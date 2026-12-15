"""FP16 Qwen4 one-token convolution, SiLU, Q/K normalisation and recurrence.

The whole update uses one CUDA grid. Each CTA owns 8 or 16 columns of a
single value head. Neighbouring CTAs reuse the same four-tap inputs, so
the convolution writes a separate next history and never races its readers.
The recurrent matrix is partitioned by column and updated in place.
"""

from __future__ import annotations

import ctypes
from contextlib import contextmanager
from contextvars import ContextVar
from functools import cache, wraps

import torch
from torch.nn import functional as F

from scripts import qwen4_speed_conv as conv
from scripts import qwen4_speed_delta as delta

_DIRECT = ContextVar("rq4_direct_state", default=False)
_BINDING = ContextVar("rq4_state_address", default=None)

_CUDA = r"""
namespace {
__device__ __forceinline__ half activate(const half *x, const half *w,
        const half *history, half *next, const half *lut, int i, bool save) {
    int p = i*4;
    half a=history[p+1], b=history[p+2], c=history[p+3], d=x[i];
    if(save){
        next[p]=a; next[p+1]=b; next[p+2]=c; next[p+3]=d;
    }
    float sum=mul(__half2float(a),__half2float(w[p]));
    sum=add(sum,mul(__half2float(b),__half2float(w[p+1])));
    sum=add(sum,mul(__half2float(c),__half2float(w[p+2])));
    sum=add(sum,mul(__half2float(d),__half2float(w[p+3])));
    return lut[32768 + int(__half_as_short(__float2half_rn(sum==0.f ? 0.f : sum)))];
}

// One warp per vector, using the same vectorised ATen sum as normalize.
__device__ __forceinline__ void unit(float *v, int lane, bool query){
    float u[4], acc=0.f;
    #pragma unroll
    for(int i=0;i<4;++i){
        u[i]=v[lane*4+i];
        acc=add(acc,mul(u[i],u[i]));
    }
    #pragma unroll
    for(int d=16;d;d/=2) acc=add(acc,__shfl_down_sync(mask,acc,d));
    float inv=rsqrtf(add(__shfl_sync(mask,acc,0),1.e-6f));
    #pragma unroll
    for(int i=0;i<4;++i){
        float f=mul(u[i],inv);
        v[lane*4+i]=query ? mul(f,0.08838834764831845f):f;
    }
}

template<int Segments>
__global__ void joint_update(const half *x, const half *w, const half *history,
        half *next, const half *lut, const float *g, const half *beta, float *state, half *out,
        float * const *live){
    if (live) state = *live;
    constexpr int T=8, width=T*Segments;
    int h=blockIdx.y, b=threadIdx.y, seg=threadIdx.z;
    int lane=b*T+threadIdx.x, t=seg*128+lane;
    int first=blockIdx.x*width, local=seg*T+threadIdx.x, col=first+local;
    int base=(h*128+b)*128+col;
    __shared__ float qk[256], value[width], scratch[Segments][2][16*T];
    #pragma unroll
    for(int i=t;i<256;i+=Segments*128){
        int channel=(h/2)*128+i%128+(i/128)*2048;
        qk[i]=__half2float(activate(x,w,history,next,lut,channel,first==0 && h%2==0));
    }
    if(t<width)
        value[t]=__half2float(activate(x,w,history,next,lut,4096+h*128+first+t,true));
    float s[8], key[8], decay=expf(g[h]);
    #pragma unroll
    for(int j=0;j<8;++j) s[j]=mul(state[base+j*2048],decay);
    __syncthreads();
    if(t<64) unit(qk+(t/32)*128,t%32,t<32);
    __syncthreads();
    float acc=0.f;
    #pragma unroll
    for(int j=0;j<8;++j){
        key[j]=qk[128+b+j*16];
        acc=add(acc,mul(s[j],key[j]));
    }
    float mem=finish<T>(acc,scratch[seg][0]);
    float diff=mul(__fsub_rn(value[local],mem),__half2float(beta[h]));
    float result=0.f;
    #pragma unroll
    for(int j=0;j<8;++j){
        float updated=add(s[j],mul(key[j],diff));
        state[base+j*2048]=updated;
        result=add(result,mul(updated,qk[b+j*16]));
    }
    result=finish<T>(result,scratch[seg][1]);
    if(!b) out[h*128+col]=__float2half_rn(result);
}
}
extern "C" const char* rq_joint(const half* x,const half* w,const half* history,half* next,
       const half* lut,const float* g,const half* beta,float* state,half* out,
       float * const *live,int width,cudaStream_t stream){
    if(width==16) joint_update<2><<<dim3(8,32),dim3(8,16,2),0,stream>>>(
        x,w,history,next,lut,g,beta,state,out,live);
    else joint_update<1><<<dim3(16,32),dim3(8,16),0,stream>>>(
        x,w,history,next,lut,g,beta,state,out,live);
    cudaError_t status=cudaGetLastError();
    return status==cudaSuccess ? nullptr : cudaGetErrorString(status);
}
"""


@cache
def _compile(device):
    lib = delta._compile(device, _CUDA)
    lib.rq_joint.argtypes = [ctypes.c_void_p] * 10 + [ctypes.c_int, ctypes.c_void_p]
    lib.rq_joint.restype = ctypes.c_char_p
    return lib


class _Live:
    """Bind only the current request's matrix on the owning replay stream."""

    def __init__(self, state):
        self.static = state
        self.pointer = state.new_empty((), dtype=torch.long)
        self.address = None
        self.used = False
        self.select(state)

    def select(self, state):
        if (
            state.shape != (1, 32, 128, 128)
            or state.device != self.pointer.device
            or state.dtype != torch.float32
            or not state.is_contiguous()
            or state.is_neg()
        ):
            raise ValueError("Invalid request state for direct CUDA replay")
        address = state.data_ptr()
        if address != self.address:
            self.pointer.fill_(address)
            self.address = address


@contextmanager
def bind(state):
    if not state or not _DIRECT.get():
        yield None
        return
    binding = _Live(state[1])
    token = _BINDING.set(binding)
    try:
        yield binding
        if not binding.used:
            raise RuntimeError("No joint update in direct-state capture")
    finally:
        _BINDING.reset(token)


def _address(state):
    binding = _BINDING.get()
    if binding is None:
        return None
    if binding.used or state is not binding.static or not torch.cuda.is_current_stream_capturing():
        raise RuntimeError("Expected exactly one captured update to the shadow state")
    binding.used = True
    return binding.pointer.data_ptr()


def _launch(x, weight, history, g, beta, state, width):
    q, k, v = x.reshape(1, 1, 64, 128).split((16, 16, 32), dim=2)
    if not delta._layout(q, k, v, g, beta, state) or not conv._layout(
        x, history, weight, None, "silu"
    ):
        raise ValueError("Invalid joint kernel arguments")
    with torch.cuda.device(x.device):
        lib = _compile(x.device)
        lut = conv._silu_table(x.device)
        out = torch.empty_like(v)
        next_history = torch.empty_like(history)
        inputs = (x, weight, history, next_history, lut, g, beta, state, out)
        error = lib.rq_joint(
            *(t.data_ptr() for t in inputs),
            _address(state),
            width,
            torch.cuda.current_stream().cuda_stream,
        )
        if error:
            raise RuntimeError(f"Joint CUDA launch failed: {error.decode()}")
        history.copy_(next_history)
    return out


def _ready(layer, hidden, kv, mask, extra):
    if (
        extra
        or mask is not None
        or layer.training
        or torch.is_grad_enabled()
        or torch.is_autocast_enabled()
        or hidden.shape != (1, 1, 2048)
        or not hidden.is_cuda
        or hidden.dtype != torch.float16
        or layer.activation != "silu"
        or layer.conv1d.bias is not None
        or (layer.num_k_heads, layer.num_v_heads, layer.head_k_dim, layer.head_v_dim)
        != (16, 32, 128, 128)
    ):
        return None
    state = delta._owned(kv, layer.layer_idx, hidden)
    if state is None or kv.is_recording_past(layer.layer_idx):
        return None
    history = kv.get_conv_state(layer.layer_idx, state_idx=0)
    if history is None or history.device != hidden.device:
        return None
    return history, state


def _step(layer, hidden, kv, history, state, width):
    x = layer.in_proj_qkv(hidden).transpose(1, 2)
    z = layer.in_proj_z(hidden)
    b = layer.in_proj_b(hidden)
    a = layer.in_proj_a(hidden)
    g = -layer.A_log.float().exp() * F.softplus(a.float() + layer.dt_bias)
    weight = layer.conv1d.weight.squeeze(1)
    out = _launch(x, weight, history, g, b.sigmoid(), state, width)
    kv.increase_count(layer.layer_idx, 0)
    kv.update_recurrent_state(state, layer.layer_idx)
    norm = layer.norm(out.reshape(-1, 128), z.reshape(-1, 128))
    return layer.out_proj(norm.reshape(1, 1, -1))


@contextmanager
def accelerated(width=16, *, direct=False):
    from transformers.models.qwen4_moe.modeling_qwen4_moe import Qwen4MoeTextGatedDeltaNet

    if width not in (8, 16):
        raise ValueError("Expected 8 or 16 columns")
    original = Qwen4MoeTextGatedDeltaNet.forward
    stats = {"fused": 0, "inplace": 0, "fallback": 0, "width": width, "direct": direct}

    @wraps(original)
    def forward(self, hidden_states, cache=None, attention_mask=None, **kwargs):
        pair = _ready(self, hidden_states, cache, attention_mask, kwargs)
        if pair is None:
            if hidden_states.shape[:2] == (1, 1):
                stats["fallback"] += 1
            return original(
                self, hidden_states, cache=cache, attention_mask=attention_mask, **kwargs
            )
        out = _step(self, hidden_states, cache, *pair, width)
        stats["fused"] += 1
        stats["inplace"] += 1
        return out

    Qwen4MoeTextGatedDeltaNet.forward = forward
    token = _DIRECT.set(direct)
    try:
        yield stats
    finally:
        _DIRECT.reset(token)
        Qwen4MoeTextGatedDeltaNet.forward = original
