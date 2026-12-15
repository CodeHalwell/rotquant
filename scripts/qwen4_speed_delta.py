"""Experimental Qwen4 FP16 single-token Gated DeltaNet with explicit FP32 rounding.

The CUDA kernel targets the 16 Q/K heads and 32 value heads in Qwen4-35B-A3B.
"torch" retains the ATen reductions, "state" moves both state contractions to
CUDA, and "full" also moves the Q/K normalisation and decay to CUDA.
"""

from __future__ import annotations

import ctypes
import subprocess
from contextlib import contextmanager
from contextvars import ContextVar
from functools import cache, wraps
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from rotquant.trit_cuda import _nvcc

VARIANTS = ("torch", "state", "full")
_OWNED = ContextVar("delta_cache_owner", default=None)

_CUDA = r"""
#include <cuda_runtime.h>
#include <cuda_fp16.h>

namespace {
constexpr unsigned mask = 0xffffffffu;
__device__ __forceinline__ float add(float a,float b){return __fadd_rn(a,b);}
__device__ __forceinline__ float mul(float a,float b){return __fmul_rn(a,b);}

// Contiguous 128-wide ATen sum: four adjacent scalars per lane followed
// by decreasing warp offsets, matching Reduce.cuh vectorized input.
__global__ void normalize(const half* q, const half* k, const float* g,
                          float* vectors, float* decay) {
    int h=blockIdx.x, lane=threadIdx.x;
    int pos=(h%16)*128+lane*4;
    const half* src=(h<16 ? q:k)+pos;
    float v[4], acc=0;
    #pragma unroll
    for(int i=0;i<4;++i){
        v[i]=__half2float(src[i]);
        acc=add(acc,mul(v[i],v[i]));
    }
    #pragma unroll
    for(int d=16;d;d/=2) acc=add(acc,__shfl_down_sync(mask,acc,d));
    float inv=rsqrtf(add(__shfl_sync(mask,acc,0),1.e-6f));
    #pragma unroll
    for(int i=0;i<4;++i){
        float x=mul(v[i],inv);
        vectors[h*128+lane*4+i]=h<16 ? mul(x,0.08838834764831845f):x;
    }
    if(!lane) decay[h]=expf(g[h]);
}

// For sum(-2) on contiguous [1,32,128,128], ATen vectorises 4 outputs,
// uses blockDim=(32,4), and vt0=4. Each of the sixteen independent sums
// therefore visits rows b,b+16,...; combine vt0 in order and then y=2,1.
// Grouping four adjacent buckets in a warp avoids a second block barrier.
template<int T>
__device__ __forceinline__ float finish(float acc, float *buf) {
    int x=threadIdx.x, b=threadIdx.y;
    int base=(b%4)*T+x;
    buf[b*T+x]=acc;
    __syncthreads();
    float v=add(add(add(buf[base],buf[base+4*T]),buf[base+8*T]),buf[base+12*T]);
    v=add(v,__shfl_xor_sync(mask,v,T*2));
    v=add(v,__shfl_xor_sync(mask,v,T));
    return __shfl_sync(mask,v,(threadIdx.y*T+threadIdx.x)%32/(T*4)*(T*4)+x);
}

template<int T>
__global__ void delta(const float *vectors, const half* v, const float* decay,
                      const half* beta,const float* initial, half* out, float* final) {
    int h=blockIdx.y, col=blockIdx.x*T+threadIdx.x, bucket=threadIdx.y;
    const int vec=(h/2)*128+bucket;
    const int base=(h*128+bucket)*128+col;
    __shared__ float scratch[2][16*T];
    float s[8], key[8], mem=0.f;
    #pragma unroll
    for(int j=0;j<8;++j){
        s[j]=mul(initial[base+j*16*128],decay[h]);
        key[j]=vectors[2048+vec+j*16];
        mem=add(mem,mul(s[j],key[j]));
    }
    mem=finish<T>(mem,scratch[0]);
    float diff=mul(__fsub_rn(__half2float(v[h*128+col]),mem),__half2float(beta[h]));
    float result=0.f;
    #pragma unroll
    for(int j=0;j<8;++j){
        float state=add(s[j],mul(key[j],diff));
        final[base+j*16*128]=state;
        result=add(result,mul(state,vectors[vec+j*16]));
    }
    result=finish<T>(result,scratch[1]);
    if (!bucket) out[h*128+col]=__float2half_rn(result);
}

// Conservative path materialises only the elementwise products for ATen.
template<bool Update>
__global__ void products(const float *vectors, const float *decay, const float *initial,
                         const float *diff, float *work, float *final) {
    int i=blockIdx.x*blockDim.x+threadIdx.x, h=i/(128*128);
    int vec=(h/2)*128+(i/128)%128;
    float state=mul(initial[i],decay[h]);
    float key=vectors[2048+vec];
    if constexpr (Update) {
        state=add(state,mul(key,diff[h*128+i%128]));
        final[i]=state;
        work[i]=mul(state,vectors[vec]);
    } else work[i]=mul(state,key);
}
}

extern "C" const char* rq_delta(const half* q,const half* k,const half* v,
                                const float* g,const half* beta,const float* initial,
                                float* vectors,float* decay,half* out,float* final,
                                float* work,const float* diff,int mode,int tile,cudaStream_t stream){
    if(mode==2) normalize<<<32,32,0,stream>>>(q,k,g,vectors,decay);
    if(mode==0) products<false><<<2048,256,0,stream>>>(vectors,decay,initial,nullptr,work,nullptr);
    else if(mode==3) products<true><<<2048,256,0,stream>>>(vectors,decay,initial,diff,work,final);
    else if(tile==8) delta<8><<<dim3(16,32),dim3(8,16),0,stream>>>(vectors,v,decay,beta,initial,out,final);
    else delta<4><<<dim3(32,32),dim3(4,16),0,stream>>>(vectors,v,decay,beta,initial,out,final);
    cudaError_t status=cudaGetLastError();
    return status==cudaSuccess ? nullptr : cudaGetErrorString(status);
}
"""


@cache
def _compile(device, extra=""):
    cap = torch.cuda.get_device_capability(device)
    with TemporaryDirectory(prefix="qwen4-delta-") as folder:
        src = Path(folder, "delta.cu")
        src.write_text(_CUDA + extra)
        lib = Path(folder, "delta.so")
        command = [
            _nvcc(),
            "-O3",
            "-std=c++17",
            "--fmad=false",
            "--shared",
            "-Xcompiler=-fPIC",
            f"-arch=sm_{cap[0]}{cap[1]}",
            str(src),
            "-o",
            str(lib),
        ]
        result = subprocess.run(command, check=False, capture_output=True, text=True)
        if result.returncode:
            raise RuntimeError(f"Delta CUDA build failed: {result.stderr}")
        module = ctypes.CDLL(str(lib))
    module.rq_delta.argtypes = [ctypes.c_void_p] * 12 + [
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_void_p,
    ]
    module.rq_delta.restype = ctypes.c_char_p
    return module


def _layout(q, k, v, g, beta, initial):
    return all(
        t is not None
        and t.shape == shape
        and t.dtype == dtype
        and t.device == q.device
        and t.layout == torch.strided
        and t.is_contiguous()
        and not t.is_neg()
        for t, shape, dtype in (
            (q, (1, 1, 16, 128), torch.float16),
            (k, (1, 1, 16, 128), torch.float16),
            (v, (1, 1, 32, 128), torch.float16),
            (g, (1, 1, 32), torch.float32),
            (beta, (1, 1, 32), torch.float16),
            (initial, (1, 32, 128, 128), torch.float32),
        )
    )


def _vectors(q, k):
    # Match both original per-row reductions while avoiding head repetition.
    vectors = torch.cat((q, k), dim=2).float()
    vectors *= torch.rsqrt((vectors * vectors).sum(-1, keepdim=True) + 1e-6)
    vectors[:, :, :16] /= 128**0.5
    return vectors


def _launch(q, k, v, g, beta, initial, variant, tile, overwrite):
    with torch.cuda.device(q.device):
        library = _compile(q.device)
        stream = torch.cuda.current_stream(q.device)
        if variant == "full":
            vectors = initial.new_empty(4096)
            decay = torch.empty_like(g)
        else:
            vectors = _vectors(q, k)
            decay = g.exp()
        final = initial if overwrite else torch.empty_like(initial)
        out = torch.empty_like(v)
        work = torch.empty_like(initial) if variant == "torch" else None

        def launch(mode, diff=None):
            args = (q, k, v, g, beta, initial, vectors, decay, out, final, work, diff)
            error = library.rq_delta(
                *(t.data_ptr() if t is not None else None for t in args),
                mode,
                tile,
                stream.cuda_stream,
            )
            if error:
                raise RuntimeError(f"Delta CUDA launch failed: {error.decode()}")

        launch(VARIANTS.index(variant))
        if work is not None:
            memory = work.sum(-2)
            diff = (v[:, 0].float() - memory) * beta[:, 0].float().unsqueeze(-1)
            launch(3, diff)
            out = work.sum(-2)[:, None].half()
        return out, final


def _owned(cache, index, hidden):
    if (
        cache is None
        or hidden.shape[:2] != (1, 1)
        or getattr(cache, "offloading", True)
        or not hasattr(cache, "layers")
        or index >= len(cache.layers)
    ):
        return None
    layer = cache.layers[index]
    if getattr(layer, "record_past", True) or not getattr(
        layer, "is_recurrent_states_initialized", {}
    ).get(0, False):
        return None
    return layer.recurrent_states[0]


@contextmanager
def accelerated(variant="state", *, inplace=False, tile=8):
    """Temporarily specialise the FP16 one-token path. Yield dispatch counters.

    inplace permits a write only to the current layer's own already initialized
    cache when past-state recording is off. Ordinary callers retain input state.
    """
    from transformers.models.qwen4_moe import modeling_qwen4_moe as qwen4

    if variant not in VARIANTS or tile not in (4, 8):
        raise ValueError("Expected torch, state or full with a 4/8-column tile")
    original = qwen4.torch_recurrent_gated_delta_rule
    layer_type = qwen4.Qwen4MoeTextGatedDeltaNet
    forward = layer_type.forward
    counts = {"fused": 0, "fallback": 0, "inplace": 0}

    @wraps(forward)
    def owner(self, hidden_states, *args, **kwargs):
        cache = kwargs.get("cache", args[0] if args else None)
        token = _OWNED.set(_owned(cache, self.layer_idx, hidden_states))
        try:
            return forward(self, hidden_states, *args, **kwargs)
        finally:
            _OWNED.reset(token)

    @wraps(original)
    def dispatch(
        query,
        key,
        value,
        g,
        beta,
        initial_state=None,
        output_final_state=False,
        use_qk_l2norm_in_kernel=False,
        **kwargs,
    ):
        inputs = query, key, value, g, beta, initial_state
        if (
            query.is_cuda
            and torch.version.cuda
            and not torch.is_grad_enabled()
            and output_final_state
            and use_qk_l2norm_in_kernel
            and kwargs.get("cu_seqlens") is None
            and kwargs.get("seq_idx") is None
            and _layout(*inputs)
        ):
            overwrite = inplace and initial_state is _OWNED.get()
            result = _launch(*inputs, variant, tile, overwrite)
            counts["fused"] += 1
            counts["inplace"] += int(overwrite)
            return result
        counts["fallback"] += 1
        return original(
            *inputs,
            output_final_state=output_final_state,
            use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
            **kwargs,
        )

    qwen4.torch_recurrent_gated_delta_rule = dispatch
    if inplace:
        layer_type.forward = owner
    try:
        yield counts
    finally:
        qwen4.torch_recurrent_gated_delta_rule = original
        if inplace:
            layer_type.forward = forward
