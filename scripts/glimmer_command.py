"""A single Metal command buffer per decode step with the exact compact cache."""

import ctypes as ct
import subprocess
import tempfile
from collections import OrderedDict
from pathlib import Path

import numpy as np
import torch

from scripts import glimmer_compact as compact
from scripts import glimmer_fast as fast
from scripts import glimmer_grouped as grouped
from scripts import glimmer_study as gl

SOURCE = compact.SHADER.with_name("glimmer_command.mm")
VARIANTS = {
    "base": (4, ""),
    "two": (2, ""),
    "mask": (4, "GC_MASK"),
    "two-mask": (2, "GC_MASK"),
    "bytes": (4, "GC_BYTES"),
    "stream": (4, "GC_STREAM"),
}


class Dispatch(ct.Structure):
    _fields_ = [
        ("op", ct.c_uint32),
        ("threads", ct.c_uint32),
        ("group", ct.c_uint32),
        ("count", ct.c_uint32),
        ("buffers", ct.c_void_p * 13),
        ("offset", ct.c_uint32),
        ("local", ct.c_int32),
        ("offsets", ct.c_uint32 * 13),
    ]


def commands():
    with tempfile.TemporaryDirectory() as d:
        lib = Path(d) / "command.dylib"
        subprocess.run(
            [
                "c++",
                "-std=c++17",
                "-fobjc-arc",
                "-O3",
                "-shared",
                "-framework",
                "Metal",
                "-framework",
                "Foundation",
                str(SOURCE),
                "-o",
                str(lib),
            ],
            check=True,
        )
        bridge = ct.CDLL(str(lib))
    bridge.gc_init.argtypes = [ct.c_char_p]
    bridge.gc_init.restype = ct.c_void_p
    bridge.gc_forward.argtypes = [ct.c_void_p, ct.POINTER(Dispatch), ct.c_uint32, ct.c_uint32]
    bridge.gc_forward.restype = ct.c_int
    bridge.gc_read_hidden.argtypes = [
        ct.c_void_p,
        ct.c_void_p,
        ct.c_void_p,
        ct.c_uint32,
        ct.c_void_p,
        ct.c_size_t,
    ]
    bridge.gc_read_hidden.restype = ct.c_int
    bridge.gc_free.argtypes = [ct.c_void_p]
    bridge.gc_free.restype = None
    return bridge


def pointer(t, *, aligned=False):
    if (
        t.device.type != "mps"
        or not t.is_contiguous()
        or (t.storage_offset() and (not aligned or t.storage_offset() % 64))
        or t.storage_offset() * t.element_size() >= 1 << 32
        or t.dtype not in (torch.int32, torch.float32)
        or not t.numel()
        or t.untyped_storage().nbytes() < t.nbytes + t.storage_offset() * t.element_size()
    ):
        raise ValueError("Expected a contiguous Metal allocation")
    return t.untyped_storage().data_ptr()


class Native(grouped.Grouped):
    def __init__(
        self,
        session,
        state,
        bridge,
        *,
        split=None,
        projection_threads=64,
        batch=1,
        variant="base",
        capture_mid=False,
    ):
        if not isinstance(session.gpu, compact.Compact):
            raise TypeError("Need compact resident weights")
        if projection_threads not in (32, 64, 128, 256):
            raise ValueError("Bad projection thread count")
        super().__init__(session, state)
        rows = getattr(session.gpu, "native_rows", None)
        if variant != "base":
            if variant not in VARIANTS or type(session.gpu) is not compact.UniformFour:
                raise ValueError("Variant requires a uniform-four cache")
            rows, define = VARIANTS[variant]
        if batch not in (1, 2, 4, 8) or (batch > 1 and not rows):
            raise ValueError("Invalid native verify batch")
        self.batch = batch
        self.completed = False
        self.checked_hidden = False
        if batch > 1 and not hasattr(state, "draft_inputs"):
            # The verifier often reuses draft embeddings. Bound this cache
            # to 128 pairs of 6656 floats per chat (about 6.5 MiB).
            state.draft_inputs = OrderedDict()
        source = session.gpu.source
        if rows is not None:
            if not isinstance(session.gpu, compact.Uniform) or rows not in (2, 4):
                raise ValueError("Invalid fixed-width native projection")
            source = f"#define GC_ROWS {rows}\n#define GC_BATCH {batch}\n"
            if variant != "base" and define:
                source += f"#define {define} 1\n"
            if isinstance(session.gpu, compact.PackedFour):
                if any(not p.identity for p in session.cache.values()):
                    raise ValueError("Packed rows require identity projection order")
                source += "#define GC_PACKED_ROWS 1\n" + session.gpu.source + "\n"
            elif getattr(session.gpu, "prescale", False):
                source += "#define GC_MASK 1\n"
            elif session.gpu.unpack_bytes:
                source += "#define GC_BYTES 1\n"
            source += compact.SHADER.with_name("glimmer_uniform.metal").read_text()
        self.bridge = bridge
        if batch > 1:
            self.tmp = [t.new_empty(batch, t.numel()) for t in self.tmp]
        self.x = torch.empty(
            (batch, 6656) if batch > 1 else (6656,), device="mps", dtype=torch.float32
        )
        self.y = torch.empty_like(self.x)
        self.mid = torch.empty_like(self.x) if capture_mid else None
        self.tmp_out = torch.empty_like(self.x)
        self.logits = self.x.new_empty((batch, 202048) if batch > 1 else (202048,))
        q, k, v, gate, a, u, w, h = self.tmp
        ops = []
        # Keep every referenced tensor alive for the entire dispatch list.
        self.owned = []

        def add(op, n, size, *tensors, local=0, offset=0):
            if op in (0, 3, 5):
                if rows:
                    n = n * 2 // rows
                size = projection_threads
                if n % size:
                    raise ValueError("Unaligned projection")
            else:
                n *= batch
            self.owned.extend(tensors)
            addresses = (ct.c_void_p * 13)(*(pointer(t, aligned=True) for t in tensors))
            offsets = (ct.c_uint32 * 13)(*(t.storage_offset() * t.element_size() for t in tensors))
            ops.append(Dispatch(op, n, size, len(tensors), addresses, offset, local, offsets))

        def dot(p, x, y, row=0):
            if p.width != x.shape[-1] or p.width % 512 or p.rows % 4 or row + p.rows > y.shape[-1]:
                raise ValueError("Invalid compact projection")
            if batch > 1 and ((p.rows == 6656) != (y.shape[-1] == 6656)):
                raise ValueError("Invalid batched output stride")
            add(3, p.rows * 16, 64, p.codes, p.coeff, x, y, offset=row * 4)

        if split is None:
            split = isinstance(session.gpu, compact.Split)
        if getattr(state, "bits", 0):
            split = True
        group = 256 if split else 32
        att_input = self.y
        for i, (att, ff, kn, qn, ao, down, post, pre, postff, next_norm) in enumerate(self.layers):
            local = 1 if i % 4 != 3 else -1
            add(0, 8704 * 16, 64, *att, att_input, q, k, v, gate)
            add(1, 64, 32, k, v, kn, state.phase, state.kv[i], local=local)
            add(2, group * 32, group, q, gate, qn, state.phase, state.kv[i], a, local=local)
            dot(ao, a, self.tmp_out)
            add(4, 256, 256, self.tmp_out, post, self.x, pre, self.y)
            add(5, 39936 * 16, 64, *ff, self.y, u, w)
            add(6, 4992, 64, u, w, h)
            dot(down, h, self.tmp_out)
            # Route the normalised block-36 result to its own buffer so it
            # survives subsequent writes to y. No extra Metal dispatch.
            att_input = self.mid if capture_mid and i == 35 else self.y
            add(4, 256, 256, self.tmp_out, postff, self.x, next_norm, att_input)
        for row in range(0, 202048, 8192):
            dot(session.cache["output.weight", row], self.y, self.logits, row)
        self.ops = (Dispatch * len(ops))(*ops)
        src = fast.SHADER.with_name("glimmer_step.metal").read_text() + "\n" + source
        if getattr(state, "bits", 0):
            src = state.source + src
        if split:
            src = "#define GL_SPLIT_ATTENTION 1\n" + src
        self.program = bridge.gc_init(src.encode())
        if not self.program:
            raise RuntimeError("Metal compilation failed")

    def close(self):
        if self.program:
            self.bridge.gc_free(self.program)
            self.program = None

    def read_hidden(self, count, layers):
        if (
            not self.program
            or not self.completed
            or not 1 <= count <= self.batch
            or layers not in ((36,), (52,), (36, 52))
        ):
            raise ValueError("Invalid hidden read")
        tensors = {36: self.mid, 52: self.y}
        if any(tensors[k] is None for k in layers):
            raise ValueError("Missing hidden buffer")
        # These are dedicated, zero-offset FP32 tensors. Copy the
        # confirmed rows before the next call reuses the buffers.
        dst = np.empty((count, len(layers), 6656), dtype=np.float32)
        args = [pointer(tensors[k]) if k in layers else None for k in (36, 52)]
        code = self.bridge.gc_read_hidden(self.program, *args, count, dst.ctypes.data, dst.nbytes)
        if code == -2 or not self.checked_hidden:
            ref = np.stack(
                [tensors[k].reshape(self.batch, 6656)[:count].cpu().numpy() for k in layers], axis=1
            )
            if code == -2:
                return ref
            if code or not np.array_equal(dst.view(np.uint32), ref.view(np.uint32)):
                raise RuntimeError("Metal hidden read mismatch")
            self.checked_hidden = True
        elif code:
            raise RuntimeError("Metal hidden read failed")
        return dst

    def __call__(self, token, pos):
        self.completed = False
        if not self.program or not 0 <= pos <= self.state.kv[0].shape[0] - self.batch:
            raise ValueError("Invalid native invocation")
        if self.batch == 1 and not hasattr(self.state, "draft_inputs"):
            if not 0 <= token < 202048:
                raise ValueError("Invalid token")
            self.x.copy_(gl.norm(self.session.embed(token)))
            self.y.copy_(gl.norm(self.x, self.session.norms["blk.0.attn_norm.weight"]))
        else:
            tokens = [token] if self.batch == 1 else token
            if len(tokens) != self.batch or any(not 0 <= t < 202048 for t in tokens):
                raise ValueError("Invalid verify tokens")
            # MPS uses a different sum order for a batched RMSNorm. Even a
            # one-ulp change can cross a KV centroid boundary later on.
            entries = self.state.draft_inputs
            for i, t in enumerate(tokens):
                if t not in entries:
                    x = gl.norm(self.session.embed(t))
                    entries[t] = (x, gl.norm(x, self.session.norms["blk.0.attn_norm.weight"]))
                    if len(entries) > 128:
                        entries.popitem(last=False)
                entries.move_to_end(t)
                x, y = entries[t]
                (self.x if self.batch == 1 else self.x[i]).copy_(x)
                (self.y if self.batch == 1 else self.y[i]).copy_(y)
        torch.mps.synchronize()
        code = self.bridge.gc_forward(self.program, self.ops, len(self.ops), pos)
        if code:
            raise RuntimeError(f"Metal dispatch failed ({code})")
        self.completed = True
        return self.session.logits(self.logits)
