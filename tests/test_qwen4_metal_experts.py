"""Direct Metal vs native CPU parity, including byte strides and mapped sidecars."""

from __future__ import annotations

import ctypes
import json
import os
import platform
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

pytestmark = pytest.mark.skipif(
    platform.system() != "Darwin" or platform.machine() != "arm64",
    reason="Apple silicon required",
)
_NATIVE = Path(__file__).resolve().parents[1] / "native"
_COST = np.array([0, 28, 34, 50, 66])
_BRIDGE = r"""
#include "qwen4_metal.h"
#include <chrono>
#include <string>

extern "C" const char * check(const uint8_t *file, size_t size, const unsigned *view,
        const float *x, const int32_t *ids, float *actual, float *expected,
        int tokens, int repeats, double *us) {
    static thread_local std::string error;
    try {
        rq4::Projection layer[256][3];
        for (int i=0; i<256; ++i) {
            for (int j=0; j<3; ++j, view+=4) {
                auto &p = layer[i][j];
                p = {file+view[0], reinterpret_cast<const int8_t *>(file+view[1]),
                    reinterpret_cast<const float *>(file+view[2]), int(view[3]),
                    j==2 ? 2048 : 512, j==2 ? 512 : 2048};
                rq4::validate(p, rq4::bytes(p.bits,p.rows,p.width), p.width,
                              p.bits == 1 ? 3 : 1 << p.bits);
            }
        }
        rq4::MetalExperts gpu(file,size,layer);
        auto run = [&](){gpu.run(x,2051*4,ids,256*4,actual,2053*4,tokens);};
        run();
        for (int i=0; i<repeats; ++i) {
            const auto start = std::chrono::steady_clock::now();
            run();
            us[i] = std::chrono::duration<double,std::micro>(
                std::chrono::steady_clock::now()-start).count();
        }
        for (int n=0; n<tokens; ++n) {
            for (int k=0; k<8; ++k) {
                auto &p=layer[ids[256*n+k]];
                float rotated[2048], gate[512], up[512];
                rq4::rotate(x+n*2051,p[0].signs,rotated,2048);
                rq4::project(p[0],rotated,gate,0,512);
                rq4::project(p[1],rotated,up,0,512);
                for (int j=0;j<512;++j) gate[j]=(gate[j]/(1.f+std::exp(-gate[j])))*up[j];
                rq4::matvec(p[2],gate,expected+(8*n+k)*2053,0,2048);
            }
        }
        return nullptr;
    } catch (const std::exception &e) { error=e.what(); return error.c_str(); }
}
"""


@pytest.fixture(scope="module")
def bridge(tmp_path_factory):
    if not shutil.which("clang++"):
        pytest.skip("clang++ is unavailable")
    path = tmp_path_factory.mktemp("q4_metal") / "experts.dylib"
    subprocess.run(
        [
            "clang++",
            "-std=c++17",
            "-O3",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-fobjc-arc",
            "-I",
            str(_NATIVE),
            "-dynamiclib",
            str(_NATIVE / "qwen4_metal.mm"),
            "-x",
            "c++",
            "-",
            "-framework",
            "Foundation",
            "-framework",
            "Metal",
            "-o",
            str(path),
        ],
        input=_BRIDGE,
        text=True,
        check=True,
    )
    kernel = ctypes.CDLL(str(path)).check
    ptr = ctypes.c_void_p
    kernel.argtypes = [
        ptr,
        ctypes.c_size_t,
        ptr,
        ptr,
        ptr,
        ptr,
        ptr,
        ctypes.c_int,
        ctypes.c_int,
        ptr,
    ]
    kernel.restype = ctypes.c_char_p
    return kernel


def _fixture(path):
    rng = np.random.default_rng(17)
    views = np.empty((256, 3, 4), dtype=np.uint32)
    with path.open("xb") as f:
        for bits in range(1, 5):
            book = f.tell()
            levels = 3 if bits == 1 else 1 << bits
            f.write(np.linspace(-1, 1, levels, dtype="<f4").tobytes())
            signs = f.tell()
            f.write(rng.choice([-1, 1], 2048).astype("i1").tobytes())
            packed = f.tell()
            f.write(rng.uniform(0.001, 0.028, 8192).astype("<f2").tobytes())
            codes = rng.integers(
                243 if bits == 1 else 256, size=(8192, _COST[bits] - 2), dtype="u1"
            )
            if bits == 1:
                codes[:, -1] %= 27
            f.write(codes.tobytes())
            for k in range(3):
                views[(bits - 1 - k) % 4 :: 4, k] = [packed, signs, book, bits]
    return views


def _views(path):
    with path.open("rb") as stream:
        n = int.from_bytes(stream.read(8), "little")
        header = json.loads(stream.read(n))

        def start(key):
            return 8 + n + header[key]["data_offsets"][0]

        stream.seek(start("bits"))
        bits = np.frombuffer(stream.read(256 * 3 * 8), dtype="<i8").reshape(256, 3)
    views = np.empty((256, 3, 4), dtype=np.uint32)
    offset = start("codes")
    for e, row in enumerate(bits):
        for k, b in enumerate(row):
            signs = start("down_signs") + e * 512 if k == 2 else start("signs") + e * 2048
            views[e, k] = [offset, signs, start(f"book{b}"), b]
            offset += 8192 * int(_COST[b])
    assert offset == start("codes") + header["codes"]["shape"][0]
    return views


def _check(kernel, path, views, tokens, *, invalid=False, repeats=1):
    mapped = np.memmap(path, dtype=np.uint8, mode="r")
    rng = np.random.default_rng(733)
    x = rng.normal(size=(tokens, 2051)).astype("<f4")
    ids = rng.integers(256, size=(tokens, 256), dtype="<i4")
    ids[0, :8] = [0, 1, 2, 3, 4, 5, 6, -1 if invalid else 0]
    out = np.full((tokens * 8, 2053), -93, dtype="<f4")
    ref = out.copy()
    us = np.empty(repeats)
    error = kernel(
        mapped.ctypes.data,
        mapped.nbytes,
        views.ctypes.data,
        x.ctypes.data,
        ids.ctypes.data,
        out.ctypes.data,
        ref.ctypes.data,
        tokens,
        repeats,
        us.ctypes.data,
    )
    if invalid:
        assert error and b"invalid routed expert" in error
        return
    if error and b"unified-memory GPU is required" in error:
        pytest.skip(error.decode())
    assert not error, error
    assert np.all(out[:, 2048:] == -93)
    delta = (out - ref)[:, :2048]
    relative = np.linalg.norm(delta) / np.linalg.norm(ref[:, :2048])
    print(
        path.name,
        tokens,
        "tokens, median us",
        round(float(np.median(us)), 1),
        "max",
        float(abs(delta).max()),
        "rel L2",
        float(relative),
    )
    assert relative < 2e-6
    np.testing.assert_allclose(out, ref, rtol=1e-5, atol=5e-6)


def test_mapped_split_experts(bridge, tmp_path):
    path = tmp_path / "fixture.bin"
    views = _fixture(path)
    _check(bridge, path, views, 1)
    _check(bridge, path, views, 3)
    _check(bridge, path, views, 1, invalid=True)


def test_verified_checkpoint_layer(bridge):
    sample = os.getenv("RQ4_EXPERT_SAMPLE")
    if not sample:
        pytest.skip("Set RQ4_EXPERT_SAMPLE to a layerNN.safetensors file")
    path = Path(sample)
    views = _views(path)
    _check(bridge, path, views, 1, repeats=21)
    _check(bridge, path, views, 3, repeats=3)
