"""Check all six direct dispatches against CPU expert outputs and rank-nine recovery."""

from __future__ import annotations

import ctypes
import os
import platform
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest
from test_qwen4_metal_experts import _NATIVE, _fixture, _views
from test_qwen4_metal_experts import bridge as bridge  # noqa: PLC0414

pytestmark = pytest.mark.skipif(
    platform.system() != "Darwin" or platform.machine() != "arm64",
    reason="Apple silicon required",
)

_GRAPH = r"""
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include "qwen4_metal.h"
#include <string>
extern "C" const char * run_graph(const uint8_t *file, size_t size, const unsigned *view,
    const float *x, const int32_t *ids, const float *scores,
    const float (*coeff)[9], const float (*basis)[2048], float *out, int n) {
    static thread_local std::string error;
    try {
        @autoreleasepool {
            rq4::Projection layer[256][3];
            for (int i=0; i<256; ++i) {
                for (int j=0; j<3; ++j, view+=4) {
                    layer[i][j] = {file+view[0], reinterpret_cast<const int8_t *>(file+view[1]),
                        reinterpret_cast<const float *>(file+view[2]), int(view[3]),
                        j==2 ? 2048 : 512, j==2 ? 512 : 2048};
                }
            }
            rq4::MetalExperts op(file, size, layer);
            op.bind_graph(coeff,basis);
            auto gpu = MTLCreateSystemDefaultDevice();
            auto queue = [gpu newCommandQueue];
            auto cmd = [queue commandBuffer];
            auto enc = [cmd computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
            const size_t strides[] = {2051*4, 256*4, 13*4};
            const size_t offsets[] = {64, 128, 192, 256};
            const void *src[] = {x, ids, scores};
            void *buffers[4];
            id<MTLBuffer> data[4];
            for (int j=0; j<4; ++j) {
                size_t len = j==3 ? op.graph_rows(n)*8192 : n*strides[j];
                data[j] = [gpu newBufferWithLength:offsets[j]+len options:MTLResourceStorageModeShared];
                if (j!=3) memcpy((char *)data[j].contents + offsets[j],src[j],len);
                buffers[j] = (__bridge void *)data[j];
            }
            op.encode((__bridge void *)enc, buffers, offsets, strides, n);
            [enc endEncoding];
            [cmd commit];
            [cmd waitUntilCompleted];
            if (cmd.status != MTLCommandBufferStatusCompleted) return "graph failed";
            memcpy(out, (char *)data[3].contents + offsets[3], n*8192);
        }
        return nullptr;
    } catch (const std::exception &e) { error=e.what(); return error.c_str(); }
}
"""


@pytest.fixture(scope="module")
def direct(tmp_path_factory):
    if not shutil.which("clang++"):
        pytest.skip("clang++ is unavailable")
    path = tmp_path_factory.mktemp("q4_graph") / "graph.dylib"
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
            "objective-c++",
            "-",
            "-framework",
            "Foundation",
            "-framework",
            "Metal",
            "-o",
            str(path),
        ],
        input=_GRAPH,
        text=True,
        check=True,
    )
    fn = ctypes.CDLL(str(path)).run_graph
    ptr = ctypes.c_void_p
    fn.argtypes = [ptr, ctypes.c_size_t, *([ptr] * 7), ctypes.c_int]
    fn.restype = ctypes.c_char_p
    return fn


def _check(path, views, bridge, direct):
    rng = np.random.default_rng(7254)
    weights = np.memmap(path, mode="r", dtype="u1")
    x = rng.normal(size=(3, 2051)).astype("f4")
    ids = rng.integers(0, 256, size=(3, 256), dtype=np.int32)
    ids[0, :8] = [255, 0, 9, 58, 21, 32, 19, 6]
    scores = rng.random(size=(3, 13), dtype=np.float32)
    scores[:, :8] /= scores[:, :8].sum(axis=1, keepdims=True)
    coeff = rng.normal(0, 0.05, size=(256, 9)).astype("f4")
    basis = rng.normal(0, 0.05, size=(9, 2048)).astype("f4")
    cpu = np.empty((3, 8, 2053), dtype=np.float32)
    gpu = np.empty_like(cpu)
    args = weights.ctypes.data, weights.nbytes, views.ctypes.data
    error = bridge(
        *args, x.ctypes.data, ids.ctypes.data, gpu.ctypes.data, cpu.ctypes.data, 3, 0, None
    )
    if error and b"unified-memory GPU is required" in error:
        pytest.skip(error.decode())
    assert not error, error
    mix = scores[:, :8, None]
    expected = (mix * cpu[:, :, :2048]).sum(axis=1) + (mix * coeff[ids[:, :8]]).sum(axis=1) @ basis
    for n in [1, 3, 129]:
        order = np.arange(n) % 3
        result = np.empty((n, 2048), dtype=np.float32)
        values = [x[order], ids[order], scores[order], coeff, basis, result]
        error = direct(*args, *(a.ctypes.data for a in values), n)
        assert not error, error
        np.testing.assert_allclose(result, expected[order], rtol=1e-5, atol=5e-6)
    ids[1, 2] = 256
    result = np.empty_like(expected)
    error = direct(*args, *(a.ctypes.data for a in [x, ids, scores, coeff, basis, result]), 3)
    assert not error, error
    assert np.isnan(result[1]).all()
    np.testing.assert_allclose(result[::2], expected[::2], rtol=1e-5, atol=5e-6)


def test_graph_dispatch(bridge, direct, tmp_path):
    path = tmp_path / "fixture.bin"
    _check(path, _fixture(path), bridge, direct)


def test_graph_checkpoint_layer(bridge, direct):
    if not os.getenv("RQ4_EXPERT_SAMPLE"):
        pytest.skip("Set RQ4_EXPERT_SAMPLE to a layerNN.safetensors file")
    path = Path(os.environ["RQ4_EXPERT_SAMPLE"])
    _check(path, _views(path), bridge, direct)
