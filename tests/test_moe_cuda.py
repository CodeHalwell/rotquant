"""Portable ABI and real SM75+ conformance for the direct Qwen4 routed kernels."""

import ctypes
import shutil
import subprocess
import sys
from types import SimpleNamespace

import pytest
import torch
from torch.nn import functional as F

from rotquant import moe_cuda
from rotquant.codebooks import ScalarCodebook
from rotquant.linear import QuantLinear
from rotquant.pack import PackedTensor, unpack_indices
from rotquant.quantize import QuantizedWeight
from rotquant.rotate import RandomizedHadamard


def _projection(rows, width, bits, affine, seed):
    gen = torch.Generator().manual_seed(seed)
    words = torch.randint(
        -(2**31), 2**31, (rows * width * bits // 32,), generator=gen, dtype=torch.int32
    )
    shape = (rows, width // 128)
    if affine:
        scales = torch.randint(256, shape, dtype=torch.uint8, generator=gen)
        # Exercise non-power-of-two scale metadata and a partial final block.
        blocks = (scales.numel() + 256) // 257
        offsets = torch.rand(blocks, generator=gen).mul_(0.01).half()
        steps = torch.rand(blocks, generator=gen).mul_(0.0001).half()
    else:
        scales = torch.rand(shape, generator=gen).mul_(0.03).half()
        offsets = steps = None
    q = QuantizedWeight(
        packed=PackedTensor(words, (rows * width,), bits, rows * width),
        scales=scales,
        codebook=ScalarCodebook(torch.linspace(-2, 2, 1 << bits)),
        group_size=128,
        out_features=rows,
        in_features=width,
        scale_bits_main=8 if affine else 16,
        scale_offsets=offsets,
        scale_steps=steps,
        scale_quant_group_size=257,
    )
    return QuantLinear(q, RandomizedHadamard(width, block=128, seed=seed)).eval()


@pytest.fixture(scope="module")
def packed():
    return SimpleNamespace(
        experts=[
            [
                _projection(1024, 2048, 3 + e % 2, e % 3 != 0, 2 * e),
                _projection(2048, 512, 3 + e % 2, e % 3 != 0, 2 * e + 1),
            ]
            for e in range(9)
        ]
    )


def test_exact_descriptor_addresses_and_packed_bytes(packed):
    data, descriptors = moe_cuda._pack(packed.experts)
    assert descriptors.shape == (18, 8)
    assert descriptors.nbytes == 18 * 32
    expected = 0
    for i, desc in enumerate(descriptors.tolist()):
        layer = packed.experts[i // 2][i % 2]
        q = layer.qweight
        assert desc[6:] == [q.packed.bits, 257 if q.scale_bits_main == 8 else 0]
        for tensor, start in zip(
            (
                q.packed.data,
                q.scales,
                q.scale_offsets,
                q.scale_steps,
                q.codebook.centroids,
                layer.act_rotation.signs,
            ),
            desc[:6],
            strict=True,
        ):
            if tensor is None:
                assert start == 0
                continue
            assert start == expected and start % tensor.element_size() == 0
            assert torch.equal(
                data[start : start + tensor.nbytes].view(tensor.dtype).view_as(tensor), tensor
            )
            expected += tensor.nbytes
    assert data.nbytes == expected


def test_native_mixed_quarter_unpack(tmp_path, packed):
    compiler = shutil.which("c++")
    if not compiler or sys.platform == "win32":
        pytest.skip("requires host C++17 compiler")
    path = tmp_path / "moe.so"
    source = """
#include "moe_kernel.cu"
extern "C" void decode(const uint8_t *data, const moe::Matrix *m, int *out) {
    const auto *words = reinterpret_cast<const uint32_t *>(data + m->words);
    for (int q=0; q<4; ++q)
        for (int lane=0; lane<32; ++lane)
            out[q*32+lane] = m->bits==3 ? moe::code<3>(words+q*3,lane)
                                        : moe::code<4>(words+q*4,lane);
}
"""
    subprocess.run(
        [
            compiler,
            "-std=c++17",
            "-I",
            str(moe_cuda._SOURCE.parent),
            "-shared",
            "-fPIC",
            "-x",
            "c++",
            "-",
            "-o",
            str(path),
        ],
        input=source,
        text=True,
        check=True,
    )
    decode = ctypes.CDLL(str(path)).decode
    decode.argtypes = [ctypes.c_void_p] * 3
    decode.restype = None
    data, desc = moe_cuda._pack(packed.experts)
    for i, spec in enumerate(desc):
        q = packed.experts[i // 2][i % 2].qweight
        result = torch.empty(128, dtype=torch.int32)
        decode(data.data_ptr(), spec.data_ptr(), result.data_ptr())
        first = PackedTensor(q.packed.data[: 4 * q.packed.bits], (128,), q.packed.bits, 128)
        assert torch.equal(result, unpack_indices(first))


def test_input_and_layout_guards(packed):
    x = torch.ones(2, 2048)
    ids = torch.zeros(2, 8, dtype=torch.int64)
    scores = torch.rand(2, 8)
    for args in (
        (x.half(), ids, scores),
        (x, ids.int(), scores),
        (x, ids, scores[:, :7]),
        (x, ids[:, :7], scores[:, :7]),
    ):
        with pytest.raises(ValueError, match="FP32"):
            moe_cuda._check_inputs(*args, x.device)
    with pytest.raises(ValueError, match="device"):
        moe_cuda._check_inputs(x, ids, scores, torch.device("cuda"))
    with pytest.raises(ValueError, match="experts"):
        moe_cuda._pack(packed.experts[:7])
    with pytest.raises(ValueError, match="packed Qwen4"):
        moe_cuda._pack([packed.experts[0][::-1]] * 8)
    with pytest.raises(RuntimeError, match="CUDA"):
        moe_cuda.FusedExperts(packed, "cpu")


def _branch(packed):
    gen = torch.Generator().manual_seed(197)
    return SimpleNamespace(
        experts=packed.experts,
        router=(torch.randn(len(packed.experts), 2048, generator=gen) / 50).bfloat16(),
        shared=(torch.randn(3 * 2048 * 512 + 2048, generator=gen) / 50).bfloat16(),
    )


@torch.inference_mode()
def test_full_branch_shapes_and_protected_paths(packed, monkeypatch):
    source = _branch(packed)
    x = torch.randn(3, 2048, generator=torch.Generator().manual_seed(26))
    values, expected_ids = F.linear(x, source.router.float()).softmax(-1).topk(8)
    expected_scores = values / values.sum(-1, keepdim=True)
    calls = []

    class StubExperts:
        nbytes = 42

        def __init__(self, owner, device):
            assert owner is source
            self.device = torch.device(device)

        def __call__(self, rows, ids, scores):
            calls.append((rows, ids, scores))
            return 2 * rows

    monkeypatch.setattr(moe_cuda, "FusedExperts", StubExperts)
    branch = moe_cuda.FusedMoE(source, device="cpu")
    assert branch.nbytes == 42 + 4 * (source.router.numel() + source.shared.numel())
    assert isinstance(branch.fixed, tuple)
    assert all(t.dtype == torch.float32 for t in (*branch.fixed, branch.router))
    assert torch.equal(torch.cat([t.flatten() for t in branch.fixed]), source.shared.float())
    actual = branch(x.view(1, 3, 2048))
    assert actual.shape == (1, 3, 2048)
    rows, ids, scores = calls[0]
    assert torch.equal(rows, x) and torch.equal(ids, expected_ids)
    torch.testing.assert_close(scores, expected_scores)
    d, g, u, s = source.shared.float().split([2048 * 512] * 3 + [2048])
    hidden = F.silu(x @ g.view(512, 2048).T) * (x @ u.view(512, 2048).T)
    expected = 2 * x + (x @ s.view(2048, 1)).sigmoid() * (hidden @ d.view(2048, 512).T)
    torch.testing.assert_close(actual[0], expected)
    assert branch(x[0]).shape == (2048,)
    for invalid in (x[:0], x.half(), x[:, :128]):
        with pytest.raises(ValueError, match="FP32"):
            branch(invalid)
    source.shared = source.shared[:-1]
    with pytest.raises(ValueError, match="shared expert"):
        moe_cuda.FusedMoE(source)


requires_cuda = pytest.mark.skipif(
    not torch.cuda.is_available()
    or not torch.version.cuda
    or not sys.platform.startswith("linux")
    or torch.cuda.get_device_capability() < (7, 5)
    or not moe_cuda._nvcc(),
    reason="requires Linux with SM75+ CUDA and nvcc",
)


@requires_cuda
@torch.inference_mode()
def test_full_cuda_branch(packed):
    source = _branch(packed)
    branch = moe_cuda.FusedMoE(source)
    x = torch.randn(2, 3, 2048, device="cuda").transpose(0, 1)
    rows = x.reshape(-1, 2048)
    ids, scores = moe_cuda.route(rows, branch.router)
    expected = branch.experts(rows, ids, scores) + moe_cuda.shared(rows, branch.fixed)
    with torch.autocast("cuda"):
        actual = branch(x)
    assert actual.shape == x.shape and actual.dtype == torch.float32
    torch.testing.assert_close(actual.reshape_as(expected), expected, atol=0, rtol=0)


@requires_cuda
@torch.inference_mode()
def test_cuda_mixed_routed_only_and_graph(packed, monkeypatch):
    gen = torch.Generator().manual_seed(42)
    x = torch.randn(3, 2048, generator=gen)
    scores, ids = torch.rand(3, 9, generator=gen).topk(8)
    scores = scores.softmax(-1)
    expected = torch.zeros_like(x)
    for expert, (gate_up, down) in enumerate(packed.experts):
        positions, tokens = torch.where(ids.T == expert)
        if tokens.numel():
            gate, up = gate_up(x[tokens]).chunk(2, -1)
            expected.index_add_(
                0, tokens, down(F.silu(gate) * up) * scores[tokens, positions, None]
            )
    monkeypatch.setattr(QuantizedWeight, "dequantize", lambda _: pytest.fail("dense unpack"))
    monkeypatch.setattr(moe_cuda, "_TILE", 2)
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        fused = moe_cuda.FusedExperts(packed)
        assert fused.nbytes == sum(t.nbytes for t in moe_cuda._pack(packed.experts))
        inputs = [v.cuda().repeat_interleave(2, dim=1)[:, ::2] for v in (x, ids, scores)]
        actual = fused(*inputs)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            captured = fused(*(v[:1] for v in inputs))
        graph.replay()
        bad = inputs[1].clone()
        bad[0, 0], bad[1, -1], bad[2, 1] = -1, 9, 2**32
        invalid = fused(inputs[0], bad, inputs[2])
    stream.synchronize()
    assert invalid.isnan().all()
    torch.testing.assert_close(actual.cpu(), expected, rtol=2e-4, atol=2e-5)
    torch.testing.assert_close(captured, actual[:1], rtol=0, atol=0)
