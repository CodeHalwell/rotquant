"""Opt-in Triton conformance. Set TRITON_INTERPRET=1 for the CPU interpreter."""

import os
from importlib.util import find_spec

import pytest
import torch
from torch import nn

from rotquant import kv_triton, scalar_triton
from rotquant.linear import QuantLinear
from rotquant.quantize import QuantConfig
from rotquant.rotate import RandomizedHadamard
from rotquant.scalar_cuda import fused_scalar
from rotquant.vocabulary import PackedOutputHead, VocabularyConfig, quantize_vocabulary


def test_cpu_and_pre_turing_skip_compiler_probe(monkeypatch):
    def unexpected(*args):
        pytest.fail("queried the Triton installation on an unsupported device")

    monkeypatch.setattr(scalar_triton, "find_spec", unexpected)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device: (7, 0))
    for backend in (kv_triton, scalar_triton):
        assert not backend.is_available(torch.device("cpu"))
        assert not backend.is_available(torch.device("cuda"))


@pytest.mark.parametrize("installed", [False, True])
@pytest.mark.parametrize("capability", [(7, 5), (8, 0)])
def test_triton_requires_the_optional_package(monkeypatch, installed, capability):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device: capability)
    monkeypatch.setattr(scalar_triton, "find_spec", lambda name: object() if installed else None)
    assert scalar_triton.is_available("cuda") == installed


@pytest.fixture(scope="module")
def device():
    if os.environ.get("TRITON_INTERPRET") == "1" and find_spec("triton") is not None:
        return torch.device("cpu")
    if scalar_triton.is_available("cuda") and torch.version.cuda:
        return torch.device("cuda")
    pytest.skip("requires NVIDIA SM75+ with Triton or the Triton CPU interpreter")


@pytest.mark.parametrize(
    "bits,tokens,mode",
    [
        (2, 1, "affine"),
        (3, 2, "affine"),
        (4, 1, "plain"),
        (5, 17, "affine"),
        (6, 1, "dense"),
        (8, 2, "float"),
        (4, 17, "dense"),
    ],
)
@torch.inference_mode()
def test_scalar_decode_prefill_and_vocabulary(device, bits, tokens, mode):
    dtype = torch.float32 if mode == "float" else torch.float16
    gen = torch.Generator().manual_seed(21)
    x = torch.randn(1, tokens, 256, generator=gen, dtype=dtype).to(device)
    if mode == "dense":
        owner = quantize_vocabulary(
            torch.randn(21, 256, generator=gen, dtype=dtype) / 20,
            VocabularyConfig(bits=bits, chunk_rows=13),
        )
        owner.projection_mode = "dense_equivalent"
        layer = PackedOutputHead(owner).eval().to(device)
    else:
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(137)
            layer = (
                QuantLinear.from_linear(
                    nn.Linear(256, 19, bias=mode == "affine"),
                    QuantConfig(
                        bits=bits,
                        group_size=128,
                        scale_bits=8 if mode == "affine" else 16,
                        scale_quant_group_size=16,
                    ),
                    RandomizedHadamard(256, block=128, seed=21),
                )
                .eval()
                .to(device=device, dtype=dtype)
            )
    expected = layer(x)
    if device.type == "cuda":
        with fused_scalar(strict=True, backend="triton") as stats:
            actual = layer(x)
        assert stats["triton"] == 1 and stats["fallback"] == 0
    elif mode == "dense":
        actual = torch.cat(
            [
                scalar_triton.project(x, chunk, owner.rotation, None, dense_equivalent=True)
                for chunk in owner.chunks
            ],
            dim=-1,
        )
    else:
        actual = scalar_triton.project(x, layer.qweight, layer.act_rotation, layer.bias)
    assert actual.is_contiguous()
    torch.testing.assert_close(actual, expected, atol=2e-3, rtol=2e-3)


@pytest.mark.parametrize(
    "dim,length,page,masked",
    [(64, 53, 17, True), (128, 37, 16, False), (256, 73, 1, True)],
)
@torch.inference_mode()
def test_split_attention_exact_packed_and_masked(device, dim, length, page, masked):
    pytest.importorskip("transformers")
    from rotquant.kv_adaptive import AdaptiveKVConfig
    from rotquant.kv_cache import KVQuantConfig
    from rotquant.kv_cuda import _mask, _table, fused_kv
    from rotquant.kv_runtime import RotatedKVLayer

    gen = torch.Generator().manual_seed(123)

    def inputs(*shape):
        return torch.randn(shape, generator=gen).to(device=device, dtype=torch.float16)

    config = (
        AdaptiveKVConfig(target_bits=2.75, sink_tokens=2, recent_window=3, group_size=64)
        if dim == 128
        else KVQuantConfig(
            key_bits=3,
            value_bits=2 if dim == 64 else 4,
            sink_tokens=2,
            recent_window=3,
            group_size=32,
        )
    )
    batch, heads, groups = (2, 2, 2) if dim == 64 else (1, 1, 2)
    layer = RotatedKVLayer(config, page_size=page)
    k, v = inputs(2, batch, heads, length, dim)
    layer.update(k[:, :, :-1], v[:, :, :-1])
    layer.update(k[:, :, -1:], v[:, :, -1:])
    query = inputs(batch, heads * groups, 1, dim)
    mask = None
    if masked:
        mask = torch.ones(batch, heads * groups, 1, length, device=device, dtype=torch.bool)
        mask[:, 0] = False
        mask[:, 1:, :, : 2 + page] = False
    scale = dim**-0.5
    expected = layer.attend(query, scale, mask)
    if device.type == "cuda":
        with fused_kv(strict=True, backend="triton") as stats:
            actual = layer.attend(query, scale, mask)
        assert stats["triton"] == 1 and stats["fallback"] == 0
    else:
        rotated = (
            layer.rotations[0].rotate_activation(query.float()).view(batch, heads, groups, dim)
        )
        table, keep = _table(layer, None, None)
        reduced = kv_triton.attend(
            rotated, table, scale, config.group_size, page, _mask(mask, rotated, length)
        )
        actual = layer.rotations[1].inverse_activation(reduced).reshape_as(query).to(query.dtype)
        del keep
    if masked:
        assert actual[:, 0].count_nonzero() == 0
    torch.testing.assert_close(actual, expected, atol=2e-3, rtol=2e-3)
