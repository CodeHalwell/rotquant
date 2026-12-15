"""Use the checkpoint decoder as the reference for the optional Qwen4 head."""

import json

import pytest
import torch
from safetensors import safe_open
from safetensors.torch import save_file
from torch import nn

from scripts import qwen4_small_body as body
from scripts import qwen4_speed_head as speed


def _checkpoint(root, device, width=256):
    gen = torch.Generator().manual_seed(314)
    rows = 19
    codes = torch.randint(64, (rows, width), generator=gen, dtype=torch.long)
    codes[0, :64] = torch.arange(64)
    words = body._words(codes, 6).view(rows, -1)
    scales = torch.rand(rows, width // 128, generator=gen).mul_(0.08).half()
    scales[1, 0] = 0
    signs = torch.randint(2, (width,), dtype=torch.int8, generator=gen) * 2 - 1
    book = torch.linspace(-3.19, 3.19, 64)
    packed = {
        body.HEAD + ".words": words,
        body.HEAD + ".scales": scales,
        body.HEAD + ".signs": signs,
        "book_6": book,
    }
    folder = root / "body"
    folder.mkdir()
    payload = folder / body.PAYLOAD
    save_file(packed, payload)
    spec = {"bits": 6, "shape": [rows, width], "dtype": "BF16"}
    metadata = {
        "format": body.FORMAT,
        "revision": body.prep.REVISION,
        "entries": {body.HEAD: spec},
        "payload_sha256": body._sha256(payload),
        "source_sha256": "a" * 64,
    }
    manifest = folder / "manifest.json"
    manifest.write_text(json.dumps(metadata))
    meta = {"body": {"manifest_sha256": body._sha256(manifest)}, "source_sha256": "a" * 64}
    (root / "manifest.json").write_text(json.dumps(meta))
    model = nn.Module()
    model.lm_head = nn.Linear(width, rows, bias=False, device=device)
    with safe_open(payload, framework="pt", device="cpu") as f, torch.inference_mode():
        decoded = body._decode(f, body.HEAD, spec, book.to(device), device)
        model.lm_head.weight.copy_(decoded)
    assert torch.equal(speed._unpack(speed._planes(words)), codes.flatten())
    return model.eval(), sum(t.nbytes for t in packed.values())


@pytest.mark.parametrize("mode", ["w6", "bf16"])
def test_exact_w6_reconstruction_and_chunked_logits(tmp_path, monkeypatch, mode):
    monkeypatch.setattr(speed, "_TILE", 7)
    model, packed_bytes = _checkpoint(tmp_path, "cpu")
    dense = model.lm_head
    head = speed.install(model, tmp_path, mode=mode)
    assert model.lm_head is head and head.mode == mode
    assert head.weight.dtype == torch.float32 and head.weight.numel() == 0
    assert head.nbytes == (packed_bytes if mode == "w6" else dense.weight.numel() * 2)
    with torch.inference_mode():
        decoded = head._tile(0, 19)
        assert torch.equal(decoded.view(torch.int32), dense.weight.view(torch.int32))
        x = torch.randn(3, 5, 512)[..., ::2]
        for values in (x, x[0, 0], x[:1, :1], x[:0]):
            actual = head(values)
            assert actual.dtype == torch.float32
            torch.testing.assert_close(actual, dense(values), atol=2e-6, rtol=1e-5)
    with pytest.raises(ValueError, match="FP32"):
        head(x.half())


def test_checksum_mismatch_does_not_replace_dense_head(tmp_path):
    model, _ = _checkpoint(tmp_path, "cpu")
    old = model.lm_head
    with pytest.raises(ValueError, match="mode|w6"):
        speed.install(model, tmp_path, mode="fp16")
    with (tmp_path / "body" / body.PAYLOAD).open("ab") as f:
        f.write(b"!")
    with pytest.raises(ValueError, match="payload digest"):
        speed.install(model, tmp_path)
    assert model.lm_head is old


@pytest.mark.skipif(
    not torch.cuda.is_available() or speed.triton is None, reason="needs CUDA Triton"
)
@pytest.mark.parametrize("mode", ["w6", "bf16"])
@torch.inference_mode()
def test_cuda_qwen_width_prefill_and_single_token_gemv(tmp_path, mode):
    model, _ = _checkpoint(tmp_path, "cuda", width=2048)
    dense = model.lm_head
    head = speed.install(model, tmp_path, mode=mode)
    decoded = head._tile(0, 19)
    torch.testing.assert_close(decoded, dense.weight, atol=0, rtol=0)
    x = torch.randn(1, 4, 2048, device="cuda")
    for values in (x, x[:, :1]):
        torch.testing.assert_close(head(values), dense(values), rtol=3e-5, atol=2e-5)
