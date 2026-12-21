"""Pack original BF16 Qwen4 PLE rows into a separately loadable 17-byte table.

The fast path stores centred signs and quantised row magnitudes. The reference
trellis paths consume the same original BF16 rows. Optional trellis10_refined
searches extra paths at encode time with the standard trellis10 decoder.
"""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open
from safetensors.torch import save_file

from rotquant.checkpoint import _sha256
from scripts import prepare_qwen4_prefix as prep
from scripts import qwen4_source_budget as budget
from scripts import qwen4_trellis as tc

FORMAT = "qwen4-bf16-ple-v1"
PARTS, ROWS, WIDTH = 128, 1_250_028, 128
PREFIX = prep.PREFIX + "1." + prep.TABLE
CHUNK = 65536
SEARCH = (0.85, 1.15)


def _error(x, y):
    return np.square(x.astype(np.float64) - y).sum(1)


def encode_pair(rows, bias, book, *, threads):
    """Return standard and refined 17-byte frames with an identical decoder.

    Change the search book amplitude to propose different circular paths.
    Recompute the scale against the original book for each proposal. Selection
    compares reconstructed FP32 rows including the stored eight-bit magnitude.
    """
    plain = tc.encode(rows, bias, book, threads=threads)
    best = plain.copy()
    error = _error(rows, tc.decode(plain, bias, book))
    centered = rows.astype(np.float64) - bias
    for factor in SEARCH:
        trial = tc.encode(rows, bias, book * np.float32(factor), threads=threads)
        # Byte 200 decodes to exactly 0.5, giving the unscaled labels.
        trial[:, 16] = 200
        labels = tc.decode(trial, np.zeros_like(bias), book).astype(np.float64) * 2
        scale = (centered * labels).sum(1) / (labels * labels).sum(1)
        trial[:, 16] = np.rint(scale * 400).clip(0, 255).astype(np.uint8)
        loss = _error(rows, tc.decode(trial, bias, book))
        take = loss < error
        best[take] = trial[take]
        error[take] = loss[take]
    return plain, best


def _sign(source, bias, device):
    # A least-squares magnitude for each sign row is its mean absolute value.
    # Use the maximum over the entire shard to avoid saturating rare large rows.
    rows = torch.empty(len(source), 17, dtype=torch.uint8, device=device)
    scales = torch.empty(len(source), dtype=torch.float32, device=device)
    shifts = torch.arange(8, device=device, dtype=torch.uint8)
    offset = bias.to(device)
    for start in range(0, len(source), CHUNK):
        sl = slice(start, start + CHUNK)
        x = source[sl].to(device=device, dtype=torch.float32) - offset
        scales[sl] = x.abs().mean(-1)
        bits = (x >= 0).reshape(-1, 16, 8).byte()
        rows[sl, :16] = (bits << shifts).sum(-1, dtype=torch.uint8)
    step = scales.amax().clamp_min(1e-30).reshape(1) / 255
    if not torch.isfinite(step).all():
        raise ValueError("Nonfinite PLE magnitude")
    rows[:, 16] = (scales / step).round().clamp_(0, 255).byte()
    return {"rows": rows.cpu(), "bias": bias, "step": step.cpu()}


def _pack(source, mode, device, workers):
    if source.shape != (ROWS, WIDTH) or source.dtype != torch.bfloat16 or not source.is_cpu:
        raise ValueError("Expected an original CPU BF16 n-gram shard")
    # The same strided sample as the earlier trellis experiment, directly on BF16.
    bias = source[::153].double().mean(0).float()
    if mode == "sign":
        return _sign(source, bias, device)
    book = tc.codebook(budget.TRELLIS_BITS[mode])
    # Bound the refinement scratch space for the FP64 comparisons.
    refine = mode == "trellis10_refined"
    chunk = min(CHUNK, 8192) if refine else CHUNK
    rows = np.empty((ROWS, 17), dtype=np.uint8)
    for start in range(0, ROWS, chunk):
        sl = slice(start, start + chunk)
        x = source[sl].float().numpy()
        if refine:
            rows[sl] = encode_pair(x, bias.numpy(), book, threads=workers)[1]
        else:
            rows[sl] = tc.encode(x, bias.numpy(), book, threads=workers)
    return {"rows": torch.from_numpy(rows), "bias": bias, "book": torch.from_numpy(book)}


def _identity(mode):
    if mode not in budget.MODES:
        raise ValueError("Unknown PLE codec")
    return {
        "format": FORMAT,
        "revision": prep.REVISION,
        "inventory_sha256": budget.RANGES,
        "mode": mode,
        "shape": [PARTS, ROWS, WIDTH],
    }


@torch.inference_mode()
def compress(cache, output, *, mode="sign", device="cuda", workers=4):
    """Hash read-only source tensors one at a time and publish a new table."""
    root, dest = Path(cache).resolve(strict=True), Path(output)
    if dest.exists() or dest.is_symlink():
        raise FileExistsError(dest)
    if dest.resolve().is_relative_to(root):
        raise ValueError("Output must be outside the source cache")
    identity = _identity(mode)
    specs = budget.inventory(cache=root)
    dest.parent.mkdir(parents=True, exist_ok=True)
    parts = []
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        stage = Path(tmp)
        for i in range(PARTS):
            spec = specs[f"{PREFIX}{i}.weight"]
            source = prep.tensor(root, spec, verify=True)
            tensors = _pack(source, mode, device, workers)
            path = stage / f"{i:03}.safetensors"
            save_file(tensors, path)
            parts.append({"sha256": _sha256(path), "bytes": path.stat().st_size})
            if (i + 1) % 8 == 0:
                print(f"Packed BF16 PLE {i + 1}/{PARTS}", flush=True)
            del source, tensors
        manifest = stage / "manifest.json"
        data = {**identity, "parts": parts}
        manifest.write_text(json.dumps(data, sort_keys=True, separators=(",", ":")) + "\n")
        report = {
            **identity,
            "manifest_sha256": _sha256(manifest),
            "artifact_bytes": sum(p["bytes"] for p in parts) + manifest.stat().st_size,
        }
        stage.rename(dest)
    return report


def _mapped(path, info, mode):
    if path.is_symlink() or path.stat().st_size != info["bytes"] or _sha256(path) != info["sha256"]:
        raise ValueError("Changed packed PLE shard")
    aux = "step" if mode == "sign" else "book"
    with safe_open(path, framework="pt", device="cpu") as f:
        if set(f.keys()) != {"rows", "bias", aux}:
            raise ValueError("Invalid PLE keys")
        rows = f.get_tensor("rows")
        bias, extra = f.get_tensor("bias"), f.get_tensor(aux)
    if (
        rows.shape != (ROWS, 17)
        or rows.dtype != torch.uint8
        or bias.shape != (WIDTH,)
        or bias.dtype != torch.float32
        or not bias.isfinite().all()
        or extra.dtype != torch.float32
    ):
        raise ValueError("Unexpected PLE tensor shape or dtype")
    if mode == "sign":
        if extra.shape != (1,) or not extra.isfinite().all() or not (extra > 0).all():
            raise ValueError("Invalid PLE scale step")
    elif not np.array_equal(extra.numpy(), tc.codebook(budget.TRELLIS_BITS[mode])):
        raise ValueError("Wrong PLE trellis codebook")
    return rows.numpy(), bias.numpy(), extra.numpy()


class Table:
    """A read-only host map. Only decode requested rows, preserving input order."""

    def __init__(self, mapped, mode):
        self._mapped, self.mode = mapped, mode

    def _lookup(self, ids):
        result = np.zeros((len(ids), WIDTH), dtype=np.float32)
        # Match SmallTable's zero output for padding and out-of-domain indices.
        valid = np.flatnonzero((ids >= 0) & (ids < PARTS * ROWS))
        parts = ids[valid] // ROWS
        for part in np.unique(parts):
            loc = valid[parts == part]
            packed, bias, aux = self._mapped[part]
            data = packed[ids[loc] % ROWS]
            if self.mode == "sign":
                signs = np.unpackbits(data[:, :16], axis=1, bitorder="little").astype(np.float32)
                result[loc] = (2 * signs - 1) * (data[:, 16, None] * aux) + bias
            else:
                result[loc] = tc.decode(data, bias, aux)
        return torch.from_numpy(result)

    @torch.inference_mode()
    def __call__(self, ids):
        if ids.dtype not in (torch.int32, torch.int64):
            raise ValueError("Expected integer PLE row IDs")
        flat = ids.flatten().cpu().numpy()
        out = torch.empty((ids.numel(), WIDTH), device=ids.device, dtype=torch.float32)
        for start in range(0, len(flat), CHUNK):
            sl = slice(start, start + CHUNK)
            out[sl].copy_(self._lookup(flat[sl]))
        return out.view(*ids.shape, WIDTH)


def load_table(output, manifest_sha256):
    root = Path(output)
    manifest = root / "manifest.json"
    if manifest.is_symlink() or _sha256(manifest) != manifest_sha256:
        raise ValueError("Wrong PLE manifest digest")
    data = json.loads(manifest.read_bytes())
    if data.get("format") == "qwen4-bf16-ple-magnitude-v1":
        from scripts import qwen4_reference_ple

        return qwen4_reference_ple.load_table(root, data)
    parts = data.pop("parts")
    if len(parts) != PARTS or data != _identity(data["mode"]):
        raise ValueError("Wrong PLE layout or revision")
    mapped = [
        _mapped(root / f"{i:03}.safetensors", desc, data["mode"]) for i, desc in enumerate(parts)
    ]
    return Table(mapped, data["mode"])
