"""Build a 12 GB text hybrid from the calibrated backbone and IQ4_NL table.

Rows remain directly addressable. Each row contains 16 eight-dimensional
indices and an 8-bit scale. A shard shares a codebook, bias and scale table.
The fitting sample covers all hash ranges without consulting any evaluation IDs.
"""

from __future__ import annotations

import argparse
import json
import tempfile
from pathlib import Path

import numpy as np
from safetensors.numpy import load_file, save_file

from scripts import qwen4_hybrid as hybrid
from scripts import qwen4_hybrid_backbone as bb
from scripts import qwen4_sparse_ple as prior

LIMIT = 12_000_000_000
FORMAT = "rotquant-qwen4-twelve-v1"
LAYOUT = "rotquant-qwen4-dense17-v1"
TRELLIS = "rotquant-qwen4-trellis-v1"
ROWS, PARTS = prior.ROWS, prior.PARTS
STRIDE = 17
SAMPLE_STRIDE = 153


def decode_iq4(raw):
    """ggml IQ4_NL, four 32-value blocks per embedding."""
    if raw.dtype != np.uint8 or raw.shape != (len(raw), 72):
        raise ValueError("Invalid IQ4_NL rows")
    # Each byte yields a pair of values separated by 16 coordinates.
    x = raw.reshape(-1, 4, 18)
    scale = x[:, :, :2].copy().view("<f2").astype(np.float32)
    levels = np.array(
        [-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113], np.float32
    )
    y = np.empty((len(raw), 4, 32), np.float32)
    y[:, :, :16] = levels[x[:, :, 2:] & 15]
    y[:, :, 16:] = levels[x[:, :, 2:] >> 4]
    y *= scale
    return y.reshape(-1, 128)


def fit(sample, kind, center=True):
    bias = (
        sample.mean(0, dtype=np.float64).astype(np.float32) if center else np.zeros(128, np.float32)
    )
    if kind == "sign":
        code = np.arange(256, dtype=np.uint8)[:, None]
        lut = np.unpackbits(code, axis=1, bitorder="little").astype(np.float32) * 2 - 1
    elif kind == "e8":
        from scripts import qwen4_dense_e8

        lut = qwen4_dense_e8.book()
    elif kind == "vq":
        from scripts import qwen4_dense_vq

        lut = qwen4_dense_vq.fit(sample - bias)
    else:
        raise ValueError("Unknown dense codec")
    return {"lut": lut, "bias": bias}


def quantize(x, params, kind):
    y = x - params["bias"]
    if kind == "sign":
        return np.packbits(y >= 0, axis=1, bitorder="little"), np.abs(y).mean(1)
    if kind == "e8":
        from scripts import qwen4_dense_e8

        return qwen4_dense_e8.encode(y)
    if kind == "vq":
        from scripts import qwen4_dense_vq

        return qwen4_dense_vq.encode(y, params["lut"], refine=False)
    raise ValueError("Unknown dense codec")


def rows_and_scales(codes, scale, gain):
    if not np.isfinite(scale).all() or not 0.25 <= gain <= 2:
        raise ValueError("Invalid dense row scale or gain")
    # Only the 256-entry scale table changes when scanning different gains.
    rows = np.empty((len(codes), STRIDE), np.uint8)
    rows[:, :16] = codes
    rows[:, 16] = np.rint(scale * 400).clip(0, 255).astype(np.uint8)
    return rows, np.arange(256, dtype=np.float32) * np.float32(gain / 400)


def reconstruct(data):
    rows = data["rows"]
    values = data["lut"][rows[:, :16]].reshape(len(rows), 128)
    scale = data["scales"][0] if rows.shape[1] == 16 else data["scales"][rows[:, 16], None]
    return values * scale + data["bias"]


def hot_quota(row_bytes):
    # Allow 2 MB for 128 LUTs, scales, shard metadata and both manifests.
    if type(row_bytes) is not int or row_bytes not in (16, 17):
        raise ValueError("Expected 16 or 17 bytes per PLE row")
    return (LIMIT - hybrid.BACKBONE_BYTES - ROWS * PARTS * row_bytes - 2_000_000) // 76


def hot_ids(counts, count):
    # Rank across shards. Break ties by the original row address.
    if count == 0:
        return [np.empty(0, np.uint32) for f in counts]
    if count < 0 or count > counts.size:
        raise ValueError("Invalid override count")
    hist = np.zeros(int(counts.max()) + 1, dtype=np.int64)
    for f in counts:
        hist += np.bincount(f, minlength=len(hist))
    threshold = len(hist) - 1 - int(np.searchsorted(hist[::-1].cumsum(), count))
    left = int(count - hist[threshold + 1 :].sum())
    selected = []
    for f in counts:
        keep = f > threshold
        if left:
            tied = np.flatnonzero(f == threshold)[:left]
            keep[tied] = True
            left -= len(tied)
        selected.append(np.flatnonzero(keep).astype("<u4"))
    return selected


def constant_scale(sample, params, kind, gain):
    _, scale = quantize(sample, params, kind)
    return np.full(256, np.mean(scale, dtype=np.float64) * gain, np.float32)


def compensation(metric, damping):
    """For each 8D choice, minimize projected error over the remaining groups."""
    if not np.isfinite(damping) or damping <= 0:
        raise ValueError("Positive projection damping required")
    h = metric + damping * (np.trace(metric) / 128) * np.eye(128)
    return [
        np.linalg.solve(h[k + 8 :, k + 8 :], h[k + 8 :, k : k + 8]).T.astype(np.float32)
        for k in range(0, 120, 8)
    ]


def shape_codes(x, params, kind, scale, feedback):
    """Quantize sequentially and compensate for error in preceding groups."""
    from scripts import qwen4_dense_e8 as e8

    y = x - params["bias"]
    lut = params["lut"]
    codes = np.empty((len(x), 16), np.uint8)
    for j in range(16):
        start = j * 8
        group = y[:, start : start + 8]
        if kind == "e8":
            batch = np.zeros(((len(group) + 15) // 16 * 16, 8), np.float32)
            batch[: len(group)] = group
            codes[:, j] = e8.encode(batch.reshape(-1, 128))[0].ravel()[: len(group)]
        elif kind == "sign":
            codes[:, j] = np.packbits(group >= 0, axis=1, bitorder="little").ravel()
        else:
            distance = group @ lut.T
            distance -= (0.5 * scale[:, None]) * np.einsum("ij,ij->i", lut, lut)
            codes[:, j] = distance.argmax(1)
        if j < 15:
            error = group - lut[codes[:, j]] * scale[:, None]
            y[:, start + 8 :] += error @ feedback[j]
    return codes


def _layout(width):
    hot_quota(width)
    return {"format": LAYOUT, "width": 128, "rows_per_part": ROWS, "row_bytes": width}


def _check(data, width, hot):
    expected = {
        "rows": ((ROWS, width), np.uint8),
        "lut": ((256, 8), np.float32),
        "bias": ((128,), np.float32),
        "scales": ((256,), np.float32),
    }
    if type(hot) is not int or not 0 <= hot <= ROWS:
        raise ValueError("Invalid dense override count")
    if hot:
        expected["hot"] = ((hot, 76), np.uint8)
    if set(data) != set(expected):
        raise ValueError("Unexpected dense tensors")
    for name, (shape, dtype) in expected.items():
        x = data[name]
        if x.shape != shape or x.dtype != dtype:
            raise ValueError(f"Invalid dense tensor {name}")
        if dtype == np.float32 and not np.isfinite(x).all():
            raise ValueError(f"Nonfinite {name}")
    if width == 16 and np.any(data["scales"] != data["scales"][0]):
        raise ValueError("Expected a shared scale")
    if hot:
        raw = data["hot"]
        indices = raw[:, :4].copy().view("<u4").ravel()
        if indices[-1] >= ROWS or np.any(indices[1:] <= indices[:-1]):
            raise ValueError("Invalid override IDs")
        blocks = raw[:, 4:].reshape(-1, 4, 18)
        if not np.isfinite(blocks[:, :, :2].copy().view("<f2")).all():
            raise ValueError("Invalid IQ4_NL scale")


def _manifest(body, binding, size, profile=None):
    length = hybrid.BACKBONE_BYTES
    if profile is not None:
        from scripts import qwen4_trellis_recover as recovery

        length += recovery.extra_bytes(profile)
    return hybrid._encode(
        {
            "format": FORMAT,
            "budget": LIMIT,
            **({"profile": profile} if profile is not None else {}),
            "backbone": {"bytes": length, "sha256": body},
            "table": {"artifact_bytes": size, "manifest_sha256": binding},
        }
    )


def _trellis_layout(bits):
    if type(bits) is not int or bits not in (8, 10, 12):
        raise ValueError("Invalid trellis state width")
    return {**_layout(STRIDE), "format": TRELLIS, "state_bits": bits}


def _check_trellis(data, bits):
    _trellis_layout(bits)
    expected = {
        "rows": ((ROWS, STRIDE), np.uint8),
        "bias": ((128,), np.float32),
        "book": ((2 << bits,), np.float32),
    }
    if set(data) != set(expected):
        raise ValueError("Unexpected trellis tensors")
    for key, (shape, dtype) in expected.items():
        array = data[key]
        if array.dtype != dtype or array.shape != shape:
            raise ValueError(f"Invalid trellis {key}")
        if key != "rows" and not np.isfinite(array).all():
            raise ValueError(f"Nonfinite trellis {key}")


def _pack_trellis(folder, i, source, bits, workers):
    from scripts import qwen4_trellis as tc

    sample = decode_iq4(source[::SAMPLE_STRIDE].copy())
    bias = sample.mean(0, dtype=np.float64).astype(np.float32)
    book = tc.codebook(bits, "cross", 891)
    rows = np.empty((ROWS, STRIDE), dtype=np.uint8)
    for start in range(0, ROWS, 65536):
        sl = slice(start, start + 65536)
        rows[sl] = tc.encode(decode_iq4(source[sl]), bias, book, threads=workers)
    tensors = {"rows": rows, "book": book, "bias": bias}
    _check_trellis(tensors, bits)
    path = folder / f"{i:03d}.tmp"
    save_file(tensors, path)
    digest = prior._digest(path)
    size = path.stat().st_size
    path.rename(folder / f"{i:03d}-{digest}.safetensors")
    return {"part": i, "sha256": digest, "bytes": size}


def verify(model, raw):
    """Verify a sealed model independently of the build inputs."""
    hybrid.serving._contents(model, {hybrid.MANIFEST, hybrid.GGUF, "ngram"})
    top = json.loads(raw)
    body = bb._valid(top["backbone"]["sha256"])
    binding = bb._valid(top["table"]["manifest_sha256"])
    folder = model / "ngram"
    if folder.is_symlink() or not folder.is_dir():
        raise ValueError("Expected a dense table directory")
    path = folder / hybrid.MANIFEST
    size = hybrid.serving._file(path)
    encoded = path.read_bytes()
    if binding != hybrid._sha(encoded):
        raise ValueError("Wrong dense table manifest checksum")
    table = json.loads(encoded)
    layout = table["config"]["layout"]
    mixed = layout.get("format") == MIXED
    trellis = layout.get("format") == TRELLIS
    width = layout["cold_bits" if mixed else "row_bytes"]
    if trellis:
        bits = layout.get("state_bits")
        required = _trellis_layout(bits)
    else:
        required = _mixed_layout(width) if mixed else _layout(width)
    if layout != required or len(table["parts"]) != PARTS:
        raise ValueError("Invalid dense table layout")
    expected = {hybrid.MANIFEST}
    for i, part in enumerate(table["parts"]):
        digest = bb._valid(part["sha256"])
        path = folder / f"{i:03d}-{digest}.safetensors"
        expected.add(path.name)
        n = hybrid.serving._file(path)
        if (
            type(part["part"]) is not int
            or part["part"] != i
            or part["bytes"] != n
            or prior._digest(path) != digest
        ):
            raise ValueError(f"Invalid dense shard {i}")
        if "hot" in part and not part["hot"]:
            raise ValueError("Unexpected empty override tensor")
        if trellis:
            if set(part) != {"part", "bytes", "sha256"}:
                raise ValueError("Unexpected trellis shard metadata")
            _check_trellis(load_file(path), bits)
        elif mixed:
            _check_mixed(load_file(path), width, part["kept"])
        else:
            _check(load_file(path), width, part.get("hot", 0))
        size += n
    hybrid.serving._contents(folder, expected)
    profile = top.get("profile")
    if profile is not None and (not trellis or bits != 10):
        raise ValueError("Recovery requires the ten-bit-state trellis")
    if (
        raw != _manifest(body, binding, size, profile)
        or len(raw) + top["backbone"]["bytes"] + size > LIMIT
    ):
        raise ValueError("Dense model size or manifest mismatch")
    if profile is None:
        hybrid._backbone(model / hybrid.GGUF, body, binding)
    else:
        hybrid._backbone(model / hybrid.GGUF, body, binding, profile=profile)
    env = {
        "RQ4_NGRAM_DIR": str(folder.resolve()),
        "RQ4_NGRAM_SHA256": binding,
        "RQ4_DENSE17": f"trellis{bits}" if trellis else ("mixed" if mixed else "1"),
    }
    if top["backbone"]["bytes"] > hybrid.BACKBONE_BYTES:
        env["RQ4_OUTPUT_BIAS"] = "1"
        from scripts import qwen4_trellis_recover as recovery

        if profile == recovery.NEUTRAL and hybrid._sha(raw) != recovery.NEUTRAL_MANIFEST:
            raise ValueError("Unexpected neutral Qwen4 package")
        if profile in (recovery.CONFIDENCE, recovery.NEUTRAL):
            env["RQ4_CONFIDENCE"] = "1"
    return env


def _pack_part(folder, i, source, ids, recipe, feedback):
    width = recipe["row_bytes"]
    kind, gain = recipe["method"], recipe["gain"]
    sample = decode_iq4(source[::SAMPLE_STRIDE].copy())
    params = fit(sample, kind, recipe["center"])
    rows = np.empty((ROWS, width), np.uint8)
    if width == 16:
        scales = constant_scale(sample, params, kind, gain)
    for lo in range(0, ROWS, 16384):
        sl = slice(lo, lo + 16384)
        x = decode_iq4(source[sl])
        if width == 17:
            codes, scale = quantize(x, params, kind)
            rows[sl], scales = rows_and_scales(codes, scale, gain)
            alpha = scales[rows[sl, 16]]
        elif feedback is None:
            rows[sl], _ = quantize(x, params, kind)
        else:
            alpha = np.full(len(x), scales[0], np.float32)
        if feedback is not None:
            rows[sl, :16] = shape_codes(x, params, kind, alpha, feedback)
    tensors = {**params, "rows": rows, "scales": scales}
    part = {"part": i}
    if len(ids):
        part["hot"] = len(ids)
        hot = np.empty((len(ids), 76), np.uint8)
        hot[:, :4] = ids.view(np.uint8).reshape(-1, 4)
        hot[:, 4:] = source[ids]
        tensors["hot"] = hot
    _check(tensors, width, len(ids))
    path = folder / f"{i:03d}.tmp"
    save_file(tensors, path)
    digest = prior._digest(path)
    part.update(bytes=path.stat().st_size, sha256=digest)
    path.rename(folder / f"{i:03d}-{digest}.safetensors")
    return part


MIXED = "rotquant-qwen4-dense-mixed-v1"
MASK_BYTES = ((ROWS + 63) // 64) * 8
W2 = np.array([-1.510418, -0.45278, 0.45278, 1.510418], np.float32)


def mixed_quota(bits):
    if type(bits) is not int or not 4 <= bits <= 7:
        raise ValueError("Expected a 4 to 7 bit subvector")
    cold = 2 * bits + 1
    available = LIMIT - hybrid.BACKBONE_BYTES - PARTS * (MASK_BYTES + ROWS * cold) - 1_100_000
    return available // (33 - cold)


def mixed_ids(counts, bits):
    # Preserve frequency as the primary criterion, distribute tied rows over
    # the entire table (the last class can include unobserved addresses).
    target = mixed_quota(bits)
    hist = np.zeros(int(counts.max()) + 1, dtype=np.int64)
    for f in counts:
        hist += np.bincount(f, minlength=len(hist))
    threshold = len(hist) - 1 - int(np.searchsorted(hist[::-1].cumsum(), target))
    ties = int(target - hist[threshold + 1 :].sum())
    total = int(hist[threshold])
    selected = []
    seen = 0
    for f in counts:
        keep = f > threshold
        group = np.flatnonzero(f == threshold)
        take = (seen + len(group)) * ties // total - seen * ties // total
        if take:
            keep[group[((2 * np.arange(take) + 1) * len(group)) // (2 * take)]] = True
        seen += len(group)
        selected.append(np.flatnonzero(keep).astype("<u4"))
    return selected


def scalar2(x):
    # Lloyd-Max boundaries with two row-specific least-squares refinements.
    a = np.abs(x)
    scale = np.sqrt(np.mean(x * x, axis=1))
    border = (W2[3] + W2[2]) * 0.5
    for _ in range(2):
        q = np.where(a > border * scale[:, None], W2[3], W2[2])
        scale = np.einsum("ij,ij->i", a, q) / np.einsum("ij,ij->i", q, q)
    outer = a > border * scale[:, None]
    codes = np.where(x >= 0, 2 + outer, 1 - outer).astype(np.uint8)
    return codes, scale


def _mixed_layout(bits):
    mixed_quota(bits)
    return {"format": MIXED, "width": 128, "rows_per_part": ROWS, "cold_bits": bits}


def _check_mixed(data, bits, kept):
    if type(kept) is not int or not 0 < kept < ROWS:
        raise ValueError("Invalid mixed row count")
    shapes = {
        "hot": (kept, 33),
        "cold": (ROWS - kept, 2 * bits + 1),
        "mask": (MASK_BYTES,),
        "bias": (128,),
        "lut": (1 << bits, 8),
        "book": (4,),
        "scales": (256,),
    }
    if set(data) != set(shapes):
        raise ValueError("Unexpected mixed tensors")
    for key, shape in shapes.items():
        x = data[key]
        dtype = np.uint8 if key in ("mask", "hot", "cold") else np.float32
        if (
            x.shape != shape
            or x.dtype != dtype
            or (dtype == np.float32 and not np.isfinite(x).all())
        ):
            raise ValueError(f"Invalid mixed tensor {key}")
    mask = np.unpackbits(data["mask"], bitorder="little")
    if mask[ROWS:].any() or mask.sum() != kept:
        raise ValueError("Invalid mixed mask")


def pack_codes(codes, bits, scale):
    if codes.dtype != np.uint8 or codes.shape != (len(scale), 16) or np.any(codes >= 1 << bits):
        raise ValueError("Invalid vector indices")
    x = codes.reshape(len(codes), 2, 8).astype(np.uint64)
    out = np.empty((len(codes), 2 * bits + 1), np.uint8)
    words = (x << (np.arange(8, dtype=np.uint64) * bits)).sum(axis=-1).astype("<u8")
    out[:, :-1] = words.view(np.uint8).reshape(-1, 2, 8)[:, :, :bits].reshape(len(codes), 2 * bits)
    out[:, -1] = np.rint(scale * 400).clip(0, 255).astype(np.uint8)
    return out


def _pack_mixed(folder, i, source, ids, recipe):
    from scripts import qwen4_dense_vq as vq

    bits = recipe["cold_bits"]
    sample = decode_iq4(source[::SAMPLE_STRIDE].copy())
    bias = sample.mean(0, dtype=np.float64).astype(np.float32)
    lut = vq.fit(sample - bias, levels=1 << bits)
    selected = np.zeros(ROWS, bool)
    selected[ids] = True
    hot = np.empty((len(ids), 33), np.uint8)
    cold = np.empty((ROWS - len(ids), 2 * bits + 1), np.uint8)
    h = 0
    for lo in range(0, ROWS, 16384):
        sl = slice(lo, lo + 16384)
        y = decode_iq4(source[sl]) - bias
        mask = selected[sl]
        count = int(mask.sum())
        if count:
            codes, scale = scalar2(y[mask])
            q = codes.reshape(-1, 32, 4)
            hot[h : h + count, :-1] = (
                q[:, :, 0] | (q[:, :, 1] << 2) | (q[:, :, 2] << 4) | (q[:, :, 3] << 6)
            )
            hot[h : h + count, -1] = np.rint(scale * 400).clip(0, 255).astype(np.uint8)
        if count < len(y):
            codes, scale = vq.encode(y[~mask], lut, refine=False)
            cold[lo - h : lo - h + len(codes)] = pack_codes(codes, bits, scale)
        h += count
    scales = np.arange(256, dtype=np.float32) * np.float32(recipe["gain"] / 400)
    tensors = {
        "mask": prior._pack_mask(selected),
        "hot": hot,
        "cold": cold,
        "lut": lut,
        "bias": bias,
        "book": W2,
        "scales": scales,
    }
    _check_mixed(tensors, bits, h)
    path = folder / f"{i:03d}.tmp"
    save_file(tensors, path)
    digest = prior._digest(path)
    size = path.stat().st_size
    path.rename(folder / f"{i:03d}-{digest}.safetensors")
    return {"part": i, "kept": h, "sha256": digest, "bytes": size}


def build(
    source,
    iq4,
    output,
    *,
    method="vq",
    row_bytes=17,
    gain=1.0,
    center=True,
    frequency=None,
    cold_bits=None,
    damping=None,
    state_bits=None,
    workers=3,
):
    """Seal a standalone text model. Training counts are optional for dense rows."""
    from concurrent.futures import ThreadPoolExecutor

    from scripts import qwen4_unsloth as stock

    lock = output.with_name(output.name + ".lock.json")
    bb._fresh(output)
    bb._fresh(lock)
    if output.resolve().is_relative_to(source.resolve()):
        raise ValueError("Output must be separate from source")
    if (
        method not in ("e8", "vq", "sign", "trellis")
        or not 0.25 <= gain <= 2
        or not 1 <= workers <= (16 if method == "trellis" else 8)
    ):
        raise ValueError("Invalid dense encoding options")
    if method == "trellis":
        if (
            frequency is not None
            or cold_bits is not None
            or row_bytes != STRIDE
            or damping is not None
            or not center
            or gain != 1.0
        ):
            raise ValueError("Trellis requires centered 17-byte rows without overrides")
        if state_bits is None:
            state_bits = 10
    elif state_bits is not None:
        raise ValueError("State bits require the trellis method")
    if cold_bits is not None and (
        frequency is None or method != "vq" or not center or damping is not None or row_bytes != 17
    ):
        raise ValueError("Mixed mode needs training counts and centered vector quantization")
    layout = _layout(row_bytes) if cold_bits is None else _mixed_layout(cold_bits)
    recipe = {
        "method": method,
        "row_bytes": row_bytes,
        "gain": gain,
        "center": center,
        "source_sha256": prior.SOURCE,
        "iq4_sha256": stock.SECOND[1],
        "sample_stride": SAMPLE_STRIDE,
    }
    if cold_bits is not None:
        recipe.pop("row_bytes")
        recipe["cold_bits"] = cold_bits
    if method == "trellis":
        layout = _trellis_layout(state_bits)
        recipe.update(state_bits=state_bits, scheme="cross", seed=891)
    if frequency is None:
        overrides = [np.empty(0, "<u4") for _ in range(PARTS)]
    else:
        hybrid.serving._verify(frequency, prior.FREQUENCY, PARTS * ROWS * 4)
        counts = np.memmap(frequency, mode="r", dtype="<u4", shape=(PARTS, ROWS))
        overrides = (
            hot_ids(counts, hot_quota(row_bytes))
            if cold_bits is None
            else mixed_ids(counts, cold_bits)
        )
        recipe["frequency_sha256"] = prior.FREQUENCY
    print("Verifying inputs", flush=True)
    hybrid.verify(source, prior.SOURCE)
    parent = json.loads((source / hybrid.MANIFEST).read_bytes())
    hybrid.serving._verify(iq4, stock.SECOND[1], stock.SECOND[0])
    tensors = bb._reader(iq4).tensors
    if (
        len(tensors) != 1
        or tensors[0].tensor_type.name != "IQ4_NL"
        or tensors[0].data.shape != (PARTS * ROWS, 72)
    ):
        raise ValueError("Invalid IQ4_NL table")
    raw = tensors[0].data
    feedback = [None] * 16
    if damping is not None:
        from scripts.qwen4_ten_projection import metrics

        feedback = [compensation(m, damping) for m in metrics(source / hybrid.GGUF)]
        recipe["damping"] = damping
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        stage = Path(tmp) / "model"
        folder = stage / "ngram"
        folder.mkdir(parents=True)

        def pack(i):
            shard = raw[i * ROWS : (i + 1) * ROWS]
            if method == "trellis":
                return _pack_trellis(folder, i, shard, state_bits, workers)
            if cold_bits is not None:
                return _pack_mixed(folder, i, shard, overrides[i], recipe)
            return _pack_part(folder, i, shard, overrides[i], recipe, feedback[i // 8])

        parts = []
        # The native trellis encoder already partitions each batch among workers.
        with ThreadPoolExecutor(1 if method == "trellis" else workers) as pool:
            for part in pool.map(pack, range(PARTS)):
                parts.append(part)
                if len(parts) % 4 == 0:
                    print("packed", len(parts), "of", PARTS, flush=True)
        index = hybrid._encode({"config": {"layout": layout, "recipe": recipe}, "parts": parts})
        binding = hybrid._sha(index)
        (folder / hybrid.MANIFEST).write_bytes(index)
        table_bytes = sum(p["bytes"] for p in parts) + len(index)
        body = bb.retarget(
            source / hybrid.GGUF, stage / hybrid.GGUF, binding, parent["backbone"]["sha256"]
        )
        encoded = _manifest(body["sha256"], binding, table_bytes)
        (stage / hybrid.MANIFEST).write_bytes(encoded)
        pin = hybrid._sha(encoded)
        hybrid.verify(stage, pin)
        receipt = {
            "artifact_bytes": table_bytes + len(encoded) + hybrid.BACKBONE_BYTES,
            "table_bytes": table_bytes,
            "manifest_sha256": pin,
            "recipe": recipe,
            "rows": PARTS * ROWS,
            "higher_precision_rows": sum(map(len, overrides)),
        }
        bb._fresh(output)
        stage.rename(output)
    with lock.open("xb") as f:
        f.write(hybrid._encode(receipt))
    return receipt


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "iq4", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--method", choices=("vq", "e8", "sign", "trellis"), default="vq")
    parser.add_argument("--state-bits", type=int, choices=(8, 10, 12))
    parser.add_argument("--no-center", dest="center", action="store_false")
    parser.add_argument("--gain", type=float, default=1.0)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument(
        "--frequency",
        type=Path,
        help="Optional verified training counts for higher precision overrides",
    )
    parser.add_argument("--row-bytes", type=int, choices=(16, 17), default=17)
    parser.add_argument("--cold-bits", type=int, choices=range(4, 8))
    parser.add_argument("--damping", type=float)
    print(json.dumps(build(**vars(parser.parse_args()))))
