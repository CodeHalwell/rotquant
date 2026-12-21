"""Replay direct Qwen4 IQ with lossless protected tensors and per-projection corrections."""

import json
import math
import struct

import torch
from safetensors.torch import load_file

from rotquant import dfloat11 as df
from rotquant import qwen4_residual_bits as bits
from scripts import qwen4_activation_runtime as activation
from scripts import qwen4_adaptive_check as check
from scripts import qwen4_matched as mixed
from scripts import qwen4_matched_runtime as runtime
from scripts import qwen4_matched_trace as trace
from scripts import qwen4_projection_pilot as pilot
from scripts import qwen4_source_screen as screen
from scripts import qwen4_source_train as tr
from scripts import qwen4_tier as tier

FORMAT = "qwen4-direct-projections-v1"
ROLES = ("gate", "up", "down")
DIMS = ((512, 2048), (512, 2048), (2048, 512))
PREFIX = struct.Struct("<4sBIBBB")
AUX = 2 * sum(math.prod(s) for s in mixed.PROTECTED.values())
COST = bits.bytes_per_expert(*DIMS[0]) + 1


def raw_header(src):
    with src.open("rb") as f:
        size = int.from_bytes(f.read(8), "little")
        if not 1 <= size <= 4096:
            raise ValueError("Unexpected IQ header")
        info = json.loads(f.read(size))
        offset = 0
        for k, shape in mixed.PROTECTED.items():
            end = offset + math.prod(shape) * 2
            if info[k] != {"shape": list(shape), "dtype": "BF16", "data_offsets": [offset, end]}:
                raise ValueError("Unexpected BF16 ordering")
            offset = end
        if info["down"]["data_offsets"][0] != AUX:
            raise ValueError("Missing IQ payload")
        raw = f.read(AUX)
    packed = df.pack(raw)
    if len(raw) != AUX or df.unpack(packed) != raw:
        raise ValueError("Protected BF16 reconstruction failed")
    header = {
        "aux": {"dtype": "U8", "shape": [AUX], "data_offsets": [0, AUX]},
        **{k: info[k] for k in tr.ROLES},
    }
    encoded = json.dumps(header, separators=(",", ":")).encode()
    if len(encoded) > size:
        raise ValueError("IQ header overflow")
    return encoded.ljust(size), packed


def capacity(packed):
    return (AUX - PREFIX.size - len(packed)) // COST


def encode(i, packed, corrections):
    counts = [len(corrections[k]) for k in ROLES]
    if sum(counts) > capacity(packed):
        raise ValueError("Residuals exceed layer budget")
    buf = bytearray(PREFIX.pack(b"RQP1", i, len(packed), *counts))
    buf.extend(packed)
    for key, shape in zip(ROLES, DIMS, strict=True):
        for expert, (sign, scale) in sorted(corrections[key].items()):
            if bits.decode(sign, scale).shape != (1, *shape):
                raise ValueError("Unexpected correction shape")
            buf.append(expert)
            buf.extend(sign.numpy().tobytes())
            buf.extend(scale.numpy().astype("<f2", copy=False).tobytes())
    return buf.ljust(AUX, b"\0")


def decode(aux, i):
    if aux.shape != (AUX,) or aux.dtype != torch.uint8:
        raise ValueError("Invalid protected frame")
    buf = bytearray(aux.numpy().tobytes())
    magic, index, n, *counts = PREFIX.unpack_from(buf)
    end = PREFIX.size + n
    if (
        magic != b"RQP1"
        or index != i
        or end + sum(counts) * COST > AUX
        or any(buf[end + sum(counts) * COST :])
    ):
        raise ValueError("Invalid projection frame")
    raw = bytearray(df.unpack(bytes(buf[PREFIX.size : end])))
    if len(raw) != AUX:
        raise ValueError("Invalid BF16 length")
    values = torch.frombuffer(raw, dtype=torch.bfloat16)
    bank = dict(
        zip(
            mixed.PROTECTED,
            [
                v.view(shape)
                for v, shape in zip(
                    values.split([math.prod(s) for s in mixed.PROTECTED.values()]),
                    mixed.PROTECTED.values(),
                    strict=True,
                )
            ],
            strict=True,
        )
    )
    corrections = {k: {} for k in ROLES}
    for key, (r, c), count in zip(ROLES, DIMS, counts, strict=True):
        for _ in range(count):
            expert = buf[end]
            if expert in corrections[key]:
                raise ValueError("Duplicate projection")
            part = memoryview(buf)[end + 1 : end + COST]
            sign = torch.frombuffer(part[: r * c // 8], dtype=torch.uint8).view(1, r, c // 8)
            scale = torch.frombuffer(part[r * c // 8 :], dtype=torch.float16).view(1, r, c // 128)
            corrections[key][expert] = (sign, scale)
            end += COST
    return bank, corrections


def write_layer(src, dst, i, header, packed, corrections):
    frame = encode(i, packed, corrections)
    with trace.publish(dst) as tmp:
        runtime._clone_file(src, tmp)
        with tmp.open("r+b") as f:
            f.seek(8)
            f.write(header)
            f.write(frame)
        data = load_file(tmp)
        old = load_file(src)
        bank, readback = decode(data["aux"], i)
        if (
            any(not torch.equal(old[k], data[k]) for k in tr.ROLES)
            or any(not torch.equal(old[k], bank[k]) for k in tr.PROTECTED)
            or encode(i, packed, readback) != frame
        ):
            raise ValueError("Layer replay mismatch")
    return {
        "index": i,
        "bytes": dst.stat().st_size,
        "sha256": tr.sha(dst),
        "corrections": sum(map(len, corrections.values())),
    }


def apply(bank, corrections):
    for key in ROLES:
        for expert, (sign, scale) in corrections[key].items():
            target = (
                bank[mixed.rec.DOWN][expert]
                if key == "down"
                else bank[mixed.rec.GATE][expert].chunk(2, 0)[int(key == "up")]
            )
            target.add_(bits.decode(sign, scale)[0])


def _components(data, i):
    aux = data.pop("aux")
    entropy = "down_ans" in data
    if entropy:
        from scripts import qwen4_projection_iq as iq

        if set(data) != {"gate_up_ans", "down_ans"}:
            raise ValueError("Unexpected IQ streams")
        data = iq.decompress(data, i)
    elif set(data) != set(tr.ROLES):
        raise ValueError("Invalid projection layer")
    if aux[:4].numpy().tobytes() == b"RQN1":
        from scripts import qwen4_projection_neurons as neurons

        bank, corrections = neurons.decode(aux, i, frame_size=aux.numel() if entropy else AUX)
        update = neurons.apply
        count = sum(len(ids) for ids, _, _ in corrections.values())
    else:
        if entropy:
            raise ValueError("Expected a sparse correction frame")
        bank, corrections = decode(aux, i)
        update = apply
        count = sum(map(len, corrections.values()))
    mixed._layout({**bank, **data}, i)
    return data, bank, corrections, update, count


def unpack(path, i, threads):
    data = load_file(path)
    if "aux" not in data:
        return mixed.unpack(path, i, threads)
    data, bank, corrections, update, _ = _components(data, i)
    for k in tr.ROLES:
        bank[f"experts.{k}_proj"] = mixed.iq.dequantize(data[k], mixed.kinds(i)[k], threads=threads)
    update(bank, corrections)
    return bank


def load(root, pin):
    check._pin(root / "manifest.json", pin)
    m = tr._read(root / "manifest.json")
    names = {
        "manifest.json",
        "tokenizer.json",
        "body",
        "ple",
        *(f"layer{i:02}.safetensors" for i in range(40)),
    }
    if "calibration" in m:
        names.add("calibration.safetensors")
        attach(root, m, {})
    if activation.load(root, m) is not None:
        names.add(activation.FILENAME)
    if (
        root.is_symlink()
        or m["format"] != FORMAT
        or m["source"] != tr.SOURCE
        or m["revision"] != tr.prep.REVISION
        or m["base"] != tier.BASE
        or len(m["layers"]) != 40
        or len(m["profile"]) != 7
        or {p.name for p in root.iterdir()} != names
        or tr._bytes(root) > mixed.CAP
        or type(m["ple_gain"]) not in (float, int)
        or not 0.5 <= m["ple_gain"] <= 1.5
    ):
        raise ValueError("Invalid direct projection package")
    runtime._verify_profile(m["profile"], gains(m))
    check._pin(root / "tokenizer.json", tr.prep.TOKENIZER)
    for part in ("body", "ple"):
        tr._verify_component(root / part, m[part])
    for i, row in enumerate(m["layers"]):
        path = root / f"layer{i:02}.safetensors"
        tr._verified(path, row)
        if row["index"] != i:
            raise ValueError("Misordered layers")
        data = load_file(path)
        if "aux" in data:
            count = _components(data, i)[-1]
            if count != row["corrections"]:
                raise ValueError("Unexpected patch count")
        elif row.get("corrections", 0):
            raise ValueError("Missing patch data")
        else:
            mixed._layout(data, i)
    return m


def body(root, manifest, tokens):
    data, table = screen.body_and_table(root, manifest, tokens)
    pilot.scale_value(data, manifest["ple_gain"])
    return data, table


def gains(manifest):
    if "gains" not in manifest:
        return torch.ones(40, 256)
    return torch.tensor(manifest["gains"], dtype=torch.float32)


def attach(root, manifest, head):
    if "calibration" not in manifest:
        return head
    path = root / "calibration.safetensors"
    check._pin(path, manifest["calibration"])
    data = load_file(path)
    if set(data) != {"coefficients"}:
        raise ValueError("Unexpected calibration keys")
    coeff = data["coefficients"]
    if (
        coeff.shape != (4, manifest["config"]["vocab_size"])
        or coeff.dtype != torch.float16
        or not torch.isfinite(coeff).all()
    ):
        raise ValueError("Invalid output calibration")
    return {**head, "_rq_output": coeff}


def forward(root, manifest, tokens, threads=4):
    corrections = activation.load(root, manifest)
    states, ids, head = runtime.forward(
        root,
        manifest,
        tokens,
        gains(manifest),
        profile=manifest["profile"],
        threads=threads,
        unpack=unpack,
        body_loader=body,
        **({"activation": corrections} if corrections is not None else {}),
    )
    return states, ids, attach(root, manifest, head)
