"""Portable CPU replay for a direct IQ package optionally carrying selected QAT experts.

No teacher tensors, other GGUF or development data are used for inference.
Read the reported manifest pin before loading any frame or calibration.
"""

import math
import shutil
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

from scripts import qwen4_hybrid_backbone as bb
from scripts import qwen4_matched as iq
from scripts import qwen4_matched_replay as replay
from scripts import qwen4_source_df11 as transport
from scripts import qwen4_source_screen as screen
from scripts import qwen4_source_train as tr

FORMAT = "qwen4-iq-profile-v1"


def _verify_profile(values, gains):
    if (
        not isinstance(values, list)
        or len(values) not in (4, 7)
        or any(type(v) not in (float, int) or not 0.5 <= v <= 1.5 for v in values)
        or gains.shape != (40, 256)
        or gains.dtype != torch.float32
        or not ((gains >= 0.5) & (gains <= 2)).all()
    ):
        raise ValueError("Invalid final layer calibration or gains")


def patch(bank, overlay):
    for expert, (gate, down) in overlay.items():
        for role, weight in ((iq.rec.GATE, gate), (iq.rec.DOWN, down)):
            if (
                type(expert) is not int
                or not 0 <= expert < len(bank[role])
                or weight.shape != bank[role][expert].shape
                or weight.dtype != torch.float32
                or not torch.isfinite(weight).all()
            ):
                raise ValueError("Invalid replacement projection")
            bank[role][expert].copy_(weight)


def _clone_file(src, dst):
    if not bb._clone(Path(src), Path(dst)):
        shutil.copyfile(src, dst)
    return dst


def export(model, base_pin, dest, values, gains, *, search_pin, overlay=None, overlay_pin=None):
    """Create a self-contained experiment. Count cloned files at full logical size."""
    values = list(values)
    _verify_profile(values, gains)
    if (overlay is None) != (overlay_pin is None):
        raise ValueError("Expected overlay and digest together")
    if any(dest.resolve().is_relative_to(p.resolve()) for p in (model, overlay) if p is not None):
        raise ValueError("Use a new export outside the inputs")
    iq.verify(model, base_pin)
    with transport._stage(dest) as stage:
        shutil.copytree(model, stage / "model", copy_function=_clone_file)
        if overlay is not None:
            tr._bytes(overlay)
            shutil.copytree(overlay, stage / "overlay", copy_function=_clone_file)
        save_file({"gains": gains.contiguous()}, stage / "gains.safetensors")
        pin = tr.write(
            stage / "manifest.json",
            {
                "format": FORMAT,
                "source": tr.SOURCE,
                "revision": tr.prep.REVISION,
                "base_manifest_sha256": base_pin,
                "gains_sha256": tr.sha(stage / "gains.safetensors"),
                "overlay_sha256": overlay_pin,
                "search_sha256": search_pin,
                "last_layer": values,
            },
        )
        load(stage, pin)
        size = tr._bytes(stage)
    return {
        "format": FORMAT,
        "artifact_bytes": size,
        "manifest_sha256": pin,
        "budget_bytes": iq.CAP,
        "search_sha256": search_pin,
        "quality_passed": None,
        "promoted": False,
    }


def load(path, pin):
    path = Path(path)
    if path.is_symlink() or tr.sha(path / "manifest.json") != pin:
        raise ValueError("Wrong export pin")
    spec = tr._read(path / "manifest.json")
    expected = {"model", "manifest.json", "gains.safetensors"}
    if spec["overlay_sha256"] is not None:
        expected.add("overlay")
    if (
        spec["format"] != FORMAT
        or spec["source"] != tr.SOURCE
        or spec["revision"] != tr.prep.REVISION
        or {p.name for p in path.iterdir()} != expected
        or tr._bytes(path) > iq.CAP
        or tr.sha(path / "gains.safetensors") != spec["gains_sha256"]
    ):
        raise ValueError("Invalid export inventory")
    model = path / "model"
    manifest = iq.verify(model, spec["base_manifest_sha256"])
    data = load_file(path / "gains.safetensors")
    if set(data) != {"gains"}:
        raise ValueError("Invalid gains file")
    gains = data["gains"]
    _verify_profile(spec["last_layer"], gains)
    replace = {}
    if spec["overlay_sha256"] is not None:
        from scripts import qwen4_matched_overlay as sparse

        folder = path / "overlay"
        reader = sparse
        if (folder / "factors.safetensors").exists():
            from rotquant import qwen4_residual as reader

        replace = reader.load(folder, spec["overlay_sha256"], spec["base_manifest_sha256"])
    return model, manifest, spec["last_layer"], gains, replace


@torch.inference_mode()
def forward(
    model,
    manifest,
    tokens,
    gains,
    *,
    profile=(1.0, 1.0, 1.0, 1.0),
    overlay=None,
    threads=4,
    capture=None,
    unpack=None,
    body_loader=None,
    activation=None,
):
    """Return the complete final states, routes and head for one batch of unpadded documents."""
    _verify_profile(list(profile), gains)
    config = manifest["config"]
    if (
        tokens.ndim != 2
        or tokens.dtype != torch.long
        or tokens.device.type != "cpu"
        or not tokens.numel()
        or (tokens < 0).any()
        or (tokens >= config["vocab_size"]).any()
    ):
        raise ValueError("Expected CPU token IDs")
    body, table = (body_loader or screen.body_and_table)(model, manifest, tokens)
    hidden = body.pop("embed_tokens.weight")[tokens].float().repeat(1, 1, config["hc_count"])
    routes = []
    for i in range(40):
        if capture is not None:
            capture(i, hidden)
        layer = screen.batched.make_layer(
            config, i, screen.layer_state(body, i, table), device="cpu"
        )
        bank = (unpack or iq.unpack)(model / f"layer{i:02}.safetensors", i, threads)
        extra = {}
        if activation is not None:
            extra["activation"] = activation[i]
        if overlay and i in overlay:
            if callable(overlay[i]):
                extra["correction"] = overlay[i]
            else:
                patch(bank, overlay[i])
        early = profile[:3] if len(profile) == 7 else (1.0, 1.0, 1.0)
        gate, routed, shared = profile[-4:-1] if i == 39 else early
        hidden, idx = replay.advance(
            layer, bank, tokens, hidden, gains[i] * routed, gate, shared, **extra
        )
        routes.append(idx)
        del bank, layer
        if (i + 1) % 8 == 0:
            print("Reloaded", i + 1, flush=True)
    tail = screen.final_state(body)
    return hidden, torch.stack(routes), tail


def logits(config, head, state, scale):
    if not math.isfinite(scale) or not 0.5 <= scale <= 1.5:
        raise ValueError("Invalid output multiplier")
    values = screen.finish(config, head, state, device="cpu") * scale
    if isinstance(head, dict) and "_rq_output" in head:
        from rotquant import qwen4_output_calibration

        return qwen4_output_calibration.apply(values, head["_rq_output"])
    return values


@torch.inference_mode()
def predict(path, manifest_sha256, tokens, *, threads=4):
    """Return next-token logits for each input sequence using only the export."""
    model, m, profile, gains, overlay = load(path, manifest_sha256)
    states, _, tail = forward(
        model, m, tokens, gains, profile=profile, overlay=overlay, threads=threads
    )
    return torch.stack([logits(m["config"], tail, s, profile[-1])[-1].clone() for s in states])
