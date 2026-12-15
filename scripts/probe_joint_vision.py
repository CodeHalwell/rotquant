"""Compare the reloaded 4B vision tower against the FP16 source on synthetic patches."""

import torch
from safetensors import safe_open

from rotquant.checkpoint import _sha256
from rotquant.inference import joint_replay
from rotquant.linear import QuantLinear
from scripts.optimise_joint_4b import SOURCE
from scripts.probe_vision_drift import PATTERNS, PREFIX, _errors, _inputs, qwen


@torch.inference_mode()
def vision_probe(model, source):
    if _sha256(source) != SOURCE:
        raise ValueError("expected the frozen 4B FP16 weights")
    cfg = model.config.vision_config
    with torch.device("meta"):
        ref = qwen.Qwen3_5VisionModel(cfg)
    ref.rotary_emb = qwen.Qwen3_5VisionRotaryEmbedding(cfg)
    with safe_open(source, framework="pt", device="cpu") as handle:
        names = handle.keys()
        weights = {
            k.removeprefix(PREFIX): handle.get_tensor(k) for k in names if k.startswith(PREFIX)
        }
        ref.load_state_dict(weights, strict=True, assign=True)
        ref = ref.cuda().eval()
    tower = model.model.visual
    inputs = tuple(t.cuda() for t in _inputs(cfg))
    expected = ref(*inputs, return_dict=True)
    with joint_replay(model, attention=False):
        actual = tower(*inputs, return_dict=True)
    result = {
        "scope": "Deterministic synthetic vision patches only",
        "matrices": sum(isinstance(m, QuantLinear) for m in tower.modules()),
    }
    if result["matrices"] != 4 * cfg.depth + 2:
        raise ValueError("incomplete packed vision tower")
    for key in ("last_hidden_state", "pooler_output"):
        a, b = (getattr(m, key).cpu() for m in (actual, expected))
        result[key] = {
            "all": _errors(a, b),
            "patterns": {
                label: _errors(x, y)
                for label, x, y in zip(PATTERNS, a.chunk(3), b.chunk(3), strict=True)
            },
        }
    return result
