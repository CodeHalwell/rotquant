"""Read teacher-trained rank-12 adapters on top of a pinned direct IQ package."""

import re
from dataclasses import dataclass

import torch
from safetensors.torch import load_file

FORMAT = "qwen4-routed-residual-v1"
RANK = 12


@dataclass(frozen=True)
class Correction:
    design: str
    factors: torch.Tensor

    def __call__(self, x, routed):
        return predict(x if self.design == "input" else routed, self.factors)


def predict(x, factors):
    left, right = factors.float()
    return (x @ left.T) @ right


def load(path, pin, base_pin):
    from scripts import qwen4_source_train as tr

    header = path / "manifest.json"
    payload = path / "factors.safetensors"
    if (
        path.is_symlink()
        or header.is_symlink()
        or payload.is_symlink()
        or set(path.iterdir()) != {payload, header}
        or tr.sha(header) != pin
    ):
        raise ValueError("Invalid routed residual inventory or pin")
    m = tr._read(header)
    if (
        m["format"] != FORMAT
        or not re.fullmatch("[a-f0-9]{64}", base_pin)
        or m["base_manifest_sha256"] != base_pin
        or tr.sha(payload) != m["factors_sha256"]
        or not isinstance(m["layers"], dict)
        or not 1 <= len(m["layers"]) <= 40
    ):
        raise ValueError("Invalid residual recipe, base or factors")
    data = load_file(payload)
    if set(data) != set(m["layers"]) or not set(data) <= {str(i) for i in range(40)}:
        raise ValueError("Invalid residual layers")
    out = {}
    for k, tensor in data.items():
        design = m["layers"][k]
        if (
            tensor.dtype != torch.float16
            or tensor.shape != (2, RANK, 2048)
            or not torch.isfinite(tensor).all()
            or design not in ("input", "routed")
        ):
            raise ValueError("Invalid residual design or factors")
        out[int(k)] = Correction(design, tensor)
    return out
