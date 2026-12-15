"""Verify a real Qwen3.8 projection tile exported by probe_joint_qwen38 on CUDA."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import torch
from safetensors.torch import load_file

from rotquant.entropy_linear import EntropyLinear, dump_entropy, load_entropy
from rotquant.rotate import RandomizedHadamard
from rotquant.trits import TritLinear


@torch.no_grad()
def check(source, sha256):
    if not torch.cuda.is_available():
        raise RuntimeError("expected a CUDA runtime")
    if hashlib.sha256(source.read_bytes()).hexdigest() != sha256:
        raise ValueError("tile digest mismatch")
    data = load_file(source)
    rotation = RandomizedHadamard(5120, block=1024, seed=0)
    rotation.signs.copy_(data["signs"])
    layer = TritLinear(data["blocks"], rotation, dtype=torch.float16).eval()
    coded = load_entropy(*dump_entropy(EntropyLinear.from_linear(layer))).cuda()
    restored = coded.restore()
    if not torch.equal(restored.blocks.cpu(), data["blocks"]) or not torch.equal(
        restored.act_rotation.signs.cpu(), data["signs"]
    ):
        raise ValueError("tile changed on reload")
    report = {
        "scope": "Qwen3.8-27B block 0 QKV tile, real calibration inputs, no task scores",
        "device": torch.cuda.get_device_name(),
        "torch": str(torch.__version__),
        "source_sha256": sha256,
        "shape": [layer.out_features, layer.in_features],
        "tensor_bytes": sum(t.nbytes for t in layer.state_dict().values()),
        "coded_bytes": coded.nbytes,
        "restored_exact": True,
    }
    for count in (1, 32):
        x = data["inputs"][:count].cuda().half()
        ref = restored(x)
        replay = coded.forward_replay(x)
        if coded.last_backend != "cuda_replay" or not torch.equal(ref, replay):
            raise ValueError("CUDA page replay failed")
        actual = coded(x)
        expected = "cuda_fused" if count == 1 else "cuda_replay"
        if coded.last_backend != expected:
            raise ValueError("wrong CUDA dispatch")
        error = (actual.float() - ref.float()).abs()
        torch.testing.assert_close(actual, ref, atol=0.005, rtol=0.005)
        report[str(count)] = {
            "dispatch": coded.last_backend,
            "replay_exact": True,
            "max_abs": float(error.max()),
            "mae": float(error.mean()),
            "vs_cpu_reference_mae": float(
                (actual.float().cpu() - data["reference_fp16"][:count].float()).abs().mean()
            ),
        }
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--sha256", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = check(args.source, args.sha256)
    with args.output.open("x") as handle:
        json.dump(result, handle, indent=2, allow_nan=False)
    print(json.dumps(result, indent=2))
