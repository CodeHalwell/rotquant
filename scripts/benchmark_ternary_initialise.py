"""CPU microbenchmark for a local Qwen3.5-4B-Base safetensors snapshot.

Run from the checkout to measure, supplying the local HF snapshot directory.
Only the requested linear-attention prefix and selected embedding rows are read.
Compare input hashes between checkouts. This measures projection reconstruction.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from importlib.metadata import version
from pathlib import Path

import torch
from safetensors import safe_open
from tokenizers import Tokenizer
from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5DecoderLayer, Qwen3_5TextConfig

# An absolute script path can be used from a second checkout for comparison.
sys.path.insert(0, str(Path.cwd()))
from rotquant.ternary import TernaryConfig, TernaryLinear
from rotquant.ternary_initialise import activation_aware_initialise


def capture(snapshot, count):
    files = json.loads((snapshot / "model.safetensors.index.json").read_text())["weight_map"]
    config = Qwen3_5TextConfig(**json.loads((snapshot / "config.json").read_text())["text_config"])

    def tensor(name):
        key = "model.language_model." + name
        with safe_open(snapshot / files[key], framework="pt") as shard:
            return shard.get_tensor(key)

    embeddings = tensor("embed_tokens.weight")
    tokenizer = Tokenizer.from_file(str(snapshot / "tokenizer.json"))
    states, receipts = {}, {}
    for filename in ("README.md", "CHANGELOG.md", "CONTRIBUTING.md"):
        ids = torch.tensor(tokenizer.encode(Path(filename).read_text(), add_special_tokens=False).ids[:512])
        states[filename] = embeddings.index_select(0, ids).float()[None]
        receipts[filename] = {"tokens": len(ids), "sha256": hashlib.sha256(ids.numpy().tobytes()).hexdigest()}
    for index in range(count):
        if config.layer_types[index] != "linear_attention":
            raise ValueError("expected a contiguous prefix of linear attention layers")
        with torch.device("meta"):
            layer = Qwen3_5DecoderLayer(config, index)
        layer.load_state_dict({name: tensor(f"layers.{index}." + name).float()
                               for name in layer.state_dict()}, assign=True)
        layer.eval()
        inputs = {}
        for filename, x in states.items():
            residual = x + layer.linear_attn(hidden_states=layer.input_layernorm(x))
            hidden = layer.post_attention_layernorm(residual)
            inputs[filename] = hidden[0]
            if index + 1 < count:
                # Propagate the original FP32 teacher, independent of fitting.
                states[filename] = residual + layer.mlp(hidden)
        yield index, layer, inputs, receipts


def measure(projection, inputs, seed):
    # 64 evenly spaced output rows, all 2560 input channels.
    weight = projection.weight[::144]
    if weight.shape != (64, 2560):
        raise ValueError("expected the Qwen3.5-4B-Base projection dimensions")
    linear = torch.nn.Linear(weight.shape[1], len(weight), bias=False)
    linear.weight.copy_(weight)
    module = TernaryLinear(linear, TernaryConfig(seed=seed))
    initial_codes = module.hard_codes()
    train = module.act_rotation.rotate_activation(inputs["README.md"])
    covariance = train.T @ train / len(train)
    start = time.perf_counter()
    fit = activation_aware_initialise(module, covariance, iterations=4, row_batch=64)
    elapsed = time.perf_counter() - start
    packed = module.to_quant_linear()
    scores = {}
    for name, x in inputs.items():
        if name != "README.md":
            target = linear(x)
            scores[name] = float((packed(x) - target).square().sum() / target.square().sum())
    return {"fit_seconds": elapsed, "fit": fit, "held_out_nmse": scores,
            "changed_symbols": int((module.hard_codes() != initial_codes).sum())}


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("snapshot", type=Path, help="local Qwen3.5-4B-Base snapshot")
    parser.add_argument("--seed", type=int, nargs="+", default=[0])
    parser.add_argument("--layers", type=int, choices=(1, 2, 3), default=1)
    args = parser.parse_args()
    torch.set_num_threads(4)
    output = []
    for index, layer, inputs, receipts in capture(args.snapshot, args.layers):
        hashes = {name: hashlib.sha256(x.contiguous().numpy().tobytes()).hexdigest()
                  for name, x in inputs.items()}
        for seed in args.seed:
            torch.manual_seed(seed)
            results = {key: measure(getattr(layer.mlp, key), inputs, seed)
                       for key in ("gate_proj", "up_proj")}
            scores = [score for result in results.values() for score in result["held_out_nmse"].values()]
            output.append({"snapshot": args.snapshot.name, "torch": torch.__version__, "seed": seed,
                           "transformers": version("transformers"), "tokenizers": version("tokenizers"),
                           "layer": index, "activation_sha256": hashes,
                           "fit_document": "README.md", "inputs": receipts, "results": results,
                           "mean_held_out_nmse": sum(scores) / len(scores)})
    print(json.dumps(output[0] if len(output) == 1 else output, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
