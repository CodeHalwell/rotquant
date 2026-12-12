"""Short, deterministic CPU benchmark of packed PyTorch inference and cached parity.

Run from the repository root with python -m scripts.benchmark_packed_decode.
The hybrid model has random weights. Its outputs serve as correctness fingerprints.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import statistics
import tempfile
import time
from pathlib import Path

import torch
import transformers

from rotquant.codebooks import ScalarCodebook
from rotquant.pack import PackedTensor, unpack_indices
from rotquant.quantize import QuantizedWeight
from rotquant.vocabulary import PackedVocabulary, VocabularyConfig, install_packed_vocabulary
from scripts.cached_decode_models import HFDecodeModel, greedy_trace
from scripts.cached_decode_parity import capture_references


def matrix(rows, width, bits):
    count = rows * width
    words = torch.randint(-(2**31), 2**31, (count * bits // 32,), dtype=torch.int32)
    return QuantizedWeight(
        PackedTensor(words, (rows, width), bits, count),
        torch.rand(rows, width // 128).half() * .04,
        ScalarCodebook(torch.linspace(-2.5, 2.5, 1 << bits)), 128, rows, width,
    )


def vocabulary(rows, width, chunk):
    chunks = [matrix(min(chunk, rows - i), width, 6) for i in range(0, rows, chunk)]
    return PackedVocabulary(chunks, VocabularyConfig(bits=6, chunk_rows=chunk),
                            (rows, width), torch.float32, "random-benchmark",
                            projection_mode="dense_equivalent")


def hybrid():
    from transformers import Qwen3_5ForCausalLM, Qwen3_5TextConfig

    config = Qwen3_5TextConfig(
        vocab_size=8192, hidden_size=128, intermediate_size=256,
        num_hidden_layers=2, num_attention_heads=1, num_key_value_heads=1, head_dim=128,
        linear_num_key_heads=1, linear_num_value_heads=2, linear_key_head_dim=128,
        linear_value_head_dim=128, layer_types=["linear_attention", "full_attention"],
        tie_word_embeddings=True, max_position_embeddings=256,
        rope_parameters={"rope_type": "default", "rope_theta": 10000000.,
                         "partial_rotary_factor": .5, "mrope_section": [11, 11, 10]},
    )
    model = Qwen3_5ForCausalLM(config).eval()
    install_packed_vocabulary(model, vocabulary(8192, 128, 512))
    return model


def timed(function, repeats):
    expected = function()
    samples = []
    for _ in range(repeats):
        start = time.perf_counter_ns()
        actual = function()
        samples.append((time.perf_counter_ns() - start) / 1e6)
        if not torch.equal(expected, actual):
            raise RuntimeError("benchmark output changed across repetitions")
    return {"ms": samples, "median_ms": statistics.median(samples),
            "sha256": hashlib.sha256(expected.contiguous().numpy().tobytes()).hexdigest()}


@torch.no_grad()
def run(seed, repeats):
    torch.manual_seed(seed)
    results = {}
    for bits in (2, 4, 5, 6, 8):
        block = matrix(1024, 2560, bits)
        results[f"unpack_w{bits}"] = timed(lambda block=block: unpack_indices(block.packed), repeats)
        results[f"dequant_w{bits}"] = timed(block.dequantize, repeats)
    owner = vocabulary(248320, 2560, 1024)
    ids = torch.tensor([[248046]])
    results["lookup_one"] = timed(lambda: owner.lookup(ids), repeats)
    prompt = torch.randint(0, owner.vocab_size, (1, 32))
    results["lookup_32"] = timed(lambda: owner.lookup(prompt), repeats)
    model = hybrid()
    tokens = list(range(10, 42))

    def factory(mode):
        return HFDecodeModel(model, "cpu", cached=mode != "recompute")

    def decode():
        return torch.tensor(greedy_trace(factory("cached"), tokens, set(), 8).tokens)

    results["hybrid_prefill_and_8_predictions"] = timed(decode, repeats)
    teacher = decode().tolist()
    cases = [{"id": "fixed", "prompt_ids": tokens, "teacher_ids": teacher}]
    stops = [next(i for i in range(8192) if i not in teacher)]

    def parity():
        with tempfile.TemporaryDirectory() as directory:
            report = capture_references(factory, cases, stops, directory, {}, max_steps=len(teacher))
            if not report["passed"]:
                raise RuntimeError("cached parity failed")
            return torch.tensor(report["cases"][0]["histories"]["candidate"]["continuation_ids"])

    results["hybrid_reference_capture"] = timed(parity, repeats)
    return {"seed": seed, "threads": torch.get_num_threads(), "torch": str(torch.__version__),
            "python": platform.python_version(), "transformers": transformers.__version__,
            "machine": platform.machine(), "system": platform.system(),
            "protocol": "packed-cpu-decode-v1", "results": results}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if min(args.threads, args.repeats) < 1:
        parser.error("threads and repeats must be positive")
    torch.set_num_threads(args.threads)
    output = json.dumps(run(args.seed, args.repeats), indent=2)
    if args.output:
        with args.output.open("x") as handle:
            handle.write(output + "\n")
    print(output)
