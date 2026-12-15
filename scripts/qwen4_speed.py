"""Compare pinned Qwen4 BF16/FP16 and compressed text models on the same CUDA workload.

Use --cache for the prepared original or --model for the corrected 18 GB export.
The n-gram table always uses host mappings with a bounded device cache. An
offloaded timing includes the wall time of reads, conversions and transfers.
"""

from __future__ import annotations

import argparse
import gc
from contextlib import nullcontext
from importlib.metadata import version
from pathlib import Path

import torch
from torch import nn

from scripts import optimise_qwen4_small as small
from scripts import prepare_qwen4_prefix as prep
from scripts import qwen4_full_metrics as metrics
from scripts import qwen4_half_table
from scripts.optimise_qwen4_full import TEXT, _Adapter
from scripts.optimise_qwen4_prefix import Source, write
from scripts.qwen4_full_context import build
from scripts.qwen4_half_experts import HalfMoE
from scripts.qwen4_small_compare import SOURCE
from scripts.qwen35_half_speed import PROMPT_SHA, _prompt

CHECKPOINT = "8d924388f166bcc2fc558e608039a32e634f66cf5db74531eac1516c7cce26af"
_DTYPES = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}
_BANK = 256 * 3 * 512 * 2048 * 2


class _PackedAdapter(_Adapter):
    def forward(self, x):
        return self.branch(x.float()).to(x.dtype)


def _capacity(sizes, free, resident):
    """Reserve space for shared projections, cache, logits and staging after body load."""
    if resident is not None:
        if type(resident) is not int or not 0 <= resident <= len(sizes):
            raise ValueError("Invalid resident layer count")
        return resident
    budget = free - 2_600_000_000
    for i, n in enumerate(sizes):
        budget -= n
        if budget < 0:
            return i
    return len(sizes)


def _tensors(source, prepared, layer=None):
    prefix = TEXT if layer is None else f"{prep.PREFIX}{layer}.mlp."
    for name, spec in source.metadata["inventory"].items():
        if layer is None:
            if ".mlp." in name or prep.TABLE in name:
                continue
        elif not name.startswith(prefix):
            continue
        if prep._file(source.root, spec).stat().st_size != spec["stop"] - spec["start"]:
            raise ValueError("Wrong source weight length")
        yield name.removeprefix(prefix), prep.tensor(source.root, spec, verify=not prepared)


def _load_body(args, dtype):
    if args.cache:
        source = Source(args.cache)
        if source.digest != SOURCE:
            raise ValueError("Unexpected source manifest")
        inv = source.metadata["inventory"]
        lookup = qwen4_half_table.load_table(args.cache, inv, verify=not args.prepared)
        state = dict(_tensors(source, args.prepared))
        config = source.config
    else:
        source = small._check_model(args.model, CHECKPOINT)
        lookup = small.table.load_table(args.model / "ngram", source["table"]["manifest_sha256"])
        state = small.body.load_body(args.model / "body", source["body"]["manifest_sha256"])
        config = source["config"]
    if config["num_hidden_layers"] != 40:
        raise ValueError("Expected the full 40-layer model")
    # Release the dense CPU state before allocating any offloaded expert banks.
    model = build(config, state, [nn.Identity() for _ in range(40)], lookup, dtype=dtype)
    if args.head:
        from scripts.qwen4_speed_head import install

        install(model, args.model, mode=args.head)
    return model, lookup, source


def _branches(args, source, dtype, count):
    if args.cache:
        for i in range(40):
            yield HalfMoE(
                dict(_tensors(source, args.prepared, i)),
                device="cuda",
                dtype=dtype,
                offload=i >= count,
            )
    else:
        for i, record in enumerate(source["layers"]):
            yield small._load_layer(args.model, record, "cuda", i >= count)


def _load(args):
    dtype = _DTYPES[args.dtype]
    model, lookup, source = _load_body(args, dtype)
    gc.collect()
    torch.cuda.empty_cache()
    sizes = [_BANK] * 40 if args.cache else [r["bytes"] for r in source["layers"]]
    count = _capacity(sizes, torch.cuda.mem_get_info()[0], args.resident)
    print("GPU expert banks", count, "of 40", flush=True)
    branches = []
    for branch in _branches(args, source, dtype, count):
        branches.append(branch)
        if len(branches) % 5 == 0:
            print("loaded", len(branches), flush=True)
    if args.model:
        from scripts.qwen4_route_patch import install

        if "expert_gains" in source:
            small.set_book_gains(branches, source["expert_gains"])
        install(args.model, branches, source["route_residual"])
    adapter = _Adapter if args.cache else _PackedAdapter
    for layer, branch in zip(model.text.layers, branches, strict=True):
        layer.mlp = adapter(branch).eval()
    torch.cuda.synchronize()
    return (
        model,
        lookup,
        {
            "resident_expert_banks": count,
            "offloaded_expert_banks": len(branches) - count,
            "host_expert_bytes": sum(b.host_nbytes for b in branches),
            "host_table_bytes": lookup.host_nbytes,
            "allocated_bytes_after_loading": torch.cuda.memory_allocated(),
            "triton_half_expert_banks": sum(
                bool(getattr(b.experts, "gemv", False)) for b in branches
            ),
        },
    )


def _validate(args):
    if args.cache and args.dtype == "fp32":
        raise ValueError("Original baseline requires half precision")
    if args.head and (args.cache or args.dtype != "fp32"):
        raise ValueError("Replacement vocabulary head requires the FP32 compressed path")
    if args.prepared and not args.cache:
        raise ValueError("--prepared requires an original source cache")
    if args.replay and (not args.cache or args.resident != 0 or args.graphs or args.profile):
        raise ValueError("--replay requires --cache and --resident 0 without --graphs or --profile")
    if args.output.exists() or args.profile and args.profile.exists():
        raise FileExistsError("Use fresh output paths")
    if args.profile == args.output:
        raise ValueError("Use separate timing and profile files")


def _graphs(model, count):
    from scripts.qwen4_speed_graph import install

    return install(model, count)


def _recurrence(enabled):
    if enabled:
        from scripts.qwen4_speed_recurrent import accelerated

        return accelerated()
    return nullcontext()


def _measure(model, prompt, recurrence, graphs):
    timing = metrics._timing(model, prompt)
    if not timing["identical_tokens"]:
        raise RuntimeError("Greedy tokens changed between rounds")
    if recurrence is not None:
        expected = (timing["warmup_requests"] + len(timing["rounds"])) * timing["updates"] * 30
        if recurrence["fused"] != expected or recurrence["fallback"]:
            raise RuntimeError(f"Unexpected recurrence dispatch {recurrence}")
    if graphs is not None:
        calls = (timing["warmup_requests"] + len(timing["rounds"])) * timing["updates"]
        n = graphs["installed"]
        if (
            not n
            or graphs["captures"] != n
            or graphs["replays"] != calls * n
            or graphs["fallbacks"]
        ):
            raise RuntimeError(f"Unexpected CUDA graph dispatch {graphs}")
    print("decode", timing["median_decode_tokens_per_second"], flush=True)
    return {
        "timing": timing,
        "recurrent_dispatch": dict(recurrence) if recurrence is not None else None,
        "graphs": dict(graphs) if graphs is not None else None,
    }


def _identity(args):
    return {
        "manifest_sha256": SOURCE if args.cache else CHECKPOINT,
        "prompt_ids_sha256": PROMPT_SHA,
        "model": small.MODEL,
        "revision": small.REVISION,
        "dtype": args.dtype,
        "head": args.head or "dense",
        "weights": "original" if args.cache else "compressed",
        "fresh_prepared_cache": args.prepared,
        "device": torch.cuda.get_device_name(),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "transformers": version("transformers"),
    }


@torch.inference_mode()
def run(args):
    _validate(args)
    prompt = _prompt(args.records).cuda()
    model, lookup, placement = _load(args)
    if args.replay:
        from scripts.qwen4_speed_replay import profile as replay

        report = replay(model, prompt, fast_recurrent=args.fast_recurrent)
        report.update(placement=placement, table=lookup.counters, **_identity(args))
        print("saved", args.output, write(args.output, report), flush=True)
        return
    graphs = _graphs(model, placement["resident_expert_banks"]) if args.graphs else None
    with _recurrence(args.fast_recurrent) as recurrence:
        report = _measure(model, prompt, recurrence, graphs)
        report["table"] = lookup.counters
        logits, _ = metrics._forward(model, prompt)
        ref = logits[-(metrics._TAIL + 1) :].cpu()
        del logits
        report["parity"] = metrics._parity(model, prompt, ref)
        report.update(placement=placement, **_identity(args))
        print("saved", args.output, write(args.output, report), flush=True)
        if args.profile:
            from scripts.qwen4_speed_profile import profile

            print(
                "profile",
                write(args.profile, profile(model, prompt, args.profile_steps)),
                flush=True,
            )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--cache", type=Path)
    source.add_argument("--model", type=Path)
    parser.add_argument("--records", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--dtype", choices=_DTYPES, required=True)
    parser.add_argument("--resident", type=int)
    parser.add_argument(
        "--prepared",
        action="store_true",
        help="Skip repeat hashing only for a freshly prepared, unmodified source cache",
    )
    parser.add_argument(
        "--replay",
        action="store_true",
        help="Profile one offloaded request with individual GPU replays",
    )
    parser.add_argument("--profile", type=Path)
    parser.add_argument("--profile-steps", type=int, choices=range(1, 9), default=4)
    parser.add_argument("--head", choices=["bf16", "w6"])
    parser.add_argument("--fast-recurrent", action="store_true")
    parser.add_argument("--graphs", action="store_true")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
