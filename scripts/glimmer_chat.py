"""Low-reasoning Glimmer chats, independent by default or linked with --conversation."""

import argparse
import contextlib
import json
import os
import shutil
import struct
import subprocess
import sys
import tempfile
import time
from datetime import date
from functools import partial
from pathlib import Path

import torch

from scripts import glimmer_command as command
from scripts import glimmer_compact as compact
from scripts import glimmer_draft, glimmer_prefill
from scripts import glimmer_fast as fast
from scripts import glimmer_grouped as grouped
from scripts import glimmer_hidden as hidden
from scripts import glimmer_hybrid as hybrid
from scripts import glimmer_jump as jump
from scripts import glimmer_kv as kv
from scripts import glimmer_mixed as mix
from scripts import glimmer_pairs as pairs
from scripts import glimmer_resident as packed
from scripts import glimmer_spec as spec
from scripts import glimmer_speed as speed
from scripts import glimmer_study as gl

EOS = (200001, 200008)


def vocabulary(header):
    # This layout is restricted to the hash-pinned Q4 vocabulary.
    gl.validate(header, gl.hub.load(gl.KEY))
    key = b"tokenizer.ggml.tokens"
    i = header.index(key) + len(key)
    if struct.unpack_from("<IIQ", header, i) != (9, 8, 202048):
        raise ValueError("Unsupported vocabulary")
    i += 16
    pieces = []
    for _ in range(202048):
        n = struct.unpack_from("<Q", header, i)[0]
        i += 8
        pieces.append(header[i : i + n].decode())
        i += n
    key = b"tokenizer.chat_template"
    i = header.index(key) + len(key) + 4
    n = struct.unpack_from("<Q", header, i)[0]
    return pieces, header[i + 8 : i + 8 + n].decode()


def prompt(reader, text, vocab, template, *, history=()):
    from transformers.utils.chat_template_utils import render_jinja_template

    # The original template inserts today's date. Freeze it only for a dated
    # reference replay, otherwise leave the template's default intact.
    replay = os.environ.get("ROTQUANT_GLIMMER_REPLAY_DATE")
    variables = {"current_date": date.fromisoformat(replay).isoformat()} if replay else {}
    rendered, _ = render_jinja_template(
        conversations=[[*history, {"role": "user", "content": text}]],
        chat_template=template,
        add_generation_prompt=True,
        reasoning_effort="low",
        bos_token=vocab[200000],
        eos_token=vocab[200001],
        **variables,
    )
    with tempfile.TemporaryDirectory() as d:
        model = Path(d) / "header.gguf"
        source = Path(d) / "prompt.txt"
        with model.open("xb") as f:
            f.write(reader.header)
            f.truncate(reader.index["bytes"])
        source.write_text(rendered[0], encoding="utf-8")
        ids = json.loads(
            subprocess.check_output(
                [
                    str(gl.fetch.TOK),
                    "-m",
                    str(model),
                    "-f",
                    str(source),
                    "--no-escape",
                    "--no-bos",
                    "--ids",
                ],
                stderr=subprocess.PIPE,
            )
        )
    if ids[:2] != [200000, 200022] or any(type(i) != int or not 0 <= i < len(vocab) for i in ids):
        raise ValueError("Invalid chat template or special tokens")
    return ids


def reply(vocab, ids):
    from tokenizers.decoders import ByteLevel

    decoded = ByteLevel().decode([vocab[i] for i in ids])
    messages = ("<|start|>assistant" + decoded).split("<|start|>assistant to=user<|message|>")
    if len(messages) < 2:
        return ""
    return messages[-1].split("<|eot|>")[0].split("<|end_of_text|>")[0].split("<|eom|>")[0].strip()


def generate(
    session,
    ids,
    limit,
    vocab,
    *,
    batch,
    bridge=None,
    projection_threads=64,
    tiled=False,
    kv_bits=0,
    speculate=1,
    min_match=2,
    draft=None,
    threshold=0.15,
    wide=0.55,
    profile=None,
    on_tokens=None,
):
    capacity = len(ids) + limit - 1
    if limit < 1 or not ids or capacity > 2048:
        raise ValueError("Prompt plus generation exceeds the 2048-position decoder")
    if speculate not in (1, 2, 4, 8) or not 1 <= min_match <= 12:
        raise ValueError("Invalid speculative policy")
    proposer = None
    observer = None
    capture_mid = False
    kernels = {}
    if profile is not None:
        kernels = glimmer_draft.profile_for(profile, draft, command.VARIANTS)
        threshold, wide = profile["threshold"], profile["wide"]
    if draft is not None:
        if (
            kv_bits != 8
            or speculate not in (2, 4)
            or not 0 <= threshold <= 1
            or not 0 <= wide <= 1
            or draft.target != session.reader.receipt["sha256"]
        ):
            raise ValueError(
                "Learned drafting requires matching weights, eight-bit KV and width 2 or 4"
            )
        source = draft
        if isinstance(draft, hidden.Hidden):
            source = draft.session()
            observer = source.observe
            capture_mid = 36 in draft.layers
        proposer = partial(source.propose, threshold=threshold, wide=wide)
    if (kv_bits or speculate > 1) and (
        not bridge or not isinstance(session.gpu, compact.UniformFour)
    ):
        raise ValueError("Packed KV and speculation require native four-row projections")
    state = kv.Packed(capacity, kv_bits) if kv_bits else fast.Incremental(capacity)
    steps = {}
    with contextlib.ExitStack() as close:
        if bridge:
            for size in (1, 2, 4, 8):
                if size > speculate:
                    break
                settings = kernels.get(size, {"projection_threads": projection_threads})
                steps[size] = command.Native(
                    session, state, bridge, batch=size, capture_mid=capture_mid, **settings
                )
                close.callback(steps[size].close)
            step = steps.pop(1)
        elif isinstance(session.gpu, packed.Entropy):

            def step(token, pos):
                scores = session.next(token, [None] * 52, pos, state)
                session.gpu.check()
                return scores
        else:
            step = grouped.Grouped(session, state)
        result = _generate(
            session,
            step,
            state,
            ids,
            limit,
            vocab,
            batch,
            tiled,
            steps,
            min_match,
            proposer,
            observer,
            on_tokens,
        )
        if draft is not None:
            result.update(draft_sha256=draft.digest, threshold=threshold, wide=wide, min_match=None)
            if observer is not None:
                result["hidden_layers"] = list(draft.layers)
                result["shared_hidden_widths"] = [
                    s.batch for s in (step, *steps.values()) if s.checked_hidden
                ]
            if profile is not None:
                result["draft_profile"] = profile
        result.update(
            kv_bits=kv_bits or 32, kv_bytes=sum(t.nbytes for t in state.kv), kv_capacity=capacity
        )
        return result


def _generate(
    session,
    step,
    state,
    ids,
    limit,
    vocab,
    batch,
    tiled=False,
    steps=None,
    min_match=2,
    proposer=None,
    observer=None,
    on_tokens=None,
):
    capacity = len(ids) + limit - 1
    torch.mps.synchronize()
    driver = {}
    start = time.perf_counter()
    if batch and len(ids) > 1:
        small = tiled == "small"
        tiles = jump.Tiles(session.gpu, elements=1 << (21 if small else 22)) if tiled else None
        glimmer_prefill.prefill(
            session, state, ids[:-1], tiles=tiles, ffn_chunk=96 if small else None
        )
        if tiles is not None:
            driver["prompt_max_sample"] = tiles.maximum
            del tiles
        if isinstance(session.gpu, (packed.Slabs, compact.Compact)):
            # The prompt matmuls expand full projections. Decode never reuses those buffers.
            torch.mps.synchronize()
            driver["after_prefill"] = torch.mps.driver_allocated_memory()
            torch.mps.empty_cache()
            driver["before_decode"] = torch.mps.driver_allocated_memory()
    else:
        for pos, t in enumerate(ids[:-1]):
            if type(step) is grouped.Grouped:
                step(t, pos, logits=False)
            else:
                step(t, pos)
            if isinstance(session.gpu, jump.Shared) and pos % 16 == 0:
                driver["prompt_max_sample"] = max(
                    driver.get("prompt_max_sample", 0), torch.mps.driver_allocated_memory()
                )
        if isinstance(session.gpu, jump.Shared):
            torch.mps.synchronize()
            driver["after_prefill"] = driver["before_decode"] = torch.mps.driver_allocated_memory()

    def first_sample():
        if driver:
            driver["first_token"] = torch.mps.driver_allocated_memory()

    if steps:
        output, rounds = spec.decode(
            {1: step, **steps},
            ids,
            limit,
            EOS,
            min_match,
            start,
            first_sample,
            proposer=proposer,
            observe=observer,
            on_tokens=on_tokens,
        )
        times = [r["seconds"] for r in rounds]
        timing = {"rounds": rounds, "min_match": min_match, "speculate": max(steps)}
    else:
        token = ids[-1]
        times = []
        output = []
        for pos in range(len(ids) - 1, capacity):
            scores = step(token, pos).cpu()
            (token,) = spec.greedy(scores)
            now = time.perf_counter()
            times.append(now - start)
            start = now
            output.append(token)
            if on_tokens is not None:
                on_tokens([token])
            if len(output) == 1:
                first_sample()
            if token in EOS:
                break
        timing = {"decode_seconds": times[1:]}
    return {
        "batched": batch,
        "driver_bytes": driver,
        "input_sha256": gl.sf.sha(json.dumps(ids).encode()),
        "output_sha256": gl.sf.sha(json.dumps(output).encode()),
        "prompt_tokens": len(ids),
        "generated_tokens": len(output),
        "stop": "eos" if output[-1] in EOS else "limit",
        "answer": reply(vocab, output),
        "first_token_seconds": times[0],
        **timing,
        "tokens_per_second": (len(output) - 1) / sum(times[1:]) if len(times) > 1 else None,
    }


def resolve_backend(receipt, mode, backend):
    if backend != "auto":
        return backend
    if receipt["format"] != mix.TRADE_MAGIC.rstrip(b"\0").decode():
        return "original"
    return "pairs-hybrid" if mode in ("tiles", "small") else "uniform-four"


def chat(
    folder,
    prompts,
    limit,
    report,
    mode,
    backend="auto",
    projection_threads=64,
    kv_bits=0,
    speculate=1,
    min_match=2,
    draft_model=None,
    threshold=0.15,
    wide=0.55,
    draft_profile=None,
    conversation=False,
):
    if draft_model is not None and (kv_bits != 8 or speculate not in (2, 4)):
        raise ValueError("Learned drafting requires eight-bit KV and width 2 or 4")
    if backend == "auto":
        backend = resolve_backend(json.loads((folder / "model.json").read_bytes()), mode, backend)
    if draft_profile is not None and (
        draft_model is None or backend != "uniform-four" or projection_threads != 64
    ):
        raise ValueError(
            "A draft profile requires the learned draft and default uniform-four settings"
        )
    profile = json.loads(draft_profile.read_bytes()) if draft_profile is not None else None
    if (kv_bits or speculate > 1) and backend not in (
        "uniform-four",
        "uniform-four-split",
        "packed-four",
    ):
        raise ValueError("Use a four-row native backend for packed KV and speculation")
    if mode in ("tiles", "small") and backend not in (
        "prefetch",
        "shared",
        "hybrid",
        "pairs",
        "pairs-hybrid",
    ):
        raise ValueError("Tiled prefill requires a shared rANS backend")
    if projection_threads not in (64, 128) or (
        projection_threads != 64 and backend not in ("arena", "split", *compact.NATIVE)
    ):
        raise ValueError(
            "128 projection threads require the arena or split backend, or a native cache variant"
        )
    if report:
        gl.glimmer_archive.entropy._destination(report)
    with torch.inference_mode(), contextlib.redirect_stdout(sys.stderr):
        start = time.perf_counter()
        reader = mix.Reader(folder)
        vocab, template = vocabulary(reader.header)
        draft = None
        if draft_model is not None:
            kind = json.loads(draft_model.read_bytes())["format"]
            loader = hidden.Hidden if kind == hidden.FORMAT else glimmer_draft.Draft
            draft = loader.load(draft_model, reader.receipt["sha256"], vocab)
        if profile is not None:
            glimmer_draft.profile_for(profile, draft, command.VARIANTS)
        history = []
        inputs = [
            prompt(reader, s, vocab, template) for s in (prompts[:1] if conversation else prompts)
        ]
        if limit < 1 or any(len(ids) + limit - 1 > 2048 for ids in inputs):
            raise ValueError("Invalid request for 2048 positions")
        gpu = {
            "original": fast.Fast,
            "compact": compact.Compact,
            "native": compact.Compact,
            "entropy": packed.Entropy,
            "slabs": packed.Slabs,
            "jump": jump.Jump,
            "paged": jump.Paged,
            "shared": jump.Shared,
            "prefetch": jump.Prefetch,
            "hybrid": hybrid.Hybrid,
            "pairs": pairs.Pairs,
            "pairs-hybrid": hybrid.PairHybrid,
            "arena": compact.Arena,
            **compact.NATIVE,
            "split": compact.Split,
            "tuned": partial(compact.Compact, dot=True),
        }[backend]()
        bridge = (
            command.commands()
            if backend in ("native", "tuned", "arena", "split", *compact.NATIVE)
            else None
        )
        resident = speed.Session(reader, gpu, True)
        reply_for = partial(
            generate,
            resident,
            limit=limit,
            vocab=vocab,
            bridge=bridge,
            projection_threads=projection_threads,
            tiled="small" if mode == "small" else mode == "tiles",
            kv_bits=kv_bits,
            speculate=speculate,
            min_match=min_match,
            draft=draft,
            threshold=threshold,
            wide=wide,
            profile=profile,
        )
        result = {
            "sha256": reader.receipt["sha256"],
            "backend": backend,
            "prefill": mode,
            "projection_threads": projection_threads if bridge else None,
            "cache_bytes": resident.bytes(),
            "load_and_tokenize_seconds": time.perf_counter() - start,
            "chats": [],
        }
        if conversation:
            result["conversation"] = True

        def usage():
            return {
                "free": shutil.disk_usage(folder).free,
                "driver": torch.mps.driver_allocated_memory(),
            }

        for i, text in enumerate(prompts):
            if conversation:
                before = usage()
            turn_start = time.perf_counter()
            ids = (
                inputs[i]
                if i < len(inputs)
                else prompt(reader, text, vocab, template, history=history)
            )
            batched = mode in ("batch", "tiles", "small") or (mode == "compare" and i % 2 == 0)
            answer = reply_for(ids, batch=batched)
            if mode == "compare":
                second = reply_for(ids, batch=not batched)
                if answer["output_sha256"] != second["output_sha256"]:
                    raise ValueError("Prefill changed generated tokens")
                if not batched:
                    answer, second = second, answer
                answer["serial"] = second
                answer["batch_first"] = batched
            if conversation:
                answer.update(
                    elapsed=time.perf_counter() - turn_start,
                    limit=limit,
                    before=before,
                    after=usage(),
                )
                if i + 1 < len(prompts):
                    if not answer["answer"] or answer["stop"] != "eos":
                        raise ValueError(
                            f"Turn {i + 1} ended at {answer['generated_tokens']} tokens "
                            f"({answer['stop']}) without a complete visible answer. Increase --limit."
                        )
                    history.extend(
                        (
                            {"role": "user", "content": text},
                            {"role": "assistant", "content": answer["answer"]},
                        )
                    )
            result["chats"].append({"prompt": text, **answer})
            print(
                "complete",
                i,
                answer["first_token_seconds"],
                answer["tokens_per_second"],
                flush=True,
            )
        result["driver_bytes_after"] = torch.mps.driver_allocated_memory()
    if report:
        gl.write(report, result)
    for row in result["chats"]:
        print(row["answer"] or "No final answer within the token budget.")
        print(
            row["generated_tokens"],
            row["stop"],
            row["tokens_per_second"],
            "tokens/s",
            file=sys.stderr,
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("prompts", nargs="+")
    p.add_argument(
        "--conversation",
        action="store_true",
        help="Feed each visible reply into the next turn using the model chat template",
    )
    p.add_argument(
        "--draft-profile",
        type=Path,
        help="Use calibrated proposal thresholds and per-width Metal kernels",
    )
    p.add_argument(
        "--draft-model",
        type=Path,
        help="Use a Glimmer learned draft with eight-bit KV and 4-position verification",
    )
    p.add_argument(
        "--draft-threshold",
        type=float,
        help="Minimum predicted acceptance for the first proposal",
    )
    p.add_argument(
        "--draft-wide",
        type=float,
        help="Minimum predicted joint acceptance of two proposals to verify four positions",
    )
    p.add_argument("--limit", type=int, default=128)
    p.add_argument(
        "--kv-bits",
        type=int,
        choices=(4, 8),
        help="RotQuant packed keys and values. Defaults to FP32, or 8 with a learned draft.",
    )
    p.add_argument(
        "--speculate",
        type=int,
        choices=(1, 2, 4, 8),
        help="Maximum target batch including the current token and proposed tokens",
    )
    p.add_argument("--min-match", type=int, choices=range(1, 13), default=2)
    p.add_argument("--report", type=Path)
    p.add_argument(
        "--prefill", choices=("serial", "batch", "tiles", "small", "compare"), default="batch"
    )
    p.add_argument(
        "--projection-threads",
        type=int,
        choices=(64, 128),
        default=64,
        help="Projection threadgroup width, 128 available with arena, split or uniform",
    )
    p.add_argument(
        "--backend",
        choices=(
            "auto",
            "original",
            "compact",
            "native",
            "entropy",
            "slabs",
            "tuned",
            "arena",
            *compact.NATIVE,
            "split",
            "jump",
            "paged",
            "shared",
            "prefetch",
            "hybrid",
            "pairs",
            "pairs-hybrid",
        ),
        default="auto",
        help="Auto selects fast native decode for RQGLM3D, or pairs-hybrid for tiled prompts. Older layouts keep original.",
    )
    args = p.parse_args()
    if (args.draft_threshold is not None or args.draft_wide is not None) and (
        not args.draft_model or args.draft_profile
    ):
        p.error("Explicit thresholds require --draft-model without --draft-profile")
    chat(
        args.folder,
        args.prompts,
        args.limit,
        args.report,
        args.prefill,
        args.backend,
        args.projection_threads,
        args.kv_bits or (8 if args.draft_model else 0),
        args.speculate or (4 if args.draft_model else 1),
        args.min_match,
        args.draft_model,
        args.draft_threshold if args.draft_threshold is not None else 0.15,
        args.draft_wide if args.draft_wide is not None else 0.55,
        args.draft_profile,
        args.conversation,
    )
