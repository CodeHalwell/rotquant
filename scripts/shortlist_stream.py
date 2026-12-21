"""Whole-model development ladder for LFM, Flint and Inkling on a bounded disk.

Each pass uses the pinned Q4 GGUF as a matched reference. No training or
fresh-document decisions. Experts are evaluated from the actual packed bytes.
"""

import argparse
import hashlib
import json
import math
import tempfile
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from dataclasses import fields, is_dataclass, replace
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from scripts import shortlist_eval as ev
from scripts import shortlist_gguf as hub
from scripts import shortlist_stream_codec as codec
from scripts import shortlist_stream_input as fetch
from scripts.shortlist_lfm import Liquid

LADDER = ("input", "light", "one", "pair", "rot3", "plain3", "mixed", "rot2", "binary")
DEPTH = {"lfm": 40, "flint": 49, "inkling": 24}
TAIL = {f"tail{n}": n for n in (1, 2, 4, 6, 8, 12, 16)}
END = {f"end{n}": n for n in (1, 2, 3, 4, 6, 8, 12)}
ARMS = (*LADDER, *TAIL, *END, "half_up1", "up1", "pair1")
PROTECTED = {"lfm": (7, 8), "flint": (14,), "inkling": tuple(range(20, 24))}
CORE = tuple(range(6, 18))


def method(key, arm, layer, role):
    if arm not in ARMS:
        raise ValueError("Unknown arm")
    if arm == "input":
        return 0
    if arm in ("half_up1", "up1", "pair1"):
        if key != "flint":
            raise ValueError("This 1/2-bit ladder requires separate Flint projections")
        if role == "up" and (arm != "half_up1" or layer % 2 == 0):
            return 1
        return 1 if arm == "pair1" and role == "gate" else 2
    primary = "down" if key == "lfm" else "up" if key == "flint" else "gate_up"
    if arm in TAIL or arm in END:
        # Probe the final layers, including previously guarded late banks.
        # Never alter the repeated core in this family.
        count = TAIL.get(arm) or END[arm]
        if key == "inkling" and count > 6:
            raise ValueError("Inkling has only six post-loop layers")
        if layer < DEPTH[key] - count or (arm in TAIL and role != primary):
            return 0
        return -3 if key == "flint" else 3
    if arm in ("binary", "rot2"):
        return 1 if arm == "binary" else 2
    if layer in PROTECTED[key]:
        return 0
    if arm == "plain3":
        return -3
    if arm == "rot3":
        return 3
    keep = "gate" if key == "lfm" else "down"
    if arm == "mixed":
        return 3 if role == keep else 2
    if key == "inkling" and layer in CORE:
        return 0
    if arm == "pair":
        if key == "inkling":
            # Gate/up is fused. Quantise both physical matrices outside the core.
            return 3
        return 0 if role == keep else (-3 if key == "flint" else 3)
    if role != primary or (arm == "light" and layer % 4 != 2):
        return 0
    return -3 if key == "flint" else 3


def directory(index, arm):
    key = index["key"]
    specs = {}
    for name in index["tensors"]:
        if name.endswith("_exps.weight"):
            _, layer, part, _ = name.split(".")
            role = part.removeprefix("ffn_").removesuffix("_exps")
            mode = method(key, arm, int(layer), role)
            if mode:
                specs[name] = mode
    if not specs and arm != "input":
        raise ValueError("No tensors replaced")
    if not specs:
        return b"", specs
    return (
        json.dumps(
            {
                "format": "rq-stream-planes-v1",
                "source": index["sha256"],
                "modes": specs,
                "scales": "external-applied-once",
                "group": 128,
            },
            sort_keys=True,
            separators=(",", ":"),
        )
        + "\n"
    ).encode(), specs


class Ledger:
    """Count encoded matrix bytes once per physical layer, with content digests."""

    def __init__(self, index, arms):
        self.index = index
        self.arms = arms
        self.headers = {a: directory(index, a) for a in arms}
        self.count = {}
        self.digest = {}
        for name in index["tensors"]:
            for mode in {s.get(name, 0) for _, s in self.headers.values()} - {0}:
                self.count[name, mode] = 0
                self.digest[name, mode] = hashlib.sha256()

    def record(self, name, mode, frame):
        self.count[name, mode] += frame.nbytes
        self.digest[name, mode].update(frame)

    def summary(self):
        result = {}
        for a, (header, specs) in self.headers.items():
            size = self.index["bytes"] + len(header)
            for name, mode in specs.items():
                t = self.index["tensors"][name]
                stored = self.count[name, mode]
                if stored != math.prod(t["shape"]) // 128 * (2 + 16 * abs(mode)):
                    raise ValueError(f"Missing encoded bytes {name} {mode}")
                size += stored - t["bytes"]
            result[a] = {
                "bytes": size,
                "header_bytes": len(header),
                "changed_banks": len(specs),
                "header_sha256": hashlib.sha256(header).hexdigest(),
                "retained": False,
            }
        return result

    def proofs(self):
        return {
            f"{name}/{m}": [n, self.digest[name, m].hexdigest()]
            for (name, m), n in self.count.items()
        }


def bank(raw, name, index):
    e = index["tensors"][name]["shape"][-1]
    if len(raw[name]) % e:
        raise ValueError("Misaligned bank")
    n = len(raw[name]) // e

    def slice_at(j):
        if not 0 <= j < e:
            raise IndexError(j)
        return raw[name][j * n : (j + 1) * n]

    return slice_at


def routes(ids, weights, variants, experts):
    groups = []
    for idx, prob in zip(ids.chunk(variants, 0), weights.chunk(variants, 0), strict=True):
        k = idx.size(-1)
        order = idx.flatten().argsort(stable=True)
        choice = idx.flatten().bincount(minlength=experts)
        if len(choice) != experts:
            raise ValueError("Unexpected expert ID")
        tokens = order // k
        scores = prob.flatten()[order, None]
        sizes = choice.tolist()
        groups.append(list(zip(tokens.split(sizes), scores.split(sizes), strict=True)))
    return groups


def expert_layer(net, x, ids, scores, layer, raw, index, coder, ledger, first, pool):
    key = index["key"]
    experts = index["metadata"][index["architecture"] + ".expert_count"]
    roles = ("gate_up", "down") if key == "inkling" else ("gate", "up", "down")
    names = [f"blk.{layer}.ffn_{r}_exps.weight" for r in roles]
    banks = [bank(raw, n, index) for n in names]
    facts = [index["tensors"][n] for n in names]
    scales = []
    for n, t in zip(names, facts, strict=True):
        s = raw.get(n.removesuffix(".weight") + ".scale")
        if (s is not None) != (t["type"] == "NVFP4"):
            raise ValueError("Scale mismatch")
        scales.append(np.frombuffer(s, "<f4") if s is not None else None)
    arms = ledger.arms
    variants = len(arms)
    maps = routes(ids, scores, variants, experts)
    flat = x.view(variants, -1, x.size(-1))
    if hasattr(ledger, "layer"):
        result = ledger.layer(net, layer, names, banks, scales, facts, flat, maps, pool, coder)
        ids = ids.view(variants, -1, ids.size(-1))
        top = (ids.unsqueeze(-1) == ids[:1].unsqueeze(-2)).any(-1)
        return result.view_as(x), top.float().mean((1, 2)).tolist()
    modes = [tuple(ledger.headers[a][1].get(n, 0) for n in names) for a in arms]
    result = torch.zeros_like(flat)

    @torch.inference_mode()
    def one(j):
        current = {}
        frames = []
        for pos, (name, t, s) in enumerate(zip(names, facts, scales, strict=True)):
            mat = coder.read(banks[pos](j), t["type"], tuple(reversed(t["shape"][:-1])))
            if s is not None:
                mat.mul_(float(s[j]))
            current[pos, 0] = mat
            for m in {v[pos] for v in modes} - {0}:
                if not first and not any(
                    v[pos] == m and len(maps[b][j][0]) for b, v in enumerate(modes)
                ):
                    continue
                y, f = coder.transcode(mat, abs(m), name + "/" + str(j) if m > 0 else None)
                current[pos, m] = y
                if first:
                    frames.append((name, m, f))
        edited = False
        if getattr(ledger, "calibration_tokens", 0) and modes[1][-1] == 3:
            from scripts.shortlist_fidelity import correct

            assert first and frames[-1][0] == names[-1]
            name, m, f = frames[-1]
            updated = correct(
                net,
                flat[0],
                maps[0][j],
                current,
                modes[1],
                f,
                name + "/" + str(j),
                coder,
                ledger.calibration_tokens,
            )
            if updated is not None:
                frames[-1] = (name, m, updated)
                edited = True
        outputs = []
        for b, selection in enumerate(modes):
            take, weight = maps[b][j]
            if not len(take):
                continue
            z = flat[b].index_select(0, take)
            if len(roles) == 2:
                gate, up = F.linear(z, current[0, selection[0]]).chunk(2, -1)
            else:
                gate, up = (F.linear(z, current[pos, selection[pos]]) for pos in (0, 1))
            y = F.linear(net.activation(gate, up), current[len(roles) - 1, selection[-1]])
            outputs.append((b, take, y * weight))
        return frames, outputs, edited

    pending = deque()
    for j in range(experts + 3):
        if j < experts:
            pending.append(pool.submit(one, j))
        if j >= 3:
            frames, outputs, edited = pending.popleft().result()
            if edited:
                ledger.corrected.append([layer, j])
            for f in frames:
                ledger.record(*f)
            for b, take, y in outputs:
                result[b].index_add_(0, take, y)
    ids = ids.view(variants, -1, ids.size(-1))
    top = (ids.unsqueeze(-1) == ids[:1].unsqueeze(-2)).any(-1)
    return result.view_as(x), top.float().mean((1, 2)).tolist()


def score(net, hidden, ids, head, head_info, coder, arms, diagnose=False):
    """Accumulate over vocabulary tiles without a full [arms,time,vocab] tensor."""
    n = ids.shape[1] // 2
    h = hidden.view(len(arms), ids.size(0), ids.size(1), -1)[:, :, n - 1 : -1, :].flatten(1, 2)
    target = ids[:, n:].flatten()
    width, vocab = head_info["shape"]
    stride = len(head) // vocab
    if stride * vocab != len(head):
        raise ValueError("Invalid output head")
    # Cache vocabulary scores only per small target slice; the head is
    # dequantized once per vocabulary tile, with log-sum-exp accumulated online.
    total = torch.full(h.shape[:-1], -torch.inf, dtype=torch.float64)
    truth = total.clone()
    top = total.clone()
    choices = torch.zeros_like(total, dtype=torch.long)
    expectation = torch.zeros_like(total)
    # Fixed temperature grid. No temperature tuning enters the quality metric.
    probes = {t: total.clone() for t in (1.25, 1.5, 2.0)} if diagnose else {}
    for start in range(0, vocab, 2048):
        end = min(vocab, start + 2048)
        w = coder.read(head[start * stride : end * stride], head_info["type"], (end - start, width))
        logits = F.linear(h, w)
        if hasattr(net, "vocab_size"):
            if start >= net.vocab_size:
                break
            logits = logits[:, :, : net.vocab_size - start]
        logits = net.logits(logits)
        for t, prev in probes.items():
            probes[t] = torch.logaddexp(prev, (logits / t).logsumexp(-1).double())
        inside = (target >= start) & (target < start + logits.shape[-1])
        truth[:, inside] = logits[:, inside, target[inside] - start].double()
        high, loc = logits.max(dim=-1)
        choices = torch.where(high > top, loc + start, choices)
        top = torch.maximum(top, high.double())
        part = logits.logsumexp(-1).double()
        updated = torch.logaddexp(total, part)
        p = logits[0].softmax(-1)
        gap = (p[None] * (logits[0:1] - logits)).sum(-1).double()
        expectation = expectation * torch.exp(total[:1] - updated[:1]) + gap * torch.exp(
            part[:1] - updated[:1]
        )
        total = updated
    nll = total - truth
    if not torch.isfinite(nll).all():
        raise ValueError("Invalid NLL")
    kl = (expectation + total - total[:1]).mean(dim=1)
    results = {
        arm: {
            "nll": nll[b].mean().item(),
            "ppl": math.exp(nll[b].mean().item()),
            "per_chunk_nll": nll[b].view(ids.size(0), -1).mean(1).tolist(),
            "kl": kl[b].item(),
            "top1": (choices[b] == choices[0]).float().mean().item(),
        }
        for b, arm in enumerate(arms)
    }
    if diagnose:
        for b, arm in enumerate(arms):
            results[arm]["diagnostic"] = {
                "next_token_accuracy": (choices[b] == target).double().mean().item(),
                "mean_top1_confidence": (top[b] - total[b]).exp().mean().item(),
                "temperature_ppl": {
                    str(t): math.exp((z[b] - truth[b] / t).mean().item()) for t, z in probes.items()
                },
            }
    return results


def branch(state, copies):
    """Copy a shared prefix in arm-major order, including Inkling loop history."""
    if state is None:
        return None
    if isinstance(state, torch.Tensor):
        return state.repeat(copies, 1, 1)
    if isinstance(state, tuple):
        return tuple(branch(x, copies) for x in state)
    if is_dataclass(state):
        return replace(
            state, **{f.name: branch(getattr(state, f.name), copies) for f in fields(state)}
        )
    raise TypeError("Unknown state")


def run(
    key,
    folder,
    library=codec.LIBRARY,
    docs=8,
    length=96,
    workers=3,
    cache_gb=0,
    arms=LADDER,
    archive=False,
    share_prefix=False,
    reuse_layers=None,
    diagnose=False,
    fidelity=False,
    panel=0,
    mixed_experts=False,
    expert_refine=False,
    teacher_recovery=False,
    scale_recovery=False,
    joint_recovery=False,
    protect_experts=False,
    multipass=False,
    teacher_refit=False,
    confirm_refit=None,
    capture_refit=None,
    scales=None,
    unscored=None,
):
    if (
        not 1 <= workers <= 4
        or not arms
        or arms[0] != "input"
        or len(set(arms)) != len(arms)
        or length % 2
        or not 0 <= cache_gb <= 8
        or key not in PROTECTED
    ):
        raise ValueError("Invalid study")
    if capture_refit is not None:
        if confirm_refit or scales or unscored:
            raise ValueError("Capture only")
        confirm_refit = capture_refit
    if (scales or unscored) and not (
        scales and unscored and confirm_refit and unscored != confirm_refit
    ):
        raise ValueError("Expected --confirm-refit, --scales and --unscored")
    if confirm_refit is not None:
        teacher_refit = True
    if teacher_refit:
        multipass = True
    if protect_experts or multipass:
        joint_recovery = True
    if scale_recovery or joint_recovery:
        teacher_recovery = True
    if teacher_recovery:
        if teacher_refit:
            from scripts import shortlist_teacher as rec
        elif multipass:
            from scripts import shortlist_multipass as rec
        elif protect_experts:
            from scripts import shortlist_protected as rec
        elif joint_recovery:
            from scripts import shortlist_joint as rec
        elif scale_recovery:
            from scripts import shortlist_distill as rec
        else:
            from scripts import shortlist_recovery as rec

        if expert_refine:
            raise ValueError("Recovery includes its own comparison")
        mixed_experts = True
    if expert_refine and not mixed_experts:
        raise ValueError("Refinement requires --mixed-experts")
    if mixed_experts:
        from scripts import shortlist_experts as experts
        from scripts import shortlist_fidelity as trial

        if fidelity or archive or length != 96 or key not in experts.START:
            raise ValueError("Invalid mixed study")
        docs = rec.TOTAL if joint_recovery else experts.TOTAL
    elif fidelity:
        from scripts import shortlist_fidelity as trial

        if archive or length != 96:
            raise ValueError("Unexpected protocol")
        arms = ("input", trial.recipe(key, panel))
        docs = 32
        share_prefix = True
        diagnose = True
    started = time.monotonic()
    if key == "lfm":
        net = Liquid()
    else:
        from scripts import shortlist_arch

        net = (shortlist_arch.Flint if key == "flint" else shortlist_arch.Inkling)()
    index = hub.load(key)
    ledger = (
        rec.Recovery(index, folder)
        if teacher_recovery
        else experts.Mixed(index, expert_refine)
        if mixed_experts
        else Ledger(index, arms)
    )
    restored = None
    if capture_refit or scales:
        from scripts import shortlist_frozen as frozen

        ledger = (
            frozen.Capture(index, folder)
            if capture_refit
            else frozen.Replay(index, folder, confirm_refit, scales)
        )
    start = 0
    if mixed_experts:
        arms = ledger.arms
        start = net.schedule.index(ledger.start)
    elif share_prefix and len(arms) > 1:
        changed = {
            int(name.split(".")[1]) for _, specs in ledger.headers.values() for name in specs
        }
        start = next(i for i, l in enumerate(net.schedule) if l in changed)
    active = Ledger(index, ("input",)) if start else ledger
    account = nullcontext()
    if archive:
        from scripts.shortlist_stream_archive import Accounting

        account = Accounting(index, ledger)
    folder.mkdir()
    if capture_refit or scales:
        restored = frozen.restore(capture_refit or unscored, folder, confirm_refit, key)
    with (
        tempfile.TemporaryDirectory(dir=folder) as tmp,
        ThreadPoolExecutor(max_workers=workers) as pool,
        torch.inference_mode(),
        account as storage,
    ):
        scratch = Path(tmp)
        if teacher_recovery:
            ledger.scratch = scratch
        path = scratch / "scalar.dylib"
        codec.build(path)
        coder = (
            codec.Codec(path, library, refit=True) if teacher_refit else codec.Codec(path, library)
        )
        hdr = hub.read(index, 0, index["data_offset"])
        if mixed_experts:
            ids, protocol = trial.prepare(
                key,
                hdr,
                index,
                scratch,
                length,
                folder,
                mixed=True,
                refine=expert_refine,
                recovery=teacher_recovery,
                scale_recovery=scale_recovery,
                joint_recovery=joint_recovery,
                protect_experts=protect_experts,
                multipass=multipass,
                teacher_refit=teacher_refit,
                confirm_refit=confirm_refit,
                restored=restored,
            )
        elif fidelity:
            ids, protocol = trial.prepare(key, hdr, index, scratch, length, folder, panel)
            ledger.corrected = []
            if key != "flint":
                ledger.calibration_tokens = trial.CAL * length
        else:
            ids, protocol = fetch.tokens(hdr, index, scratch, docs, length, disjoint=diagnose)
        extra = rec.LOOP if multipass and not scales and key == "inkling" else []
        schedule = [*net.schedule[:6], *extra, *net.schedule[6:]]
        stream = fetch.Stream(index, hdr, schedule, scratch, int(cache_gb * 1e9), reuse_layers)
        if extra:
            teacher = Ledger(index, ("input",))
        steps = []
        state = calibration_state = None
        for pos, (layer, raw, body, first) in enumerate(stream):
            step = pos - 1
            if 6 <= step < 6 + len(extra):
                calibration_state = rec.collect(
                    ledger,
                    net,
                    state if step == 6 else calibration_state,
                    raw,
                    step,
                    index,
                    coder,
                    pool,
                    teacher,
                    expert_layer,
                )
                print("calibration", step, layer, flush=True)
                continue
            if step >= 6:
                step -= len(extra)
            overlap = None
            if first and storage is not None:
                storage.add(raw)
            if layer == -1:
                embedding = index["tensors"]["token_embd.weight"]
                output = "output.weight" if "output.weight" in raw else "token_embd.weight"
                head_info = index["tensors"][output]
                head = bytes(raw[output])
                width, vocab = embedding["shape"]
                selected = ids.flatten().numpy()
                x = np.frombuffer(raw["token_embd.weight"], np.uint8).reshape(vocab, -1)[selected]
                x = coder.read(x, embedding["type"], (len(selected), width)).reshape(
                    docs, length, width
                )
                g = {
                    n: coder.read(
                        b, index["tensors"][n]["type"], index["tensors"][n]["shape"][::-1]
                    )
                    for n, b in raw.items()
                    if n not in ("token_embd.weight", "output.weight")
                }
                state = net.embed(x.repeat(len(active.arms), 1, 1), g)
            else:
                if start and step == start:
                    state = branch(state, len(arms))
                    active = ledger
                w = {
                    n.split(".", 2)[2]: coder.read(
                        b, index["tensors"][n]["type"], index["tensors"][n]["shape"][::-1]
                    )
                    for n, b in raw.items()
                    if "_exps." not in n
                }
                ctx, x, chosen, weights = net.prepare(state, w, step)
                if chosen is None:
                    out = torch.zeros_like(x)
                else:
                    out, overlap = expert_layer(
                        net, x, chosen, weights, layer, raw, index, coder, active, first, pool
                    )
                    if active is not ledger:
                        overlap = overlap * len(arms)
                state = net.finish(ctx, out)
                if not torch.isfinite(out).all():
                    raise ValueError("Nonfinite activations")
                del w, ctx, chosen, weights, out
            steps.append(
                {
                    "layer": layer,
                    "step": step,
                    "seconds": round(time.monotonic() - started, 2),
                    "overlap": overlap,
                }
            )
            print(
                key,
                step,
                layer,
                steps[-1]["seconds"],
                None if overlap is None else [round(v, 3) for v in overlap],
                flush=True,
            )
            del raw, body
        sizes = ledger.summary()
        if storage is not None:
            for arm, size in storage.summary().items():
                sizes[arm]["archive_bytes"] = size
        h = net.final(state, g)
        if fidelity:
            h = h.reshape(len(arms), docs, length, -1)[:, trial.CAL :].flatten(0, 1)
            ids = ids[trial.CAL :]
            docs = len(ids)
            protocol["adjusted_experts"] = ledger.corrected
            protocol["routing_scope"] = "all tokens including calibration"
            protocol["temperature_grid"] = [1, 1.25, 1.5, 2]
        if confirm_refit is not None:
            from scripts import shortlist_confirm

            shortlist_confirm.before_scoring(confirm_refit, ledger)
            if capture_refit:
                with (folder / "verified.json").open("x") as f:
                    json.dump(shortlist_confirm.identity(confirm_refit), f)
                print("Verified frozen weights", flush=True)
                return
            if unscored:
                with (unscored / "resumed").open("x") as f:
                    f.write(str(folder))
        if mixed_experts:
            scores = (rec if teacher_recovery else experts).evaluate(
                folder, ledger, h, ids, head, head_info, net, coder, score, protocol
            )
            docs = 2 * rec.PANEL if joint_recovery else experts.TEST
        else:
            scores = score(net, h, ids, head, head_info, coder, arms, diagnose)
        for j, arm in enumerate(arms):
            if arm not in scores:
                continue
            m = scores[arm]
            m["paired"] = ev.paired(scores["input"], m)
            m["routing_overlap"] = float(
                np.mean([t["overlap"][j] for t in steps if t["overlap"] is not None])
            )
            m.update(sizes[arm])
            print(
                arm,
                m["bytes"],
                round(m["ppl"], 5),
                round(m["paired"]["change_percent"], 3),
                round(m["kl"], 5),
                round(m["top1"], 4),
                round(m["routing_overlap"], 4),
                flush=True,
            )
        result = {
            "format": "rq-expert-recovery-1"
            if teacher_recovery
            else "rq-mixed-experts-1"
            if mixed_experts
            else "rq-fidelity-1"
            if fidelity
            else "rq-whole-model-ladder-v1",
            "key": key,
            "reference": hub.spec(key),
            "source_sha256": stream.digest.hexdigest(),
            "codec_sha256": ev.digest(codec.SOURCE),
            "library_sha256": ev.digest(library),
            "protocol": protocol,
            "targets": docs * (length // 2),
            "shared_prefix_steps": start,
            "arms": list(scores),
            "scores": scores,
            "steps": steps,
            "layer_sha256": stream.hashes,
            "bank_sha256": ledger.proofs(),
            "fresh": fidelity or mixed_experts,
            "qualified": False,
            "retained": False,
            "seconds": time.monotonic() - started,
        }
        with (folder / "scores.json").open("x") as f:
            json.dump(result, f, indent=2, allow_nan=False)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("key", choices=("lfm", "inkling", "flint"))
    p.add_argument("--folder", required=True, type=Path)
    p.add_argument("--docs", type=int, default=8)
    p.add_argument("--length", type=int, default=96)
    p.add_argument("--workers", type=int, default=3)
    p.add_argument("--cache-gb", type=float, default=0)
    p.add_argument("--library", type=Path, default=codec.LIBRARY)
    p.add_argument("--arms", nargs="+", choices=ARMS, default=LADDER)
    p.add_argument("--reuse-layers", type=Path)
    p.add_argument("--panel", type=int, choices=[0, 1, 2, 3], default=0)
    p.add_argument("--capture-refit", type=Path)
    p.add_argument("--scales", type=Path)
    p.add_argument("--unscored", type=Path)
    p.add_argument("--confirm-refit", type=Path)
    p.add_argument("--teacher-refit", action="store_true")
    p.add_argument("--multipass", action="store_true")
    p.add_argument("--protect-experts", action="store_true")
    p.add_argument("--joint-recovery", action="store_true")
    p.add_argument("--scale-recovery", action="store_true")
    p.add_argument("--teacher-recovery", action="store_true")
    p.add_argument("--expert-refine", action="store_true")
    p.add_argument("--mixed-experts", action="store_true")
    p.add_argument("--fidelity", action="store_true")
    p.add_argument("--archive", action="store_true")
    p.add_argument(
        "--diagnose",
        action="store_true",
        help="Use windows disjoint from the 8/24 by 96 screens and record confidence",
    )
    p.add_argument("--share-prefix", action="store_true")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    run(**vars(p.parse_args()))
