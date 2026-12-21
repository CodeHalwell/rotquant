"""Compare packed KV and batched verification with identical teacher-forced histories."""

import argparse
import contextlib
import time
from pathlib import Path

import torch

from scripts import glimmer_kv as kv
from scripts.glimmer_trials import PROMPTS, chat, cmd, compact, gl, race, sample
from scripts.verify_shortlist_experts import require


def compare(a, b):
    x = torch.log_softmax(a, dim=-1)
    y = torch.log_softmax(b, dim=-1)
    return {
        "top1": float((x.argmax(-1) == y.argmax(-1)).float().mean()),
        "kl": float((x.exp() * (x - y)).sum(-1).mean()),
        "relative_l2": float(((a - b).norm(dim=1) / a.norm(dim=1)).max()),
    }


@torch.inference_mode()
def probe(folder, path, count):
    gl.glimmer_archive.entropy._destination(path)
    sample(folder)
    reader = race.mix.Reader(folder)
    vocab, template = chat.vocabulary(reader.header)
    session, stats = race.load(reader, compact.UniformFour)
    bridge = cmd.commands()
    stats.update(sha256=reader.receipt["sha256"], count=count, probes=[])
    for key in ("code", "story"):
        ids = chat.prompt(reader, PROMPTS[key][0], vocab, template)
        for bits in (0, 8, 4):
            start = len(ids) - 1
            size = start + count
            state = kv.Packed(size, bits) if bits else race.fast.Incremental(size)
            chat.glimmer_prefill.prefill(session, state, ids[:-1])
            torch.mps.synchronize()
            torch.mps.empty_cache()
            for batch in (1, 2, 4, 8):
                step = cmd.Native(session, state, bridge, batch=batch)
                with contextlib.closing(step):
                    if batch == 1 and bits == 0:
                        tokens = [ids[-1]]
                    result = []
                    times = []
                    for j in range(0, count, batch):
                        x = tokens[j : j + batch]
                        t = time.perf_counter()
                        logits = step(x[0] if batch == 1 else x, start + j).cpu().reshape(batch, -1)
                        require(bool(torch.isfinite(logits).all()), "invalid scores")
                        ids_out = logits.argmax(1).tolist()
                        times.append(time.perf_counter() - t)
                        if batch == 1 and bits == 0:
                            tokens.extend(ids_out)
                        result.append(logits)
                scores = torch.cat(result)
                if batch == 1:
                    serial = scores
                    if not bits:
                        reference = scores
                row = {
                    "key": key,
                    "bits": bits,
                    "batch": batch,
                    "capacity": size,
                    "kv_bytes": sum(t.nbytes for t in state.kv),
                    "seconds": times,
                    "tokens": tokens,
                    "host": sample(folder),
                    "versus_fp32": compare(reference, scores),
                    "versus_serial": compare(serial, scores),
                }
                print(
                    key,
                    bits,
                    batch,
                    round(count / sum(times), 2),
                    row["versus_fp32"],
                    row["versus_serial"],
                    flush=True,
                )
                stats["probes"].append(row)
                del step
            del state
    gl.write(path, stats)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--count", type=int, default=64)
    args = p.parse_args()
    if not 8 <= args.count <= 512 or args.count % 8:
        p.error("Use a multiple of eight in [8,512]")
    probe(args.folder, args.out, args.count)
