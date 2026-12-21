"""Frozen, two-panel, multilingual verification of a mixed Glimmer checkpoint."""

import argparse
import json
import shutil
import tempfile
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from rotquant.eval.holdouts import claim_holdout, require_reservation
from scripts import glimmer_languages as lang
from scripts import glimmer_metal as gm
from scripts import glimmer_metal_eval as ev
from scripts import glimmer_metal_pack as pack
from scripts import glimmer_mixed as mix
from scripts import glimmer_select as gs
from scripts import glimmer_study as gl

PANEL = 80


def lock(root, folder, out, reader):
    ids, docs, pins = gs.windows(root)
    held = docs[gs.DEV :]
    if (
        len(held) != PANEL * 2
        or docs[: gs.DEV] != json.loads((root / "cal/dev.json").read_bytes())["documents"]
    ):
        raise ValueError("Wrong document split")
    if len(set(gs.keys(docs))) != len(docs) * 3:
        raise ValueError("Overlapping splits")
    if reader.receipt["bytes"] > mix.TARGET:
        raise ValueError("Byte budget")
    record = {
        "revision": lang.REVISION,
        "files": pins,
        "documents": held,
        "dev": docs[: gs.DEV],
        "panels": [PANEL, PANEL],
        "languages": lang.LANGS,
        "length": lang.LENGTH,
        "threshold": 2,
        "model": gl.ev.digest(folder / "model.json"),
        "source": reader.index["sha256"],
        "code": {
            p.name: gl.ev.digest(p)
            for p in (
                Path(__file__),
                Path(mix.__file__),
                Path(lang.__file__),
                Path(gs.__file__),
                Path(ev.__file__),
                Path(gl.__file__),
                gm.GPU,
                gm.CPU,
                lang.TOKEN,
            )
        },
    }
    key = gl.write(out / "lock.json", record)
    # The ledger stores the canonical source URL as well as the language-specific
    # content and token window. This excludes translations across runs.
    confirmation = [d["source"] for d in held] + [d["passage"] for d in held]
    aliases = [d["window"] for d in held] + [d["passage"] for d in held]
    receipt = claim_holdout(
        gl.LEDGER,
        development=gs.keys(docs[: gs.DEV]),
        confirmation=confirmation,
        windows=aliases,
        run_id=str(out) + "/" + key,
        skip_reused=True,
    )
    if not receipt["fresh"]:
        raise ValueError("Reused holdout")
    require_reservation(gl.LEDGER, confirmation=gs.keys(held), run_id=receipt["run_id"])
    receipt.update({"lock_sha256": key, "source_keys": len(confirmation), "documents": len(held)})
    gl.write(out / "reservation.json", receipt)
    return ids[gs.DEV :], receipt


def group(data):
    nll = np.array(data["nll"])
    if nll.shape[0] != 2 or not np.isfinite(nll).all():
        raise ValueError("Incomplete NLL")
    n = nll.shape[1] * lang.LENGTH // 2
    u, v = [{"ppl": float(np.exp(a.mean())), "per_chunk_nll": a.tolist()} for a in nll]
    return {
        "input": u["ppl"],
        "mixed": v["ppl"],
        "paired": gl.ev.paired(u, v),
        "top1": sum(data["matches"]) / n,
        "kl": float(np.mean(data["kl"])),
        "tokens": n,
    }


def analyse(metrics, panel=PANEL):
    def sub(idx):
        return group({k: np.take(a, idx, axis=-1) for k, a in metrics.items()})

    panels = [sub(range(start, start + panel)) for start in (0, panel)]
    by_lang = {l: sub(range(i, 2 * panel, len(lang.LANGS))) for i, l in enumerate(lang.LANGS)}
    return {
        "pooled": group(metrics),
        "panels": panels,
        "languages": by_lang,
        "passes": all(
            p["paired"]["change_percent"] < 2 and p["paired"]["one_sided_upper_95_percent"] < 2
            for p in panels
        ),
    }


def evaluate(root, folder, out, *, read_layer=mix.get, reserve=lock, forward=ev.forward):
    out.mkdir()
    reader = mix.Reader(folder)
    start = time.monotonic()
    with torch.inference_mode(), tempfile.TemporaryDirectory() as tmp:
        lib = Path(tmp) / "reference.dylib"
        gl.codec.build(lib)
        coder = gl.codec.Codec(lib)
        gpu = gm.Metal()
        ids, protocol = reserve(root, folder, out, reader)
        # Compare both models in the same physical row order. The permutation
        # is bijective and applies to embeddings, targets and both output heads.
        mapping = reader.token_map
        if mapping is not None:
            ids = mapping[ids]

        def vocab(name):
            raw = mix.get(root, name)
            if mapping is None:
                return raw
            order = mapping.argsort().numpy()
            return np.frombuffer(raw, "u1").reshape(202048, -1)[order].reshape(-1)

        print("locked", protocol["lock_sha256"], flush=True)
        x = torch.empty((2, *ids.shape, gs.WIDTH))
        emb = vocab("token_embd.weight")
        stride = gs.WIDTH // 256 * 144
        for row in range(0, 202048, pack.TILE):
            sel = (ids >= row) & (ids < row + pack.TILE)
            if not sel.any():
                continue
            idx = ids[sel] - row
            a = memoryview(emb)[row * stride : (row + pack.TILE) * stride]
            x[0, sel] = coder.read(a, "Q4_K", (len(a) // stride, gs.WIDTH))[idx]
            x[1, sel] = (
                reader.apply(gpu, "token_embd.weight", row).index_select(0, idx.to("mps")).cpu()
            )
        del a, emb
        x = gl.norm(x)
        errs = []

        def layer(i):
            data = read_layer(root, str(i))
            w = {
                n.split(".")[2]: gl.tensor(coder, info, buf).to("mps")
                for n, info, buf in gs.tensors(reader.index, i, data)
            }
            forward(x[0], w, i)
            gate = w["attn_gate"].cpu()
            del w
            w = {}
            for n, info, raw in gs.tensors(reader.index, i, data):
                role = n.split(".")[2]
                if info["type"] == "Q4_K":
                    w[role] = reader.apply(gpu, n)
                else:
                    if gl.sf.sha(raw) != gl.sf.sha(reader.norms[n].numpy()):
                        raise ValueError("Norm mismatch")
                    w[role] = reader.norms[n].to("mps")
            if not torch.equal(w["attn_gate"].cpu().view(torch.int32), gate.view(torch.int32)):
                raise ValueError("Changed attention gate")
            forward(x[1], w, i)
            return float((x[1] - x[0]).norm() / x[0].norm())

        for i in range(52):
            errs.append(layer(i))
            torch.mps.empty_cache()
            print(
                i,
                round(errs[-1], 5),
                round(time.monotonic() - start, 1),
                round(shutil.disk_usage(root).free / (1 << 30), 2),
                flush=True,
            )
        if (
            mix.get(root, "output_norm.weight")
            != reader.norms["output_norm.weight"].numpy().tobytes()
        ):
            raise ValueError("Output norm")
        h = (
            gl.norm(x[:, :, lang.LENGTH // 2 - 1 : -1], reader.norms["output_norm.weight"])
            .flatten(1, 2)
            .to("mps")
        )
        head = vocab("output.weight")

        def tiles():
            for row in range(0, 202048, pack.TILE):
                a = memoryview(head)[row * stride : (row + pack.TILE) * stride]
                w = coder.read(a, "Q4_K", (len(a) // stride, gs.WIDTH)).to("mps")
                y = reader.apply(gpu, "output.weight", row)
                for a, b in zip(w.split(2048), y.split(2048), strict=True):
                    yield gl.Glimmer.logits(
                        torch.stack([F.linear(h[0], a), F.linear(h[1], b)])
                    ).cpu()
                if row % 32768 == 0:
                    print("head", row, round(time.monotonic() - start, 1), flush=True)

        stats = ev.score(ids, tiles())
        m = {
            "nll": stats["nll"].view(2, len(ids), -1).mean(-1).tolist(),
            "matches": stats["matches"][1].view(len(ids), -1).sum(-1).tolist(),
            "kl": stats["kl"][1].view(len(ids), -1).mean(-1).tolist(),
        }
        metrics = analyse(m, len(ids) // 2)
        receipt = {
            "seconds": time.monotonic() - start,
            "metrics": metrics,
            "documents": m,
            "lock_sha256": protocol["lock_sha256"],
            "sha256": reader.receipt["sha256"],
            "exact_gates": len(errs),
            "layer_errors": errs,
        }
        gl.write(out / "scores.json", receipt)
        print("result", metrics["passes"], metrics["pooled"], metrics["panels"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "folder", "out"):
        p.add_argument(name, type=Path)
    args = p.parse_args()
    torch.set_num_threads(3)
    evaluate(args.root, args.folder, args.out)
