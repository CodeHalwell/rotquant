"""CPU checks for paired teacher fidelity and one-use Qwen4 confirmations."""

from __future__ import annotations

import gzip
import io
import json
from collections import namedtuple
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from safetensors.torch import load_file, save_file

from scripts import qwen4_fidelity as fd
from scripts import qwen4_fidelity_eval as run
from scripts import qwen4_fidelity_recipe as recipe


@pytest.fixture
def tiny(monkeypatch):
    monkeypatch.setattr(fd.stock, "VOCAB", 9)
    monkeypatch.setattr(fd, "K", 3)
    monkeypatch.setattr(run, "_DOCS", 2)
    rng = torch.Generator().manual_seed(87)
    ids = torch.randint(9, (2, 128), generator=rng)
    a = torch.randn(2, 127, 9, generator=rng)
    b = torch.randn(a.shape, generator=rng)
    return ids, a, b


def losses(z, ids):
    return -z.log_softmax(-1).gather(-1, ids[:, 1:, None]).squeeze(-1)


def reference(ids, a):
    observer = fd.Reference()
    for z in a:
        observer.observe(z)
    return observer.finish(ids, losses(a, ids))


def test_projected_kl_matches_independent_tail_and_full_top1(tiny):
    ids, a, b = tiny
    ref = reference(ids, a)
    candidate = fd.Comparison(ref, ids)
    # Native reuses one FP32 output buffer per document.
    nll = fd.stock._losses(io.BytesIO(b.numpy().tobytes()), ids, observe=candidate.observe)
    report = candidate.finish(nll)
    top = a.topk(3).indices

    def coarsen(x):
        p = x.double().softmax(-1).gather(-1, top)
        return torch.cat([p, 1 - p.sum(-1, keepdim=True)], dim=-1)

    p, q = coarsen(a), coarsen(b)
    exact = (p * (p.log() - q.log())).sum(-1).mean().item()
    full = (
        (a.double().softmax(-1) * (a.double().log_softmax(-1) - b.double().log_softmax(-1)))
        .sum(-1)
        .mean()
        .item()
    )
    assert report["teacher_topk_tail_kl"] == pytest.approx(exact)
    assert 0 < exact < full
    assert report["top1_agreement"] == (a.argmax(-1) == b.argmax(-1)).double().mean().item()
    assert report["targets"] == 254
    assert len(report["paired_bootstrap"]["teacher_topk_tail_kl_ci95"]) == 2
    assert len(report["top1_agreement_by_document"]) == 2


def test_tied_argmax_identity_and_tiny_tail(tiny):
    ids, a, _ = tiny
    a[:, ::2] = 0
    a[:, 1::2, 0] = 500  # rounded top-1 probability equals 1; tail log mass is finite
    ref = reference(ids, a)
    assert ref["top1"].eq(0).all()
    assert ref["logp"][..., -1].isfinite().all()
    paired = fd.Comparison(ref, ids)
    for z in a:
        paired.observe(z)
    report = paired.finish(losses(a, ids))
    assert report["teacher_topk_tail_kl"] == 0
    assert report["top1_agreement"] == 1
    assert report["confirmed_below_2_percent"]


@pytest.mark.parametrize("case", ["window", "loss", "mass", "duplicate", "short", "nan"])
def test_even_rehashed_reference_must_be_a_valid_distribution(tiny, case):
    ids, a, _ = tiny
    ref = reference(ids, a)
    if case == "window":
        ref["input_ids"] = ids.flip(0)
    elif case == "loss":
        ref["nll"] += 1
    elif case == "mass":
        ref["logp"] -= 0.5
    elif case == "duplicate":
        ref["ids"][0, 0, 0] = ref["ids"][0, 0, 1]
    elif case == "short":
        ref["logp"] = ref["logp"][:, :-1]
    else:
        ref["logp"][0, 0, 0] = torch.nan
    with pytest.raises(ValueError):
        fd.Comparison(ref, ids)


def test_missing_and_extra_candidate_windows_fail(tiny):
    ids, a, b = tiny
    paired = fd.Comparison(reference(ids, a), ids)
    with pytest.raises(ValueError, match="Incomplete"):
        paired.finish(losses(b, ids))
    with pytest.raises(ValueError, match="complete"):
        paired.observe(b[0, :-1])
    for z in b:
        paired.observe(z)
    with pytest.raises(ValueError, match="Extra"):
        paired.observe(b[0])


def test_document_uncertainty_can_overturn_point_estimate(tiny):
    ids, a, _ = tiny
    ref = reference(ids, a)
    paired = fd.Comparison(ref, ids)
    for z in a:
        paired.observe(z)
    measured = ref["nll"].clone()
    measured[0] += 0.03
    report = paired.finish(measured)
    assert report["point_below_2_percent"]
    assert report["one_sided_upper_95_percent"] > 2
    assert not report["confirmed_below_2_percent"]


def test_missing_or_corrupt_exclusions_fail_before_reading_models(monkeypatch, tmp_path):
    assert run.unseen.prior_source_rows()
    history = tmp_path / "w4_prior_c4_rows_v1.json"
    monkeypatch.setattr(run.unseen, "_HISTORY_FILE", history)
    monkeypatch.setattr(run, "_deployment", lambda *_: pytest.fail("opened the model"))
    opts = SimpleNamespace(output=tmp_path / "frozen", model=None, digest=None)
    with pytest.raises(FileNotFoundError, match="research/eval_suites"):
        run.prepare(opts)
    history.write_text('{"source_rows":[]}')
    with pytest.raises(ValueError, match="prior C4"):
        run.prepare(opts)
    assert not opts.output.exists()


def test_new_windows_exclude_prior_blind_and_full_training(monkeypatch, tmp_path):
    shard = tmp_path / "c4-train.00517-of-01024.json.gz"
    texts = {n: list(range(1000 * n, 1000 * n + 512)) for n in range(6)}

    def line(n):
        return json.dumps({"text": n, "url": str(n)}).encode()

    shard.write_bytes(gzip.compress(b"\n".join(map(line, range(6))) + b"\n").ljust(8 << 20, b"\0"))
    opts = SimpleNamespace(
        inputs=None,
        tokenizer=None,
        previous=None,
        held=None,
        prefix=shard,
        prefix_sha256=run.sha(shard),
    )
    blind = run.blind
    monkeypatch.setattr(blind, "DOCUMENTS", {"dev": 1, "final": 2})
    monkeypatch.setattr(blind, "FIRST", {"dev": 0, "final": 0})
    monkeypatch.setattr(blind, "_history", lambda *args: (None, None, {}, set(), set()))
    monkeypatch.setattr(blind, "_training", lambda *_: ([], set(), set(blind._spans(texts[3]))))
    monkeypatch.setattr(blind.original.base, "_eligible", lambda item, *_: texts[item["text"]])
    old = [line(0), line(1), line(2)]
    data = SimpleNamespace(
        WIDTH=128, base=blind.original.base, _prefix=lambda *_: old, _validate=lambda *_: None
    )
    monkeypatch.setattr(blind, "_data", lambda: data)
    rows, meta = run._windows(opts)
    assert [r["row"] for r in rows] == [4, 5]
    assert meta["rejected"] == {"previous_row_label": 3, "training_span": 1}
    assert len(meta["prior_windows"]) == 3
    opts.prefix = tmp_path / "c4-train.00516-of-01024.json.gz"
    with pytest.raises(ValueError, match="new English C4"):
        run._windows(opts)


def _pipeline(tmp_path, monkeypatch, tiny, native):
    ids, a, b = tiny
    options = SimpleNamespace(
        digest="b" * 64,
        output=tmp_path / "dataset",
        limit_bytes=12000000000,
        model=tmp_path,
        bridge=(tmp_path / "native") if native else None,
        ggml=None if native else tmp_path / "ggml",
        tokenizer=None,
        cache=tmp_path,
        ledger=tmp_path / "shared.sqlite",
    )
    rows = [{"row": i, "split": "test", "ids": t.tolist()} for i, t in enumerate(ids)]
    meta = {
        "previous_blind_sha256": run.blind.RECORDS,
        "prior_windows": ["old"],
        "document_keys": ["site1", "site2"],
    }
    monkeypatch.setattr(run, "_windows", lambda _: (rows, meta))
    engine = {"manifest_sha256": options.digest, "artifact_bytes": 98, "sha256": "0" * 64}
    monkeypatch.setattr(run, "_deployment", lambda *_: (engine, {}, None))

    class Source:
        digest = run._SOURCE
        layers = 40
        mode = None
        root = tmp_path

        def __init__(self):
            self.config = {}
            self.metadata = {"inventory": {}}

        def inputs(self, split):
            return list(ids), torch.arange(2)

        def final(self):
            return self.tensors["output.weight"] if hasattr(self, "tensors") else b, None

    # Exercise the real BF16 loss loop with synthetic final-layer logits.
    ref = run.ev.ref
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda: "test")
    monkeypatch.setattr(ref.teacher, "expanded_source", lambda *_: Source())
    monkeypatch.setattr(ref, "_advance", lambda s, i, docs, hidden: hidden)
    monkeypatch.setattr(ref.teacher, "_state", lambda *a, **k: [])

    def finish(config, state, index):
        z = state if isinstance(state, torch.Tensor) else a
        return torch.cat([z[index], torch.zeros_like(z[index, :1])])

    monkeypatch.setattr(ref.teacher, "finish", finish)
    monkeypatch.setattr(run.replay, "HybridSource", lambda *_: Source())
    monkeypatch.setattr(run.ev.stock, "_token_map", lambda *_: None)

    def bridge(*unused, observe):
        return fd.stock._losses(io.BytesIO(b.numpy().tobytes()), ids, observe=observe)

    monkeypatch.setattr(run.ev, "_native", bridge)
    return options, engine


@pytest.mark.parametrize("native", [True, False])
def test_one_shot_sealed_fidelity_pipeline(tmp_path, monkeypatch, tiny, native):
    ids, a, b = tiny
    options, engine = _pipeline(tmp_path, monkeypatch, tiny, native)
    options.pin = run.prepare(options)
    options.lock = options.output / "lock.json"
    with pytest.raises(FileExistsError):
        run.prepare(options)
    options.output = tmp_path / "spent"
    with pytest.raises(ValueError, match="Spent"):
        run.prepare(options)

    options.output = options.teacher = tmp_path / "reference"
    options.teacher_sha256 = run.teacher(options)
    options.output = tmp_path / "candidate"
    ledger = options.ledger
    options.ledger = tmp_path / "missing.sqlite"
    with pytest.raises(ValueError, match="ledger"):
        run.score(options)
    assert not options.ledger.exists()
    run.claim_holdout(
        options.ledger, development=[], confirmation=["site1", "site2"], run_id="other-run"
    )
    with pytest.raises(ValueError, match="ledger"):
        run.score(options)
    assert not options.output.exists()
    options.ledger = ledger
    engine["artifact_bytes"] += 1
    with pytest.raises(ValueError, match="changed after locking"):
        run.score(options)
    engine["artifact_bytes"] -= 1
    assert run.score(options) == run.sha(options.output / "report.json")
    result = json.loads((options.output / "report.json").read_bytes())
    assert result["holdout"]["fresh"]
    for key in ("uncalibrated", "stock"):
        assert result["controls"][key]["status"] == "absent"
    assert result["quality"]["teacher_topk_tail_kl"] > 0
    assert result["quality"]["top1_agreement"] == pytest.approx(
        (a.argmax(-1) == b.argmax(-1)).double().mean().item()
    )
    options.output = tmp_path / "replay"
    with pytest.raises(ValueError, match="Spent"):
        run.score(options)
    path = options.teacher / "teacher.safetensors"
    tensors = load_file(path)
    save_file({**tensors, "input_ids": ids.flip(0)}, path)
    with pytest.raises(ValueError, match="Mismatched teacher"):
        run.score(options)


def _recipe(tmp_path, monkeypatch, tiny, native):
    options, _ = _pipeline(tmp_path, monkeypatch, tiny, native)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    template = Path(__file__).resolve().parents[1] / "recipes/qwen4-fidelity.json"
    spec = json.loads(template.read_bytes())
    spec.update(
        digest=options.digest,
        prefix="prefix",
        output_root="results",
        cache=".",
        holdout_ledger="ledger.sqlite",
    )
    if native:
        spec["bridge"] = spec.pop("ggml")
    (tmp_path / "prefix").write_bytes(b"fixture")
    path = tmp_path / "recipe.json"
    path.write_text(json.dumps(spec))
    return path


@pytest.mark.parametrize("confirmed,code", [(False, 2), (True, 0)])
def test_recipe_cli_signals_failed_confirmation(monkeypatch, capsys, confirmed, code):
    result = {"confirmed_below_2_percent": confirmed}
    monkeypatch.setattr(recipe, "run_recipe", lambda **kw: result)
    assert recipe.main(["example.json"]) == code
    assert json.loads(capsys.readouterr().out) == result


def test_automatic_recipe_returns_verified_report(tmp_path, monkeypatch, tiny):
    path = _recipe(tmp_path, monkeypatch, tiny, False)
    result = recipe.run_recipe(path)
    root = Path(result["run_dir"])
    assert root.parent == tmp_path / "results"
    assert (tmp_path / "ledger.sqlite").is_file()
    assert result["pin"] == run.sha(root / "frozen" / "lock.json")
    assert result["teacher_sha256"] == run.sha(root / "teacher" / "manifest.json")
    assert result["report_sha256"] == run.sha(Path(result["report"]))
    assert result["teacher_topk_tail_kl"] > 0
    assert result["artifact_bytes"] == 98
    for record in ("teacher_timing", "candidate_timing"):
        assert result[record]["targets"] == 254
        assert result[record]["scored_targets_per_second"] == pytest.approx(
            254 / result[record]["elapsed_seconds"]
        )
    with pytest.raises(FileExistsError):
        recipe.run_recipe(path, run_dir=root)
    with pytest.raises(ValueError, match="Spent"):
        recipe.run_recipe(path)
    assert run.sha(Path(result["report"])) == result["report_sha256"]


def test_published_recipes_lock_table_mode_and_distinct_batches(tmp_path, monkeypatch):
    from scripts.qwen4_chat import RELEASES

    recipes = Path(__file__).resolve().parents[1] / "recipes"
    small = recipe._load(recipes / "qwen4-fidelity.json")
    large = recipe._load(recipes / "qwen4-fidelity-15gb.json")
    assert small.ledger == large.ledger and small.prefix != large.prefix
    for spec, size, encoding in ((small, 12, "trellis10"), (large, 15, run.replay.mixed.FORMAT)):
        assert spec.digest == RELEASES[f"{size}gb"].manifest
        assert spec.limit_bytes == size * 10**9 and spec.bridge is None
        spec.model = tmp_path
        spec.ggml = tmp_path / "libggml-base.so"
        spec.ggml.write_bytes(b"mock")
        env = {"RQ4_NGRAM_DIR": ".", "RQ4_NGRAM_SHA256": "0" * 64}
        if size == 12:
            env["RQ4_DENSE17"] = "trellis10"
        monkeypatch.setattr(run.replay.hybrid, "verify", lambda *_, env=env: env)
        identity, _, _ = run._deployment(spec, spec.digest)
        assert identity["table_encoding"] == encoding


def test_two_host_recipe_requires_explicit_pins(tmp_path, monkeypatch, tiny, capsys):
    path = _recipe(tmp_path, monkeypatch, tiny, True)
    opts = [str(path), "--run-dir", str(tmp_path / "staged")]
    with pytest.raises(ValueError, match="staged"):
        recipe.run_recipe(path)
    recipe.main([*opts, "--stage", "prepare"])
    pin = json.loads(capsys.readouterr().out)["pin"]
    root = tmp_path / "staged"
    with pytest.raises(ValueError, match="pin"):
        recipe.run_recipe(path, stage="teacher", run_dir=root)
    with pytest.raises(ValueError, match="pinned"):
        recipe.run_recipe(path, stage="teacher", pin="0" * 64, run_dir=root)
    recipe.main([*opts, "--stage", "teacher", "--pin", pin])
    teacher = json.loads(capsys.readouterr().out)["teacher_sha256"]
    with pytest.raises(ValueError, match="teacher_sha256"):
        recipe.run_recipe(path, stage="score", run_dir=root, pin=pin)
    recipe.main([*opts, "--stage", "score", "--pin", pin, "--teacher-sha256", teacher])
    report = json.loads(capsys.readouterr().out)
    assert report["pin"] == pin and report["teacher_sha256"] == teacher
    assert report["report_sha256"] == run.sha(root / "scored/report.json")


def _shards(monkeypatch, tmp_path):
    stock = run.ev.stock
    first, second = (tmp_path / stock._name("UD-IQ1_S", i) for i in (1, 2))
    first.parent.mkdir()
    first.write_bytes(b"abc")
    second.write_bytes(b"def")
    monkeypatch.setitem(stock.FIRST, "UD-IQ1_S", (3, run.sha(first)))
    monkeypatch.setattr(stock, "SECOND", (3, run.sha(second)))
    return first, second


def test_same_window_controls_are_frozen_and_paired(tmp_path, monkeypatch, tiny):
    _, a, b = tiny
    recipe_path = _recipe(tmp_path, monkeypatch, tiny, False)
    spec = json.loads(recipe_path.read_bytes())
    spec["stock_shards"] = "."
    recipe_path.write_text(json.dumps(spec))
    first, second = _shards(monkeypatch, tmp_path)
    initial = recipe.run_recipe(recipe_path, stage="prepare")
    opts = {"run_dir": initial["run_dir"], "pin": initial["pin"]}
    out = recipe.run_recipe(recipe_path, stage="teacher", **opts)
    opts["teacher_sha256"] = out["teacher_sha256"]
    second.write_bytes(b"xyz")
    with pytest.raises(ValueError, match="checksum"):
        recipe.run_recipe(recipe_path, stage="score", **opts)
    second.write_bytes(b"def")
    source = run.replay.HybridSource()
    source.tensors = {"output.weight": b, "output.bias": "fitted"}
    monkeypatch.setattr(run.replay, "HybridSource", lambda *_: source)
    monkeypatch.setattr(run.controls.bb, "_reader", lambda path: path)
    monkeypatch.setattr(run.controls, "_projection", lambda reader: a if reader == first else None)

    def stock(candidate, path1, path2):
        assert (path1, path2) == (first, second)
        assert candidate.tensors["output.bias"] == "fitted"
        other = type(candidate)()
        other.tensors = {"output.weight": a.flip(-1)}
        return other

    monkeypatch.setattr(run.controls, "stock_source", stock)
    result = recipe.run_recipe(recipe_path, stage="score", **opts)
    assert result["controls"] == {"uncalibrated": "scored", "stock": "scored"}
    report = json.loads(Path(result["report"]).read_bytes())
    raw = report["controls"]["uncalibrated"]
    assert raw["quality"]["teacher_topk_tail_kl"] == 0
    assert raw["quality"]["top1_agreement"] == 1
    assert (
        raw["candidate_vs_control"]["ppl_change_percent"] == report["quality"]["ppl_change_percent"]
    )
    assert report["controls"]["stock"]["quality"]["teacher_topk_tail_kl"] > 0


def test_native_uncalibrated_copy_and_unavailable_stock(tmp_path, monkeypatch, tiny):
    ids, a, b = tiny
    args, identity = _pipeline(tmp_path, monkeypatch, tiny, True)
    args.stock_shards = tmp_path
    first, _ = _shards(monkeypatch, tmp_path)
    current = tmp_path / "current.gguf"
    original = b"xxxx" + b"q" * (9 * 8 * 4)
    current.write_bytes(original)
    monkeypatch.setattr(run, "_deployment", lambda *_: (identity, {"hybrid": "1"}, current))

    def reader(path):
        head = SimpleNamespace(
            name="output.weight",
            tensor_type=SimpleNamespace(name="Q4_K"),
            shape=(2048, 9),
            n_bytes=4,
            data_offset=0,
            data=np.arange(4, dtype=np.uint8),
        )
        bias = SimpleNamespace(
            name="output.bias", tensor_type=SimpleNamespace(name="F32"), shape=(9, 8), data_offset=4
        )
        return SimpleNamespace(tensors=[head] if path == first else [head, bias])

    monkeypatch.setattr(run.controls.bb, "_reader", reader)
    calls = []

    def native(exe, path, windows, tokens, output, env, *, observe):
        calls.append(path)
        assert torch.equal(windows, ids) and exe == args.bridge
        if path == first:
            assert not env
            return fd.stock._losses(io.BytesIO(b""), ids, observe=observe)
        assert env == {"hybrid": "1"}
        if path != current:
            raw = path.read_bytes()
            assert raw[:4] == bytes(range(4))
            neutral = torch.from_numpy(np.frombuffer(raw[4:], dtype="<f4").copy().reshape(8, 9))
            assert torch.equal(run.replay.output_logits(a, neutral, "confidence-v1"), a)
        scores = b if path == current else a
        return fd.stock._losses(io.BytesIO(scores.numpy().tobytes()), ids, observe=observe)

    monkeypatch.setattr(run.ev, "_native", native)
    args.pin = run.prepare(args)
    args.lock = args.output / "lock.json"
    args.output = args.teacher = tmp_path / "teacher"
    args.teacher_sha256 = run.teacher(args)
    args.output = tmp_path / "report"
    run.score(args)
    assert len(calls) == 3 and not calls[1].exists() and current.read_bytes() == original
    controls = json.loads((args.output / "report.json").read_bytes())["controls"]
    assert controls["uncalibrated"]["quality"]["top1_agreement"] == 1
    assert controls["stock"]["status"] == "absent" and "quality" not in controls["stock"]


def test_stock_views_replace_all_candidate_weights_and_embeddings(monkeypatch):
    ctl = run.controls
    Tensor = namedtuple("Tensor", "tensor_type shape n_bytes data data_offset")
    tensor = Tensor(1, (2,), 2, np.array([9, 9], dtype=np.uint8), 0)
    source = SimpleNamespace(
        tensors={"token_embd.weight": tensor, "output.weight": tensor, "output.bias": tensor},
        rows={"ids": torch.arange(2), "ple_row_ids": torch.arange(2)},
        decode=lambda item, rows: item.data[rows],
    )
    raw = SimpleNamespace(data=np.arange(4, dtype=np.uint8), fields={})
    items = [
        ctl.bb._Tensor(key, (2,), 1, i * 2, 2)
        for i, key in enumerate(("token_embd.weight", "output.weight"))
    ]
    monkeypatch.setattr(ctl.bb, "_inventory", lambda _: items)
    monkeypatch.setattr(ctl.dense, "PARTS", 1)
    monkeypatch.setattr(ctl.dense, "ROWS", 2)
    table = SimpleNamespace(
        tensor_type=SimpleNamespace(name="IQ4_NL"), data=np.ones((2, 72), np.uint8)
    )
    monkeypatch.setattr(ctl.bb, "_reader", lambda _: SimpleNamespace(tensors=[table]))
    stock = ctl.stock_source(source, raw, "table")
    assert stock.rows["embeddings"].tolist() == [0, 1]
    assert np.array_equal(stock.rows["ple_row_weights"], table.data)
    assert stock.tensors["output.weight"].data.tolist() == [2, 3]
    assert "output.bias" not in stock.tensors and "output.bias" in source.tensors
    items.pop()
    with pytest.raises(ValueError, match="coverage"):
        ctl.stock_source(source, raw, "table")
