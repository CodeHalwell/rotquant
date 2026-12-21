"""Small CPU controls for development-only component attribution."""

import json
import math
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import save_file

from rotquant import qwen4_gain
from rotquant.eval.statistics import bootstrap_mean_interval
from scripts import qwen4_source_interventions as study


def test_paired_interactions_and_shapley_include_three_way_terms():
    docs = torch.tensor([0.1, 0.5, -0.15, 0.3], dtype=torch.float64)
    nll = {}
    for i, name in enumerate(study.ARMS):
        body, experts, table = [int(bool(i & bit)) for bit in (1, 2, 4)]
        # Main effects 1, 2, 3. Pair effects 4, -5, 6. Three-way effect -12.
        nll[name] = 10 + docs * (
            body
            + 2 * experts
            + 3 * table
            + 4 * body * experts
            - 5 * body * table
            + 6 * experts * table
            - 12 * body * experts * table
        )
    nll.update(
        recovered=nll["direct"] - docs,
        direct_trellis_refined=nll["direct"] - 2 * docs,
        recovered_trellis_refined=nll["direct"] - 7 * docs,
    )
    result = study._attribution(nll)
    for key, coefficient in {"body": -3.5, "experts": 3, "table": -0.5}.items():
        assert result["shapley_nll"][key]["per_document"] == pytest.approx(
            (docs * coefficient).tolist()
        )
    for key, coefficient in {
        "body_x_experts": -2,
        "body_x_table": -11,
        "experts_x_table": 0,
        "recovery_x_trellis_refined": -4,
    }.items():
        expected = docs * coefficient
        row = result["pairwise_nll"][key]
        assert row["per_document"] == pytest.approx(expected.tolist())
        assert row["ci95"] == pytest.approx(bootstrap_mean_interval(expected))
        assert row["mean"] == pytest.approx(float(expected.mean()))


def test_scores_full_vocabulary_kl_and_shifted_targets(monkeypatch):
    tokens = torch.tensor([[2, 0, 1, 2]])
    original = torch.tensor([[7.0, 3, 2, 1], [0, 2, 1, 2], [0, 1, 2, 1], [0, 0, 0, 0]])
    direct = original.clone()
    direct[:, -1] += 0.25
    states = {"bf16": original[None], "direct": direct[None]}
    arms = {k: study._arms(None, None)[k] for k in states}
    monkeypatch.setattr(study.screen, "finish", lambda cfg, tail, h, **kwargs: h)
    rows = study._score({"vocab_size": 4}, (None, None), arms, tokens, states)
    q, p = [x[:-1].double().log_softmax(-1) for x in (direct, original)]
    expected_kl = float(((p - q) * p.exp()).sum(-1).mean())
    nll, kl, agreement = rows["direct"][0]
    assert nll == pytest.approx(float(-q[:, :3].diag().mean()))
    assert kl == pytest.approx(expected_kl, abs=1e-7) and kl > 0
    assert agreement == pytest.approx(2 / 3)
    assert rows["bf16"][0][1:] == (0.0, 1.0)


def _probe(path, ids):
    meta = {
        "format": "qwen4-source-ple-probe-v1",
        "source_sha256": "ple",
        "sign_manifest_sha256": "sign",
    }
    save_file(
        {
            "ids": ids,
            "trellis": torch.full((len(ids), 1), 0.2),
            "trellis_refined": torch.full((len(ids), 1), 0.18),
        },
        path,
        metadata={"probe": json.dumps(meta)},
    )
    return study.tr.sha(path)


def test_table_addresses_and_pins_must_match(tmp_path):
    ids = torch.tensor([1, 3, 7])
    source = {"ple_row_ids": ids, "ple_row_weights": torch.arange(3).view(3, 1).bfloat16()}
    sign = {"ple_row_ids": ids[::2].contiguous(), "ple_row_weights": torch.ones(2, 1)}
    probe = tmp_path / "table.safetensors"
    pin = _probe(probe, ids)
    tables = study._tables(source, sign, probe, pin, "ple", "sign")
    assert tables["bf16"]["ple_row_weights"].flatten().tolist() == [0, 2]
    assert tables["trellis"]["ple_row_weights"].shape == (2, 1)
    for args in (("bad", "ple", "sign"), (pin, "bad", "sign"), (pin, "ple", "bad")):
        with pytest.raises(ValueError):
            study._tables(source, sign, probe, *args)
    pin = _probe(probe, ids + 1)
    with pytest.raises(ValueError, match="addresses"):
        study._tables(source, sign, probe, pin, "ple", "sign")
    with pytest.raises(ValueError, match="Missing BF16"):
        study._tables(source, {"ple_row_ids": torch.tensor([9])}, None, None, "ple", "sign")


def test_recovery_reuses_gates_and_accepts_only_down_scale_changes(tmp_path, monkeypatch):
    tr = study.tr
    monkeypatch.setattr(tr, "EXPERTS", 2)
    rng = torch.Generator().manual_seed(42)
    g, d, _ = tr.qat.fit_pair(
        torch.randn(2, 16, 16, generator=rng),
        torch.randn(2, 16, 8, generator=rng),
        torch.randn(2, 32, 16, generator=rng),
        steps=0,
        group_size=8,
    )
    model, recovered = tmp_path / "base", tmp_path / "new"
    model.mkdir()
    recovered.mkdir()
    key = "layer00.safetensors"
    base = {k: torch.ones(1, dtype=torch.bfloat16) for k in tr.PROTECTED}
    base.update(gate_up=tr._stack(g, len(g[0])), down=tr._stack(d, len(d[0])))
    save_file(base, model / key)
    calibrated = [qwen4_gain.fold(x, 1.25) for x in d]
    new = {**base, "down": tr._stack(calibrated, len(d[0]))}
    save_file(new, recovered / key)
    spec = {"shape": [16, 8], "ternary_rows": 8, "ternary_fraction": 0.5, "frame_bytes": len(d[0])}
    manifest = {"plan": {"roles": {"down": spec}, "group_size": 8}}
    bank = {study.recovery.DOWN: None}
    study._replace_down(model, recovered, manifest, 0, bank)
    torch.testing.assert_close(bank[study.recovery.DOWN], tr.qat.decode_batch(calibrated))
    for role in ("gate_up", "down"):
        changed = new[role].flip(0)
        save_file({**new, role: changed}, recovered / key)
        with pytest.raises(ValueError, match="Recovery changed"):
            study._replace_down(model, recovered, manifest, 0, bank)


def _stage(root, recipe):
    model = root / "model"
    model.mkdir(parents=True)
    pin = study.tr.write(root / "config.json", recipe)
    layers = []
    for i in range(40):
        path = model / f"layer{i:02}.safetensors"
        path.write_bytes(bytes([i]))
        item = {"index": i, "experts": 256, "sha256": study.tr.sha(path), "bytes": 1}
        study.tr.write(root / f"layer{i:02}.json", {**item, "config": recipe})
        layers.append(item)
    study.tr.write(
        root / "recovery.json",
        {
            "format": "qwen4-source-recovered-v1",
            "parent": "base",
            "model": "model",
            "layers": 40,
            "manifest_sha256": "new",
        },
    )
    return pin, layers


def test_staging_rejects_inconsistent_pins_records_or_final_files(tmp_path, monkeypatch):
    recipe = {
        "format": "qwen4-source-recovery-v1",
        "manifest_sha256": "base",
        "source_sha256": study.tr.SOURCE,
        "ple_sha256": "ple",
        "records_sha256": study.stream.RECORDS,
        "refit": False,
        "fit_windows": 22,
    }
    pin, layers = _stage(tmp_path, recipe)
    with pytest.raises(ValueError, match="staging pin"):
        study._Staging(tmp_path, "0" * 64, "base", "ple")
    active = study._Staging(tmp_path, pin, "base", "ple")
    record = tmp_path / "layer00.json"
    original = study.tr._read(record)
    for problem in ({"index": 1}, {"config": {**recipe, "fit_windows": 6}}, {"sha256": "a" * 64}):
        record.write_text(json.dumps({**original, **problem}))
        with pytest.raises(ValueError):
            active.consume(0)
    record.write_text(json.dumps(original))
    assert active.consumed == []
    for i in range(40):
        active.consume(i)
    layers[25]["sha256"] = "0" * 64
    monkeypatch.setattr(study.tr, "verify", lambda *a: {"layers": layers, "recovery": recipe})
    with pytest.raises(ValueError, match="differs from consumed"):
        active.finish({})


def test_staging_cli_contract_checked_before_any_weight_reads(tmp_path):
    args = (tmp_path, "meta", "docs", "ple", "base", "pin", tmp_path / "result")
    staged = {"staging": tmp_path, "staging_pin": "pin"}
    for bad in (
        staged,
        {"staging": tmp_path, "wait": True},
        {"staging_pin": "pin"},
        {**staged, "wait": True, "recovered": tmp_path, "recovered_sha256": "pin"},
    ):
        with pytest.raises(ValueError, match="--staging"):
            study.evaluate(*args, **bad)


@pytest.mark.parametrize("interleaved", [False, True])
def test_all_twelve_arms_end_to_end_using_only_disjoint_dev_rows(
    tmp_path, monkeypatch, interleaved
):
    sc, tr = study.screen, study.tr
    records = tmp_path / "docs.json"
    records.write_text(json.dumps([{"ids": [int(i < 16)] * 128} for i in range(64)]))

    def validate(rows, split):
        assert split == "dev"

    monkeypatch.setattr(sc.blind, "_data", lambda: SimpleNamespace(_validate=validate))
    ids = torch.tensor([3])
    probe = tmp_path / "probe.safetensors"
    pin = _probe(probe, ids)
    base = {"plan": {"ple_mode": "sign"}, "ple": {"manifest_sha256": "sign"}, "body": {}}
    recipe = {
        "format": "qwen4-source-recovery-v1",
        "manifest_sha256": "base",
        "source_sha256": tr.SOURCE,
        "ple_sha256": "ple",
        "records_sha256": study.stream.RECORDS,
        "refit": False,
        "fit_windows": 22,
    }
    new = {**base, "recovery": recipe}
    monkeypatch.setattr(tr, "verify", lambda p, sha: {"base": base, "new": new}[sha])
    protected = {k: torch.ones(1, dtype=torch.bfloat16) for k in tr.PROTECTED}

    class Teacher:
        def __init__(self, cache, metadata, docs, digest, wait):
            assert docs == records and digest == "ple" and wait
            self.config = {"hc_count": 1, "ple_layer_ids": [2], "vocab_size": 2}
            self.table = {"ple_row_ids": ids, "ple_row_weights": torch.tensor([[0.15]])}

        def tensor(self, key):
            assert key == tr.prep.EMBED
            return torch.full((2, 1), -0.2)

        def block(self, i):
            return {}, {
                **protected,
                study.recovery.GATE: torch.zeros(1),
                study.recovery.DOWN: torch.zeros(1),
            }

        def final(self):
            return {"lm_head.weight": torch.zeros(1)}

    def body_and_table(model, m, tokens):
        assert tokens.shape == (2, 128) and not tokens.any()
        return {
            "embed_tokens.weight": torch.full((2, 1), -0.1),
            "layers.0.bias": 0.2,
            "lm_head.weight": torch.tensor([0.1]),
        }, {"ple_row_ids": ids, "ple_row_weights": torch.tensor([[0.25]])}

    def layer(cfg, index, state, device):
        assert device == "cpu"
        return state["ple_row_weights"].item() if index == 1 else state.get("bias", 0.0)

    def advance(layer, bank, tokens, h):
        shift = bank[study.recovery.DOWN].item()
        routes = torch.arange(8).expand(tokens.numel(), -1) + int(shift)
        return h + layer + (0, 0.01, 0.005)[int(shift)], (routes, None)

    def finish(cfg, tail, h, device):
        return torch.cat((h + tail["lm_head.weight"], torch.zeros_like(h)), dim=1)

    monkeypatch.setattr(study.recovery, "Originals", Teacher)
    monkeypatch.setattr(sc, "body_and_table", body_and_table)
    monkeypatch.setattr(sc.batched, "make_layer", layer)
    monkeypatch.setattr(sc, "unpack", lambda *a: {**protected, study.recovery.DOWN: torch.ones(1)})
    monkeypatch.setattr(study, "_replace_down", lambda *a: a[-1][study.recovery.DOWN].fill_(2))
    monkeypatch.setattr(sc, "advance", advance)
    monkeypatch.setattr(sc, "finish", finish)
    output = tmp_path / "result"
    args = (tmp_path, "meta", records, "ple", tmp_path / "model", "base", output)
    opts = {
        "probe": probe,
        "probe_sha256": pin,
        "count": 2,
        "wait": True,
    }
    if interleaved:
        root = tmp_path / "ongoing"
        staging_pin, new["layers"] = _stage(root, recipe)
        opts.update(staging=root, staging_pin=staging_pin)
    else:
        opts.update(recovered=tmp_path / "new", recovered_sha256="new")
    with pytest.raises(ValueError, match="final 48"):
        study.evaluate(*args, **opts, start=15)
    recipe["refit"] = True
    rejected = tmp_path / "rejected"
    with pytest.raises(ValueError, match="gains-only"):
        study.evaluate(*args[:-1], rejected, **opts)
    assert not (rejected / "summary.json").exists()
    recipe["refit"] = False
    digest = study.evaluate(*args, **opts)
    assert digest == tr.sha(output / "summary.json")
    result = tr._read(output / "summary.json")
    assert result["recovered_sha256"] == "new"
    assert result.get("staging_pin") == opts.get("staging_pin")
    assert result["quality_passed"] is None and result["promoted"] is False
    assert result["start"] == 16 and result["scored_tokens"] == 254
    assert len(result["arms"]) == 12
    assert "recovery_x_trellis_refined" in result["pairwise_nll"]
    for name, row in result["arms"].items():
        body = name.startswith(("body", "direct", "recovered"))
        experts = "experts" in name or name.startswith("direct")
        gain = name.startswith("recovered")
        sign = "table" in name or name in ("direct", "recovered")
        table = 0.18 if "refined" in name else 0.2 if "trellis" in name else 0.25 if sign else 0.15
        logit = -0.2 + 0.4 * body + 0.4 * experts + 0.2 * gain + table
        nll = math.log1p(math.exp(-logit))
        assert row["per_document_nll"] == pytest.approx([nll, nll], abs=1e-6)
        assert row["top8_by_layer"] == [(8 - experts - 2 * gain) / 8] * 40
        assert row["ppl_change_percent"] == pytest.approx(
            100 * math.expm1(nll - result["arms"]["bf16"]["nll"]), abs=1e-4
        )
    with pytest.raises(FileExistsError):
        study.evaluate(*args, **opts)
