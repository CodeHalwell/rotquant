"""Offline, end-to-end regression checks using actual HF checkpoint round trips."""

import json
from dataclasses import replace

import pytest
import torch

from rotquant import auto, cli

transformers = pytest.importorskip("transformers")


@pytest.fixture
def case(tmp_path):
    from tokenizers import Tokenizer, models, pre_tokenizers

    root = tmp_path / "source"
    config = transformers.LlamaConfig(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        tie_word_embeddings=True,
        max_position_embeddings=128,
    )
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(3)
        model = transformers.LlamaForCausalLM(config)
        model.save_pretrained(root)
    tokenizer = Tokenizer(models.WordLevel({str(i): i for i in range(64)}, unk_token="0"))
    tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
    transformers.PreTrainedTokenizerFast(tokenizer_object=tokenizer, unk_token="0").save_pretrained(
        root
    )
    data = tmp_path / "data.jsonl"
    data.write_text(
        "".join(
            json.dumps({"split": split, "text": " ".join([str(i + 3)] * 16)}) + "\n"
            for i, split in enumerate(("calibration", "selection", "test", "long_test"))
        )
    )
    settings = auto.CompressionConfig(
        target_device="cpu",
        dtype="float32",
        bits=(4, 6),
        group_size=16,
        max_ppl_increase=1.0,
        rotation_trials=2,
        refine_sites=1,
        context_length=32,
        eval_length=16,
        calibration_tokens=16,
    )

    def run(name="run", *, override_data=data, **changes):
        return auto.compress(
            root,
            settings=replace(settings, **changes),
            data=override_data,
            output_dir=tmp_path / name,
            local_files_only=True,
            cache_dir=tmp_path / "cache",
        )

    return root, data, settings, run


def test_coding_checks_repeat_on_cached_scores_and_the_packed_reload(case, monkeypatch, tmp_path):
    """Real checkpoint round trip with frozen synthetic answer sequences."""
    from rotquant import auto_repetition

    _, _, _, run = case
    for i, name in enumerate(("gateway", "imports", "csv")):
        monkeypatch.setitem(auto_repetition.CODING_PROMPTS, name, f"40 {i + 1}")

    outputs = []
    requests = []

    def generate(self, input_ids, **kwargs):
        requests.append(input_ids.tolist())
        reply = torch.tensor([outputs.pop(0)])
        return torch.cat([input_ids, reply], dim=1)

    monkeypatch.setattr(transformers.LlamaForCausalLM, "generate", generate)
    options = {"context_length": 96, "repetition_tokens": 64, "bits": (4,), "kv_cache": "fp16"}
    clean, loop = [12, 2], [17, 18] * 32
    outputs.extend([clean] * 8 + [loop])
    first = run("failed-reload", **options)
    assert not outputs and requests[:3] == requests[3:6] == requests[6:9]
    assert first["selection"]["passes_selection"] and not first["qualified"]
    assert first["rejected"] == ["coding_repetition"]
    assert first["repetition"]["reload"]["new_loops"] == ["csv"]
    assert not (tmp_path / "failed-reload" / "model").exists()
    assert first["agent"]["action"] == "shrink"  # No reload information leaks into advice.

    outputs.extend([clean] * 4 + [loop, clean])
    second = run("cached", **options)
    assert not outputs and second["scores"]["reused"] == 2
    assert not second["trials"][0]["passes_selection"] and not second["qualified"]
    assert second["agent"]["action"] == "recover"
    assert second["repetition"]["passed"] is False
    assert "holdout" not in second

    outputs.extend([clean] * 9)
    fresh = run("clean", **options)
    assert not outputs and fresh["repetition"]["passed"] is True
    assert fresh["status"] == "regression_only" and not fresh["qualified"]


def test_fresh_checkpoint_and_changed_budget_reuse_every_fit(case, tmp_path, monkeypatch):
    root, _, settings, run = case
    planned = auto.compress(
        root, output_dir=tmp_path / "plan", settings=settings, plan_only=True, local_files_only=True
    )
    assert planned["status"] == "planned" and not planned["qualified"]
    cold = run()
    assert cold["status"] == "passed"
    assert cold["projections"] == 14 and cold["calibration"]["fitted"] == 30
    assert cold["vocabulary"]["mode"] == 6
    assert cold["costs"]["minimum_tensor_bytes"] == planned["plan"]["minimum_tensor_bytes"]
    assert cold["runtime"]["decode_tokens"] > 0 and not cold["runtime"]["estimated"]
    path = tmp_path / "run" / "model"
    actual = sum(p.stat().st_size for p in path.rglob("*") if p.is_file())
    assert cold["export"]["artifact_bytes"] == actual
    assert (tmp_path / "run" / "selection-lock.json").is_file()
    auto.verify_checkpoint(path, expected_manifest_sha256=cold["export"]["manifest_sha256"])
    with pytest.raises(FileExistsError):
        run()
    from rotquant import auto_calibration

    monkeypatch.setattr(
        auto_calibration,
        "collect_activations",
        lambda *a, **kw: pytest.fail("repeated calibration"),
    )
    monkeypatch.setattr(
        auto_calibration.VariantBank, "fit", lambda *a, **kw: pytest.fail("repeated fit")
    )
    warm = run("warm", max_bytes=actual, compute_budget=60.0)
    assert warm["status"] == "regression_only" and not warm["qualified"]
    assert not warm["holdout"]["fresh"] and warm["calibration"]["sample_reused"]
    assert warm["calibration"]["reused"] == 30 and warm["calibration"]["fitted"] == 0
    # Only selection data may enter the reusable score bank.
    assert warm["scores"] == {"reused": 2, "computed": 0}
    assert not (tmp_path / "warm/model").exists()
    assert warm["holdout"]["overlap_count"] == 2
    assert warm["export"]["artifact_bytes"] == actual
    assert warm["held_out"] == cold["held_out"]
    assert warm["trials"][0]["recipe"] == cold["trials"][0]["recipe"]
    failed = run("too-small", max_bytes=actual - 1)
    assert failed["status"] == "no_qualified_model"
    assert not (tmp_path / "too-small" / "model").exists()
    assert (tmp_path / "run" / "model").is_dir()


def test_strict_locked_verification_and_cache_corruption(case, tmp_path, monkeypatch):
    *_, run = case
    evaluate = auto.evaluate
    calls = []

    def reject_reload(model, rows, **options):
        result = evaluate(model, rows, **options)
        if (tmp_path / "run" / "selection-lock.json").exists():
            calls.append(len(rows))
            return {**result, "ppl": 1e6}
        return result

    monkeypatch.setattr(auto, "evaluate", reject_reload)
    result = run()
    assert calls == [1, 1]
    assert result["status"] == "no_qualified_model"
    assert result["rejected"] == ["test", "long_test"]
    assert not (tmp_path / "run" / "model").exists()
    next((tmp_path / "cache" / "activation").glob("*/sample.safetensors")).write_bytes(b"x")
    with pytest.raises(ValueError, match="sample failed integrity"):
        run("corrupt")
    assert json.loads((tmp_path / "corrupt" / "report.json").read_text())["status"] == "failed"


def test_cache_identity_tracks_inputs_and_only_additional_widths_are_fitted(case, tmp_path):
    root, data, _, run = case
    result = run(bits=(4,), vocabulary="keep", rotation_trials=1, refit=True)
    assert result["calibration"]["refitted"] == 1
    mixed = run("more", bits=(4, 5), vocabulary="keep", rotation_trials=1)
    assert mixed["calibration"]["fitted"] == mixed["calibration"]["reused"] == 14
    assert mixed["calibration_key"] == result["calibration_key"]
    changed = tmp_path / "more.jsonl"
    changed.write_text(data.read_text().replace("3 3 3", "7 7 7"))
    again = run("other-calibration", override_data=changed, rotation_trials=1)
    assert again["calibration_key"] != mixed["calibration_key"]
    assert not again["calibration"]["sample_reused"]
    model = transformers.LlamaForCausalLM.from_pretrained(root, local_files_only=True)
    with torch.no_grad():
        model.model.layers[0].self_attn.q_proj.weight[0, 0].add_(0.125)
    model.save_pretrained(root)
    new = run("other-model", rotation_trials=1)
    assert new["source_hash"] != result["source_hash"]
    assert new["calibration"]["prior_models"] == 1 and new["calibration"]["reused"] == 0


def test_cli_budget_and_validation(case, tmp_path, capsys):
    root, data, _, run = case
    output = tmp_path / "deadline"
    rc = cli.main(
        [
            "compress",
            str(root),
            "--output",
            str(output),
            "--data",
            str(data),
            "--bits",
            "3,4",
            "--compute-budget",
            "0.000000001s",
            "--local-files-only",
            "--max-ppl-increase",
            "2%",
            "--max-bytes",
            "2.75GB",
            "--max-vram",
            "14GiB",
        ]
    )
    report = json.loads((output / "report.json").read_text())
    assert rc == 2 and report["status"] == "budget_exhausted" and not report["qualified"]
    assert report["settings"]["max_bytes"] == 2_750_000_000
    assert report["settings"]["max_vram"] == 14 * 1024**3
    assert report["settings"]["max_ppl_increase"] == 0.02
    assert "budget_exhausted" in capsys.readouterr().out
    assert cli._duration("60m") == 3600
    with pytest.raises(ValueError, match="bits"):
        run(bits=(3, 3))
    with pytest.raises(ValueError, match="offline mode"):
        run(override_data=None)
    with pytest.raises(ValueError, match="finite"):
        run(max_ppl_increase=float("nan"))


def test_corrupt_score_is_not_reused(tmp_path):
    stats = {"computed": 0, "reused": 0}
    key = auto.fingerprint(["demo"])
    auto._score(tmp_path, key, lambda: {"ppl": 10.0}, stats)
    score = tmp_path / "scores" / (key + ".json")
    score.write_text(score.read_text().replace("10.0", "1.0"))
    with pytest.raises(ValueError, match="integrity"):
        auto._score(tmp_path, key, lambda: pytest.fail("regenerated"), stats)


def test_budget_conflict_stops_before_loading_weights(case, tmp_path, monkeypatch):
    *_, run = case
    monkeypatch.setattr(auto, "_load", lambda *a, **kw: pytest.fail("downloaded model"))
    for name, options in (("storage", {"max_bytes": 1}), ("memory", {"max_vram": 1})):
        report = run(name, **options)
        assert not report["qualified"]
        assert report["status"] == "no_qualified_model"
        assert report["plan"]["budget_conflicts"]
        assert not (tmp_path / name / "model").exists()


def test_preflight_published_sizes_and_local_only(tmp_path, monkeypatch):
    from types import SimpleNamespace

    import huggingface_hub

    def info(repo, *, revision, timeout, expand):
        assert (repo, revision, expand) == ("a/b", "pinned", ["safetensors"])
        return SimpleNamespace(safetensors=SimpleNamespace(parameters={"F32": 4, "BF16": 16}))

    monkeypatch.setattr(huggingface_hub, "model_info", info)
    assert auto._source_sizes("a/b", "pinned", False) == {
        "source_parameters": 20,
        "source_bytes": 48,
    }
    assert auto._source_sizes("a/b", None, True) == {}
    (tmp_path / "model.safetensors.index.json").write_text('{"metadata":{"total_size":20.0}}')
    assert auto._source_sizes(tmp_path, None, True) == {"source_bytes": 20}


def test_joint_block_search_is_cached_and_restores_dense_modules(case, monkeypatch):
    from rotquant import auto_block

    *_, run = case
    first = run(block_trials=8, vocabulary="keep", rotation_trials=1)
    assert first["qualified"]
    assert first["block_search"]["combinations"] == first["block_search"]["computed"] == 8
    assert first["block_search"]["best_relative_mse"] > 0
    monkeypatch.setattr(
        auto_block, "collect_block_calls", lambda *a, **kw: pytest.fail("repeated block capture")
    )
    second = run(
        "more-blocks",
        block_trials=8,
        vocabulary="keep",
        rotation_trials=1,
        max_bytes=first["export"]["artifact_bytes"],
    )
    assert second["status"] == "regression_only" and not second["qualified"]
    assert second["block_search"]["reused"] == 8
    assert first["held_out"] == second["held_out"]


@pytest.mark.parametrize("vocab", ["auto", "keep", "6"])
def test_ternary_only_tied_round_trip_and_byte_count(case, tmp_path, vocab):
    from rotquant.trits import TritLinear

    root, _, settings, run = case
    settings = replace(
        settings, bits=("ternary",), ternary_blocks=(128, 1024), vocabulary=vocab, rotation_trials=1
    )
    plan = auto.compress(
        root, output_dir=tmp_path / "plan", settings=settings, plan_only=True, local_files_only=True
    )["plan"]
    cold = run(
        bits=settings.bits,
        ternary_blocks=settings.ternary_blocks,
        vocabulary=vocab,
        rotation_trials=1,
    )
    assert cold["qualified"]
    assert cold["vocabulary"]["packed_bytes"] == plan["vocabulary"]["packed_bytes"]
    assert cold["costs"]["minimum_tensor_bytes"] == plan["minimum_tensor_bytes"]
    assert cold["calibration"]["fitted"] == 14  # both rotations reduce to the same block
    assert cold["trials"][0]["widths"] == {"ternary": 14}
    assert cold["export"]["format_version"] == 4
    path = tmp_path / "run" / "model"
    dense = auto.load_packed_model(path, fallback=True)
    packed = auto.load_packed_model(path, fallback=False)
    for model, cached in [(dense, True), (packed, False)]:
        layer = model.model.layers[1].mlp.up_proj
        assert isinstance(layer, TritLinear)
        assert layer.fallback is cached
        assert (layer._fp_cache is not None) is cached
        if vocab == "auto":
            assert model.get_input_embeddings().owner is model.get_output_embeddings().owner
            assert model.get_output_embeddings().owner._fp_cache is None
    batch = torch.tensor([[1, 2, 3, 4, 5]])
    with torch.no_grad():
        expect = dense(batch).logits
        torch.testing.assert_close(packed(batch).logits, expect, rtol=0, atol=0)
    warm = run(
        "warm-trit",
        bits=settings.bits,
        rotation_trials=1,
        vocabulary=vocab,
        max_bytes=cold["export"]["artifact_bytes"],
    )
    assert warm["status"] == "regression_only" and not warm["qualified"]
    assert warm["held_out"] == cold["held_out"]
    assert warm["calibration"]["reused"] == 14 and warm["calibration"]["fitted"] == 0


def test_projection_and_vocabulary_controls_and_legacy_compatibility(case, tmp_path):
    from rotquant.format import FormatValidationError, validate_checkpoint_manifest

    *_, run = case
    result = run(bits=(4,), vocabulary="ternary", rotation_trials=1)
    assert result["qualified"]
    path = tmp_path / "run" / "model" / "rotquant_config.json"
    manifest = json.loads(path.read_text())
    assert len(manifest["quantized_modules"]) == 14
    assert manifest["trits"]["vocabulary"]["tied"]
    assert manifest["trits"]["modules"] == []
    for key, value in [("encoding", "pq2_0"), ("bytes_per_group", 27), ("group_size", 64)]:
        with pytest.raises(FormatValidationError, match="trits"):
            validate_checkpoint_manifest({**manifest, "trits": {**manifest["trits"], key: value}})
    with pytest.raises(FormatValidationError, match="trits"):
        validate_checkpoint_manifest({**manifest, "format_version": 2})
    manifest["trits"]["vocabulary"]["head"]["block"] = 3
    with pytest.raises(FormatValidationError, match="block"):
        validate_checkpoint_manifest(manifest)


@pytest.mark.parametrize("bits", ["4", "5"])
def test_tied_scalar_vocabulary_matches_requested_width_and_plan(case, tmp_path, bits):
    from rotquant.auto_plan import _vocabulary as planned_vocab

    args = cli.parser().parse_args(["compress", "model", "--vocabulary", bits])
    root, _, settings, _ = case
    settings = replace(settings, vocabulary=args.vocabulary)
    model = transformers.LlamaForCausalLM.from_pretrained(root, local_files_only=True)
    planned = planned_vocab(model, settings)
    actual = auto._vocabulary(model, settings, tmp_path, lambda: None)
    assert planned["mode"] == actual["mode"] == int(bits)
    assert planned["packed_bytes"] == actual["packed_bytes"]


def test_parse_trit_and_scalar_candidates():
    args = cli.parser().parse_args(
        [
            "compress",
            "model",
            "--bits",
            "ternary,2,3,4",
            "--ternary-blocks",
            "1024,128",
            "--vocabulary",
            "ternary",
        ]
    )
    assert args.bits == ("ternary", 2, 3, 4)
    assert args.ternary_blocks == (1024, 128)
    for blocks in [(), (3,), (128, 128), (0,)]:
        with pytest.raises(ValueError, match="ternary_blocks"):
            auto.CompressionConfig(ternary_blocks=blocks)


def test_mixed_checkpoint_shared_rotation_and_scalar(case, tmp_path):
    from rotquant.auto_bank import VariantBank
    from rotquant.trits import TritLinear

    root, *_ = case
    model = transformers.LlamaForCausalLM.from_pretrained(root, local_files_only=True).eval()
    layer = model.model.layers[0].self_attn
    layer.q_proj = TritLinear.from_linear(layer.q_proj, seed=77)
    layer.k_proj = TritLinear.from_linear(layer.k_proj, seed=77)
    layer.k_proj.act_rotation = layer.q_proj.act_rotation
    bank = VariantBank(tmp_path / "bank", "v4-mixed")
    (v,) = bank.fit("v", layer.v_proj, (2,), seed=3, group_size=16, activations=torch.ones(3, 32))
    layer.v_proj = bank.load(v)
    batch = torch.tensor([[1, 2, 3, 4]])
    with torch.no_grad():
        before = model(batch).logits
    path = tmp_path / "mixed"
    receipt = auto.save_packed_checkpoint(model, path)
    assert receipt["format_version"] == 4 and receipt["quantized_modules"] == 3
    restored = auto.load_packed_model(path)
    attn = restored.model.layers[0].self_attn
    assert attn.q_proj.act_rotation is attn.k_proj.act_rotation
    assert attn.v_proj.qweight.packed.bits == 2
    with torch.no_grad():
        torch.testing.assert_close(restored(batch).logits, before, rtol=0, atol=0)


def test_ternary_auto_protects_nonstandard_vocabulary(case, tmp_path):
    from rotquant.auto_plan import _vocabulary as planned_vocab

    root, _, settings, _ = case
    settings = replace(settings, bits=("ternary", 2, 3))
    model = transformers.LlamaForCausalLM.from_pretrained(root, local_files_only=True)
    model.lm_head.bias = torch.nn.Parameter(torch.zeros(model.config.vocab_size))
    planned = planned_vocab(model, settings)
    actual = auto._vocabulary(model, settings, tmp_path, lambda: None)
    assert planned["mode"] == actual["mode"] == "keep"
    assert planned["reason"] == actual["reason"]
    with pytest.raises(ValueError, match="biased"):
        auto._vocabulary(model, replace(settings, vocabulary="ternary"), tmp_path, lambda: None)


def test_mixed_block_rescoring_reuses_calibration(case, tmp_path):
    *_, run = case
    cold = run(bits=("ternary", 2, 3, 4), vocabulary="keep", block_trials=32, rotation_trials=1)
    assert cold["qualified"]
    assert 1 < cold["block_search"]["combinations"] <= 32
    assert cold["block_search"]["computed"] == cold["block_search"]["combinations"]
    warm = run(
        "repeat", bits=("ternary", 2, 3, 4), vocabulary="keep", block_trials=32, rotation_trials=1
    )
    assert warm["block_search"]["computed"] == 0
    assert warm["block_search"]["reused"] == cold["block_search"]["combinations"]
    assert warm["held_out"] == cold["held_out"]


def test_joint_quality_reuses_prior_and_preserves_frozen_windows(case, tmp_path):
    source, _, base, run = case
    prior = run(name="prior", group_size=128, rotation_trials=1)
    windows = {
        split: [torch.full((1, 16), index + 5, dtype=torch.long)]
        for index, split in enumerate(("calibration", "selection", "test", "long_test"))
    }
    report = auto.compress(
        source,
        settings=replace(
            base,
            joint=True,
            group_size=128,
            objective="quality",
            max_bytes=1_000_000,
            max_trials=3,
            prior_checkpoint=tmp_path / "prior/model",
            prior_sha256=prior["export"]["manifest_sha256"],
            rotation_trials=1,
            refine_sites=0,
            kv_cache="fp16",
        ),
        output_dir=tmp_path / "joint",
        cache_dir=tmp_path / "cache",
        data=windows,
        local_files_only=True,
    )
    assert report["qualified"]
    assert report["trials"][0]["stage"] == "prior"
    assert report["dataset"]["splits"]["selection"]["lengths"] == [16]
    assert len(report["calibration"]["initial"]) == report["projections"]
    lock = json.loads((tmp_path / "joint" / "selection-lock.json").read_bytes())
    best = min(t["increase"] for t in report["trials"])
    assert lock["selection"]["increase"] == best
    assert report["export"]["artifact_bytes"] <= 1_000_000


def test_diagnostic_artifact_cannot_be_promoted_on_failure(case, tmp_path, monkeypatch):
    source, data, settings, _ = case
    monkeypatch.setattr(auto, "_verify", lambda *args: False)
    report = auto.compress(
        source,
        output_dir=tmp_path / "attempt",
        cache_dir=tmp_path / "cache",
        settings=settings,
        data=data,
        local_files_only=True,
        keep_rejected=True,
    )
    assert report["status"] == "no_qualified_model" and not report["qualified"]
    assert not (tmp_path / "attempt" / "model").exists()
    assert report["diagnostic_artifact"] == "rejected_model"
    auto.verify_checkpoint(
        tmp_path / "attempt" / "rejected_model",
        expected_manifest_sha256=report["export"]["manifest_sha256"],
    )


def test_biased_banks_require_bias_free_energy_identity(case):
    """A pre-merge calibration cache must not supply bias-normalised scores."""
    from types import SimpleNamespace

    _, _, settings, _ = case
    data = {"splits": {"calibration": {"digest": "calibration-sample"}}}
    model = torch.nn.Linear(8, 4)
    model.config = SimpleNamespace()
    environment, _, key = auto._identity(model, settings, "same-source", data)
    assert environment["projection_metric"] == "bias-free-energy-v1"
    model.bias = None
    previous, _, old_key = auto._identity(model, settings, "same-source", data)
    assert "projection_metric" not in previous and key != old_key


def test_separate_fresh_confirmation_and_strict_teacher_gate(case, tmp_path):
    root, data, settings, run = case
    first = run("first", max_teacher_kl=0)
    assert not first["qualified"] and "teacher_kl" in first["rejected"]
    assert first["holdout"]["fresh"] and first["fidelity"]["mean_teacher_kl"] > 0
    assert not (tmp_path / "first/model").exists()
    fresh = tmp_path / "confirm.jsonl"
    fresh.write_text("".join(
        json.dumps({"split": split, "text": " ".join([str(i + 22)] * 16)}) + "\n"
        for i, split in enumerate(("test", "long_test"))
    ))
    result = auto.compress(root, data=data, holdout_data=fresh, settings=settings,
                           output_dir=tmp_path / "second", cache_dir=tmp_path / "cache",
                           local_files_only=True)
    assert result["qualified"] and result["holdout"]["fresh"]
    assert result["calibration"]["sample_reused"]
    assert result["fidelity"]["tokens"] == result["paired_quality"]["tokens"] == 22
    assert result["fidelity"]["distribution"] == "full"
    assert not run("replay", seed=1)["holdout"]["fresh"]
    fresh.write_text(fresh.read_text().replace("22", "3"))
    with pytest.raises(ValueError, match="duplicate|overlap"):
        auto.compress(root, data=data, holdout_data=fresh, settings=settings,
                      output_dir=tmp_path / "leak", cache_dir=tmp_path / "cache",
                      local_files_only=True)


def test_development_only_inputs_and_exact_frozen_window_replay(case, tmp_path):
    root, data, settings, run = case
    tokenizer = transformers.AutoTokenizer.from_pretrained(root, local_files_only=True)
    dev, fresh = tmp_path / "dev.jsonl", tmp_path / "fresh.jsonl"
    lines = data.read_text().splitlines(keepends=True)
    dev.write_text("".join(lines[:2]))
    fresh.write_text("".join(lines[2:]))
    frozen, _ = auto._data(tokenizer, dev, False, settings, lambda: None, fresh)
    two = {name: frozen[name] for name in ("calibration", "selection")}
    restored, _ = auto._data(tokenizer, two, False, settings, lambda: None, fresh)
    assert all(torch.equal(frozen[k][0], restored[k][0]) for k in frozen)
    first = auto.compress(root, data=dev, holdout_data=fresh, settings=settings,
                          output_dir=tmp_path / "separate", cache_dir=tmp_path / "cache",
                          local_files_only=True)
    assert first["qualified"]
    repeat = run("frozen", override_data=frozen)
    assert repeat["status"] == "regression_only"
    assert repeat["holdout"]["overlap_count"] == 2
