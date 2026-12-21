"""Opt-in layer allocation and refinement from the public SDK to the packed reader."""

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from rotquant import qwen4_refine, sdk
from scripts import qwen4_source_allocate as alloc
from scripts import qwen4_source_train as tr


@pytest.fixture
def study(tmp_path, monkeypatch):
    """Use the real planner's reference layout, solver, trainer and manifest checks."""
    root = Path(__file__).resolve().parents[1]
    plan = json.loads((root / "app/skills/qwen4-source/plans.json").read_bytes())[0]
    folds = [[0.125 if i < 20 else 0.5] * 4 for i in range(40)]
    monkeypatch.setattr(alloc, "FOLDS", alloc.b._digest(folds))
    path = tmp_path / "allocation.json"
    pin = alloc.write(path, alloc._proposal(plan, folds, None))
    cache = tmp_path / "source"
    cache.mkdir()
    (cache / "tokenizer.json").write_bytes(b"{}")
    monkeypatch.setattr(tr.prep, "TOKENIZER", tr.sha(cache / "tokenizer.json"))
    monkeypatch.setattr(tr.budgeter, "CONFIG", tr.budgeter._digest({}))
    monkeypatch.setattr(tr.budgeter, "inventory", lambda **kw: {})
    monkeypatch.setattr(tr.budgeter, "plan", lambda specs, **kw: plan)

    def inputs(split):
        assert split == "calibration"
        return [[0] * 128 for _ in range(8)], None

    source = SimpleNamespace(inputs=inputs, config={}, digest=tr.SOURCE)
    monkeypatch.setattr(tr, "Source", lambda _: source)
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda: "fixture")
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda: 0)

    def block(source, docs, hidden, output, index, plan, cfg):
        layer = output / "model" / f"layer{index:02}.safetensors"
        layer.write_bytes(bytes([index]))
        return hidden, {
            "index": index,
            "experts": 256,
            "bytes": 1,
            "sha256": tr.sha(layer),
            "trained_projections": 0,
            "nonzero_rotations": 0,
        }

    def component(folder, name, fn, model):
        (model / name).mkdir()
        return {}

    monkeypatch.setattr(tr, "_block", block)
    monkeypatch.setattr(tr, "_component", component)
    monkeypatch.setattr(tr, "_verify_component", lambda *args: None)
    return cache, tmp_path / "run", {"allocation": path, "allocation_sha256": pin}


@pytest.mark.parametrize(
    "allocate,refine", [(False, False), (True, False), (False, True), (True, True)]
)
def test_sdk_and_trainer_preserve_requested_expert_options(study, allocate, refine):
    cache, output, allocation = study
    opts = allocation.copy() if allocate else {}
    if refine:
        opts.update(refinement_rounds=2, refinement_moves=5)
    report = sdk.train_qwen4_source(cache, output, **opts)
    assert report["quality_passed"] is None and not report["promoted"]
    config = tr._read(output / "config.json")
    model = output / "model"
    manifest = tr.verify(model, report["manifest_sha256"])
    for record in (config, manifest):
        assert ("allocation" in record) == ("allocation_sha256" in record) == allocate
        assert ("refinement" in record) == refine
        if allocate:
            assert record["allocation"] == tr._read(opts["allocation"])
            assert record["allocation_sha256"] == opts["allocation_sha256"]
        if refine:
            assert record["refinement"] == {
                "rounds": 2,
                "moves": 5,
                "sha256": tr.sha(Path(qwen4_refine.__file__)),
            }
    if allocate:
        manifest["allocation_sha256"] = "0" * 64
        path = model / "manifest.json"
        path.write_text(json.dumps(manifest))
        with pytest.raises(ValueError, match="allocation digest"):
            tr.verify(model, tr.sha(path))


def test_invalid_options_do_not_start_training(study, monkeypatch):
    cache, output, allocation = study
    monkeypatch.setattr(tr, "train", lambda *a, **kw: pytest.fail("started training"))
    invalid = [
        {"allocation": allocation["allocation"]},
        {"allocation_sha256": allocation["allocation_sha256"]},
        {**allocation, "allocation_sha256": "a" * 64},
        *({"refinement_rounds": r} for r in (-1, True, 1.0, 65)),
        *({"refinement_rounds": 1, "refinement_moves": m} for m in (0, True, 1.0, 129)),
        {"refinement_moves": 4},
    ]
    for opts in invalid:
        with pytest.raises(ValueError):
            sdk.train_qwen4_source(cache, output, **opts)
    assert not output.exists()


def test_reloading_a_repinned_manifest_still_validates_refinement_metadata(study):
    cache, output, _ = study
    sdk.train_qwen4_source(cache, output, refinement_rounds=1)
    model = output / "model"
    path = model / "manifest.json"
    manifest = tr._read(path)
    # Historical encoders have a different digest but a valid identity.
    original = {**manifest["refinement"], "sha256": "a" * 64}
    path.write_text(json.dumps({**manifest, "refinement": original}))
    assert tr.verify(model, tr.sha(path))["refinement"] == original
    for bad in (
        None,
        {},
        {**original, "rounds": False},
        {**original, "rounds": 0},
        {**original, "moves": True},
        {**original, "moves": 129},
        {**original, "sha256": "g" * 64},
        {**original, "unrecognised": 1},
    ):
        path.write_text(json.dumps({**manifest, "refinement": bad}))
        with pytest.raises(ValueError, match="refinement provenance"):
            tr.verify(model, tr.sha(path))


@pytest.mark.parametrize("setting", ["allocation", "refinement"])
def test_sdk_rejects_completed_run_with_substituted_options(study, monkeypatch, setting):
    cache, output, allocation = study
    train = tr.train

    def changed(*args, **kw):
        # Even a self-consistent manifest and matching receipt must agree
        # with the recipe supplied to the public SDK.
        if setting == "allocation":
            kw.pop("allocation")
            kw.pop("allocation_sha256")
        else:
            kw["refinement_moves"] = 4
        return train(*args, **kw)

    monkeypatch.setattr(tr, "train", changed)
    with pytest.raises(ValueError, match="expert settings"):
        sdk.train_qwen4_source(cache, output, **allocation, refinement_rounds=2)


def test_resume_requires_original_allocation_and_refinement(study, monkeypatch):
    cache, output, allocation = study
    opts = {**allocation, "refinement_rounds": 1, "refinement_moves": 3}

    def stop(*args):
        raise InterruptedError

    with monkeypatch.context() as m:
        m.setattr(tr, "_block", stop)
        with pytest.raises(InterruptedError):
            sdk.train_qwen4_source(cache, output, **opts)
    for changed in (
        {"refinement_rounds": 1, "refinement_moves": 3},
        allocation,
        {**opts, "refinement_rounds": 2},
        {**opts, "refinement_moves": 4},
    ):
        with pytest.raises(ValueError, match="matching, unfinished"):
            sdk.train_qwen4_source(cache, output, resume=True, **changed)
    report = sdk.train_qwen4_source(cache, output, resume=True, **opts)
    assert report["status"] == "candidate"


def test_layer_selected_layout_survives_refinement_and_student_reload(tmp_path, monkeypatch):
    # Two layouts with the same shapes, different ternary row counts. The
    # student must load the second layout, independently of the uniform plan.
    def roles(fraction):
        return {
            role: {
                "shape": [16, width],
                "ternary_fraction": fraction,
                "ternary_rows": round(16 * fraction),
                "frame_bytes": tr.qat.packed_nbytes(
                    16, width, ternary_fraction=fraction, group_size=8
                ),
            }
            for role, width in (("gate_up", 16), ("down", 8))
        }

    monkeypatch.setattr(tr, "EXPERTS", 8)
    plan = {"roles": roles(0.25), "group_size": 8}
    allocation = {"layers": [{"roles": roles(0.25)}, {"roles": roles(0.75)}]}
    config = {
        "allocation": allocation,
        "batch_size": 5,
        "seed": 8,
        "steps": 1,
        "learn_rotation": True,
        "compare_rotations": True,
        **tr._options(plan, None, None, 2, 3),
    }
    rng = torch.Generator().manual_seed(7)
    mlp = {k: torch.ones(1, dtype=torch.bfloat16) for k in tr.PROTECTED}
    for role, width in (("gate_up", 16), ("down", 8)):
        mlp[f"experts.{role}_proj"] = (torch.randn(8, 16, width, generator=rng) * 0.1).bfloat16()
    x = torch.randn(1024, 16, generator=rng)
    ids = torch.arange(8).expand(1024, 8)
    scores = torch.full(ids.shape, 1 / 8)
    path = tmp_path / "layer01.safetensors"
    result = tr._save_layer(path, mlp, x, ids, scores, plan, config, 1)
    for row in result["measurements"]:
        assert (row["refinement_rounds"], row["refinement_moves"]) == (2, 3)
        assert row["best_nmse"] == min(row["fixed_qat_nmse"], row["learned_qat_nmse"])
        assert row["best_nmse"] <= row["warm_nmse"]
    student = tr.Student.__new__(tr.Student)
    student.root, student.plan, student.allocation = tmp_path, plan, allocation
    student.config, student.body = {"ple_layer_ids": []}, {}
    monkeypatch.setattr(tr.batched, "make_layer", lambda *a: None)
    restore = tr._restore
    monkeypatch.setattr(tr, "_restore", lambda *args: restore(*args, device="cpu"))
    _, loaded = student.load(1)
    for role, width in (("gate_up", 16), ("down", 8)):
        tensor = loaded[f"experts.{role}_proj"]
        assert tensor.shape == (8, 16, width) and torch.isfinite(tensor).all()
    student.allocation = None
    with pytest.raises(ValueError, match="expert frames|mixed-precision"):
        student.load(1)
