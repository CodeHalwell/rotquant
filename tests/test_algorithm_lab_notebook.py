"""The algorithm-lab Colab must remain structurally runnable and fail-safe."""

from __future__ import annotations

import ast
import json
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK = ROOT / "notebooks" / "rotquant_algorithm_lab_colab.ipynb"


def _notebook_source(payload: dict) -> str:
    return "\n".join("".join(cell["source"]) for cell in payload["cells"])


def test_retrieval_prefers_cache_and_only_falls_back_for_none():
    cell = next(cell for cell in json.loads(NOTEBOOK.read_text())["cells"]
                if "def find_output_cache(" in "".join(cell["source"]))
    # Execute only the two lookup helpers, without any Colab runtime or model.
    tree = ast.parse("".join(cell["source"]))
    tree.body = [node for node in tree.body if isinstance(node, ast.FunctionDef)]
    scope = {"torch": SimpleNamespace(is_tensor=lambda _: False)}
    exec(compile(tree, str(NOTEBOOK), "exec"), scope)  # noqa: S102 - authored lookup helpers only
    lookup = scope["find_output_cache"]

    class ModernOutput:
        cache = ()

        @property
        def past_key_values(self):
            raise AssertionError("the legacy property must not be read when cache is present")

    assert lookup(ModernOutput()) is ModernOutput.cache
    legacy = object()
    assert lookup(SimpleNamespace(cache=None, past_key_values=legacy)) is legacy
    assert lookup(SimpleNamespace(child=SimpleNamespace(past_key_values=legacy))) is legacy
    assert lookup(SimpleNamespace()) is None


def test_algorithm_lab_notebook_is_valid_and_code_cells_compile():
    payload = json.loads(NOTEBOOK.read_text())

    assert payload["nbformat"] == 4
    assert payload["metadata"]["kernelspec"]["name"] == "python3"
    assert all(cell.get("id") for cell in payload["cells"])

    for index, cell in enumerate(payload["cells"]):
        if cell["cell_type"] == "code":
            ast.parse(
                "".join(cell["source"]),
                filename=f"{NOTEBOOK}:cell-{index}",
            )


def test_algorithm_lab_notebook_covers_every_track_and_requires_confirmation():
    payload = json.loads(NOTEBOOK.read_text())
    source = _notebook_source(payload)

    assert "CONFIRM_EXPENSIVE_RUN = False" in source
    assert 'REPO_REF = "main"' in source
    assert 'def run_git(arguments, *, cwd=None):' in source
    assert 'if not Path("/content/drive/MyDrive").exists():' in source
    assert "algorithmic_trial_matrix" in source
    assert "MIN_ALLOCATION_BYTE_SAVING" in source
    assert "RUN_CROSS_FAMILY = True" in source
    assert "RUN_TRAJECTORY_VALIDATION = True" in source
    assert "RUN_LOGIT_FIDELITY = True" in source
    assert "RUN_SCREEN_LAYER_DRIFT = True" in source
    assert "RUN_LAYER_DRIFT = True" in source
    assert "REQUIRE_FAST_HADAMARD = True" in source
    assert 'fht_release = "v1.1.0.post2"' in source
    assert "fht_wheel_url" in source
    assert "Fast Hadamard CUDA smoke test passed" in source
    assert '"fast_hadamard_install_method"' in source
    assert "stream_output=True" in source
    assert "with torch.no_grad():" in source
    assert "ROTQUANT_DISABLE_FAST_HADAMARD" in source
    assert '"fast_hadamard_disabled"' in source
    assert 'stage not in {\n        "validation", "cross_family"' in source
    assert "trajectory_token_agreement" in source
    assert "median_teacher_kl" in source
    assert "p95_teacher_kl" in source
    assert "MIN_CONFIRM_TRAJECTORY_TOKEN_AGREEMENT" in source
    assert "MIN_CONFIRM_TOP1_AGREEMENT" in source
    assert 'validation_summary["diagnostics_passed"]' in source
    assert "paired_window_statistics" in source
    assert "MATCHED_CONTROL_MAP" in source
    assert "select_promoted_profiles" in source
    assert "cross_family_matched_controls" in source
    assert "COMPETITIVE_PROMPT_COUNT = 300" in source
    assert "COMPETITIVE_GENERATION_TOKENS = 32" in source
    assert '"status": "not_run"' in source
    assert "persist_frame" in source
    assert "complete_persistent_model_bytes" in source
    assert "quarantined incomplete record" in source
    assert "CUDA cleanup failed; restart the runtime" in source
    assert "Divergence-300-style" in source
    assert "oracle_value_retrieval_curve" in source
    assert '"packed_key_recall_measured": False' in source

    for heading in (
        "Verify the CUDA runtime",
        "synthetic exact-rate preflight",
        "content-addressed, resumable model runner",
        "source/W4 fail-fast sentinel",
        "prioritized primary-model seed-0 screen",
        "Promote only bounded, matched-control Pareto candidates",
        "Validate promoted profiles across three full primary-model seeds",
        "Confirm promoted profiles on a second model family",
        "Collect real attention probabilities and cache values",
        "Measure source and quantized-value retrieval curves",
        "Persist the audit trail and compact archive",
    ):
        assert heading in source
