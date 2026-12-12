"""Check the older Qwen and Algorithm Lab installers without running notebook code."""
import ast
import importlib
import json
from pathlib import Path

import pytest
from packaging.requirements import Requirement
from packaging.utils import canonicalize_name

from scripts.native_gpu_environment import package_pins

ROOT = Path(__file__).resolve().parents[1]
BUILDERS = (
    "algorithm_lab", "qwen35_allocator_v2", "qwen35_allocator_v3", "qwen35_allocator_v4",
    "qwen35_dynamic_mixed", "qwen35_fresh_eval", "qwen35_next_stage", "qwen35_packed_validation",
    "qwen35_public_tasks", "qwen35_vocabulary_budget",
)
STANDALONE = (
    "export", "joint_release_followup", "joint_rotquant_kv", "joint_winner_export",
    "kv_cache_matrix", "kv_frozen_transfer", "lora_qat", "lora_trial_matrix",
)


def _runtime_packages(cells):
    lists = [ast.literal_eval(node.value) for cell in cells for node in cell.body
             if isinstance(node, ast.Assign)
             and getattr(node.targets[0], "id", None) in {"packages", "runtime_packages"}]
    assert len(lists) == 1
    extras = [node.value for cell in cells for node in ast.walk(cell)
              if isinstance(node, ast.Constant) and isinstance(node.value, str)
              and node.value.startswith(("typing-extensions==", "pillow=="))]
    return [Requirement(spec) for spec in lists[0] + extras]


def _active_pins(requirements, version):
    pins = {}
    for req in requirements:
        if req.marker and not req.marker.evaluate({"python_version": version}):
            continue
        name = canonicalize_name(req.name)
        assert name not in pins, (name, version)
        pins[name] = str(req.specifier)
    return pins


def _check_installer(path, generated=None):
    cells = json.loads(path.read_text())["cells"]
    sources = ["".join(cell["source"]) for cell in cells if cell["cell_type"] == "code"]
    if generated is not None:
        assert sources == [cell.source for cell in generated.cells if cell.cell_type == "code"]
    requirements = _runtime_packages([ast.parse(source) for source in sources])
    names = {canonicalize_name(req.name) for req in requirements}
    assert not {"torch", "torchvision", "torchaudio"} & names
    for minor in range(10, 16):
        version = f"3.{minor}"
        active = _active_pins(requirements, version)
        shared = package_pins(python_version=version)
        for name in set(shared) - {"numpy", "cmake", "ninja"}:
            assert active[name] == f"=={shared[name]}", (path, version, name)
        assert ("kernels" in active) == (minor >= 11)
        assert active["accelerate"] == ("==1.15.0" if minor == 10 else "==1.16.0")
        for name, py310, newer in (("pandas", "2.3.3", "3.1.2"),
                                   ("matplotlib", "3.10.9", "3.11.2"),
                                   ("pillow", "12.3.0", "13.0.0"),
                                   ("typing-extensions", "4.16.0", "4.16.0")):
            if name in names:
                assert active[name] == "==" + (py310 if minor == 10 else newer)


@pytest.mark.parametrize("name", BUILDERS)
def test_generated_runtime_matches_checked_in_notebook(name):
    builder = importlib.import_module(f"scripts.build_{name}_notebook")
    _check_installer(ROOT / builder.OUTPUT, builder.build_notebook())
    if hasattr(builder, "REVALIDATION_OUTPUT"):
        _check_installer(ROOT / builder.REVALIDATION_OUTPUT, builder.build_notebook(revalidate=True))


@pytest.mark.parametrize("name", STANDALONE)
def test_standalone_runtime_matches_shared_pins(name):
    _check_installer(ROOT / "notebooks" / f"qwen35_4b_{name}_colab.ipynb")
