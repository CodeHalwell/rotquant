"""Bootstrap fail-closed unit tests; real installs have a separate Linux check."""
from __future__ import annotations

import subprocess
import sys
from types import SimpleNamespace

import pytest

from scripts import native_gpu_environment as bootstrap


def test_target_inspection_rejects_base_interpreter(tmp_path):
    with pytest.raises(ValueError, match="not the requested virtual environment"):
        bootstrap.inspect_target(tmp_path, "test", tmp_path / "torch.py")


def test_pin_checks_reject_missing_and_drifted_versions(monkeypatch):
    def version(name):
        if name == "missing":
            raise bootstrap.metadata.PackageNotFoundError(name)
        return "1.0"

    monkeypatch.setattr(bootstrap.metadata, "version", version)
    assert bootstrap.package_versions({"match": "1.0"}) == {"match": "1.0"}
    for package in ("missing", "drifted"):
        with pytest.raises(ValueError, match="unexpected dependency versions"):
            bootstrap.package_versions({package: "2.0"})
    assert bootstrap.package_versions({"drifted": "2.0"}, enforce=False) == {"drifted": "1.0"}
    with pytest.raises(ValueError, match="missing"):
        bootstrap.package_versions({"missing": "2.0"}, enforce=False)


@pytest.mark.parametrize("pin", ["huggingface_hub==1.0", "extra>=1.0", "extra==1.*"])
def test_notebook_cannot_override_native_pins_or_allow_floating_packages(pin):
    with pytest.raises(ValueError):
        bootstrap.package_pins([pin])


@pytest.mark.parametrize("fault", [None, "version", "origin", "inheritance", "unsupported"])
def test_target_inspection_checks_inherited_torch(tmp_path, monkeypatch, fault):
    monkeypatch.setattr(sys, "prefix", str(tmp_path))
    monkeypatch.setattr(sys, "base_prefix", "/test-base")
    (tmp_path / "pyvenv.cfg").write_text(
        "include-system-site-packages = " + ("false" if fault == "inheritance" else "true") + "\n")
    origin = str(tmp_path.parent / "base-torch.py")
    expected = "2.5.1+cu124" if fault == "unsupported" else "2.14.1+cu130"
    monkeypatch.setattr(bootstrap.metadata, "version", lambda _: "wrong" if fault == "version" else expected)
    monkeypatch.setattr(bootstrap, "torch_origin", lambda: "shadow-torch.py" if fault == "origin" else origin)
    if fault:
        with pytest.raises(ValueError, match="PyTorch"):
            bootstrap.inspect_target(tmp_path, expected, origin)
    else:
        assert bootstrap.inspect_target(tmp_path, expected, origin)["passed"]


@pytest.mark.parametrize("failed_label", ["create-environment", "verify-target", "check-installer", "dependencies"])
def test_bootstrap_failure_never_reaches_later_install(tmp_path, failed_label):
    calls = []
    def command(words, label):
        calls.append(label)
        if label == failed_label:
            raise subprocess.CalledProcessError(1, words)
    stage = SimpleNamespace(command=command, directory=tmp_path)
    with pytest.raises(subprocess.CalledProcessError):
        bootstrap.prepare_environment(stage, tmp_path, tmp_path / "venv", "test")
    assert calls[-1] == failed_label
    assert "install-rotquant" not in calls
