"""Exercise the top-level llama.cpp language setup without a download or model."""

import shutil
import subprocess
import sys

import pytest

from scripts.build_qwen4_server import INTEGRATION


@pytest.mark.skipif(not shutil.which("cmake"), reason="CMake unavailable")
@pytest.mark.parametrize("experts", ["OFF", "ON"])
def test_metal_languages_before_subdirectories(tmp_path, experts):
    # The pinned top-level prefix followed by a probe at the point where ggml
    # and llama must already share the Objective-C and Objective-C++ rules.
    (tmp_path / "CMakeLists.txt").write_text(
        """cmake_minimum_required(VERSION 3.14...3.28) # for add_link_options and implicit target directories.
project("llama.cpp" C CXX)
include(CheckIncludeFileCXX)

### llama.cpp version
set(LLAMA_VERSION_MAJOR 0)
get_property(languages GLOBAL PROPERTY ENABLED_LANGUAGES)
file(WRITE "${CMAKE_BINARY_DIR}/languages" "${languages}")
"""
    )
    subprocess.run(
        ["git", "apply", "--include=CMakeLists.txt", INTEGRATION / "rotquant-qwen4.patch"],
        cwd=tmp_path,
        check=True,
    )
    build = tmp_path / "build"
    options = ["-DRQ4_METAL_EXPERTS=ON"] if experts == "ON" else []
    subprocess.run(["cmake", "-S", tmp_path, "-B", build, *options], check=True)
    assert f"RQ4_METAL_EXPERTS:BOOL={experts}" in (build / "CMakeCache.txt").read_text()
    loaded = set((build / "languages").read_text().split(";"))
    expected = {"OBJC", "OBJCXX"} if sys.platform == "darwin" and experts == "ON" else set()
    assert loaded & {"OBJC", "OBJCXX"} == expected
