"""Emit self-contained Colab installers at notebook generation time."""
from pathlib import Path
from textwrap import dedent

from nbformat.v4 import new_code_cell

NATIVE_PINS = Path(__file__).resolve().parents[1] / "requirements/native-gpu.txt"
SHARED = {"transformers", "huggingface-hub", "tokenizers", "kernels", "regex",
          "safetensors", "sentencepiece", "scipy", "pyyaml"}


def runtime_list(*extras):
    """Keep Python markers intact until pip runs in the target runtime."""
    selected = SHARED.union(extras)
    pins = [line for line in NATIVE_PINS.read_text().splitlines()
            if line.partition("==")[0] in selected]
    pins.extend([
        "datasets==5.2.0",
        'accelerate==1.16.0 ; python_version >= "3.11"',
        'accelerate==1.15.0 ; python_version < "3.11"',
    ])
    if "pandas" in extras:
        pins.extend(['pandas==3.1.2 ; python_version >= "3.11"',
                     'pandas==2.3.3 ; python_version < "3.11"'])
    if "matplotlib" in extras:
        pins.extend(['matplotlib==3.11.2 ; python_version >= "3.11"',
                     'matplotlib==3.10.9 ; python_version < "3.11"'])
    if "nbformat" in extras:
        pins.append("nbformat==5.11.1")
    if "trackio" in extras:
        pins.append("trackio")
    return "[\n" + "".join(f"    {pin!r},\n" for pin in pins) + "]"


def install_cell(source, *extras):
    return new_code_cell(dedent(source).strip().replace("COLAB_PACKAGES", runtime_list(*extras)))
