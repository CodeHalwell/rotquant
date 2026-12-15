#!/bin/sh
set -eu
cd "$(dirname "$0")"

if ! command -v uv >/dev/null 2>&1; then
    echo "RotQuant needs uv. Install it with 'brew install uv' and retry." >&2
    exit 1
fi

# Parse flags and check the Mac before installing the model dependencies.
exec uv run --no-project --python 3.12 python -m scripts.qwen4_chat "$@"
