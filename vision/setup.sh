#!/usr/bin/env bash
# Idempotent one-time environment setup for the repository vision pipeline.
# Creates vision/.venv (Python 3.12, matching other pipeline venvs) and installs
# the pinned vision/requirements.txt via uv.
set -euo pipefail

PIPELINE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VENV="$PIPELINE_DIR/.venv"

if ! command -v uv >/dev/null 2>&1; then
  echo "Error: 'uv' command is required but not found on PATH." >&2
  exit 1
fi

VENV_PYTHON=""
for candidate in python3.12 python3.11 python3; do
  if command -v "$candidate" >/dev/null 2>&1; then
    VENV_PYTHON="$candidate"
    break
  fi
done
if [[ -z "$VENV_PYTHON" ]]; then
  echo "No python3.12, python3.11 or python3 on PATH; cannot build $VENV." >&2
  exit 1
fi

if [[ ! -x "$VENV/bin/python" ]]; then
  echo "Creating virtualenv at $VENV with uv ($VENV_PYTHON) ..."
  uv venv "$VENV" --python "$VENV_PYTHON"
else
  echo "Virtualenv already exists at $VENV."
fi

echo "Installing pinned requirements into $VENV ..."
uv pip install --python "$VENV/bin/python" -r "$PIPELINE_DIR/requirements.txt"

echo "Setup complete: $VENV/bin/python"
