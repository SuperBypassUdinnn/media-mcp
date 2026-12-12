#!/usr/bin/env bash
# Run vision description analysis inside the repository virtualenv (vision/.venv).
# Bootstraps that virtualenv via vision/setup.sh on first use, so agents
# never touch system pip. Writes one JSON object to argv[2] (out_json).
#
# MEDIA_VISION_BIN is deliberately ignored here. The server forwards to this
# script through that variable, so honouring it would let the two call each
# other; only the forwarder reads it.
set -euo pipefail

PIPELINE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VENV="$PIPELINE_DIR/.venv"
PY="$VENV/bin/python"
CAPTION="$PIPELINE_DIR/caption.py"

if [[ ! -x "$PY" ]]; then
  echo "Vision virtualenv not found; running one-time setup ..." >&2
  bash "$PIPELINE_DIR/setup.sh"
fi

exec "$PY" "$CAPTION" "$@"
