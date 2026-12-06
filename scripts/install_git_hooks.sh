#!/usr/bin/env bash
# install_git_hooks.sh - point core.hooksPath at .githooks/ for this checkout.
#
# Purpose:
#   One-command activation of the repository's git hooks (pre-commit runs
#   scripts/verify_pipeline.py --fast).
#
# Data & Logic Flow:
#   repo root detection -> .git presence check (dir or submodule file) ->
#   git config core.hooksPath .githooks -> confirmation message.
#
# Key Components:
#   - REPO_ROOT resolution
#   - core.hooksPath configuration
# install_git_hooks.sh - Configure git to use version-controlled .githooks/
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

# .git may be a directory (normal repo) or a file (submodule worktree); both
# mean "this is a git checkout".
if [ ! -e ".git" ]; then
    echo "ERROR: Not a git repository. Run 'git init' first." >&2
    exit 1
fi

if [ -d ".githooks" ]; then
    chmod +x .githooks/* 2>/dev/null || true
    git config core.hooksPath .githooks
    echo "[SUCCESS] Configured git core.hooksPath to .githooks/"
else
    echo "ERROR: .githooks directory not found." >&2
    exit 1
fi
