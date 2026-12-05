# 01: Monolith Split & Verification Gates

- **Status**: Merged
- **Landed in**: `d965623` (feat(media): split monolith modules and harden avsync, frames and image quality), merged to `main` via PR #1 (`56b18c6`).
- **Parent roadmap**: [`.planning/README.md`](./README.md)

## Objective

Bring media-mcp under the workspace governance model: split the `media.py`,
`server.py`, and `artifacts.py` monoliths into focused modules under the
600-line ceiling behind unchanged facades, and wire the standard verification
gates (ruff, pytest, vulture dead-code, documentation drift, backlog parity).

## Delivered

1. `media/` split into 30 modules, all under 600 lines
   (`scripts/check_module_loc.py --strict media`, checked by the parent repo).
2. Facade stability preserved: `media.py`, `server.py`, and `artifacts.py`
   re-export the split modules; module-level proxy lookups keep monkeypatch
   targets in the test suite working.
3. AV sync saturation guard with Monte Carlo baseline enrichment, frame cache
   keys with label/edge options, and `ui`/`motion`/`auto` image-quality
   profiles with multi-cluster palette critique.
4. Governance scaffold: `AGENTS.md`, `CODING_STANDARDS.md`, `.agents/`,
   `.planning/`, `docs/contracts/`, `scripts/verify_pipeline.py`,
   `scripts/doc_drift_check.py`, `scripts/sync_backlog_status.py`,
   `.githooks/`, and CI dead-code wiring.

## Verification

| Command | Result |
| :--- | :--- |
| `media/.venv/bin/python -m pytest -q` | 334 passed, 1 skipped |
| `media/.venv/bin/python -m ruff check .` / `ruff format --check .` | clean |
| Parent `scripts/check_module_loc.py --strict submodules/media-mcp/media` | 30 files, 0 over limit |
