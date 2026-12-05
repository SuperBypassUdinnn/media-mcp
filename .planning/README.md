# media-mcp Roadmap

## 1. Executive Summary
This directory contains the operational technical plans for media-mcp, the
local MCP media-tools server consumed by media-studio. Plans are
contract-first, test-driven, and traced to the feature logs under
`docs/backlog/features/`.

---

## 2. Plan Catalog & Execution Sequence

```mermaid
graph TD
    P1["01: Monolith Split & Verification Gates (Merged)"] --> P2["02: Beat Character & Color Motion (Merged)"]
    P2 --> P3["03: Media Music Pipeline (Merged)"]
```

| Plan | Document | Status | Core Objective |
| :--- | :--- | :--- | :--- |
| **01** | [`01-monolith-split-and-gates.md`](./01-monolith-split-and-gates.md) | Merged | Split `media.py`/`server.py`/`artifacts.py` under the 600-line ceiling behind stable facades; wire verification gates. |
| **02** | [`../docs/superpowers/plans/2026-11-19-beat-character-and-color-motion.md`](../docs/superpowers/plans/2026-11-19-beat-character-and-color-motion.md) | Merged | Beat character metadata and color motion analysis (spec: [`specs/2026-11-19-beat-character-and-color-motion-design.md`](../docs/superpowers/specs/2026-11-19-beat-character-and-color-motion-design.md)). |
| **03** | [`../docs/superpowers/plans/2026-11-20-media-music.md`](../docs/superpowers/plans/2026-11-20-media-music.md) | Merged | Music analysis and mixing pipeline (spec: [`specs/2026-11-20-media-music-design.md`](../docs/superpowers/specs/2026-11-20-media-music-design.md)). |

---

## 3. Definition of Done (DoD)

Before declaring a plan complete and merging to `main`:
1. **Contract Consistency**:
   - The stdio JSON-RPC contract stays backward compatible; tool descriptions
     in `media/server_descriptions.py` match the handlers they describe.
   - Machine-readable error messages end with the exit code and captured
     stderr of the failing subprocess (`media/proc.py` contract).
2. **Automated Quality Verification**:
   - Pipeline passes completely: `media/.venv/bin/python scripts/verify_pipeline.py`.
   - Zero ruff errors; dead-code findings resolved or whitelisted with rationale.
   - Backlog parity verified: `python3 scripts/sync_backlog_status.py --check`.
   - Module ceiling respected: no `media/` module over 600 lines.
3. **Resilience & Security**:
   - Secrets and environment keys isolated from version control.
   - The stdio contract test passes (no repository writes during a session).

---

## 4. Planning Lifecycle & Archiving Governance

### Hybrid Planning Hierarchy
- **Epic & Architectural Roadmaps (`.planning/`)**: high-level technical
  specifications and cross-cutting plans (`NN-name.md`).
- **Feature Execution Logs (`docs/backlog/features/`)**: task-level logs
  (`F-XXX-name.md`) tied to specific issues, linking to parent plans in
  `.planning/`.
- Historical superpowers plans and specs live under `docs/superpowers/` and
  are cataloged above.

### Plan Lifecycle Statuses
1. `Draft`: architectural exploration or planning alignment in progress.
2. `Backlog`: approved plan awaiting implementation priority.
3. `In Progress`: active development under feature branches.
4. `Merged`: all child issues and pull requests merged into `main`. Retained
   in root `.planning/` until release.
5. `Archived`: moved to `.planning/archive/<version>/` upon milestone release.
