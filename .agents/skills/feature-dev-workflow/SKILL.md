---
name: feature-dev-workflow
description: Build features contract-first from backlog issue to verified Pull Request for media-mcp.
---

# Feature Development Workflow (media-mcp)

- **Target Stacks**: `python`

## Trigger Keywords
`new feature`, `feature`, `implementation`, `new endpoint`, `new screen`, `new API`, `migration`, `dispatch`, `new domain`

---

## Workflow Summary

| Step | Action | Artifacts |
| :--- | :--- | :--- |
| **-3** | **Backlog Overview** — Run `python3 scripts/sync_backlog_status.py --check` to audit documentation parity, inspect open issues, and check `.planning/README.md`. | Compact status summary |
| **-2** | **Discovery** — Explore target domain symbols, inspect existing patterns, ask up to 3 clarifying questions if ambiguous. Write initial plan to `docs/backlog/features/F-XXX-name.md`. | Feature log draft |
| **-1** | **Resolve Backlog** — Match/create GitHub issue. Link parent plan in `.planning/`. | Initialized feature log |
| **0** | **Branch & Assign** — Create git branch `feature/F-XXX-name` from base branch. | Git branch |
| **1** | **Contract & Schema** — Extend OpenAPI YAML in `docs/api/paths/` and update `docs/DATABASE_SCHEMA.md` if schema changes. | Updated contracts |
| **2** | **Implementation** — Implement domain handlers, services, models, and UI components with Architecture Headers. | Clean source files |
| **3** | **Tests & Verification** — Author unit tests alongside new or co-evolved E2E tests (never delete or weaken assertions to force a green run) and execute automated quality gate: `python3 scripts/verify_pipeline.py`. | Green unit & E2E suites |
| **4** | **Review Gate & PR** — Run the two-axis `code-review` gate (Standards against `CODING_STANDARDS.md` + `.agents/rules/`; Spec against `.planning/`, `docs/backlog/features/`, and the issue) and resolve all blocking findings before committing. Open the PR only after the referenced issue/plan is fully resolved and the change is verified end-to-end (full `python3 scripts/verify_pipeline.py` passes plus the acceptance flow demonstrated); never PR experimental, test, or in-progress work to `main`. | Clean review & Rich GFM PR |

---

## Agent Invariants
1. **Backlog Overview First**: Always verify parity (`python3 scripts/sync_backlog_status.py --check`) before planning changes.
2. **Contract-First**: Never write business logic before updating API definitions or database schema specifications.
3. **Architecture Headers**: Every non-trivial file must begin with `Purpose`, `Data & Logic Flow`, and `Key Components`.
4. **Goal-Driven Verification**: Never claim a task is complete without running `python3 scripts/verify_pipeline.py`.
5. **Pre-Commit Code Review**: Never commit implementation or technical contract changes before passing the two-axis `code-review` gate.
6. **E2E Co-Evolution**: Every non-trivial behavioral or contract change must add E2E tests or update existing E2E assertions and fixtures to match the new contract; never delete or weaken E2E checks, and report `NOT PERFORMED` with the exact blocker if live execution is impossible.
