# media-mcp Agent Governance & System Rules

Canonical repository governance contract for OpenCode and Antigravity AI agents.

## Session Start (Mandatory)

1. Read `.planning/README.md` to identify the active architectural roadmap and target issues.
2. Read `CODING_STANDARDS.md` and `.agents/rules/README.md` for project coding standards, rules, and invariants.
3. Read `.agents/skills/README.md` to select and activate the required workflow skill (e.g. `feature-dev-workflow`).
4. Read `docs/ARCHITECTURE.md` before proposing or modifying structural boundaries.
5. Review `docs/backlog/features/` for in-flight task execution logs (`F-XXX-name.md`).
6. Execute the verification pipeline (`media/.venv/bin/python scripts/verify_pipeline.py --fast`) to ensure clean initial state.

## Session End

1. Verify all automated pipeline checks pass (`media/.venv/bin/python scripts/verify_pipeline.py`).
2. Run the documentation drift gate (`python3 scripts/doc_drift_check.py --check`) and update the governing docs before committing.
3. Run backlog status check (`python3 scripts/sync_backlog_status.py --check`).
4. Persist technical gotchas and architectural decisions to workspace memory. Notify user upon completion.

## Tool Mapping (Dual-Support)

| Antigravity Native | OpenCode Native |
| :--- | :--- |
| `grep_search` | `grep` |
| `find_by_name` | `glob` |
| `view_file` | `read` |
| `ask_question` | `question` |
| skill trigger keywords | `skill` tool or `@<skill-id>` mention |

## Verification Defaults

- Runtime virtualenv: `media/.venv` (server suite, ruff, vulture); `rhythm/.venv` (librosa); `transcribe/.venv` (optional, absent in CI)
- Backend/Scripts (Python): `media/.venv/bin/python -m pytest -q`, `media/.venv/bin/python -m ruff check .`, `media/.venv/bin/python -m ruff format --check .`
- Automated Pipeline Gate: `media/.venv/bin/python scripts/verify_pipeline.py --fast` (fast iterations) or `media/.venv/bin/python scripts/verify_pipeline.py` (full pre-PR)
- Backlog Parity Gate: `python3 scripts/sync_backlog_status.py --check`
- Documentation Drift Gate: `python3 scripts/doc_drift_check.py --check`
- Module Ceiling Gate (parent repo): `python3 scripts/check_module_loc.py --strict media` - every `media/` module stays under 600 lines
- Dead-Code Gate: `scripts/verify_pipeline.py` scans unused declarations and exports with vulture (documented false positives live in `whitelist.py`) - warnings in `--fast`, blocking in full mode
- End-to-End (E2E) Gate: `scripts/verify_pipeline.py` auto-detects E2E suites in full mode (skipped under `--fast`); the stdio contract test (`tests/test_stdio_contract.py`) is part of the unit suite and always runs

## Architectural & Behavioral Governance

### 1. Karpathy Behavioral Guidelines
1. **Think Before Coding**: Surface assumptions explicitly, inspect the codebase autonomously before asking questions, and state trade-offs.
2. **Simplicity First (KISS & YAGNI)**: Implement the minimum code that solves the problem. Forbid speculative abstractions, unrequested features, or unnecessary indirection.
3. **Surgical Changes**: Restrict code edits strictly to target symbols. Never modify adjacent lines, reformat untouched code, or refactor unrelated files.
4. **Goal-Driven Execution**: Define objective verification commands before applying changes and iterate until all checks pass.

### 2. Code File Hygiene & Architecture Headers
1. **Top-of-File Architecture Header**: Every non-trivial source file must begin with an architectural header comment detailing:
   - `Purpose`: Why the file exists and its primary responsibility.
   - `Data & Logic Flow`: High-level summary of inputs, processing pipeline, and outputs.
   - `Key Components`: Primary structs, classes, handlers, or services.
2. **Visual Breathing Room**: Maintain 2 blank lines between major functions, classes, structs, endpoint handlers, and distinct logic sections.

### 3. Documentation Consistency Gate
1. **Contract Map**: `docs/contracts/doc-contracts.json` maps code paths to the documentation that governs them through `codePaths`, `docPaths`, and `prohibitedStaleReferences`.
2. **Local Gate**: `python3 scripts/doc_drift_check.py --check` fails when a governing document mentions a deprecated entity, or when staged code changes lack a staged documentation update.
3. **Pre-Commit Enforcement**: `.githooks/pre-commit` runs `scripts/verify_pipeline.py --fast`, which includes the documentation drift gate. Update the governing docs, or adjust the contract map when a mapping is obsolete.

### 4. Persistent Planning & Archiving Lifecycle
1. **Hybrid Planning Hierarchy**:
   - `.planning/`: High-level architectural roadmaps, domain epic specifications, and technical designs (`NN-name.md`), cataloged in `.planning/README.md`.
   - `docs/backlog/features/`: Task-level feature execution logs (`F-XXX-name.md`) tied to specific issues. Every feature log must link to its parent plan in `.planning/`.
2. **Active Frontier in Root**: Plans under active consideration (`Draft`, `Backlog`, `In Progress`) or completed in the current cycle (`Merged`) remain in `.planning/`.
3. **Milestone Release Archiving Trigger**: When cutting a release and incrementing `VERSION` (e.g. `v1.0.0`), all plans marked `Merged` during that cycle MUST be archived into `.planning/archive/<version>/`.

### 5. End-to-End (E2E) Verification & Co-Evolution
1. **Universal Co-Evolution Mandate**: Every non-trivial behavioral, functional, or contract change MUST add new E2E tests alongside unit/integration tests or update existing E2E tests and fixtures so they stay aligned with the new contract.
2. **No Weakening & Real Boundaries**: Never delete, disable, or weaken E2E assertions to force a green run. Exercise real user or consumer boundaries from input to observable output; mock only at true external third-party boundaries.
3. **Trivial-Edit Exemption**: Pure typo, comment, or formatting-only edits with zero behavioral, structural, or output impact do not require authoring new E2E tests, though existing E2E suites must still pass.
4. **Strict No-Skip & Explicit Blockers**: Never claim E2E `PASS` without an executed run. If environment constraints genuinely prevent live E2E execution, report `NOT PERFORMED` with the exact blocker and run the closest isolated substitute.


## Git & Operational Constraints

1. **Strictly No Uninstructed Commits/Pushes/Merges**: AI workers must never create Git commits, push branches, or open or merge Pull Requests unless specifically commanded by the user in the current turn.
2. **No PR to `main` for Unfinished Work**: Experimental, test, and development commits stay on their feature branches. A pull request targeting the default branch (`main`) may only be opened when the referenced issue, plan, or feature log is fully resolved (every acceptance criterion checked) and the change is verified end-to-end: full `python3 scripts/verify_pipeline.py` passes and the feature's acceptance flow has been demonstrated. Never open a `main` PR to "save state" or "get early feedback" on in-progress work.
3. **Mandatory Pre-Commit Code Review**: Before committing implementation changes (source code, scripts, hooks, tests, CI workflows, runtime configuration, behavior-changing rules/skills) or technical contract documents (`docs/api/**`, `docs/DATABASE_SCHEMA.md`, `docs/decisions/**`, `CODING_STANDARDS.md`, `docs/contracts/doc-contracts.json`, `AGENTS.md`), run the two-axis `code-review` check (**Standards** against `CODING_STANDARDS.md` and `.agents/rules/`; **Spec** against `.planning/`, `docs/backlog/features/`, or the originating issue), resolve every blocking finding, and verify `python3 scripts/verify_pipeline.py` passes. Lightweight prose documentation (READMEs, notes, plans) remains review-free.
4. **Concise Plain-Text Commit Messages vs Rich Detailed PRs**:
   - **Commit Messages**: Keep commit messages short, concise, and focused. Follow Conventional Commits (`<type>(<scope>): <subject>`) with an optional brief 1-3 line plain-text explanation of WHY. Never use Markdown formatting (no `#`, `**`, code fences) in commit messages.
   - **Pull Request Descriptions**: Place comprehensive breakdowns (problem context, architectural rationale, component updates, verification matrix) in the PR description where rich GitHub Flavored Markdown is supported.
5. **Exclude Local Tooling from PRs & Commits**: Never include status, checkboxes, or verification logs for developer-side indexing tools (like `codegraph sync`) in commit messages or PR descriptions.
6. **Language Policy**:
   - All written code, repository artifacts, documentation, and agent task files must be authored in formal **technical English**.
   - Interactive chat dialogue adapts to the user's conversational preference.
