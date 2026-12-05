# Coding Standards — media-mcp

Canonical repository coding standards evaluated during the `code-review` **Standards** axis and human code review.

- **Mode**: `standalone`
- **Active Stacks**: `python`

## Scope and Non-Duplication Rule

- Reserve this document for **judgement calls**, cross-file consistency, architectural conventions, and explicit overrides that automated tools cannot verify.
- Do **not** duplicate mechanical formatting, import-order, or syntax rules already enforced by `scripts/verify_pipeline.py` and stack linters. If a recurring mistake can be caught deterministically, add a linter rule or CI check instead of prose here.

## Cross-Stack Standards

### 1. Naming and Intent
- Name functions, types, modules, and error codes after the media domain concept they represent (`avsync`, `frames_crop`, `music_mix`), not generic wrappers.
- Avoid vague catch-all names (`util`, `helper`, `misc`, `common`) when a specific responsibility exists.

### 2. Module Boundaries and Dependencies
- Respect the module map in `docs/ARCHITECTURE.md`: `server_work_*` handlers own tool logic, `proc.py` is the only subprocess boundary, and `media.py`/`server.py`/`artifacts.py` are stable re-export facades.
- Keep every module under `media/` under 600 lines (enforced by the parent repository's `scripts/check_module_loc.py --strict`).

### 3. Error Handling and Observability
- Subprocess failures surface one actionable message ending with the exit code and captured stderr (`media/proc.py` contract); never raise bare `CalledProcessError` upward.
- Stderr noise alone (for example ffmpeg `Fontconfig` lines) is never a failure: only the exit code decides.
- Keep secrets, tokens, and absolute user paths out of tool results and log lines.

### 4. Testing Expectations
- The suite runs 100% offline and engine-free by default; heavy optional stacks (transcription, rhythm) skip gracefully when their venvs are absent.
- The stdio contract (`tests/test_stdio_contract.py`) is inviolable: a server session must never write into the repository.
- Assert observable tool output (artifact paths, JSON payload shape), not private implementation details; monkeypatch at the stable facade names.

### 5. Change Discipline and Scope
- Keep changes surgical and scoped to the task; avoid speculative abstractions (KISS/YAGNI).
- Do not mix unrelated formatting sweeps or refactors into feature or bugfix commits.
- When splitting or moving modules, update the facades and the parent repository's consumer imports in the same change.

## Stack-Specific Standards

### Python

- Annotate public functions, methods, and boundary data structures with explicit types.
- Use `pathlib.Path` for filesystem paths instead of string concatenation or hardcoded `/` separators.
- Raise and catch specific exception types with actionable context; never use bare `except:` or swallow errors silently.
- Avoid mutable default arguments and hidden module-level state; inject external dependencies for deterministic testing.
- Prefer dataclasses (`@dataclass(frozen=True)`) for tool result payloads; keep them JSON-serializable.

## Fowler Smell Baseline Overrides

`code-review` applies a Fowler code-smell baseline heuristic by default. Document deliberate repository patterns here when a smell warning should be suppressed:

| Smell | Permitted Context / Rationale |
| :--- | :--- |
| Middle Man | `media/media.py`, `media/server.py`, and `media/artifacts.py` are deliberate re-export facades preserving import paths and monkeypatch targets across the module split. |
| Speculative Generality | Optional heavy-stack venvs (`rhythm/.venv`, `transcribe/.venv`) are probed at runtime and skipped gracefully; the skip paths are contract, not dead code. |
