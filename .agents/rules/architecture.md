# Architecture & Coding Rules — media-mcp

Canonical system rules for code quality, architectural consistency, and agent discipline.

- **Mode**: `standalone`
- **Active Stacks**: `python`
- **Database**: `none`
- **Infrastructure**: `none`

---

## 1. Karpathy Behavioral Invariants (MANDATORY)

Every AI worker and human contributor must adhere to these 4 principles:
1. **Think Before Coding**: Explicitly surface assumptions, inspect the codebase before asking questions, and state trade-offs.
2. **Simplicity First (KISS & YAGNI)**: Implement the minimum code that solves the problem. Never introduce speculative abstractions, unrequested features, or unnecessary indirection.
3. **Surgical Changes**: Restrict code edits strictly to target symbols. Never modify adjacent lines, reformat untouched code, or refactor unrelated files.
4. **Goal-Driven Execution**: Define objective verification commands before applying changes and iterate until all checks pass.

---

## 2. File Hygiene & Architecture Headers

1. **Top-of-File Architecture Header**: Every non-trivial source file must begin with an architectural header comment detailing:
   - `Purpose`: Why the file exists and its primary responsibility.
   - `Data & Logic Flow`: High-level summary of inputs, processing pipeline, and outputs.
   - `Key Components`: Primary structs, classes, handlers, or services.
2. **Visual Breathing Room**: Maintain 2 blank lines between major functions, classes, structs, endpoint handlers, and distinct logic sections.

---

## 3. Contract-First Development

1. **API Contracts**: Update OpenAPI definitions in `docs/api/paths/` and `docs/api/components/` before implementing network handlers.
2. **Database Migrations**: When schema changes occur, update `docs/DATABASE_SCHEMA.md` and write reversible migration scripts.
3. **Machine-Readable Error Codes**: Return structured error responses containing a standard error code (`ERR_...`) alongside human-readable localized messages.

---

## 4. Entrypoint Decomposition & Interface Seams

1. **Thin Entrypoint**: `main()` handles config load, one wiring call (`app.New(cfg)`), and server lifecycle only. Route registration lives in its own layer and never shares a file with shutdown logic; every dependency is parsed or constructed exactly once in the wiring constructor.
2. **Interface Seams**: Every external integration that can vary per deployment (object storage, payment gateway, mailer, AI/search provider, notification channel, cache) is consumed through an interface with a factory constructor (for example `storage.New(cfg)`); backend selection lives inside the factory, never as inline `switch`/`if` blocks in entrypoint wiring.
