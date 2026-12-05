# Project Rules Catalog — media-mcp

This directory contains the operational and architectural rules enforced for AI agents and human contributors working on media-mcp.

## Active Rules Index

- [`CODING_STANDARDS.md`](../../CODING_STANDARDS.md): Canonical repository coding standards (judgement calls, stack conventions, Fowler smell overrides) evaluated by `code-review`.
- [`architecture.md`](architecture.md): Core architectural boundaries, coding hygiene, file headers, Karpathy guidelines, error handling, and git discipline.

## Rule Precedence
1. Project-specific rules in this directory take precedence over generic assumptions.
2. Mandatory invariants in `AGENTS.md` and `.agents/rules/` must be followed without exception.
