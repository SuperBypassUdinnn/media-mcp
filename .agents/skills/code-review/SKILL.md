---
name: code-review
description: "Review changes in media-mcp since a fixed point (commit, branch, tag, merge-base, or HEAD for uncommitted work) along two axes: Standards (CODING_STANDARDS.md and .agents/rules/) and Spec (originating issue, plan, feature log, or contract doc). Runs both reviews in parallel sub-agents when available, or states plainly when degraded to self-review."
---

# Two-Axis Code Review (media-mcp)

Review the diff between `HEAD` and a fixed point along two independent axes:

- **Standards**: Does the change follow `media-mcp`'s documented coding standards and architectural rules?
- **Spec**: Does the change faithfully implement the originating issue, plan, feature log, or contract document?

Run both axes as **parallel sub-agents** when sub-agents are available so their contexts stay isolated, then aggregate their findings without merging or reranking across axes.

## Process

### 1. Pin the fixed point

Identify the fixed point (commit SHA, branch name, tag, `main`, `HEAD~N`, or `HEAD` for uncommitted work).

- For committed branch work: capture `git diff <fixed-point>...HEAD` (three-dot against merge-base) and `git log <fixed-point>..HEAD --oneline`.
- For uncommitted work: stage the intended diff and use `git diff --cached`, or use `git diff HEAD` for tracked edits. State which form produced the diff.
- Confirm `git rev-parse <fixed-point>` resolves and the diff is non-empty before spawning sub-agents. An empty diff is never a pass.

### 2. Identify the spec source

Locate the originating specification in this order:

1. Issue references in commit messages (`#123`, `Closes #45`, etc.), fetched with `gh issue view <num>` when GitHub CLI access is available.
2. A path explicitly supplied by the user.
3. Repository plans and specifications: `.planning/*.md`, `docs/backlog/features/F-*.md`, `docs/ARCHITECTURE.md`, `docs/api/**`, `docs/DATABASE_SCHEMA.md`, `docs/decisions/**`, `docs/*spec*.md`, `docs/*design*.md`.
4. If no spec exists, ask the user where the spec lives. If there is none, skip the Spec sub-agent and report "no spec available".

Name the spec source(s) explicitly in the sub-agent prompt and final report.

### 3. Identify the standards sources

Collect the repository's standards documents in this order:

1. `CODING_STANDARDS.md` at the repository root (canonical coding standards).
2. `.agents/rules/*.md` (architectural, domain, and localization rules).
3. `AGENTS.md` and `CONTRIBUTING.md` (operational constraints and contribution rules).

Apply the **Fowler smell baseline** on top of repository standards:

- **Repo standards override**: Whenever a documented standard in `CODING_STANDARDS.md` or `.agents/rules/` endorses a pattern, suppress the corresponding baseline smell.
- **Judgement calls only**: Baseline smells are labelled heuristics, never hard violations. Skip rules already enforced mechanically by `scripts/verify_pipeline.py` and stack linters.

Baseline smells (`what it is` -> `remedy`):

- **Mysterious Name**: Identifier does not reveal intent -> rename clearly.
- **Duplicated Code**: Same logic shape repeated across hunks/files -> extract shared helper.
- **Feature Envy**: Function reaches into another object's data more than its own -> move closer to the data.
- **Data Clumps**: Same group of fields/params travel together -> introduce a dedicated type.
- **Primitive Obsession**: Raw primitive/tuple standing in for a domain concept -> give it a named type.
- **Repeated Switches**: Same type/tag dispatch cascade repeated -> consolidate into a map or polymorphism.
- **Shotgun Surgery**: One logical change requires scattered edits across many modules -> co-locate cohesive logic.
- **Divergent Change**: One module changes for multiple unrelated reasons -> split by responsibility.
- **Speculative Generality**: Unused abstractions, hooks, or parameters -> delete and inline.
- **Message Chains**: Deep `a.b().c().d()` traversal -> hide behind a focused method.
- **Middle Man**: Wrapper that only forwards calls without adding value -> call the target directly.
- **Refused Bequest**: Subclass ignoring or breaking inherited contract -> prefer composition.

### 4. Spawn both sub-agents in parallel

- **Standards sub-agent brief**: Provide the diff command, commit list, standards files from Step 3, and the full smell baseline above. Ask for a report under 400 words covering (a) documented-standard violations (hard vs judgement call, citing file + rule) and (b) baseline smells with quoted hunks, skipping linter-enforced items.
- **Spec sub-agent brief**: Provide the diff command, commit list, and spec path/content from Step 2. Ask for a report under 400 words covering (a) missing or partial requirements, (b) unrequested scope creep, (c) wrong or broken implementations, quoting the spec line for each finding, and (d) E2E co-evolution: for behavioral, functional, or contract changes, verify that corresponding E2E tests were added or existing E2E tests were updated to match the new behavior (or that an explicit `NOT PERFORMED` blocker stating the exact blocker is documented), flagging missing, deleted, disabled, or weakened E2E assertions.
- **Degraded fallback**: If sub-agents are unavailable or a dispatch fails (for example, due to a rate limit), run both axes sequentially in the main session, label the output clearly as a **self-review**, and state plainly that the sub-agent path was unavailable.

### 5. Aggregate without merging axes

Present the two reports under separate `## Standards` and `## Spec` headings. Do not merge or rerank findings across axes. End with a one-line summary stating total findings per axis and the worst issue within each axis (if any).
