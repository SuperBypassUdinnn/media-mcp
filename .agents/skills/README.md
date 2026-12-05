# Agent Skills Catalog — media-mcp

This directory contains project-local **agent skills** for media-mcp. Each skill provides instructions and workflows for AI agents.

## Directory Structure

```text
.agents/skills/
├── README.md                      <- Catalog and execution guide
├── code-review/
│   └── SKILL.md                   <- Two-axis pre-commit code review gate (Standards + Spec)
└── feature-dev-workflow/
    └── SKILL.md                   <- Contract-first feature development pipeline
```

## Agent Execution Steps
1. Read this `README.md` to identify the skill matching your current task.
2. Read `<skill>/SKILL.md` to understand the step-by-step workflow.
3. Execute Step -3 (Backlog Overview) before starting feature implementations, and run `code-review` before committing implementation or technical contract changes.

## Skill Catalog

| Skill | Trigger Keywords | Directory | Description |
| :--- | :--- | :--- | :--- |
| **feature-dev-workflow** | `feature`, `new feature`, `endpoint`, `migration`, `screen`, `API` | [`feature-dev-workflow/`](feature-dev-workflow/SKILL.md) | Contract-first feature development pipeline from backlog to PR |
| **code-review** | `review`, `code-review`, `review since`, `pre-commit review`, `PR review` | [`code-review/`](code-review/SKILL.md) | Two-axis pre-commit review (Standards + Spec) against repo standards and specs |
