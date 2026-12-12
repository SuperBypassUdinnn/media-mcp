# Proposals ledger

Statuses: draft, open, accepted, executing, applied, rejected.
A proposal authored in one session stops at `open`; a later session reviews,
accepts, and drives design and implementation. See the self-improvement skill.

| ID | Created | Project | Category | Title | Status | Detail | Note |
|---|---|---|---|---|---|---|---|
| P-20261211-01 | 2026-12-11 | project:media-mcp | mcp | Local image-to-text pathway for text-only model sessions | applied | `P-20261211-01-image-to-text-pathway.md` | Implemented 2026-12-11: media_ocr standalone images (decode-first routing), media_describe tool with Florence-2-base engine (torch 2.14.0 + transformers 4.46.3 pinned) + deterministic fallback rung; final review APPROVED; commits 83eecb4..d75aabf |
