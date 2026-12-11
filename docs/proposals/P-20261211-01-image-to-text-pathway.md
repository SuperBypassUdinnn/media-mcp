# P-20261211-01: Local image-to-text pathway for text-only model sessions

ID: P-20261211-01
Status: accepted
Category: mcp
Target: media MCP server (new image-parsing capability; tool surface decided in design)
Project: project:media-mcp
Key: mcp/media-mcp/image-to-text-pathway
Session: ses_d9a7dab08ffeama5TZlMSD8Fe2
Created: 2026-12-11
Requested by: user (feature proposal; design discussion intentionally deferred to the implementing session)

## Symptom

A model without working multimodal input (a text-only model, or a provider
whose image pipeline is currently failing) can receive almost no image-derived
context from media-mcp. The only local parse paths today are OCR over video
frames and quality metrics over a standalone image. Images whose content is
general visual information (objects, scenes, layout, colors, charts without
embedded text) cannot inform the model at all.

## Evidence

### Code baseline (what exists, verbatim locations)

- `media_ocr` recognizes text in video frames only: `_require_video_stream`
  guards the work at `media/server_work_text.py:95`; the video-stream rule
  lives at `media/server_pipeline.py:208-219`. A standalone PNG/JPG has no
  designed OCR path.
- `media_image_quality` / `media_image_sort` accept a standalone image but
  return quality metrics only (blur, brightness, contrast, resolution,
  BRISQUE, tier): `media/server_work_iqa.py:43-110`, `media/iqa.py`. Nothing
  about the depicted content.
- The pixel route `media_frames(image_inline=true)` attaches MCP
  `ImageContent` blocks (`media/server_work_core.py:457-493`) and depends on
  the model's native image input end to end; measured positive for a vision
  model in `docs/image-inline-finding.md` (2026-10-22), and measured failing
  when the provider's image path fails (below).
- No captioning or visual-description capability exists anywhere in `media/`;
  every parse path is deterministic analytics (tesseract, OpenCV/numpy,
  ffmpeg).

### Provider failure measurements (2026-12-11, this machine)

- Attachment route: a probe session posted a PNG via the prompt API
  `files[]` and every image-bearing request to
  `https://integrate.api.nvidia.com/v1/chat/completions` failed with
  HTTP 504 (`~/.local/share/opencode/log/opencode.log`, 14:20-14:26,
  sessions `ses_d9a86318dffewc8bXh9xfk8cQc`, `ses_dc128e004ffepKWZl6YqJV6e7h`).
- Tool-result route: a fresh session pinned to `nvidia/z-ai/glm-5.3-flash`
  called `media_frames(image_inline=true)` successfully (frames written,
  image attached), and the follow-up provider request carrying that
  `ImageContent` failed with the same HTTP 504. Probe log:
  `~/.local/state/opencode-work/image-path-probe/probeB-media-inline.log`.
- Text-only requests succeeded throughout (nvidia key pool log, status 200,
  300-600 ms), and a 320x240 ~25 KB frame still 504'd, so neither request
  timing nor payload size was the deciding factor; the provider's image
  pipeline itself was failing.
- A control probe routed to a different provider
  (`aistudio-flash/gemini-flash`) did not complete in the observation window
  and is inconclusive; it is recorded only for completeness.
- Known standing server-side constraint: the nvidia vLLM endpoint refuses
  prompts with more than 8 images (image-limit plugin compensates; see
  `~/.config/opencode/plugins/image-limit`).

### Conclusion the evidence supports

Pixel delivery is provider- and model-dependent by construction. The repo
already proved the alternative philosophy (deterministic local parsing
delivered as text) for two narrow cases (OCR, quality metrics). The gap is
general visual content and standalone-image OCR.

## Goal

Give a text-only model session (or any session whose image input path is
broken) the ability to reason about image content using only text tool
output, with all parsing running locally on this machine. Two capability gaps
close:

1. A description path for general visual content of an image (what is
   depicted), beyond embedded text.
2. Text extraction for a standalone image (no video wrapper required).

Priority between them, and their shape, are design decisions.

## Explicitly deferred to the design discussion (not decided here)

Per the requester, the design conversation happens between the user and the
implementing session before any implementation. Open questions that session
should settle include, non-exhaustively:

- Engine choice for visual description (local VLM vs deterministic
  heuristics vs hybrid; GPU/CPU policy; model size and runtime budget).
- Tool surface: new tool(s) vs extending `media_ocr` to standalone images vs
  extending the manifest visual stage; parameter and naming conventions.
- Output schema: free text vs structured records; description language.
- Caps, budgets, and cost guards consistent with existing `COUNT_CAP` /
  timeout patterns.
- Cache layout and whether descriptions feed `media_search` / the timeline
  like OCR records do.
- Degradation story when the engine or model is unavailable (the repo
  forbids silent degradation; see `_report_label_notes` pattern).
- Whether video frames in `media_manifest(profile=visual)` also get
  descriptions, and how that changes the profile contract.

## Non-goals

- Do not replace or weaken the pixel route: `image_inline` remains the
  right answer for multimodal models on healthy providers.
- No third-party cloud vision API by default. The repo's philosophy is
  local, bounded, deterministic-when-possible inference; if the design
  session wants to relax that, it must say so explicitly in the spec.

## Constraints inherited from the repo (confirm, don't re-derive)

- Local execution through the bounded child runner (`media/proc.py`
  `run_child`), per-call timeout, and cancellation support.
- Cache-first artifacts under the source's entry, reuse over recompute,
  eviction after job (`_evict_after_job` pattern).
- Errors are actionable `MediaError`s; degradation lands in the status
  block's `skipped:`/`capped:` lines, never silent.
- Docs are part of the contract: `docs/design.md` decisions table (section
  3) and tool table (section 5) must be updated with the implementation.
- Tests co-evolve; lint via ruff; the E2E mandate applies.

## Blast radius and risk

- Adds tools to the server tool table: touches `media/server.py`,
  `media/server_descriptions.py`, `media/server_config.py` (caps/defaults),
  and tests. Existing tools keep their contracts.
- Runtime cost: local descriptive models can be heavy; without a budget the
  first call could exceed the call timeout ceiling. Mitigation belongs in
  design (bounded stages, staging paths, cancellation).
- The `image-limit` plugin and the nvidia 8-image cap are unaffected: this
  pathway ships text, not image parts.
- No permissions or read-root changes expected; a local model download is a
  new operational dependency the design must name (size, source, license).

## Verification (design-agnostic)

1. Unit tests for the new parse path(s) following existing test patterns
   (`tests/test_ocr.py`, `tests/test_image_quality.py`).
2. E2E probe mirroring the `image-inline-finding.md` method, inverted: a
   text-only session answers questions about an image's content using only
   the tool's text output, with ground truth recorded on disk.
3. A run with the model's image input broken (the 2026-12-11 nvidia state)
   still yields usable image context through this pathway.
4. `ruff check`, `pytest`, and updated `docs/design.md` sections present
   before merge.

## Handoff

- The implementing session reviews this proposal, then runs the design
  discussion with the user (repo superpowers workflow: brainstorming spec
  under `docs/superpowers/specs/`, then a plan) before writing code.
- This proposal intentionally contains no engine, schema, or API decisions;
  treat every "open questions" bullet as unsettled.
