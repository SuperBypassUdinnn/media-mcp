# Image-to-Text Pathway for Text-Only Model Sessions

Date: 2026-12-11
Status: approved design, pending implementation plan
Origin proposal: `docs/proposals/P-20261211-01-image-to-text-pathway.md` (accepted)
Session: controller session of 2026-12-11 (design interview with user)

## 1. Context

A model without working multimodal input receives almost no image-derived
context from media-mcp today. The measured trigger (2026-12-11): every
image-bearing request to the nvidia endpoint failed with HTTP 504, both via
prompt attachments and via `media_frames(image_inline=true)` image content,
while text-only requests succeeded throughout. The pixel route is
provider- and model-dependent by construction; the repo already proved the
alternative philosophy (deterministic local parsing delivered as text) for
two narrow cases: OCR over video frames, and quality metrics over a
standalone image.

Two capability gaps close:

1. Text extraction for a standalone image (no video wrapper required).
2. A description path for general visual content (what is depicted), beyond
   embedded text.

All inference stays local on this machine (GTX 1650, 4 GB VRAM). No
third-party cloud vision API. The pixel route (`image_inline`) remains the
right answer for multimodal models on healthy providers and is untouched.

## 2. Goals and non-goals

Goals:

- `media_ocr` accepts standalone images with the existing OCR contract.
- A new `media_describe` tool returns per-image textual descriptions with
  honest engine/degradation reporting, batch input, and a cached JSON
  artifact.
- A local description engine with a deterministic fallback rung, following
  the house engine-wrapper pattern (`rhythm/`, `separators/`).

Non-goals:

- No cloud vision API by default (explicit philosophy statement in section
  7).
- No change to `media_frames(image_inline=...)` or the image-limit plugin.
- No description of video frames in this effort (phase 2 candidate).
- No `media_search` integration (deferred; separate follow-up proposal).
- No new permission or read-root changes.

## 3. Decisions (interview outcomes)

| # | Decision | Choice | Rejected alternatives |
|---|---|---|---|
| D1 | Scope | Both gaps in one spec and plan; OCR standalone is a cheap early task | OCR only; describe only |
| D2 | Visual coverage | Standalone images only; video-frame description is phase 2 | Video keyframes now; opt-in flag now |
| D3 | Engine philosophy | Hybrid: local VLM plus deterministic fallback rung | Deterministic only (leaves gap 1 mostly open); VLM only (violates degradation pattern) |
| D4 | Model selection policy | Pin the CLASS in this spec; a benchmark spike early in the plan picks the verified candidate | Pinning a model family now; zero-shot tagging only |
| D5 | Runtime policy | GPU-first with automatic CPU fallback | CPU only; GPU only |
| D6 | Tool surface | Extend `media_ocr` to standalone images; new `media_describe` tool | Single combined tool; two new image tools |
| D7 | Output schema | Structured records + `descriptions.json` artifact + text summary | Free text only |
| D8 | Batch input shape | `sources: list` (house pattern of `media_image_sort`) | Single source per call; directory glob |
| D9 | Fallback rung content | Heuristics (palette, orientation, brightness/contrast, edge density) plus a tesseract text excerpt | Heuristics only (discards readable text) |
| D10 | `media_search` integration | Deferred to a follow-up proposal | Extending the search contract now |

## 4. Tool surface

### 4.1 `media_ocr` extension (gap 2)

- Signature unchanged in full:
  `media_ocr(source, at, window, fps, count, crop, track, psm, lang,
  identity)`; the source may now be a standalone image file in addition to
  a video.
- Timeline parameters are meaningless for a still image: when the source is
  a standalone image and any of `at`, `window`, `fps`, `count`, `crop`,
  `track` is explicitly set, raise a named `MediaError` explaining that
  images have no timeline. Defaults (`at="scenes"` etc.) are ignored for
  image sources.
- Source routing: classification by the probe's video-stream presence plus
  an image decode check; an image source is decoded to PNG bytes and handed
  to the existing `ocr_png(png_bytes, psm, lang)` path. Video sources keep
  the current frame-extraction pipeline unchanged.
- `_require_video_stream` applies only to non-image sources; an image source
  must never reach it.
- Output contract unchanged: the same OCR records, artifact, and summary.
- Image decode errors raise actionable `MediaError`s naming the file.

### 4.2 New tool `media_describe` (gap 1)

- Signature: `media_describe(sources: list, detail: str = "detailed",
  identity: str = "sampled") -> str`.
  - `sources`: one or more standalone image paths (house batch pattern from
    `media_image_sort`).
  - `detail`: engine caption verbosity, passed through to the runner
    (`brief` | `detailed` | `more_detailed` mapped per engine's native tiers;
    engines without tiers accept and ignore it, noted in status).
- Per-image record in the response and artifact:

  ```json
  {
    "source": "...", "key": "...",
    "description": "...",
    "engine": "vision/caption.py (model <name>)",
    "rung": "gpu" | "cpu" | "deterministic",
    "degraded": false,
    "elapsed_s": 3.2,
    "text_excerpt": "optional tesseract excerpt from the fallback rung",
    "detail": "detailed"
  }
  ```

- Artifact: `descriptions.json` written under the cache entry of each
  source (one artifact per source entry, consistent with `music.json`).
  Failed decodes land in a `skipped:` status line with the reason and never
  abort the batch (clash-neutral pattern from mix scoring).
- Text summary: one block per image (description, engine/rung, elapsed),
  then a status block (skipped, capped, degraded notes) via
  `_report_label_notes`.
- Caps: batch default 8, hard cap 32 (new `DESCRIBE_BATCH_DEFAULT` /
  `DESCRIBE_BATCH_CAP` in `media/server_config.py`); per-image engine
  timeout under the shared job timeout ceiling; the status block reports any
  cap application (INLINE_IMAGE_CAP pattern).

## 5. Engine architecture

- New top-level `vision/` directory, sibling of `rhythm/` and `separators/`:
  - `vision/caption.py`: the runner. argv: `<image> <out_json> [--detail
    X]`. Import-safe without torch (heavy imports lazy, like
    `separators/roformer_runner.py`). Writes one JSON description record to
    `out_json`; exits non-zero with stderr detail on failure.
  - `vision/vision.sh`: the wrapper resolved via `MEDIA_VISION_BIN` env
    override (falls back to `vision/caption.py` under the venv interpreter),
    mirroring `rhythm/music.sh`.
  - `vision/requirements.txt`: pinned engine closure.
  - `vision/setup.sh`: idempotent venv bootstrap using `uv venv
    vision/.venv --python 3.12` and `uv pip install -r` (repo rule for
    `~/.clone/Github`: uv, never raw pip; minimum Python 3.12; plain PyPI
    torch so wheels dedupe across this tree's venvs).
- Server wiring in `media/server_work_*` mirrors `_music_work`: resolve
  wrapper, run per image via the bounded child runner (`media/proc.py`
  `run_child`) with cancellation, parse the JSON record, degrade on
  missing/broken engine.
- Degradation rungs (reported in every record):
  1. `gpu`: VLM under the vision venv with free-VRAM check (roformer
     pattern).
  2. `cpu`: same engine after CUDA OOM or insufficient VRAM.
  3. `deterministic`: numpy/OpenCV heuristics (dominant palette, orientation
     and composition, brightness/contrast, edge density) plus a tesseract
     text excerpt (`degraded: true`). Never silent: the status block states
     the degradation and reason.

## 6. Model class criteria (D4)

The spec pins the class, not a family. The candidate must:

- Generate free-text image descriptions (captioning), not only classify.
- Fit a 4 GB GPU at fp16 (model weight budget: 2 GB VRAM at inference).
- Carry an open license (MIT, Apache-2.0, or comparable).
- Run under `transformers` on Python 3.12 with plain PyPI torch.
- Degrade to CPU inference without code changes.

The plan's first implementation task is a benchmark spike: 2-3 candidates
matching the class (the Florence-2 family is one known candidate to
evaluate; newer 2026 candidates must be checked via the pkg-intel source
ladder before the spike, never from memory). The spike measures: load time,
VRAM at inference, wall time per image at 1024 px on the GTX 1650, CPU
fallback time, and description quality on 3 fixed probe images with ground
truth recorded on disk. The chosen engine and its measured numbers are
recorded in the task report and quoted in `docs/design.md` section 3 before
integration proceeds.

## 7. Determinism philosophy statement

This is the repository's first deliberately non-deterministic inference
path. The relaxation is explicit and bounded: descriptions generated by the
VLM may vary between runs and between engine versions; every other field of
the record (rung, engine, elapsed, caps, skips) and the entire fallback rung
stay deterministic. OCR remains fully deterministic (tesseract). Any future
consumer that must not see non-determinism should read the `rung` field and
treat `deterministic` records as the stable contract.

## 8. Documentation contract

`docs/design.md` is part of the delivery:

- Section 3 (decisions): one row per D1-D10 with the chosen engine and its
  spike measurements.
- Section 5 (tool surface): `media_ocr` image-source note and the
  `media_describe` entry with parameter semantics (sources, detail, caps).

## 9. Testing and E2E verification

- Unit: `tests/test_ocr.py` extended for standalone-image sources
  (synthetic PNG fixtures with known text, decode-failure `MediaError`).
- Unit: new `tests/test_describe.py` following `tests/test_music.py`
  patterns: a fake `MEDIA_VISION_BIN` writing a canned JSON record
  (deterministic engine tests), batch caps, skipped-decode neutrality,
  fallback-rung content (heuristics plus tesseract excerpt), and the
  import-safety of `vision/caption.py` without torch.
- Contract: `tests/test_stdio_contract.py` gains `media_describe` in
  `TOOL_NAMES`.
- E2E (mirrors `docs/image-inline-finding.md`, inverted): a text-only
  session answers questions about an image's content using only
  `media_describe` / `media_ocr` text output; questions, ground truth, and
  the probe log are recorded under a task artifact directory.
- Gates: `ruff check .`, `ruff format --check .`, full `pytest` before
  merge; the roformer-style real-engine smoke test auto-skips when the
  vision venv or model weights are absent (CI-safe).

## 10. Risks and mitigations

| Risk | Mitigation |
|---|---|
| First call exceeds the call timeout (model load plus inference) | Per-image engine timeout; engine load measured in the spike; caps reported in status |
| VLM quality on small GPU is unusable | Spike gates integration: the candidate must produce usable descriptions on the 3 probe images or the engine task does not proceed (fallback rung ships regardless) |
| New heavy dependency (torch in a new venv) | uv reflink from the existing shared cache; separate venv keeps `media/.venv` (py3.14, no torch) untouched |
| Non-determinism surprises consumers | Explicit section 7 statement; `rung` field; deterministic rung as the stable contract |
| 4 GB VRAM contention with other media jobs | Free-VRAM check before CUDA; automatic CPU fallback |

## 11. Handoff

Implementation follows the repo superpowers workflow: a plan under
`docs/superpowers/plans/` (task order: spike benchmark, `media_ocr`
extension, engine + wrapper, `media_describe` server wiring, docs + E2E),
executed via subagent-driven development with per-task review, then the
final whole-branch review, user-approved push, and CI watch.


