# Image-to-Text Pathway Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Text-only model sessions get image context as text: `media_ocr` accepts standalone images, and a new `media_describe` tool returns per-image descriptions from a local VLM engine with a deterministic fallback rung.

**Architecture:** House engine-wrapper pattern: a new `vision/` directory (runner + wrapper + uv venv) behind `MEDIA_VISION_BIN`, wired through `media/server_work_describe.py` with rung ladder gpu -> cpu -> deterministic. Gap 2 reuses the existing `ocr_png` tesseract path behind a standalone-image source route in `_ocr_work`.

**Tech Stack:** Python 3.14 server venv (no torch), Python 3.12 `vision/.venv` via uv (plain PyPI torch + transformers), tesseract 5.5.5, OpenCV/numpy.

**Spec:** `docs/superpowers/specs/2026-12-11-image-to-text-pathway-design.md`

## Global Constraints

- All inference local; no third-party cloud vision API.
- `media/.venv` is Python 3.14 and must stay torch-free; the engine venv is `vision/.venv` created with `uv venv vision/.venv --python 3.12` and `uv pip install` only (never raw pip, never `python -m venv`), plain PyPI torch so wheels dedupe across this tree.
- Model class (spec section 6): free-text captioning VLM, <= 2 GB VRAM at fp16 inference, open license, `transformers`-compatible on Python 3.12, CPU inference possible without code changes.
- Batch caps: `DESCRIBE_BATCH_DEFAULT = 8`, `DESCRIBE_BATCH_CAP = 32`, per-image engine timeout `DESCRIBE_IMAGE_TIMEOUT_S = 300`.
- `detail` choices: `brief` | `detailed` | `more_detailed`, default `detailed`.
- Runner argv contract: `<image> <out_json> [--detail <choice>]`, one JSON object on success, non-zero exit with stderr on failure, import-safe without torch.
- Per-image record fields: `source`, `key`, `description`, `engine`, `rung` (`gpu` | `cpu` | `deterministic`), `degraded`, `elapsed_s`, `detail`, optional `text_excerpt`.
- Degradation never silent: rung + status lines via `_report_label_notes`; failed decode = `skipped:` entry, batch continues.
- `media_ocr` signature unchanged; explicitly-set timeline params on an image source raise a named `MediaError`.
- `image_inline`, the image-limit plugin, and `media_search` are untouched.
- Gates every task: `media/.venv/bin/python -m ruff check .` and `media/.venv/bin/python -m ruff format --check .` clean; tests co-evolve; written artifacts in English.
- Real-engine smoke tests auto-skip when the venv or model weights are absent (CI-safe).

## Review Focus

Inputs the spec implies but that most easily break in practice; each is pinned by a named test in its owning task:

1. Mixed batch (one good image + one corrupt file): good images described, corrupt one in `skipped:` with reason, tool succeeds. Test: `test_media_describe_mixed_batch_skips_corrupt` (Task 5).
2. Engine entirely missing (`MEDIA_VISION_BIN` unset, no `vision/.venv`): every image gets a `deterministic`-rung record and the status block notes the degradation; tool succeeds. Test: `test_media_describe_deterministic_rung_without_engine` (Task 5).
3. Engine present but broken (non-zero exit or malformed JSON on argv[2]): that image degrades to the deterministic rung, others unaffected. Test: `test_media_describe_broken_engine_falls_back` (Task 5).
4. Batch above the hard cap: first 32 processed, remainder reported as capped. Test: `test_media_describe_batch_cap_reported` (Task 5).
5. Standalone image passed to `media_ocr` with an explicitly-set timeline param: named `MediaError` mentioning "no timeline", not a confusing video error. Test: `test_media_ocr_image_rejects_timeline_params` (Task 2).

---

### Task 1: Engine spike benchmark (decision, no product commit)

**Files:**
- Create (scratch, gitignored): `.superpowers/sdd/2026-12-11-image-to-text-pathway/spike/bench.py`
- Create (scratch): `.superpowers/sdd/2026-12-11-image-to-text-pathway/spike/report.md`

**Interfaces:**
- Consumes: repo rule source ladder (pkg-intel: web search / registry APIs) to verify current small captioning VLM candidates; the spec's model-class criteria (section 6).
- Produces: the engine decision (`model id + transformers version + measured numbers`) recorded in `spike/report.md` and in the progress ledger; `vision/.venv` may be created here for measurement but requirements are pinned in Task 3.

- [ ] **Step 1: Verify candidates via the source ladder**

Check the current small captioning VLM landscape (2026) with web search / registry sources: the Florence-2 family is one mandatory candidate; find up to two more candidates meeting the model-class criteria. Record exact model ids, licenses, parameter counts, and transformers versions in `spike/report.md`. Never quote versions from memory.

- [ ] **Step 2: Build the measurement harness**

`spike/bench.py`: argv `<model_id> <image> <out_json>`, loads the model under `vision/.venv` (create it with `uv venv vision/.venv --python 3.12; uv pip install --python vision/.venv/bin/python torch transformers`), runs one caption pass at fp16, writes `{model, description, load_s, infer_s, vram_used_mib, device}`. Three fixed probe images: pick 3 real photos present on this machine (e.g. under `~/Pictures` or `~/Downloads`), copy them into the spike directory, and write their ground-truth descriptions (what is actually depicted) into `spike/report.md`.

- [ ] **Step 3: Measure each candidate**

Run each candidate on the 3 images on the GTX 1650, then once on CPU. Record all numbers in `spike/report.md`.

- [ ] **Step 4: Decide**

The chosen candidate must produce usable descriptions (ground truth recognizable) on all 3 images at acceptable speed (<= 15 s/image GPU). If no candidate passes, record that: Task 3 ships fallback-only and Task 5 runs deterministic-only with the engine absent. Append the decision to the task report.

- [ ] **Step 5: No commit**

The spike produces a decision and a report, not product code. `git status` must stay clean (the spike directory is gitignored scratch).

### Task 2: `media_ocr` standalone-image extension

**Files:**
- Modify: `media/server_work_text.py` (`_ocr_work`, line 68)
- Modify: `media/server_pipeline.py` (image-source classification helper, near `_require_video_stream` at line 208)
- Test: `tests/test_ocr.py`

**Interfaces:**
- Consumes: `_entry_for(settings, source, identity, report) -> (Identity, Path, entry, note)` (`media/server_cache.py:186`); `_ensure_probe`; `ocr_png(png_bytes: bytes, psm: int, lang: str) -> OcrResult` (`media/ocr.py:89`); `cv2.imread`/`cv2.imencode` (graceful `MediaError` when cv2 missing, pattern from `media/iqa.py:124`).
- Produces: image-source routing inside `_ocr_work`; `_decode_image_png_bytes(path: Path) -> bytes` helper in `media/server_pipeline.py` (raises `MediaError` naming the file on decode failure). No signature changes to `media_ocr`.

- [ ] **Step 1: Write the failing tests**

In `tests/test_ocr.py` (mirror its existing fixture style; build small PNGs with cv2 or Pillow as the file already does):

```python
def test_media_ocr_accepts_standalone_image(tmp_path, monkeypatch):
    # PNG with known rendered text (reuse the file's existing text fixture
    # helper; assert the recognized records contain the known token)
    ...

def test_media_ocr_image_rejects_timeline_params(tmp_path, monkeypatch):
    with pytest.raises(ToolError, match="no timeline"):
        asyncio.run(server_mod.media_ocr(str(png), at=[1.0]))

def test_media_ocr_corrupt_image_names_the_file(tmp_path, monkeypatch):
    corrupt = tmp_path / "broken.png"; corrupt.write_bytes(b"not an image")
    with pytest.raises(ToolError, match="broken.png"):
        asyncio.run(server_mod.media_ocr(str(corrupt), at=None))
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `media/.venv/bin/python -m pytest tests/test_ocr.py -v -k "standalone or timeline or corrupt"`
Expected: FAIL (image sources currently hit `_require_video_stream` or the timeline validation path).

- [ ] **Step 3: Implement routing**

In `_ocr_work`: after `_entry_for` and `_ensure_probe`, branch on probe video-stream presence. Video present -> existing pipeline unchanged. No video stream -> try `_decode_image_png_bytes(path)`: success means image source; if any of `at`, `window`, `fps`, `count`, `crop`, `track` was explicitly passed (not the function defaults), raise `MediaError(f"{path} is a standalone image with no timeline; at/window/fps/count/crop/track do not apply")`; otherwise `ocr_png(png_bytes, psm_value, language)` and render through the existing OCR summary renderer. If the image decode also fails, keep the existing no-video-stream `MediaError`. `count_value`/`fps_value` etc. must not be validated for image sources before this branch decision (move their validation below the branch or make them conditional).

- [ ] **Step 4: Run tests to verify they pass**

Run: `media/.venv/bin/python -m pytest tests/test_ocr.py -v`
Expected: PASS, including all pre-existing video tests (no contract change for video).

- [ ] **Step 5: Commit**

```bash
git add media/server_work_text.py media/server_pipeline.py tests/test_ocr.py
git commit -m "feat(ocr): accept standalone images on media_ocr"
```

### Task 3: Deterministic fallback module `media/describe.py`

**Files:**
- Create: `media/describe.py`
- Test: `tests/test_describe.py` (new file)

**Interfaces:**
- Consumes: `media.iqa._image_stats(path) -> dict` (blur/brightness/contrast/resolution metrics); `media.ocr.ocr_png(png_bytes, psm, lang) -> OcrResult`; `cv2` with the graceful-MediaError pattern of `media/iqa.py`.
- Produces: `deterministic_description(path: Path) -> dict` returning exactly `{"source": str(path), "description": str, "engine": "deterministic", "rung": "deterministic", "degraded": True, "detail": "detailed", "text_excerpt": str (only when tesseract finds confident text)}`. The description string is one sentence built from the measured facts, e.g. `"Landscape photo, dominant colors #1a2b3c/#.../#..., brightness 0.42, low edge density, no readable text."` The palette step: downscale to 64x64 BGR, `cv2.kmeans` with K=3, convert to hex.

- [ ] **Step 1: Write the failing tests**

In `tests/test_describe.py` (synthesize fixtures with cv2, pattern from `tests/test_image_quality.py`):

```python
def test_deterministic_description_solid_color(tmp_path):
    # 320x240 solid #ff0000 image -> palette contains "#ff0000" (case-insensitive),
    # orientation "landscape", rung "deterministic", degraded True
    ...

def test_deterministic_description_orientation_portrait(tmp_path):
    # 240x320 image -> orientation "portrait"
    ...

def test_deterministic_description_text_excerpt(tmp_path):
    # image with large rendered "SAMPLE" text -> record["text_excerpt"]
    # contains "SAMPLE" (case-insensitive); an image with no text omits the key
    ...
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `media/.venv/bin/python -m pytest tests/test_describe.py -v`
Expected: FAIL with `ModuleNotFoundError: media.describe` (or equivalent).

- [ ] **Step 3: Implement `deterministic_description`**

One module, one public function per the interface above. Reuse `_image_stats` for brightness/contrast; derive orientation from image shape (w > h landscape, h > w portrait, else square); edge density from `cv2.Canny` mean; text excerpt from `ocr_png` records filtered to confidence >= 0.6, joined and truncated to 200 chars, key omitted when empty.

- [ ] **Step 4: Run tests to verify they pass**

Run: `media/.venv/bin/python -m pytest tests/test_describe.py -v`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add media/describe.py tests/test_describe.py
git commit -m "feat(describe): deterministic fallback description rung"
```

### Task 4: Engine runner, wrapper, and venv bootstrap (`vision/`)

**Files:**
- Create: `vision/setup.sh`, `vision/requirements.txt`, `vision/caption.py`, `vision/vision.sh`
- Test: `tests/test_describe.py` (additions)

**Interfaces:**
- Consumes: Task 1 engine decision (`spike/report.md`: model id + transformers version); the pinned runner argv contract from Global Constraints.
- Produces: `vision/vision.sh` executable; runner JSON `{description, engine, rung: "gpu" | "cpu", elapsed_s, model}`; `vision/caption.py` import-safe without torch. Task 5 calls the wrapper via `MEDIA_VISION_BIN` with argv `<image> <out_json> [--detail <choice>]`.

- [ ] **Step 1: Write the failing tests**

Append to `tests/test_describe.py`:

```python
def test_caption_runner_import_safe_without_torch():
    # exec_module the runner file under the media/.venv interpreter (no torch);
    # must not raise (heavy imports are lazy)
    ...

def test_vision_wrapper_canned_run(tmp_path, monkeypatch):
    # fake bin: bash script writing a canned JSON to argv[2], exit 0;
    # run it directly (subprocess) with a fixture PNG and assert exit 0 and
    # the canned JSON lands at argv[2] — pins the fake-bin contract that
    # Task 5's server tests reuse
    ...

@pytest.mark.skipif(not (REPO_ROOT / "vision/.venv/bin/python").exists()
                    or not _model_weights_present(),
                    reason="vision/.venv or model weights absent")
def test_vision_engine_real_smoke(tmp_path):
    # run vision/vision.sh on a fixture PNG with --detail brief; assert
    # exit 0, out_json has description (non-empty str), rung in {gpu, cpu},
    # elapsed_s > 0
    ...
```

`_model_weights_present()` returns True when the Task 1 chosen model is cached under `~/.cache/huggingface/hub` (glob the model id from `vision/requirements.txt` or a constant in `vision/caption.py`).

- [ ] **Step 2: Run tests to verify they fail**

Run: `media/.venv/bin/python -m pytest tests/test_describe.py -v -k "import_safe or wrapper_canned or real_smoke"`
Expected: FAIL (runner and wrapper do not exist yet).

- [ ] **Step 3: Implement the engine directory**

- `vision/requirements.txt`: pinned closure from the Task 1 decision (exact torch + transformers versions measured; plain PyPI torch).
- `vision/setup.sh`: idempotent, mirrors `rhythm/setup.sh` structure but creates the venv with `uv venv "$VENV" --python 3.12` and installs with `uv pip install --python "$VENV/bin/python" -r requirements.txt`; fails with a clear message when `uv` is absent.
- `vision/caption.py`: lazy heavy imports inside `main()`; `MODEL_ID` module constant from the Task 1 decision; loads fp16, free-VRAM check via `torch.cuda.mem_get_info` before CUDA (roformer pattern), automatic CPU fallback; accepts `--detail brief|detailed|more_detailed` mapping to the engine's native prompt/tier (engines without tiers: accepted and ignored, noted in the JSON `detail` field); writes exactly one JSON object to `out_json` with the runner contract fields; non-zero exit + stderr on failure.
- `vision/vision.sh`: byte-level mirror of `rhythm/music.sh` structure (bootstrap via `setup.sh` when the venv is missing, then `exec` the runner); ignores `MEDIA_VISION_BIN` itself (music.sh comment pattern).

- [ ] **Step 4: Run tests to verify they pass**

Run: `media/.venv/bin/python -m pytest tests/test_describe.py -v`
Expected: PASS (the real smoke runs locally when weights are cached; skips in CI).

- [ ] **Step 5: Commit**

```bash
git add vision/setup.sh vision/requirements.txt vision/caption.py vision/vision.sh tests/test_describe.py
git commit -m "feat(vision): local captioning engine runner and wrapper"
```

### Task 5: `media_describe` server tool

**Files:**
- Create: `media/server_work_describe.py` (`_describe_work`)
- Modify: `media/server_config.py` (caps + choices), `media/server.py` (tool + registration), `media/server_descriptions.py` (`_TOOL_DESCRIPTIONS["media_describe"]`)
- Test: `tests/test_describe.py` (additions), `tests/test_stdio_contract.py` (`TOOL_NAMES` gains `"media_describe"`)

**Interfaces:**
- Consumes: Task 3 `media.describe.deterministic_description(path)`; Task 4 wrapper via `MEDIA_VISION_BIN` (default `Path(__file__).resolve().parent.parent / "vision" / "vision.sh"`, env override mirrored from `_music_work`); `_entry_for`/`_write_json`/`_record_entry` (`media/server_cache.py`); `run_child(argv, timeout_seconds, cancel)` (`media/proc.py:121`); `validate_choice` (pattern from `_sort_work`); `_report_label_notes` (`media/server_pipeline.py:261`).
- Produces: `async media_describe(sources: list, detail: str = "detailed", identity: str = "sampled") -> str` registered in `build_server` and `_TOOL_DESCRIPTIONS`; artifact `descriptions.json` per source entry (one per source, `music.json` pattern).

- [ ] **Step 1: Write the failing tests**

Append to `tests/test_describe.py` (fake bin = bash script `printf '%s' '<canned json>' > "$2"; exit 0`, monkeypatched into `MEDIA_VISION_BIN`):

```python
def test_media_describe_batch_via_fake_bin(tmp_path, monkeypatch): ...
    # 2 image sources -> response starts "# media_describe", one block per
    # image (description + rung "gpu"), exactly 2 descriptions.json artifacts
    # (one per cache entry, found via cache.rglob), paths named in the text

def test_media_describe_mixed_batch_skips_corrupt(tmp_path, monkeypatch): ...
    # 1 good + 1 corrupt (b"not an image") -> good image described, response
    # contains "skipped:" naming the corrupt file, exit not an error

def test_media_describe_deterministic_rung_without_engine(tmp_path, monkeypatch): ...
    # MEDIA_VISION_BIN unset and vision/.venv absent (monkeypatch the default
    # wrapper path constant to /nonexistent) -> every record rung
    # "deterministic", degraded True, status block notes degradation

def test_media_describe_broken_engine_falls_back(tmp_path, monkeypatch): ...
    # fake bin writes malformed JSON to argv[2] and exits 0; second fake bin
    # exits 1 -> both cases: that image rung "deterministic", tool succeeds

def test_media_describe_batch_cap_reported(tmp_path, monkeypatch): ...
    # monkeypatch server_config.DESCRIBE_BATCH_CAP to 2; pass 3 sources ->
    # first 2 described, response contains "capped:" naming the limit

def test_media_describe_invalid_detail(tmp_path, monkeypatch): ...
    # detail="verbose" -> ToolError matching "detail"

def test_media_describe_empty_sources(tmp_path, monkeypatch): ...
    # sources=[] -> ToolError matching "sources"
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `media/.venv/bin/python -m pytest tests/test_describe.py -v -k "media_describe"`
Expected: FAIL (`media_describe` not registered / module missing).

- [ ] **Step 3: Implement `_describe_work` and registration**

`media/server_config.py`: add `DESCRIBE_BATCH_DEFAULT = 8`, `DESCRIBE_BATCH_CAP = 32`, `DESCRIBE_IMAGE_TIMEOUT_S = 300`, `DESCRIBE_DETAIL_DEFAULT = "detailed"`, `DESCRIBE_DETAIL_CHOICES = ("brief", "detailed", "more_detailed")`. Read them in `_describe_work` via the module (import `server_config` and reference attributes) so tests can monkeypatch the cap.

`media/server_work_describe.py::_describe_work(settings, sources, detail, identity, cancel) -> str`:
1. `validate_choice(detail, "detail", DESCRIBE_DETAIL_CHOICES)`; reject empty `sources` with a named `MediaError` mentioning "sources".
2. Truncate to `DESCRIBE_BATCH_CAP` with a `capped:` report note when exceeded.
3. Per source: `_entry_for` + `_record_entry`; engine attempt -> `run_child([wrapper, str(path), str(out_json), "--detail", detail], timeout_seconds=DESCRIBE_IMAGE_TIMEOUT_S, cancel=cancel)`; parse the JSON on exit 0 (parse failure treated as broken engine); record `engine` = `f"vision/caption.py (model {runner_json['model']})"` and `rung` from the runner JSON, `degraded = rung != "gpu"` is false for gpu/cpu engine records; on missing wrapper / non-zero exit / malformed JSON, fall back to `deterministic_description(path)` (its own `engine`/`rung`/`degraded` fields) with a degradation note; on image decode failure, `skipped:` note and continue the batch.
4. Write `descriptions.json` (the per-image record dict) under each source's entry via `_write_json`.
5. Render one text block per image (description, engine/rung, elapsed_s), then the status block via `_report_label_notes` (skipped / capped / degraded notes) and the `Artifact:` lines (house summary style).

`media/server.py`: async `media_describe` guarded by `_guarded`, added to the `build_server` tuple near `media_image_quality`; `media/server_descriptions.py`: description text stating batch semantics, the rung ladder, caps, and that descriptions are generated locally.

- [ ] **Step 4: Run tests to verify they pass**

Run: `media/.venv/bin/python -m pytest tests/test_describe.py tests/test_stdio_contract.py -v`
Expected: PASS (stdio contract includes `media_describe`).

- [ ] **Step 5: Commit**

```bash
git add media/server_work_describe.py media/server_config.py media/server.py media/server_descriptions.py tests/test_describe.py tests/test_stdio_contract.py
git commit -m "feat(server): register media_describe with per-image records"
```

### Task 6: Docs, full gates, and E2E probe

**Files:**
- Modify: `docs/design.md` (section 3 decisions table, section 5 tool surface)
- Create (scratch, gitignored): `.superpowers/sdd/2026-12-11-image-to-text-pathway/e2e/probe.md`

**Interfaces:**
- Consumes: Tasks 2-5 deliverables; spec sections 7 (determinism statement), 8 (docs contract), 9 (E2E probe).

- [ ] **Step 1: Update `docs/design.md`**

Section 3: one row per decision D1-D10 from the spec, quoting the Task 1 chosen engine and its measured numbers (model id, VRAM, s/image). Section 5: `media_ocr` standalone-image note (timeline params rejected for images) and the `media_describe` entry with parameter semantics (`sources` batch, `detail` choices, caps).

- [ ] **Step 2: Full gates**

Run: `media/.venv/bin/python -m pytest -q` and both ruff gates.
Expected: full suite green, ruff clean.

- [ ] **Step 3: E2E probe (inverted image-inline finding)**

Using 3 real photos (the Task 1 probe images): call `media_ocr` and `media_describe` through the server, record the tool text outputs, then answer 3 content questions per image (objects, scene, any embedded text) using ONLY the tool text output. Write `probe.md` with: per-image question, tool-output excerpt used, answer, and ground-truth verdict (correct/incorrect). The probe passes when every answer is derivable from the text output.

- [ ] **Step 4: Sync and commit**

Run `codegraph sync`, then:

```bash
git add docs/design.md
git commit -m "docs(design): record image-to-text pathway decisions and tool surface"
```

## Execution notes

- Task order is mandatory: Task 1's decision feeds Task 4; Tasks 2 and 3 are independent of Task 1 and could run in parallel with it, but the SDD pipeline keeps the order above for review simplicity.
- If Task 1 concludes no candidate passes, Task 4 shrinks to runner-scaffolding-only for the fallback path (runner still ships so a later engine can slot in) and Task 5's engine rung reports the absent engine honestly; record the deviation in the progress ledger.


