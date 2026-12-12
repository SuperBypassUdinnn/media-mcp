"""MCP tool description strings for FastMCP registration.

Purpose:
    Holds the detailed tool-schema description strings bound onto FastMCP
    tool entries in ``media.server.build_server``.

Data & Logic Flow:
    Static mapping ``_TOOL_DESCRIPTIONS`` -> consumed by ``build_server``.

Key Components:
    - ``_TOOL_DESCRIPTIONS``
"""

from __future__ import annotations

_TOOL_DESCRIPTIONS = {
    "media_probe": (
        "Measure a media source (a local path or an http/https URL, downloaded "
        "into the cache with yt-dlp) without decoding it: resolution, duration, "
        "fps, codecs, stream presence, the audio-video start_time offset, and the "
        "estimated cost of each later stage. Caches probe.json in the source's "
        "entry. Use this first to learn what the source contains."
    ),
    "media_manifest": (
        "Assemble a Markdown digest of a media source (a local path or an "
        "http/https URL) from cached "
        "artifacts: scene events, audio events, the audio-video offset, and a "
        "status block. `profile` presets the work: manifest (probe+scenes+audio, "
        "default), read (+transcript), visual (+OCR on selected frames), full "
        "(both). Use this to survey a source cheaply before asking for frames or "
        "a transcript."
    ),
    "media_frames": (
        "Write PNG stills for the timestamps in `at`, returning the absolute "
        "paths. `at` is a list of timestamps, one timestamp, or the literal "
        "'scenes' (the default, which returns one contact sheet of the ranked "
        "scene candidates) or 'beats' (one still per cached beat grid from "
        "media_beats; a missing beats.json is an error naming it). `window` "
        "samples a span around one timestamp at `fps`; `tile` chooses sheet "
        "(grid), filmstrip (vertical stack), or individual (one file per "
        "timestamp). Point the `read` tool at the returned paths to view "
        "them. `image_inline=true` also attaches each returned PNG (at most "
        "8) as image content."
    ),
    "media_ocr": (
        "Recognize on-screen text at the timestamps in `at` and return it per "
        "timestamp; `at` is a list, one timestamp, or 'scenes' (the default). "
        "`crop` narrows the region before OCR, and `track=true` reports numeric "
        "values that disagree with both neighbours as candidate events. Use for "
        "slides, subtitles burned into video, and UI numbers."
    ),
    "media_transcript": (
        "Transcribe speech by delegating to the MEDIA_TRANSCRIBE_BIN pipeline, "
        "returning the segments and the paths to the SRT, VTT, JSON, and Markdown "
        "artifacts. Heavy work; the single-flight lock serializes it, and any "
        "model-tier downgrade is reported with its reason."
    ),
    "media_search": (
        "Rank cached transcript and OCR moments for a query, returning timestamp, "
        "layer, and snippet. `scope` picks transcript, ocr, or all; `k` caps the "
        "hits. Run media_transcript or media_ocr first so there is something to "
        "search."
    ),
    "media_image_quality": (
        "Assess one image's quality: blur score (Laplacian variance), brightness, "
        "contrast, resolution, format, size, BRISQUE NR-IQA score, and a "
        "``poor``/``fair``/``good`` tier (worst of all metrics wins). "
        "`source` is an absolute local path or an http/https media URL, downloaded "
        "into the cache with yt-dlp when needed. `flag_poor=true` appends a "
        "``FLAG: POOR`` line when the tier is ``poor``. Caches quality.json in the "
        "source's entry. Use it to pick which photos in a series are worth keeping."
    ),
    "media_describe": (
        "Describe every image in `sources` with a per-image record. Each image is "
        "captioned by the vision/ engine (``vision/caption.py`` run through "
        "``vision.sh``, overridable with ``MEDIA_VISION_BIN``) and cached as "
        "``descriptions.json`` in the source's entry. When the engine is absent or "
        "broken, the deterministic rung runs instead (marked degraded). Corrupt "
        "images are skipped and named in the status block. `detail` is "
        "``brief``/``detailed``/``more_detailed`` (default ``detailed``). The "
        "batch is capped at ``DESCRIBE_BATCH_CAP``. Descriptions are generated "
        "locally; no data leaves the machine."
    ),
    "media_image_sort": (
        "Rank a list of images by a quality metric, with optional filtering. "
        "`sources` is a list of local paths or http/https media URLs. `by` picks "
        "blur, brightness, contrast, size, resolution, or ``quality`` (the tier "
        "plus blur as tie-break, default); `order` is ``desc`` or ``asc``; "
        "`min_quality`` (``poor``/``fair``/``good``) drops everything below it. "
        "Returns the kept images ranked, so you can quickly discard bad photos. "
        "Also writes the full ranking to a JSON file — `output` path when given, "
        "or a timestamped file under <cache>/sorts/ by default — and names that "
        "path in the response so the result survives context compaction."
    ),
    "media_motion": (
        "Analyze a video's visual motion in one decimated decode pass "
        "(default 10 fps at 320 px wide, overridable): per-frame difference "
        "energy and histogram correlation, summarized as burst (animation "
        "spans), hold (static points), transition (gradual blends the "
        "hard-cut detector cannot see), and keyframe (rest points inside "
        "bursts) events; color_sweep events mark spans where chromatic delta "
        "rises while luma motion stays flat. Each curve point also carries "
        "`chroma_diff` and `p95_chroma`, and motion.json's summary reports "
        "`color_peak`, `color_mean`, and `p95_chroma_peak`. `source` is an "
        "absolute local path or an http/https media URL. Writes motion.json "
        "plus a motion-curve.tsv sidecar in "
        "the source's cache entry and names both in the response. Sources "
        "beyond the frame cap analyze their first span only. Use it to find "
        "where a motion-graphics video actually animates, then pull frames "
        "with media_frames."
    ),
    "media_beats": (
        "Analyze a media source's rhythm: onset times, tempo estimate, and a "
        "beat grid. Runs the repository's rhythm/ pipeline (librosa in its "
        "own Python 3.12 virtualenv) and falls back to a pure-numpy spectral "
        "flux baseline marked `degraded` when that venv is missing — build "
        "it once with rhythm/setup.sh. Writes beats.json in the source's "
        "cache entry and names it in the response; media_frames(at='beats') "
        "consumes the same file. beats.json also carries `beat_details`: per-"
        "beat `t`, `strength`, spectral `band` (low/mid/high), `is_downbeat`, "
        "`bar_index`, `beat_in_bar`, and `phrase_energy`. Use it for AMV-style "
        "work: find the beat grid, then pull frames on it."
    ),
    "media_avsync": (
        "Correlate a media source's visual cuts with its audio onsets - "
        "is the edit on the beat? Reads the cached scene cuts, the cached "
        "beats.json (run media_beats first; a missing one is an error "
        "naming it, never an implicit decode), and the probe's A/V "
        "offset. Reports per-cut distance to the nearest onset, the "
        "share of cuts within tolerance against a shuffled-onsets "
        "baseline, the cuts' beat phase, and a synced/unsynced/"
        "inconclusive verdict. Zero decodes on a warm cache. Writes "
        "sync.json in the source's entry and names it in the response."
    ),
    "media_music": (
        "Measure a source's musicality and character: key and mode with "
        "confidence, the harmonic ratio, transient and onset density, flux, "
        "the low-band ratio, mood tags, and an arrangement table. Runs the "
        "rhythm/ `music.sh` pipeline (librosa in its own virtualenv) and "
        "falls back to a pure-numpy baseline marked `degraded` when it is "
        "missing. Writes `music.json` in the source's cache entry and names "
        "it in the response; the harmonic ratio reads above 0.55 as "
        "harmonic-dominated and below 0.4 as percussive-dominated. "
        "`sfx_manifest` opts into mix scoring with the pinned gates "
        "(sfx_density at most 1.2, duck_pump at most 2 per scene, key_clash "
        "at most 0.25); this call validates the manifest's path and JSON, "
        "with full scoring a later task. `with_vocals=true` opts into the "
        "vocal ladder, also a later task."
    ),
    "media_cache": (
        "Report the artifact cache: `list` shows the entry table, `stats` shows "
        "total_bytes against the cap plus the transcription dependency self-check, "
        "and `clean` evicts least-recently-used entries and reports what it "
        "removed."
    ),
}
