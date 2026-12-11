"""Transcript staging, visual frame extraction, timeline projection, and OCR tracking.

Purpose:
    Runs the shared visual frame extraction stage, caches transcripts with
    tier downgrade fallback, projects ``timeline.md``, and records numeric OCR
    change candidates.

Data & Logic Flow:
    Cached artifacts -> ``_ensure_transcript`` / ``_visual_stage`` ->
    ``_timeline_events`` -> ``artifacts.write_timeline``.

Key Components:
    - ``_ensure_transcript`` / ``_cached_transcript`` / ``_visual_stage``
    - ``_candidate_timestamps`` / ``_timeline_events`` / ``_record_ocr_changes``
"""

from __future__ import annotations

import sys as _sys
import threading
from pathlib import Path

from media import artifacts, contracts, media
from media.media import MediaError

try:
    import cv2
except ImportError:
    cv2 = None
from media.server_cache import (
    _choose_tier,
    _ensure_scene_candidates,
    _read_json,
    _write_json,
)
from media.server_config import (
    Settings,
    _file_stamp,
    _Report,
    _stamp,
    parse_timestamp,
)
from media.server_locks import acquire_transcribe_lock, release_transcribe_lock


def _srv_mod():
    return _sys.modules.get("media.server")


def _s_get(name: str, default):
    mod = _srv_mod()
    return getattr(mod, name, default) if mod is not None else default


def _ensure_transcript(
    settings: Settings,
    entry: Path,
    path: Path,
    source: str,
    model: str | None,
    num_speakers: int,
    language: str | None,
    device: str | None,
    queue: str,
    report: _Report,
    cancel: threading.Event,
) -> tuple[list[dict[str, object]], dict[str, object], dict[str, Path], str]:
    """Return the transcript segments, meta, artifact paths, and tier.

    A cached `transcript.json` is reused as-is. Otherwise the delegated
    pipeline runs once under the single-flight lock, with an `--out` inside
    the entry so nothing lands in a working directory. The cache is consulted
    again *after* the lock is taken: a caller that waited for a holder finds
    the entry that holder just wrote and reports it as a cache hit instead of
    decoding the same source a second time, and only then is the stale
    `transcribe/` work directory wiped. The tier is reported only from
    evidence: the pipeline's confirmed `meta["tier"]`/`meta["model"]` (via
    `contracts.run_transcript`), never from the server's own assumption.
    """
    transcript_path = entry / "transcript.json"
    cached = _cached_transcript(transcript_path)
    if cached is not None:
        report.cached.append("transcript.json")
        return cached

    note = _s_get("acquire_transcribe_lock", acquire_transcribe_lock)(
        settings,
        source=source,
        queue=queue,
        cancel=cancel,
        timeout_seconds=settings.call_timeout_seconds,
    )
    if note is not None:
        report.capped.append(f"transcribe lock: {note}")
    try:
        # A second identical call waits on the flock above; once it is handed
        # the lock the holder's `transcript.json` is already in place, so it is
        # reported as a cache hit rather than a second pipeline run (design
        # section 12, "the second job runs after the first and then reuses the
        # cache entry", and the stale-workdir wipe is skipped with it).
        cached = _cached_transcript(transcript_path)
        if cached is not None:
            report.cached.append("transcript.json")
            return cached

        tier, device_choice, rationale = _s_get("_choose_tier", _choose_tier)(
            settings, model, device
        )
        report.extras.append(f"tier: {tier} ({rationale})")
        out_dir = entry / "transcribe"
        _empty_dir(out_dir)
        argv = contracts.build_argv(
            str(path),
            out_dir,
            tier,
            int(num_speakers or 0),
            language or "",
            device_choice,
            queue == "fail",
            settings.call_timeout_seconds,
        )
        result = contracts.run_transcript(argv, settings.call_timeout_seconds, cancel)
    finally:
        release_transcribe_lock(settings)

    meta = dict(result.meta)
    meta.setdefault("tier", result.tier)
    meta["requested_tier"] = tier
    meta["device"] = device_choice
    _write_json(transcript_path, {"meta": meta, "segments": result.segments})
    report.computed.append("transcript")
    return result.segments, meta, result.artifacts, result.tier


def _cached_transcript(
    transcript_path: Path,
) -> tuple[list[dict[str, object]], dict[str, object], dict[str, Path], str] | None:
    """Read a usable `transcript.json`, or `None` when there is nothing cached."""
    data = _read_json(transcript_path)
    if not isinstance(data, dict) or not isinstance(data.get("segments"), list):
        return None
    meta = data.get("meta") if isinstance(data.get("meta"), dict) else {}
    tier = str(meta.get("tier") or meta.get("model") or "unknown")
    return list(data["segments"]), dict(meta), {}, tier


def _empty_dir(path: Path) -> None:
    """Create `path`, removing any stale contents, so an `--out` is fresh."""
    if path.exists():
        for child in path.iterdir():
            if child.is_dir():
                _remove_tree(child)
            else:
                child.unlink()
    path.mkdir(parents=True, exist_ok=True)


def _remove_tree(path: Path) -> None:
    for child in path.iterdir():
        if child.is_dir():
            _remove_tree(child)
        else:
            child.unlink()
    path.rmdir()


# ---------------------------------------------------------------------------
# Frames, OCR, and the visual stage
# ---------------------------------------------------------------------------


def _window_timestamps(
    center: float, span: float, fps: int, duration: float, cap: int
) -> list[float]:
    """Sample `[center - span/2, center + span/2]` at `fps`, capped by `count`."""
    start = max(0.0, center - span / 2.0)
    stop = center + span / 2.0
    if duration > 0:
        stop = min(stop, duration)
    step = 1.0 / max(1, fps)
    stamps: list[float] = []
    current = start
    while current <= stop + 1e-9 and len(stamps) < cap:
        stamps.append(round(current, 6))
        current += step
    if not stamps:
        stamps.append(max(0.0, center))
    return stamps


def _requested_timestamps(
    at: object, span: float | None, fps: int, duration: float, cap: int
) -> list[float]:
    """Resolve the `at`/`window`/`fps` shape into an explicit timestamp list."""
    if at is None:
        raise MediaError(
            "a timestamp is required: pass a number, HH:MM:SS.mmm, a list of "
            "timestamps, or 'scenes'"
        )
    if isinstance(at, str) and at.strip().lower() == "scenes":
        raise MediaError("at='scenes' is resolved by the caller, not here")
    if isinstance(at, (list, tuple)):
        stamps = [parse_timestamp(item) for item in at]
        if not stamps:
            raise MediaError("the timestamp list is empty")
        return stamps[:cap]
    center = parse_timestamp(at)
    if span is not None:
        return _window_timestamps(center, span, fps, duration, cap)
    return [center]


def _decode_image_png_bytes(path: Path) -> bytes:
    """Decode one standalone image file into PNG bytes.

    OpenCV reads the image in any format it understands and the pixels are
    re-encoded as PNG, so `ocr_png` always receives a decodable PNG stream
    and the source never needs a video stream or a timeline. Raises
    `MediaError` naming `path` when OpenCV is unavailable or the file does
    not decode as an image.
    """
    if cv2 is None:
        raise MediaError(
            f"{path} cannot be decoded as an image: opencv-python-headless "
            "(cv2) is not installed in the server virtualenv"
        )
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise MediaError(f"could not decode image {path}; not an image cv2 reads")
    ok, encoded = cv2.imencode(".png", image)
    if not ok:
        raise MediaError(f"{path} could not be encoded as a PNG image")
    return encoded.tobytes()


def _require_video_stream(
    path: Path, result: media.ProbeResult, consequence: str
) -> None:
    """Refuse frame work on a source whose probe found no video stream.

    The design's edge case is explicit: an audio-only source makes the frame
    and OCR tools return a clear "no video stream" error rather than an empty
    result. The check runs on the probe that all frame paths already need, so
    it holds whichever way `at` selects timestamps.
    """
    if not result.has_video:
        raise MediaError(f"{path} has no video stream, so {consequence}")


def _resolve_crop_box(
    crop_spec: object,
    result: media.ProbeResult,
    path: Path,
    start: float,
    stop: float,
    fps: int,
    report: _Report,
) -> media.Box | None:
    """Resolve a validated crop spec into a frame-pixel box, or None."""
    if crop_spec is None:
        return None
    if crop_spec == "auto":
        box = media.resolve_crop("auto", result, path, start, stop, fps)
        if box is None:
            report.skipped["crop"] = (
                "crop='auto' found no movement to bound, so the full frame is used"
            )
        return box
    return media.resolve_crop(crop_spec, result, path, start, stop, fps)


def _render_frame(
    timestamp: float,
    png: bytes,
    labels: bool,
    max_edge: int,
    scratch_dir: Path | None = None,
    notes: list[str] | None = None,
) -> bytes:
    """Return one labelled, bounded frame image (a one-tile sheet).

    `scratch_dir` stages the tile and ASS intermediates in the caller's cache
    entry rather than the OS temp directory, and `notes` receives the reason a
    label could not be burned instead of failing the whole render.
    """
    return media.render_sheet([(timestamp, png)], labels, max_edge, scratch_dir, notes)


def _report_label_notes(report: _Report, notes: list[str]) -> None:
    """Add per-tile label degradations to the status block, never overwriting it.

    A tile whose label could not be burned is returned unlabelled, and the
    reason has to reach the caller: the design forbids a silent degradation.
    """
    if not notes:
        return
    joined = "; ".join(notes)
    prior = report.skipped.get("labels")
    report.skipped["labels"] = f"{prior}; {joined}" if prior else joined


def _visual_stage(
    entry: Path,
    path: Path,
    result: media.ProbeResult,
    candidates: list[media.Candidate],
    count: int,
    labels: bool,
    max_edge: int,
    psm: int,
    lang: str,
    report: _Report,
) -> list[dict[str, object]]:
    """Rasterize up to `count` selected candidates and OCR each one.

    Each selected timestamp yields a PNG under `frames/` and an OCR record
    under `ocr/`, both reused when they already exist. The record's text and
    confidence are what `media_search(scope="ocr")` reads later.
    """
    label_notes: list[str] = []
    selected = candidates[:count]
    if not selected:
        report.skipped["ocr"] = "no frame candidates were available to OCR"
        return []
    font_ok = media.resolve_font() is not None
    if labels and not font_ok:
        report.skipped["labels"] = (
            "no usable font was found, so tiles are returned unlabelled"
        )
    records: list[dict[str, object]] = []
    frames_dir = artifacts.stage_path(entry, "frames/")
    ocr_dir = artifacts.stage_path(entry, "ocr/")
    for candidate in selected:
        timestamp = candidate.timestamp
        stamp = _file_stamp(timestamp)
        frame_path = frames_dir / f"{stamp}.png"
        ocr_path = ocr_dir / f"{stamp}.json"
        cached_ocr = _read_json(ocr_path)
        if (
            frame_path.is_file()
            and isinstance(cached_ocr, dict)
            and "text" in cached_ocr
        ):
            report.cached.append(f"frames/{stamp}.png")
            records.append(
                {
                    "timestamp": timestamp,
                    "frame": frame_path,
                    "text": str(cached_ocr.get("text", "")),
                }
            )
            continue
        png = media.extract_frame(path, timestamp, None, max_edge)
        frame_path.write_bytes(
            _render_frame(timestamp, png, labels, max_edge, entry, label_notes)
        )
        recognized = media.ocr_png(png, psm=psm, lang=lang)
        _write_json(
            ocr_path,
            {"timestamp": timestamp, "text": recognized.text},
        )
        records.append(
            {
                "timestamp": timestamp,
                "frame": frame_path,
                "text": recognized.text,
            }
        )
    _report_label_notes(report, label_notes)
    report.computed.append("frames")
    report.computed.append("ocr")
    return records


def _candidate_timestamps(
    entry: Path,
    path: Path,
    result: media.ProbeResult,
    threshold: float,
    budget: int,
    report: _Report,
) -> list[float]:
    """Rank frame candidates and return their timestamps (for `at="scenes"`).

    The candidate list stays complete in `scenes.json`; only the timestamps
    handed to rasterization are bounded to what this source can actually
    produce. A scene boundary or, more often, a silence boundary reported at
    the probed duration is a real moment, but `-ss` cannot reach past the last
    frame's presentation time (`duration - 1/fps`), so such a candidate would
    fail extraction with an empty output. It is dropped here — and the drop is
    stated in `skipped`, never silent — rather than merged away in the list.
    """
    _scenes, candidates, _accounting = _ensure_scene_candidates(
        entry, path, result, threshold, budget, report
    )
    last = result.duration - (1.0 / result.fps) if result.fps > 0 else result.duration
    stamps = [
        candidate.timestamp for candidate in candidates if candidate.timestamp <= last
    ]
    omitted = len(candidates) - len(stamps)
    if omitted:
        report.skipped["scenes"] = (
            f"{omitted} candidate(s) at or beyond the last frame "
            f"({_stamp(last)}) of a {_stamp(result.duration)} clip: omitted, "
            "no frame exists to rasterize"
        )
    return stamps


# ---------------------------------------------------------------------------
# The timeline projection
# ---------------------------------------------------------------------------


def _number(value: object) -> float | None:
    """Coerce a JSON value to a float, or `None` when it is not a number."""
    if isinstance(value, bool):
        return None
    try:
        return float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return None


def _as_dicts(value: object) -> list[dict[str, object]]:
    """Return the object items of a JSON array, ignoring anything else."""
    if not isinstance(value, list):
        return []
    return [item for item in value if isinstance(item, dict)]


def _stored_list(path: Path) -> list[dict[str, object]]:
    """Read a JSON array of objects from disk, or an empty list."""
    return _as_dicts(_read_json(path))


def _timeline_events(entry: Path) -> list[artifacts.TimelineEvent]:
    """Project the entry's cached artifacts into timeline events.

    One layer per stage: `scene` boundaries from `scenes.json`, `audio` events
    from `audio_events.json`, `speech` from `transcript.json`, `ocr` strings
    from the `ocr/` records, and the persisted value-tracking candidates from
    `ocr_changes.json`. Reading the artifacts instead of accumulating events
    in memory is what lets a later stage rebuild the whole file without
    dropping what an earlier stage contributed. A malformed record is skipped
    rather than crashing the tool: the projection is a convenience over the
    artifacts, never their source of truth.
    """
    events: list[artifacts.TimelineEvent] = []

    scenes = _read_json(entry / "scenes.json")
    if isinstance(scenes, dict):
        for item in _as_dicts(scenes.get("scenes")):
            timestamp = _number(item.get("timestamp"))
            if timestamp is not None:
                score = _number(item.get("score")) or 0.0
                events.append(
                    artifacts.TimelineEvent(timestamp, "scene", f"score {score:.3f}")
                )

    for item in _stored_list(entry / "audio_events.json"):
        timestamp = _number(item.get("timestamp"))
        if timestamp is not None:
            kind = str(item.get("kind") or "audio")
            detail = str(item.get("detail") or "")
            events.append(
                artifacts.TimelineEvent(timestamp, "audio", f"{kind} {detail}".strip())
            )

    transcript = _read_json(entry / "transcript.json")
    if isinstance(transcript, dict):
        for item in _as_dicts(transcript.get("segments")):
            timestamp = _number(item.get("start"))
            if timestamp is not None:
                speaker = str(item.get("speaker") or "(unknown)")
                events.append(
                    artifacts.TimelineEvent(
                        timestamp,
                        "speech",
                        f"{speaker}: {item.get('text') or ''}",
                    )
                )

    ocr_dir = entry / "ocr"
    if ocr_dir.is_dir():
        for record in sorted(ocr_dir.glob("*.json")):
            item = _read_json(record)
            if isinstance(item, dict):
                timestamp = _number(item.get("timestamp"))
                if timestamp is not None:
                    text = str(item.get("text") or "").strip()
                    events.append(
                        artifacts.TimelineEvent(timestamp, "ocr", text or "(no text)")
                    )

    for item in _stored_list(entry / "ocr_changes.json"):
        timestamp = _number(item.get("timestamp"))
        if timestamp is not None:
            events.append(
                artifacts.TimelineEvent(timestamp, "ocr-change", _change_payload(item))
            )

    return events


def _change_payload(item: dict[str, object]) -> str:
    """Render one persisted value-tracking candidate as a short timeline payload."""
    return (
        f"value {item.get('value')}, neighbours {item.get('before')} "
        f"then {item.get('after')}"
    )


def _refresh_timeline(entry: Path, report: _Report) -> None:
    """Rewrite the entry's `timeline.md` as the projection of its artifacts."""
    artifacts.write_timeline(entry, _timeline_events(entry))
    report.computed.append("timeline")


def _record_ocr_changes(entry: Path, candidates: list[media.ChangeCandidate]) -> None:
    """Persist the value-tracking candidates beside the OCR records.

    Keyed and merged by timestamp rather than replaced, so running OCR over a
    second window appends to the record instead of erasing the first window's
    candidates; the timeline can then be rebuilt at any later call without
    losing them.
    """
    stored: dict[float, dict[str, object]] = {}
    for item in _stored_list(entry / "ocr_changes.json"):
        timestamp = _number(item.get("timestamp"))
        if timestamp is not None:
            stored[timestamp] = item
    for candidate in candidates:
        stored[candidate.timestamp] = {
            "timestamp": candidate.timestamp,
            "value": candidate.value,
            "before": candidate.before,
            "after": candidate.after,
            "confidence": candidate.confidence,
        }
    _write_json(
        entry / "ocr_changes.json",
        [stored[stamp] for stamp in sorted(stored)],
    )
