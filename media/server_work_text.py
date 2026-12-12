"""MCP tool workers for OCR, transcription, search, and cache management.

Purpose:
    Implements the synchronous worker bodies behind ``media_ocr``,
    ``media_transcript``, ``media_search``, and ``media_cache``.

Data & Logic Flow:
    Validated inputs -> OCR / transcript / search / cache operations ->
    formatted Markdown reports + JSON artifacts.

Key Components:
    - ``_ocr_work`` / ``_transcript_work`` / ``_search_work`` / ``_cache_work``
"""

from __future__ import annotations

import os
import sys as _sys
import threading
from pathlib import Path

from media import artifacts, contracts, media
from media.media import MediaError
from media.server_cache import (
    _ensure_probe,
    _entry_for,
    _evict_after_job,
    _record_entry,
    _record_identity_note,
    _write_json,
)
from media.server_config import (
    _QUEUE_MODES,
    _SEARCH_SCOPES,
    COUNT_CAP,
    SCENE_THRESHOLD_DEFAULT,
    Settings,
    _file_stamp,
    _Report,
    _stamp,
    validate_choice,
    validate_count,
    validate_crop,
    validate_fps,
    validate_k,
    validate_window,
)
from media.server_pipeline import (
    _candidate_timestamps,
    _decode_image_png_bytes,
    _ensure_transcript,
    _record_ocr_changes,
    _refresh_timeline,
    _requested_timestamps,
    _require_video_stream,
    _resolve_crop_box,
)


def _srv_mod():
    return _sys.modules.get("media.server")


def _s_get(name: str, default):
    mod = _srv_mod()
    return getattr(mod, name, default) if mod is not None else default


def _refuse_image_timeline_params(
    at: object,
    window: object,
    fps: object,
    count: object,
    crop: object,
    track: bool,
    path: Path,
) -> None:
    """Refuse explicit timeline params on a standalone image source.

    Only values that differ from ``media_ocr``'s function defaults count as
    explicitly set (``at="scenes"``, ``window=fps=count=crop=None``,
    ``track=False``), so a bare image source with every default passes through
    while any explicitly-set timeline param raises a `MediaError` naming the
    file and "no timeline".
    """
    if (
        at != "scenes"
        or window is not None
        or fps is not None
        or count is not None
        or crop is not None
        or track
    ):
        raise MediaError(
            f"{path} is a standalone image with no timeline; "
            "at/window/fps/count/crop/track do not apply"
        )


def _ocr_work(
    settings: Settings,
    source: str,
    at: object,
    window: object,
    fps: object,
    count: object,
    crop: object,
    track: bool,
    psm: object,
    lang: str,
    identity: str,
    cancel: threading.Event,
) -> str:
    psm_value = validate_count(psm, 6, 13, name="psm")
    language = str(lang or "eng")
    report = _Report()
    resolved, path, entry, identity_note = _s_get("_entry_for", _entry_for)(
        settings, source, identity, report
    )
    _record_identity_note(report, identity_note)
    result = _ensure_probe(entry, path, report)
    _record_entry(entry, resolved)

    # Decode-first routing: classify by the probe's video-stream presence
    # PLUS an image decode check. Real ffprobe reports a VIDEO stream for
    # still images (PNG -> png codec, JPEG -> mjpeg), so `has_video` alone
    # cannot gate the standalone-image branch. Try to decode the source as an
    # image first; only a source that does not decode as an image falls
    # through to the existing video pipeline, which is kept byte-for-byte.
    png_bytes: bytes | None = None
    try:
        png_bytes = _decode_image_png_bytes(path)
    except MediaError:
        png_bytes = None

    if png_bytes is not None:
        # Standalone image: OCR the whole image as a single frame. No
        # timeline, no frame extraction, no timestamps.
        _refuse_image_timeline_params(at, window, fps, count, crop, track, path)
        recognized = media.ocr_png(png_bytes, psm=psm_value, lang=language)
        results = [
            media.OcrResult(
                timestamp=0.0,
                text=recognized.text,
                confidence=recognized.confidence,
            )
        ]
        ocr_dir = artifacts.stage_path(entry, "ocr/")
        _write_json(
            ocr_dir / f"{_file_stamp(0.0)}.json",
            {"timestamp": 0.0, "text": recognized.text},
        )
        report.computed.append("ocr")
    else:
        _require_video_stream(path, result, "no frame can be extracted for OCR")
        span = validate_window(at, window)
        count_value = validate_count(count)
        fps_value = validate_fps(fps)
        crop_spec = validate_crop(crop)

        if isinstance(at, str) and at.strip().lower() == "scenes":
            stamps = _candidate_timestamps(
                entry, path, result, SCENE_THRESHOLD_DEFAULT, count_value, report
            )[:count_value]
        else:
            stamps = _requested_timestamps(
                at, span, fps_value, result.duration, count_value
            )
            if isinstance(at, (list, tuple)) and len(at) > count_value:
                report.capped.append(
                    f"ocr: {count_value} of {len(at)} requested timestamps "
                    f"(count cap {COUNT_CAP})"
                )
        if not stamps:
            raise MediaError("no timestamps were selected for OCR")

        start, stop = stamps[0], stamps[-1]
        if len(stamps) > 1:
            stop = min(result.duration, stop + (1.0 / max(1, fps_value)))
        box = _resolve_crop_box(crop_spec, result, path, start, stop, fps_value, report)

        ocr_dir = artifacts.stage_path(entry, "ocr/")
        results: list[media.OcrResult] = []
        for timestamp in stamps:
            png = media.extract_frame(path, timestamp, box, settings.frame_max_edge)
            recognized = media.ocr_png(png, psm=psm_value, lang=language)
            record = media.OcrResult(
                timestamp=timestamp,
                text=recognized.text,
                confidence=recognized.confidence,
            )
            results.append(record)
            _write_json(
                ocr_dir / f"{_file_stamp(timestamp)}.json",
                {"timestamp": timestamp, "text": record.text},
            )
        report.computed.append("ocr")

    lines = [
        "# media_ocr",
        "",
        f"Source: {resolved.source}",
        f"Language: {language} (psm {psm_value})",
        "",
        "Recognized text per timestamp:",
    ]
    for record in results:
        lines.append(
            f"[{_stamp(record.timestamp)}] {record.text.strip() or '(no text)'} "
            f"(confidence {record.confidence:.2f})"
        )
    if track:
        candidates = media.track_values(results)
        _record_ocr_changes(entry, candidates)
        lines += ["", "Value tracking candidates (candidate events, not conclusions):"]
        if candidates:
            for candidate in candidates:
                lines.append(
                    f"candidate: value {candidate.value} at "
                    f"{_stamp(candidate.timestamp)}, neighbours {candidate.before} "
                    f"then {candidate.after} (confidence {candidate.confidence:.2f})"
                )
        else:
            lines.append(
                "No numeric value was found that disagrees with both neighbours, so "
                "there is no candidate event in this window."
            )
    _refresh_timeline(entry, report)
    _evict_after_job(settings, entry, report)
    lines += ["", report.status()]
    return "\n".join(lines)


def _transcript_work(
    settings: Settings,
    source: str,
    model: str | None,
    num_speakers: object,
    language: str | None,
    device: str | None,
    queue: str,
    identity: str,
    cancel: threading.Event,
) -> str:
    queue = validate_choice(queue, "wait", _QUEUE_MODES, "queue")
    report = _Report()
    resolved, path, entry, identity_note = _s_get("_entry_for", _entry_for)(
        settings, source, identity, report
    )
    _record_identity_note(report, identity_note)
    _ensure_probe(entry, path, report)
    _record_entry(entry, resolved)
    speakers = int(num_speakers) if num_speakers is not None else 0
    segments, _meta, artifacts_paths, tier = _ensure_transcript(
        settings,
        entry,
        path,
        str(path),
        model,
        speakers,
        language,
        device,
        queue,
        report,
        cancel,
    )
    report.capped.append("transcript: one heavy job at a time (single-flight lock)")

    lines = [
        "# media_transcript",
        "",
        f"Source: {resolved.source}",
        f"Tier: {tier}",
    ]
    lines += [line for line in report.extras if line.startswith("tier:")]
    lines += [f"Segments: {len(segments)}", ""]
    if segments:
        lines += ["| start | speaker | text |", "| --- | --- | --- |"]
        for segment in segments:
            lines.append(
                f"| {_stamp(float(segment.get('start') or 0.0))} | "
                f"{segment.get('speaker') or '(unknown)'} | "
                f"{str(segment.get('text', '')).replace('|', chr(92) + '|')} |"
            )
    else:
        lines.append("The pipeline returned no speech segments.")
    if artifacts_paths:
        lines += ["", "Artifacts:"]
        lines += [f"- {key}: {value}" for key, value in sorted(artifacts_paths.items())]
    else:
        lines += ["", "Artifacts: (reused from cache)"]
    _refresh_timeline(entry, report)
    _evict_after_job(settings, entry, report)
    lines += ["", report.status()]
    return "\n".join(lines)


def _search_work(
    settings: Settings,
    source: str,
    query: str,
    k: object,
    scope: str,
    identity: str,
    cancel: threading.Event,
) -> str:
    k_value = validate_k(k)
    scope = validate_choice(scope, "all", _SEARCH_SCOPES, "scope")
    report = _Report()
    resolved, _path, entry, identity_note = _s_get("_entry_for", _entry_for)(
        settings, source, identity, report
    )
    _record_identity_note(report, identity_note)
    if not str(query).strip():
        raise MediaError("query must be a non-empty search string")

    transcript_present = (entry / "transcript.json").is_file()
    ocr_present = (
        any((entry / "ocr").glob("*.json")) if (entry / "ocr").is_dir() else False
    )
    wanted_transcript = scope in ("all", "transcript")
    wanted_ocr = scope in ("all", "ocr")
    if (
        wanted_transcript
        and not transcript_present
        and (scope == "transcript" or not ocr_present)
    ):
        raise MediaError(
            f"no searchable transcript is cached for {resolved.source}: "
            f"{entry / 'transcript.json'} is missing; run media_transcript "
            "for this source first"
        )
    if scope == "ocr" and not ocr_present:
        raise MediaError(
            f"no searchable OCR is cached for {resolved.source}: "
            f"{entry / 'ocr'} holds no records; run media_ocr for this source first"
        )
    if scope == "all" and not transcript_present and not ocr_present:
        raise MediaError(
            f"nothing is searchable for {resolved.source} yet: both "
            "transcript.json and the ocr/ records are missing; run "
            "media_transcript or media_ocr for this source first"
        )

    hits = artifacts.search(entry, str(query), k=k_value, scope=scope)
    if transcript_present and wanted_transcript:
        report.cached.append("transcript.json")
    if ocr_present and wanted_ocr:
        report.cached.append("ocr/*.json")

    lines = [
        "# media_search",
        "",
        f"Source: {resolved.source}",
        f'Query: "{query}" (scope {scope}, k {k_value})',
        "",
    ]
    if hits:
        lines.append("Ranked moments:")
        for index, hit in enumerate(hits, start=1):
            lines.append(
                f"{index}. [{_stamp(hit.timestamp)}] {hit.layer} | {hit.text} "
                f"(score {hit.score:.2f})"
            )
    else:
        lines.append(
            "No cached moment matched this query. Layer coverage: "
            f"transcript={'yes' if transcript_present else 'no'}, "
            f"ocr={'yes' if ocr_present else 'no'}."
        )
    lines += ["", report.status()]
    return "\n".join(lines)


def _entry_bytes(entry: Path) -> int:
    total = 0
    for dirpath, _dirnames, filenames in os.walk(entry):
        for name in filenames:
            try:
                total += (Path(dirpath) / name).lstat().st_size
            except OSError:
                continue
    return total


def _cache_work(settings: Settings, action: str, cancel: threading.Event) -> str:
    action = validate_choice(action, "list", ("list", "stats", "clean"), "action")
    report = _Report()
    entries_root = settings.cache_dir / "entries"
    entries = (
        sorted(child for child in entries_root.iterdir() if child.is_dir())
        if entries_root.is_dir()
        else []
    )
    lines = ["# media_cache", "", f"Cache root: {settings.cache_dir}"]
    if action == "list":
        report.computed.append("cache:list")
        lines += ["", f"Cache entries: {len(entries)}", ""]
        if entries:
            lines += ["| key | source | bytes |", "| --- | --- | --- |"]
            for entry in entries:
                meta = artifacts.read_meta(entry) or {}
                lines.append(
                    f"| {entry.name} | {meta.get('source', '(unknown)')} | "
                    f"{_entry_bytes(entry)} |"
                )
        else:
            lines.append("No entries are cached yet.")
    elif action == "stats":
        report.computed.append("cache:stats")
        total = artifacts.total_bytes(settings.cache_dir)
        status = contracts.self_check()
        lines += [
            "",
            f"total_bytes: {total} of cap {settings.cache_cap_bytes} bytes",
            f"entries: {len(entries)}",
            f"cap_bytes: {settings.cache_cap_bytes}",
            f"device: {settings.device}",
            "",
            "dependencies:",
            f"- ok: {status.ok}",
            f"- path: {status.path}",
            f"- detail: {status.detail}",
        ]
    else:
        report.computed.append("cache:clean")
        evicted = artifacts.evict(settings.cache_dir, settings.cache_cap_bytes)
        lines += [
            "",
            f"evicted {len(evicted)} entr(y/ies)",
            (
                "Evicted keys: " + ", ".join(evicted)
                if evicted
                else "Nothing was over the cap, so nothing was evicted."
            ),
        ]
    lines += ["", report.status()]
    return "\n".join(lines)
