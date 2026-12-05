"""Core MCP tool workers for probe, manifest, and frame extraction.

Purpose:
    Implements the synchronous blocking worker bodies behind ``media_probe``,
    ``media_manifest``, and ``media_frames``.

Data & Logic Flow:
    Validated inputs -> ``_entry_for`` + ``_ensure_*`` / ``_visual_stage`` ->
    Markdown response (or list of ``TextContent`` / ``ImageContent`` blocks).

Key Components:
    - ``_probe_work`` / ``_manifest_work`` / ``_frames_work``
"""

from __future__ import annotations

import base64
import sys as _sys
import threading
from pathlib import Path

from mcp_types import ContentBlock, ImageContent, TextContent

from media import artifacts, media
from media.media import MediaError
from media.server_cache import (
    _ensure_audio_events,
    _ensure_probe,
    _ensure_scene_candidates,
    _entry_for,
    _evict_after_job,
    _read_json,
    _record_entry,
    _record_identity_note,
    _write_atomic_bytes,
)
from media.server_config import (
    _LOUDNESS_QUALIFICATION,
    _TILE_MODES,
    COUNT_CAP,
    COUNT_DEFAULT,
    FRAME_BUDGET_DEFAULT,
    INLINE_IMAGE_CAP,
    NUM_SPEAKERS_DEFAULT,
    PROFILES,
    SCENE_THRESHOLD_DEFAULT,
    Settings,
    _counted,
    _file_stamp,
    _Report,
    _stamp,
    _stream_start,
    _yes_no,
    validate_choice,
    validate_count,
    validate_crop,
    validate_fps,
    validate_window,
)
from media.server_pipeline import (
    _candidate_timestamps,
    _ensure_transcript,
    _refresh_timeline,
    _render_frame,
    _report_label_notes,
    _requested_timestamps,
    _require_video_stream,
    _resolve_crop_box,
    _visual_stage,
)


def _srv_mod():
    return _sys.modules.get("media.server")


def _s_get(name: str, default):
    mod = _srv_mod()
    return getattr(mod, name, default) if mod is not None else default


def _probe_work(
    settings: Settings, source: str, identity: str, cancel: threading.Event
) -> str:
    report = _Report()
    resolved, path, entry, identity_note = _s_get("_entry_for", _entry_for)(
        settings, source, identity, report
    )
    _record_identity_note(report, identity_note)
    result = _ensure_probe(entry, path, report)
    _record_entry(entry, resolved)

    offset = media.av_offset_seconds(result)
    lines = [
        "# media_probe",
        "",
        f"Source: {resolved.source}",
        f"Identity: {resolved.kind} {resolved.key}",
        "",
        f"Resolution: {result.width}x{result.height}",
        f"Duration: {_stamp(result.duration)} ({result.duration:.3f} s)",
        f"Frame rate: {result.fps:.3f} fps",
        f"Container: {result.container or '(unknown)'}",
        f"Video codec: {result.video_codec or '(none)'}",
        f"Audio codec: {result.audio_codec or '(none)'}",
        f"Audio layout: {result.audio_layout or '(none)'}",
        f"Streams: video={_yes_no(result.has_video)}, audio={_yes_no(result.has_audio)}",
        (
            "Stream start_time: "
            f"video={_stream_start(result.video_start_time)}, "
            f"audio={_stream_start(result.audio_start_time)} "
            f"(audio-video offset {offset:+.3f} s)"
        ),
        f"Source size: {result.size_bytes} bytes",
    ]
    if abs(offset) > 0.5:
        lines.append(
            f"WARNING: the audio and video start_time values differ by {offset:+.3f} s, "
            "so a timestamp is correlated to audio with that much error."
        )
    if result.size_bytes > settings.max_source_bytes:
        lines.append(
            f"WARNING: the source size {result.size_bytes} bytes exceeds the "
            f"{settings.max_source_bytes} byte cap."
        )
    if result.duration > settings.max_source_seconds:
        lines.append(
            f"WARNING: the source duration {result.duration:.3f} s exceeds the "
            f"{settings.max_source_seconds:g} s cap."
        )
    lines += [
        "",
        "Estimated processing cost per stage:",
        "- probe: light",
        "- scenes: light",
        "- audio: light",
        "- transcript: heavy",
        "- ocr: medium",
        "- frames: medium",
        "",
        report.status(),
    ]
    return "\n".join(lines)


def _manifest_work(
    settings: Settings,
    source: str,
    profile: str,
    scene_threshold: object,
    frame_budget: object,
    identity: str,
    cancel: threading.Event,
) -> str:
    profile = validate_choice(profile, "manifest", tuple(PROFILES), "profile")
    stages = PROFILES[profile]
    threshold = (
        float(scene_threshold)
        if scene_threshold is not None
        else SCENE_THRESHOLD_DEFAULT
    )
    budget = validate_count(frame_budget, FRAME_BUDGET_DEFAULT, COUNT_CAP)
    report = _Report()
    resolved, path, entry, identity_note = _s_get("_entry_for", _entry_for)(
        settings, source, identity, report
    )
    _record_identity_note(report, identity_note)
    result = _ensure_probe(entry, path, report)
    _record_entry(entry, resolved)
    scenes, candidates, accounting = _ensure_scene_candidates(
        entry, path, result, threshold, budget, report
    )
    reasons = ", ".join(
        f"{reason}={accounting.get(reason, 0)}"
        for reason in ("scene", "audio", "interval", "fill")
    )
    dropped_line = (
        f"{_counted(accounting.get('dropped', 0), 'candidate')} dropped by the budget "
        f"(by reason: {reasons})."
    )

    lines = [
        "# media_manifest",
        "",
        f"Source: {resolved.source}",
        f"Profile: {profile}",
        f"Identity: {resolved.kind} {resolved.key}",
        "",
        (
            f"Duration {_stamp(result.duration)} ({result.duration:.3f} s), "
            f"{result.width}x{result.height}, {result.fps:.3f} fps"
        ),
        "",
        "## Scene events",
        (
            f"{_counted(len(scenes), 'scene boundary candidate')} scored at or above "
            f"the threshold {threshold:g} in scdet's own units."
        ),
        (
            f"{_counted(len(candidates), 'frame candidate')} after fixed-interval "
            f"sampling and perceptual dedup; the frame budget is {budget}."
        ),
        dropped_line,
    ]
    if scenes:
        lines += ["", "| timestamp | score |", "| --- | --- |"]
        lines += [
            f"| {_stamp(scene.timestamp)} | {scene.score:.3f} |" for scene in scenes
        ]
    else:
        lines.append("No scene change reached the threshold.")

    events = _ensure_audio_events(entry, path, report)
    lines += ["", "## Audio events"]
    if events:
        lines += ["", "| timestamp | kind | detail |", "| --- | --- | --- |"]
        lines += [
            f"| {_stamp(event.timestamp)} | {event.kind} | {event.detail} |"
            for event in events
        ]
        if not any(event.kind == "loud" for event in events):
            lines += ["", _LOUDNESS_QUALIFICATION]
    else:
        lines.append("No audio events. " + _LOUDNESS_QUALIFICATION)

    offset = media.av_offset_seconds(result)
    lines += ["", "## Audio-video offset", f"{offset:+.3f} s"]
    if abs(offset) > 0.5:
        lines.append(
            "WARNING: frame-to-audio correlation carries this error; a reported "
            "timestamp is approximate."
        )

    if stages["frames"] and len(candidates) > budget:
        report.capped.append(
            f"frames: kept {budget} of {len(candidates)} candidates "
            f"(frame_budget={budget})"
        )
    if stages["ocr"]:
        report.capped.append(
            f"ocr: at most {COUNT_DEFAULT} timestamps per call (count cap {COUNT_CAP})"
        )
    if stages["transcript"]:
        report.capped.append("transcript: one heavy job at a time (single-flight lock)")

    if stages["transcript"]:
        segments, _meta, artifacts_paths, tier = _ensure_transcript(
            settings,
            entry,
            path,
            str(path),
            "auto",
            NUM_SPEAKERS_DEFAULT,
            "auto",
            None,
            "wait",
            report,
            cancel,
        )
        lines += ["", "## Transcript", f"Tier: {tier}"]
        if segments:
            lines += ["", "| start | speaker | text |", "| --- | --- | --- |"]
            lines += [
                "| {start} | {speaker} | {text} |".format(
                    start=_stamp(float(segment.get("start") or 0.0)),
                    speaker=segment.get("speaker") or "(unknown)",
                    text=str(segment.get("text", "")).replace("|", "\\|"),
                )
                for segment in segments
            ]
        else:
            lines.append("The pipeline returned no speech segments.")
        if artifacts_paths:
            lines.append(
                "Artifacts: "
                + ", ".join(
                    f"{key}={value}" for key, value in sorted(artifacts_paths.items())
                )
            )

    if stages["ocr"] or stages["frames"]:
        records = _visual_stage(
            entry,
            path,
            result,
            candidates,
            COUNT_DEFAULT,
            True,
            settings.frame_max_edge,
            6,
            "eng",
            report,
        )
        lines += ["", "## OCR and frames"]
        if records:
            lines += [
                f"[{_stamp(float(record['timestamp']))}] {record['frame']} | "
                f"{str(record['text']).strip() or '(no text)'}"
                for record in records
            ]
        else:
            lines.append("No frames were selected for OCR.")

    _refresh_timeline(entry, report)
    _evict_after_job(settings, entry, report)
    lines += ["", report.status()]
    return "\n".join(lines)


def _frames_work(
    settings: Settings,
    source: str,
    at: object,
    window: object,
    fps: object,
    count: object,
    tile: object,
    crop: object,
    labels: bool,
    image_inline: bool,
    max_edge: object,
    identity: str,
    cancel: threading.Event,
) -> str | list[ContentBlock]:
    # The pure validators run before the source is resolved, so an ambiguous
    # request reports the ambiguous parameter rather than a source problem.
    span = validate_window(at, window)
    count_value = validate_count(count)
    fps_value = validate_fps(fps)
    crop_spec = validate_crop(crop)
    report = _Report()
    resolved, path, entry, identity_note = _s_get("_entry_for", _entry_for)(
        settings, source, identity, report
    )
    _record_identity_note(report, identity_note)
    result = _ensure_probe(entry, path, report)
    _record_entry(entry, resolved)
    _require_video_stream(path, result, "no frame can be extracted")
    edge = int(max_edge) if max_edge is not None else settings.frame_max_edge

    if isinstance(at, str) and at.strip().lower() == "scenes":
        stamps = _candidate_timestamps(
            entry, path, result, SCENE_THRESHOLD_DEFAULT, count_value, report
        )[:count_value]
        default_tile = "sheet"
    elif isinstance(at, str) and at.strip().lower() == "beats":
        beats_path = entry / "beats.json"
        data = _read_json(beats_path)
        if not isinstance(data, dict) or not data.get("beats"):
            raise MediaError(
                f"at='beats' needs {beats_path} from a media_beats run; run "
                "media_beats on this source first (no implicit audio decode)"
            )
        report.cached.append("beats.json")
        stamps = [float(b) for b in data["beats"]][:count_value]
        default_tile = "sheet"
    elif isinstance(at, (list, tuple)):
        stamps = _requested_timestamps(
            at, span, fps_value, result.duration, count_value
        )
        if len(at) > count_value:
            report.capped.append(
                f"frames: {count_value} of {len(at)} requested timestamps "
                f"(count cap {COUNT_CAP})"
            )
        default_tile = "individual"
    else:
        stamps = _requested_timestamps(
            at, span, fps_value, result.duration, count_value
        )
        default_tile = "filmstrip" if span is not None else "individual"
    if not stamps:
        raise MediaError("no timestamps were selected to rasterize")

    mode = validate_choice(tile, default_tile, _TILE_MODES, "tile")
    start = stamps[0]
    stop = stamps[-1]
    if len(stamps) > 1:
        stop = min(result.duration, stop + (1.0 / max(1, fps_value)))
    box = _resolve_crop_box(crop_spec, result, path, start, stop, fps_value, report)
    font_ok = media.resolve_font() is not None
    if labels and not font_ok:
        report.skipped["labels"] = (
            "no usable font was found, so frames are returned unlabelled"
        )

    frames_dir = artifacts.stage_path(entry, "frames/")
    written: list[tuple[float, Path]] = []
    label_notes: list[str] = []
    label_flag = int(bool(labels))
    crop_tag = "" if box is None else f"_c{box.x}-{box.y}-{box.width}x{box.height}"
    with media._staging_dir("media-frames-", entry) as scratch:
        frame_scratch = Path(scratch)
        if mode == "individual":
            for timestamp in stamps:
                png = media.extract_frame(path, timestamp, box, edge)
                target = (
                    frames_dir
                    / f"{_file_stamp(timestamp)}_l{label_flag}_e{edge}{crop_tag}.png"
                )
                _write_atomic_bytes(
                    target,
                    _render_frame(
                        timestamp, png, labels, edge, frame_scratch, label_notes
                    ),
                )
                written.append((timestamp, target))
        else:
            pairs = [
                (timestamp, media.extract_frame(path, timestamp, box, edge))
                for timestamp in stamps
            ]
            if mode == "sheet":
                composite = media.render_sheet(
                    pairs, labels, edge, frame_scratch, label_notes
                )
            else:
                composite = media.render_filmstrip(
                    pairs, labels, edge, frame_scratch, label_notes
                )
            target = frames_dir / (
                f"{_file_stamp(stamps[0])}-{_file_stamp(stamps[-1])}"
                f"_{mode}_l{label_flag}_e{edge}{crop_tag}.png"
            )
            _write_atomic_bytes(target, composite)
            written.append((stamps[0], target))
    _report_label_notes(report, label_notes)
    report.computed.append("frames")
    if box is not None:
        report.extras.append(
            f"crop: x={box.x} y={box.y} width={box.width} height={box.height}"
        )

    lines = [
        "# media_frames",
        "",
        f"Source: {resolved.source}",
        f"Tile mode: {mode}",
        f"Timestamps: {len(stamps)}",
        "",
        f"Frames written ({'one file per timestamp' if mode == 'individual' else 'one composite'}):",
    ]
    if mode == "individual":
        for timestamp, target in written:
            lines.append(f"[{_stamp(timestamp)}] {target}")
    else:
        lines.append(f"[{_stamp(stamps[0])}..{_stamp(stamps[-1])}] {written[0][1]}")
    lines += [
        "",
        "Point the read tool at an absolute path above to view the image.",
    ]
    if labels and not font_ok:
        lines.append(
            "No usable font was found for tile labels, so the images are "
            "returned unlabelled."
        )
    inline: list[ContentBlock] = []
    if image_inline:
        present = [target for _timestamp, target in written if target.is_file()]
        notes: list[str] = []
        if len(present) < len(written):
            notes.append(
                f"{_counted(len(written) - len(present), 'PNG')} missing from disk"
            )
        for target in present[:INLINE_IMAGE_CAP]:
            try:
                payload = base64.b64encode(target.read_bytes()).decode("ascii")
            except OSError:
                notes.append(f"{target.name} could not be read")
                continue
            inline.append(
                ImageContent(type="image", data=payload, mime_type="image/png")
            )
        if notes:
            report.skipped["inline"] = (
                f"{'; '.join(notes)}; only the paths are returned"
            )
        if len(present) > INLINE_IMAGE_CAP:
            report.capped.append(
                f"inline: attached {len(inline)} of {len(present)} PNGs "
                f"(inline cap {INLINE_IMAGE_CAP})"
            )
        if inline:
            lines.append(
                f"Inline: {_counted(len(inline), 'PNG')} above are also attached "
                "to this response as image content."
            )
    _evict_after_job(settings, entry, report)
    lines += ["", report.status()]
    text = "\n".join(lines)
    if not inline:
        return text
    return [TextContent(type="text", text=text), *inline]
