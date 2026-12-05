"""MCP tool workers for rhythm beats, music/mix analysis, and A/V sync.

Purpose:
    Implements the worker bodies behind ``media_beats``, ``media_music``,
    and ``media_avsync``.

Data & Logic Flow:
    Media/audio source -> ``detect_beats`` / ``detect_music`` / ``mix_score_music``
    / ``vocal_analysis`` / ``align_cuts_to_onsets`` -> JSON artifacts & Markdown.

Key Components:
    - ``_beats_work`` / ``_music_work`` / ``_ensure_scenes_only`` / ``_avsync_work``
"""

from __future__ import annotations

import json
import os
import sys as _sys
import threading
from pathlib import Path

from media import artifacts, contracts, media
from media.media import MediaError
from media.server_cache import (
    _ensure_probe,
    _entry_for,
    _read_json,
    _record_entry,
    _record_identity_note,
    _write_json,
)
from media.server_config import (
    Settings,
    _Report,
)
from media.server_pipeline import _empty_dir
from media.server_work_iqa import _band_character

_RHYTHM_WRAPPER = Path(__file__).resolve().parent.parent / "rhythm" / "rhythm.sh"
_MUSIC_WRAPPER = Path(__file__).resolve().parent.parent / "rhythm" / "music.sh"


def _srv_mod():
    return _sys.modules.get("media.server")


def _s_get(name: str, default):
    mod = _srv_mod()
    return getattr(mod, name, default) if mod is not None else default


def _beats_work(
    settings: Settings, source: str, identity: str, cancel: threading.Event
) -> str:
    """Run rhythm detection, write beats.json, and render the summary."""
    report = _Report()
    resolved, path, entry, identity_note = _s_get("_entry_for", _entry_for)(
        settings, source, identity, report
    )
    _record_identity_note(report, identity_note)
    wrapper = Path(os.environ.get("MEDIA_RHYTHM_BIN") or _RHYTHM_WRAPPER)
    result = media.detect_beats(path, wrapper=wrapper, scratch_dir=entry, cancel=cancel)
    if result.degraded:
        report.skipped["librosa"] = (
            "rhythm virtualenv unavailable; the pure-numpy baseline ran "
            "(weaker beat tracking). Build it with rhythm/setup.sh."
        )
    else:
        report.computed.append("rhythm engine: librosa (rhythm/.venv)")
    _write_json(
        entry / "beats.json",
        {
            "engine": result.engine,
            "degraded": result.degraded,
            "duration": result.duration,
            "tempo": result.tempo,
            "beats": list(result.beats),
            "onsets": list(result.onsets),
            "confidence": result.confidence,
            "beat_details": [
                {
                    "t": d.t,
                    "strength": d.strength,
                    "band": d.band,
                    "is_downbeat": d.is_downbeat,
                    "bar_index": d.bar_index,
                    "beat_in_bar": d.beat_in_bar,
                    "phrase_energy": d.phrase_energy,
                }
                for d in result.beat_details
            ],
            "source": resolved.source,
        },
    )
    _record_entry(entry, resolved)
    preview = ", ".join(f"{b:.3f}" for b in result.beats[:8])
    onset_preview = ", ".join(f"{o:.3f}" for o in result.onsets[:8])
    lines = [
        "# media_beats",
        "",
        f"Source: {resolved.source}",
        f"Identity: {resolved.kind} {resolved.key}",
        (
            f"Engine: {result.engine}"
            + (" (degraded pure-numpy fallback)" if result.degraded else "")
        ),
        (
            f"Tempo: {result.tempo:.1f} BPM"
            if result.tempo is not None
            else "Tempo: none detected"
        ),
        (
            f"Onsets ({len(result.onsets)}): {onset_preview}"
            + (" ..." if len(result.onsets) > 8 else "")
            if result.onsets
            else "Onsets: none"
        ),
        (
            f"Beat grid ({len(result.beats)}): {preview}"
            + (" ..." if len(result.beats) > 8 else "")
            if result.beats
            else "Beat grid: none"
        ),
        (
            f"Confidence: {result.confidence} (share of beats with an onset "
            "within 70 ms)"
            if result.confidence is not None
            else "Confidence: not measurable (no beats or no onsets)"
        ),
        (
            f"Downbeats: {sum(1 for d in result.beat_details if d.is_downbeat)}"
            if result.beat_details
            else "Downbeats: 0"
        ),
        (
            f"Character: {_band_character(result.beat_details)}"
            if result.beat_details
            else "Character: no beats"
        ),
        "",
        f"Artifact: {entry / 'beats.json'}",
        (
            "Use media_frames(at='beats') to rasterize frames on this grid; "
            "it reads the cached beats.json."
        ),
        "",
        report.status(),
    ]
    return "\n".join(lines)


def _music_work(
    settings: Settings,
    source: str,
    sfx_manifest: str | None,
    with_vocals: bool,
    identity: str,
    cancel: threading.Event,
) -> str:
    """Run music detection, write music.json, and render the summary."""
    report = _Report()
    resolved, path, entry, identity_note = _s_get("_entry_for", _entry_for)(
        settings, source, identity, report
    )
    _record_identity_note(report, identity_note)
    if sfx_manifest is not None:
        manifest_path = Path(sfx_manifest)
        if not manifest_path.is_file():
            raise MediaError(f"sfx manifest not found: {sfx_manifest!r}")
        try:
            manifest_text = manifest_path.read_text(encoding="utf-8")
        except OSError as err:
            raise MediaError(
                f"sfx manifest {sfx_manifest!r} could not be read: {err}"
            ) from err
        try:
            json.loads(manifest_text)
        except ValueError as err:
            raise MediaError(
                f"sfx manifest {sfx_manifest!r} is not valid JSON: {err}"
            ) from err
    wrapper = Path(os.environ.get("MEDIA_MUSIC_BIN") or _MUSIC_WRAPPER)
    result = media.detect_music(path, wrapper=wrapper, scratch_dir=entry, cancel=cancel)
    if result.degraded:
        report.skipped["librosa"] = (
            "rhythm virtualenv unavailable; the pure-numpy baseline ran "
            "(weaker key detection). Build it with rhythm/setup.sh."
        )
    else:
        report.computed.append("music engine: librosa (rhythm/.venv)")
    payload = {
        "engine": result.engine,
        "degraded": result.degraded,
        "duration": result.duration,
        "key": result.key,
        "key_confidence": result.key_confidence,
        "mode": result.mode,
        "harmonic_ratio": result.harmonic_ratio,
        "transient_density": result.transient_density,
        "onset_density": result.onset_density,
        "flux": result.flux,
        "low_band_ratio": result.low_band_ratio,
        "mood_tags": list(result.mood_tags),
        "arrangement": [dict(section) for section in result.arrangement],
        "loopiness": result.loopiness,
        "source": resolved.source,
    }
    mix = None
    if sfx_manifest is not None:
        manifest = json.loads(manifest_text)
        mix = media.mix_score_music(
            result,
            manifest,
            path,
            scratch_dir=entry,
            cancel=cancel,
        )
        payload["sfx_density"] = mix["sfx_density"]
        payload["duck_pump_rate"] = mix["duck_pump_rate"]
        payload["key_clash_score"] = mix["key_clash_score"]
        payload["skipped_cues"] = mix["skipped_cues"]

    # --- Vocal ladder ------------------------------------------------------
    vocal = None
    if with_vocals:
        separate_bin = os.environ.get("MEDIA_SEPARATE_BIN")

        def _transcribe_backend(
            stem_path: Path,
        ) -> tuple[list[dict[str, object]], str | None]:
            """Transcribe the vocals stem through the existing transcribe backend."""
            out_dir = entry / "transcribe-stem"
            _empty_dir(out_dir)
            argv = contracts.build_argv(
                str(stem_path),
                out_dir,
                "tiny",
                0,
                "auto",
                "cpu",
                False,
                settings.call_timeout_seconds,
                condition_on_previous_text=False,
            )
            transcript_result = contracts.run_transcript(
                argv, settings.call_timeout_seconds, cancel
            )
            meta = transcript_result.meta or {}
            language = meta.get("language") if isinstance(meta, dict) else None
            return transcript_result.segments, language if isinstance(
                language, str
            ) else None

        vocal = media.vocal_analysis(
            path,
            separate_bin=separate_bin,
            scratch_dir=entry,
            cancel=cancel,
            transcript_backend=_transcribe_backend,
        )
        payload["vocal_presence"] = vocal["vocal_presence"]
        payload["vocal_type"] = vocal["vocal_type"]
        payload["vocal_timeline"] = vocal["vocal_timeline"]
        payload["transcript_sample"] = vocal["transcript_sample"]
        payload["language"] = vocal["language"]
        payload["vocal_instrumental_possible"] = vocal["vocal_instrumental_possible"]
        payload["degraded_rung"] = vocal["degraded_rung"]
    _write_json(entry / "music.json", payload)
    _record_entry(entry, resolved)
    if result.key is None:
        lines = [
            "# media_music",
            "",
            f"Source: {resolved.source}",
            f"Identity: {resolved.kind} {resolved.key if resolved.key is not None else 'none detected'}",
            (
                f"Engine: {result.engine}"
                + (" (degraded pure-numpy fallback)" if result.degraded else "")
            ),
            "Key: none detected (no tonal center)",
        ]
    else:
        confidence = (
            f" (confidence {result.key_confidence:.2f})"
            if result.key_confidence is not None
            else ""
        )
        lines = [
            "# media_music",
            "",
            f"Source: {resolved.source}",
            f"Identity: {resolved.kind} {resolved.key if resolved.key is not None else 'none detected'}",
            (
                f"Engine: {result.engine}"
                + (" (degraded pure-numpy fallback)" if result.degraded else "")
            ),
            f"Key: {result.key} ({result.mode if result.mode is not None else 'none detected'}){confidence}",
        ]
    ratio = result.harmonic_ratio
    if ratio > 0.55:
        interpretation = "harmonic-dominated: tonal, pitched content"
    elif ratio < 0.4:
        interpretation = "percussive-dominated: transients, little tonal content"
    else:
        interpretation = "mixed harmonic and percussive energy"
    lines += [
        f"Harmonic ratio: {ratio:.2f} ({interpretation})",
        (
            f"Transient density: {result.transient_density:.2f} "
            "note boundaries per second"
        ),
        (f"Onset density: {result.onset_density:.2f} onsets per second"),
    ]
    if result.mood_tags:
        lines.append(f"Character: {', '.join(result.mood_tags)}")
    else:
        lines.append("Character: no mood tags detected")
    if mix is not None:
        density_ok = mix["sfx_density"] <= 1.2
        pump_ok = mix["duck_pump_rate"] <= 2.0
        clash = mix["key_clash_score"]
        clash_ok = clash is None or clash <= 0.25
        lines.append("")
        lines.append("Mix gates:")
        lines.append(
            f"  sfx_density: {mix['sfx_density']:.3f} cues/s "
            f"({'PASS' if density_ok else 'FAIL'} <= 1.2)"
        )
        lines.append(
            f"  duck_pump_rate: {mix['duck_pump_rate']:.3f} pumps/s "
            f"({'PASS' if pump_ok else 'FAIL'} <= 2.0)"
        )
        clash_text = "n/a (no music key)" if clash is None else f"{clash:.3f}"
        lines.append(
            f"  key_clash_score: {clash_text} "
            f"({'PASS' if clash_ok else 'FAIL'} <= 0.25)"
        )
        if mix["skipped_cues"]:
            lines.append(f"  skipped_cues: {', '.join(mix['skipped_cues'])}")
    lines.append("")
    lines.append("Arrangement:")
    for section in result.arrangement:
        lines.append(
            "  {start} - {end}  {level}".format(
                start=artifacts.format_timestamp(section["start"]),
                end=artifacts.format_timestamp(section["end"]),
                level=section.get("level", "?"),
            )
        )
    if vocal is not None:
        lines.append("")
        lines.append(
            f"Vocals: {vocal['vocal_presence']:.3f} {vocal['vocal_type']} "
            f"({vocal['degraded_rung']})"
        )
        if vocal["vocal_timeline"]:
            preview = "; ".join(
                f"{artifacts.format_timestamp(start)}-{artifacts.format_timestamp(end)}"
                for start, end in vocal["vocal_timeline"][:4]
            )
            lines.append(f"Vocal timeline: {preview}")
        if vocal["transcript_sample"]:
            lines.append(
                f"Transcript sample: {vocal['transcript_sample']}"
                + (f" (language {vocal['language']})" if vocal["language"] else "")
            )
        if vocal["vocal_instrumental_possible"]:
            lines.append(
                "Note: high vocal presence but no confident speech; review as possible instrumental."
            )
    lines += [
        "",
        f"Artifact: {entry / 'music.json'}",
        "",
        report.status(),
    ]
    return "\n".join(lines)


def _ensure_scenes_only(
    entry: Path, path: Path, report: _Report
) -> list[media.SceneScore]:
    """Return scdet cuts, from `scenes.json` when cached, else one pass.

    Unlike `_ensure_scene_candidates`, this never builds ranked candidates
    (no frame hashing), so it stays inside media_avsync's zero-decode
    promise when the cache is warm; a cold cache pays exactly one scdet
    pass and merges the scenes into whatever `scenes.json` already holds.
    """
    scenes_path = entry / "scenes.json"
    data = _read_json(scenes_path)
    if isinstance(data, dict) and "scenes" in data:
        try:
            scenes = [
                media.SceneScore(float(item["timestamp"]), float(item["score"]))
                for item in data["scenes"]
            ]
        except (KeyError, TypeError, ValueError) as err:
            report.skipped["scenes.json"] = (
                f"cached scenes.json is unreadable ({err}); re-detecting"
            )
        else:
            report.cached.append("scenes.json")
            return scenes
    scenes = media.detect_scenes(path)
    report.computed.append("scenes")
    merged = dict(data) if isinstance(data, dict) else {}
    merged["scenes"] = [
        {"timestamp": scene.timestamp, "score": scene.score} for scene in scenes
    ]
    _write_json(scenes_path, merged)
    return scenes


def _avsync_work(
    settings: Settings,
    source: str,
    tolerance: float,
    identity: str,
    cancel: threading.Event,
    cuts: list[float] | None = None,
) -> str:
    report = _Report()
    resolved, path, entry, identity_note = _s_get("_entry_for", _entry_for)(
        settings, source, identity, report
    )
    _record_identity_note(report, identity_note)
    beats_path = entry / "beats.json"
    data = _read_json(beats_path)
    if not isinstance(data, dict) or "onsets" not in data:
        raise MediaError(
            f"media_avsync needs {beats_path} from a media_beats run; run "
            "media_beats on this source first (no implicit audio decode)"
        )
    report.cached.append("beats.json")
    probe_result = _ensure_probe(entry, path, report)
    offset = media.av_offset_seconds(probe_result)
    if cuts is not None:
        cut_times = [float(c) for c in cuts]
        report.skipped["scenes.json"] = "skipped; explicit cuts provided"
    else:
        cut_times = [
            scene.timestamp for scene in _ensure_scenes_only(entry, path, report)
        ]
        motion_data = _read_json(entry / "motion.json")
        if isinstance(motion_data, dict):
            starts = [
                float(event["start"])
                for event in motion_data.get("events") or []
                if event.get("kind") == "burst"
            ]
            # Burst starts whose own hard cut already sits within 0.25 s add no
            # new visual moment; keep one entry per visual event, preferring the
            # scdet timestamp when both saw it.
            known = set(cut_times)
            for start in starts:
                if all(abs(start - cut) > 0.25 for cut in known):
                    cut_times.append(start)
                    known.add(start)
            report.cached.append("motion.json bursts")
        else:
            report.skipped["motion.json"] = (
                "absent; alignment ran on scdet cuts only - run media_motion "
                "for burst starts to join the comparison"
            )
    onsets = [float(o) for o in data.get("onsets") or []]
    beats = [float(b) for b in data.get("beats") or []]
    result = media.align_cuts_to_onsets(
        cut_times,
        onsets,
        duration=probe_result.duration,
        offset=offset,
        tolerance=tolerance,
        beats=beats,
    )
    _write_json(
        entry / "sync.json",
        {
            "params": {"tolerance_s": tolerance, "offset_s": offset},
            "cuts": result.cuts,
            "onsets": result.onsets,
            "median_distance_s": result.median_distance_s,
            "p90_distance_s": result.p90_distance_s,
            "share_within_tolerance": result.share_within_tolerance,
            "baseline_share": result.baseline_share,
            "baseline_median_distance_s": result.baseline_median_distance_s,
            "enrichment_z": result.enrichment_z,
            "verdict": result.verdict,
            "beat_phase": result.beat_phase,
            "source": resolved.source,
        },
    )
    lines = [
        "# media_avsync",
        "",
        f"Source: {resolved.source}",
        f"Identity: {resolved.kind} {resolved.key}",
        (
            f"Inputs: {result.cuts} cuts x {result.onsets} onsets, "
            f"A/V offset {offset:+.3f}s, tolerance +-{tolerance}s"
        ),
        (
            f"Distances: median {result.median_distance_s}s, "
            f"p90 {result.p90_distance_s}s"
            if result.median_distance_s is not None
            else "Distances: nothing to compare"
        ),
    ]
    if result.baseline_median_distance_s is not None:
        z_suffix = (
            f" (enrichment z={result.enrichment_z:+.2f})"
            if result.enrichment_z is not None
            else ""
        )
        lines.append(f"Baseline median: {result.baseline_median_distance_s}s{z_suffix}")
    lines.extend(
        [
            (
                f"Share of cuts on an onset: {result.share_within_tolerance} "
                f"(chance baseline {result.baseline_share})"
                if result.share_within_tolerance is not None
                else "Share: nothing to compare"
            ),
            (
                f"Beat phase of cuts: {result.beat_phase} "
                "(0.0 or 1.0 means cuts land on beats)"
                if result.beat_phase is not None
                else "Beat phase: no usable beat grid"
            ),
            f"Verdict: {result.verdict}",
            "",
            f"Artifact: {entry / 'sync.json'}",
            (
                "Interpretation: 'synced' means the share of cuts within "
                "tolerance of an onset beats the shuffled baseline by a margin "
                "(or median distance enrichment beats a saturated >=0.80 "
                "baseline); 'unsynced' means it does not beat chance; "
                "'inconclusive' means too few cuts/onsets or an unenriched "
                "saturated baseline."
            ),
            "",
            report.status(),
        ]
    )
    return "\n".join(lines)
