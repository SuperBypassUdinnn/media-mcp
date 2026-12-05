"""MCP tool workers for image quality, image sorting, and optical motion analysis.

Purpose:
    Implements the worker bodies behind ``media_image_quality``,
    ``media_image_sort``, and ``media_motion``.

Data & Logic Flow:
    Images / video source -> ``_image_stats`` + ``quality_tier`` or
    ``motion_curve`` / ``motion_events`` -> JSON artifacts & Markdown summary.

Key Components:
    - ``_quality_work`` / ``_sort_work`` / ``_motion_work`` / ``_band_character``
"""

from __future__ import annotations

import sys as _sys
import threading
import time
from dataclasses import asdict
from pathlib import Path

from media import artifacts, media
from media.media import _image_stats, quality_tier
from media.server_cache import (
    _entry_for,
    _record_entry,
    _record_identity_note,
    _write_json,
)
from media.server_config import Settings, _Report, validate_choice


def _srv_mod():
    return _sys.modules.get("media.server")


def _s_get(name: str, default):
    mod = _srv_mod()
    return getattr(mod, name, default) if mod is not None else default


def _quality_work(
    settings: Settings,
    source: str,
    identity: str,
    cancel: threading.Event,
    flag_poor: bool = False,
    profile: str = "photo",
) -> str:
    report = _Report()
    resolved, path, entry, identity_note = _s_get("_entry_for", _entry_for)(
        settings, source, identity, report
    )
    _record_identity_note(report, identity_note)
    metrics = _image_stats(path)
    tier = quality_tier(metrics, profile)
    _write_json(
        entry / "quality.json",
        {
            "metrics": metrics,
            "tier": tier,
            "profile": profile,
            "source": resolved.source,
        },
    )
    _record_entry(entry, resolved)
    lines = [
        "# media_image_quality",
        "",
        f"Source: {resolved.source}",
        f"Identity: {resolved.kind} {resolved.key}",
        f"Profile: {profile}",
        f"Quality tier: {tier}",
        "",
        f"Resolution: {metrics['width']}x{metrics['height']} ({metrics['resolution']:,} px)",
        f"Format: {metrics['format']}  Size: {metrics['size_bytes']:,} bytes",
        f"Blur score (Laplacian variance): {metrics['blur_score']}",
        f"Brightness (mean gray): {metrics['brightness']}",
        f"Contrast (gray std): {metrics['contrast']}",
        f"Channel means (BGR): {metrics['channels']}",
    ]
    if metrics.get("brisque_score") is not None:
        lines.append(f"BRISQUE score (lower is better): {metrics['brisque_score']}")
    resolved_profile = media.resolve_quality_profile(metrics, profile)
    interp = (
        (
            "Interpretation (ui/motion): blur below 60 is blurry (200+ crisp); "
            "brightness 10-250 supports dark/light UI surfaces; contrast std "
            "8-105 fits flat cards; natural-photo BRISQUE is excluded."
        )
        if resolved_profile in ("ui", "motion")
        else (
            "Interpretation: blur below 100 is likely out of focus; brightness "
            "below 40 or above 210 is extreme; contrast std below 25 or above "
            "75 is flat or harsh; BRISQUE below 25 is good, above 50 is poor. "
            "Overall tier is the worst of all metrics (worst wins)."
        )
    )
    lines += [
        "",
        interp,
    ]
    if flag_poor and tier == "poor":
        lines.append("FLAG: POOR")
    lines += [
        "",
        report.status(),
    ]
    return "\n".join(lines)


def _sort_work(
    settings: Settings,
    sources: list,
    by: str,
    order: str,
    min_quality: str | None,
    identity: str,
    cancel: threading.Event,
    output: str | None = None,
) -> str:
    """Rank a list of images by a quality metric, with optional filtering."""
    report = _Report()
    BY_ALLOWED = ("blur", "brightness", "contrast", "size", "resolution", "quality")
    by = validate_choice(by, "quality", BY_ALLOWED, "by")
    order = validate_choice(order, "desc", ("asc", "desc"), "order")
    TIER_ORDER = {"poor": 0, "fair": 1, "good": 2}
    min_tier = None
    if min_quality is not None:
        min_tier = validate_choice(
            min_quality, None, ("poor", "fair", "good"), "min_quality"
        )
        min_tier = TIER_ORDER[min_tier]

    results: list[dict[str, object]] = []
    for source in sources:
        resolved, path, _entry, note = _s_get("_entry_for", _entry_for)(
            settings, source, identity, report
        )
        _record_identity_note(report, note)
        metrics = _image_stats(path)
        tier = quality_tier(metrics)
        results.append(
            {
                "source": resolved.source,
                "key": resolved.key,
                "tier": tier,
                "tier_rank": TIER_ORDER[tier],
                "metrics": metrics,
            }
        )

    kept = [r for r in results if min_tier is None or r["tier_rank"] >= min_tier]
    if len(kept) < len(results):
        report.skipped["filter"] = (
            f"removed {len(results) - len(kept)} below min_quality={min_quality}"
        )

    if by == "quality":
        keyfn = lambda r: (r["tier_rank"], r["metrics"]["blur_score"])
    elif by == "blur":
        keyfn = lambda r: r["metrics"]["blur_score"]
    elif by == "brightness":
        keyfn = lambda r: r["metrics"]["brightness"]
    elif by == "contrast":
        keyfn = lambda r: r["metrics"]["contrast"]
    elif by == "size":
        keyfn = lambda r: r["metrics"]["size_bytes"]
    else:  # by == "resolution"
        keyfn = lambda r: r["metrics"]["resolution"]
    kept.sort(key=keyfn, reverse=(order == "desc"))

    # Write the ranking to a durable JSON file so the result survives
    # conversation compaction: `output` when given, otherwise a timestamped
    # file under <cache>/sorts/. The response names the path either way.
    kept_keys = {r["key"] for r in kept}
    payload = {
        "tool": "media_image_sort",
        "created": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "params": {"by": by, "order": order, "min_quality": min_quality},
        "kept": [dict(r, kept=True) for r in kept],
        "filtered": [dict(r, kept=False) for r in results if r["key"] not in kept_keys],
        "summary": {"total": len(results), "kept": len(kept)},
    }
    if output:
        artifact = Path(output).expanduser().resolve()
    else:
        sorts_dir = settings.cache_dir / "sorts"
        artifact = sorts_dir / f"image-sort-{time.strftime('%Y%m%d-%H%M%S')}.json"
        stem = artifact.stem
        counter = 1
        while artifact.exists():
            artifact = sorts_dir / f"{stem}-{counter}.json"
            counter += 1
    artifact.parent.mkdir(parents=True, exist_ok=True)
    _write_json(artifact, payload)

    lines = ["# media_image_sort", "", f"Sort: by={by} order={order}"]
    if min_quality:
        lines.append(f"Min quality: {min_quality}")
    lines.append(f"Kept: {len(kept)} of {len(results)}")
    lines.append("")
    for i, r in enumerate(kept, 1):
        m = r["metrics"]
        lines.append(
            f"{i}. {r['source']}  [{r['tier']}] "
            f"blur={m['blur_score']} brightness={m['brightness']} "
            f"contrast={m['contrast']} {m['width']}x{m['height']}"
        )
    lines += [
        "",
        f"Artifact: {artifact}",
        (
            "The full ranking (metrics per image, kept and filtered) is saved "
            "there; re-read it after any context compaction."
        ),
        "",
        report.status(),
    ]
    return "\n".join(lines)


def _motion_work(
    settings: Settings,
    source: str,
    analysis_fps: float,
    width: int,
    identity: str,
    cancel: threading.Event,
) -> str:
    """Compute the motion curve, derive events, and write the artifacts."""
    report = _Report()
    resolved, path, entry, identity_note = _s_get("_entry_for", _entry_for)(
        settings, source, identity, report
    )
    _record_identity_note(report, identity_note)
    points = media.motion_curve(
        path, analysis_fps=analysis_fps, width=width, scratch_dir=entry, cancel=cancel
    )
    if len(points) >= media._MOTION_MAX_FRAMES:
        report.capped.append(
            f"motion curve stopped at {media._MOTION_MAX_FRAMES} analysis "
            f"frames ({media._MOTION_MAX_FRAMES / analysis_fps:.0f}s); later "
            "content was not analyzed"
        )
    events = media.motion_events(points, analysis_fps=analysis_fps)
    report.computed.append(
        f"motion curve: {len(points)} frames at {analysis_fps} fps, width {width}"
    )
    diffs = [point.diff for point in points]
    distances = [point.hist_dist for point in points]
    color_diffs = [p.chroma_diff for p in points]
    p95_diffs = [p.p95_chroma for p in points]
    _write_json(
        entry / "motion.json",
        {
            "params": {"analysis_fps": analysis_fps, "width": width},
            "points": len(points),
            "summary": {
                "span_s": round(points[-1].t, 3) if points else 0.0,
                "peak_diff": round(max(diffs), 4) if diffs else 0.0,
                "mean_diff": round(sum(diffs) / len(diffs), 4) if diffs else 0.0,
                "color_peak": round(max(color_diffs), 4) if color_diffs else 0.0,
                "color_mean": (
                    round(sum(color_diffs) / len(color_diffs), 4)
                    if color_diffs
                    else 0.0
                ),
                "max_hist_dist": round(max(distances), 4) if distances else 0.0,
                "quiet_share": (
                    round(sum(1 for d in diffs if d <= 1.0) / len(diffs), 3)
                    if diffs
                    else 1.0
                ),
                "p95_chroma_peak": round(max(p95_diffs), 4) if p95_diffs else 0.0,
            },
            "events": [asdict(event) for event in events],
        },
    )
    tsv_path = entry / "motion-curve.tsv"
    tsv_path.write_text(
        "t\tdiff\thist_dist\tchroma_diff\tp95_chroma\n"
        + "".join(
            f"{p.t:.3f}\t{p.diff}\t{p.hist_dist}\t{p.chroma_diff}\t{p.p95_chroma}\n"
            for p in points
        ),
        encoding="utf-8",
    )
    _record_entry(entry, resolved)
    lines = [
        "# media_motion",
        "",
        f"Source: {resolved.source}",
        f"Identity: {resolved.kind} {resolved.key}",
        (
            f"Analysis: {len(points)} frames at {analysis_fps} fps, "
            f"width {width}, span "
            f"{artifacts.format_timestamp(points[0].t)}"
            f"-{artifacts.format_timestamp(points[-1].t)}"
        ),
        "",
    ]
    if events:
        lines.append(f"Events ({len(events)}):")
        for event in events:
            span = (
                artifacts.format_timestamp(event.start)
                if event.start == event.end
                else (
                    f"{artifacts.format_timestamp(event.start)}"
                    f"-{artifacts.format_timestamp(event.end)}"
                )
            )
            lines.append(f"- {event.kind:<10} {span}  {event.detail}")
    else:
        lines.append("Events: none under the default thresholds.")
    lines += [
        "",
        f"Artifacts: {entry / 'motion.json'}",
        f"           {tsv_path} (full curve)",
        (
            "Interpretation: bursts mark animation spans; holds are safe "
            "still points; transitions are gradual blends the hard-cut "
            "detector cannot see; keyframes are rest points inside bursts "
            "worth rasterizing with media_frames."
        ),
        "",
        report.status(),
    ]
    return "\n".join(lines)


_RHYTHM_WRAPPER = Path(__file__).resolve().parent.parent / "rhythm" / "rhythm.sh"


def _band_character(details: tuple[media.BeatDetail, ...]) -> str:
    """Band breakdown with a downbeat marker, e.g. ``8 low (downbeat), 12 mid, 16 high``."""
    counts: dict[str, int] = {}
    downbeat_bands: set[str] = set()
    for d in details:
        counts[d.band] = counts.get(d.band, 0) + 1
        if d.is_downbeat:
            downbeat_bands.add(d.band)
    parts = [
        f"{counts[band]} {band}" + (" (downbeat)" if band in downbeat_bands else "")
        for band in ("low", "mid", "high")
        if band in counts
    ]
    return ", ".join(parts)
