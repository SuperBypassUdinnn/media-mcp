"""MCP tool worker for image description.

Purpose:
    Implements the worker body behind ``media_describe``: per-image VLM
    captions via the vision/ runner (or env override ``MEDIA_VISION_BIN``),
    falling back to the deterministic rung when the engine is absent or
    broken, with corrupt images skipped and the batch capped.
"""

from __future__ import annotations

import json
import os
import sys as _sys
import threading
from pathlib import Path

from media import server_config
from media.describe import deterministic_description
from media.media import MediaError
from media.proc import run_child
from media.server_cache import (
    _entry_for,
    _record_entry,
    _record_identity_note,
    _write_json,
)
from media.server_config import Settings, _Report, validate_choice

_VISION_WRAPPER = Path(__file__).resolve().parent.parent / "vision" / "vision.sh"


def _srv_mod():
    return _sys.modules.get("media.server")


def _s_get(name: str, default):
    mod = _srv_mod()
    return getattr(mod, name, default) if mod is not None else default


def _describe_one(
    settings: Settings,
    path: Path,
    resolved,
    entry: Path,
    detail: str,
    cancel: threading.Event,
    report: _Report,
) -> dict[str, object]:
    """Describe one image, writing ``descriptions.json`` under its entry.

    Returns the per-image record. A corrupt image is skipped (a note is
    recorded and no artifact is written). A broken engine falls back to the
    deterministic rung and notes the degradation.
    """
    wrapper = Path(os.environ.get("MEDIA_VISION_BIN") or _VISION_WRAPPER)
    out_json = entry / "descriptions.json"

    record: dict[str, object] | None = None
    try:
        result = run_child(
            [str(wrapper), str(path), str(out_json), "--detail", detail],
            timeout_seconds=server_config.DESCRIBE_IMAGE_TIMEOUT_S,
            cancel=cancel,
        )
        if result.returncode == 0:
            data = json.loads(out_json.read_text(encoding="utf-8"))
            record = {
                "source": resolved.source,
                "key": resolved.key,
                "description": data["description"],
                "engine": f"vision/caption.py (model {data['model']})",
                "rung": data["rung"],
                "degraded": data["rung"] not in ("gpu", "cpu"),
                "detail": data.get("detail", detail),
                "elapsed_s": data.get("elapsed_s"),
            }
    except (MediaError, OSError, ValueError, KeyError, json.JSONDecodeError):
        record = None

    if record is None:
        # Broken or missing engine -> deterministic fallback.
        try:
            base = deterministic_description(path)
        except MediaError as err:
            report.skipped[resolved.source] = (
                f"could not decode image {resolved.source}: {err}"
            )
            return {
                "source": resolved.source,
                "key": resolved.key,
                "description": f"could not describe {resolved.source}",
                "engine": "deterministic",
                "rung": "deterministic",
                "degraded": True,
                "detail": detail,
            }
        base["key"] = resolved.key
        report.skipped["engine"] = (
            "vision engine unavailable; deterministic fallback used (degraded rung)"
        )
        record = dict(base)

    _write_json(out_json, record)
    _record_entry(entry, resolved)
    return record


def _describe_work(
    settings: Settings,
    sources: list,
    detail: str,
    identity: str,
    cancel: threading.Event,
) -> str:
    """Describe every source image, writing one descriptions.json per entry."""
    report = _Report()
    detail = validate_choice(
        detail,
        server_config.DESCRIBE_DETAIL_DEFAULT,
        server_config.DESCRIBE_DETAIL_CHOICES,
        "detail",
    )
    if not sources:
        raise MediaError("media_describe requires at least one source in `sources`")

    requested = len(sources)
    if requested > server_config.DESCRIBE_BATCH_CAP:
        sources = sources[: server_config.DESCRIBE_BATCH_CAP]
        report.capped.append(
            f"capped at {server_config.DESCRIBE_BATCH_CAP} images ({requested} requested)"
        )

    records: list[dict[str, object]] = []
    for source in sources:
        resolved, path, entry, note = _s_get("_entry_for", _entry_for)(
            settings, source, identity, report
        )
        _record_identity_note(report, note)
        records.append(
            _describe_one(settings, path, resolved, entry, detail, cancel, report)
        )

    lines = ["# media_describe", ""]
    for i, record in enumerate(records, 1):
        lines.append(f"{i}. {record['source']}")
        lines.append(f"   Description: {record['description']}")
        lines.append(f"   Engine: {record['engine']}  Rung: {record['rung']}")
        if record.get("elapsed_s") is not None:
            lines.append(f"   Elapsed: {record['elapsed_s']}s")
        if record.get("text_excerpt"):
            lines.append(f"   Text excerpt: {record['text_excerpt']}")
        lines.append("")
    lines.append(
        "Artifact: descriptions.json (one record per source, under each cache entry)"
    )
    lines.append("")
    lines.append(report.status())
    return "\n".join(lines)
