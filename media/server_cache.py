"""Cache entry resolution, single-flight transcribe lock, and shared stage ensure helpers.

Purpose:
    Manages artifact cache directories, atomic JSON writes, URL/local ingest
    resolution, single-flight transcribe locking, and probe/scene/audio caching.

Data & Logic Flow:
    Source + ``Settings`` -> ``_entry_for`` -> ``_ensure_probe`` /
    ``_ensure_audio_events`` / ``_ensure_scene_candidates`` / ``_choose_tier``.

Key Components:
    - ``acquire_transcribe_lock`` / ``release_transcribe_lock``
    - ``_entry_for`` / ``_ensure_probe`` / ``_ensure_audio_events``
    - ``_ensure_scene_candidates`` / ``_choose_tier``
"""

from __future__ import annotations

import json
import os
import sys as _sys
import tempfile
import threading
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from media import artifacts, ingest, media
from media.media import MediaError
from media.server_config import (
    _IDENTITIES,
    MAX_EDGE_DEFAULT,
    Settings,
    _Report,
    _stamp,
    validate_choice,
)

_LOCK_POLL_SECONDS = 0.25
_LOCK_NAME = "transcribe.lock"
_HOLDER_NAME = "transcribe.lock.holder"
_HELD_LOCKS: dict[str, int] = {}
_META_LOCK = threading.Lock()


def _srv_mod():
    return _sys.modules.get("media.server")


def _s_get(name: str, default):
    mod = _srv_mod()
    return getattr(mod, name, default) if mod is not None else default


def _write_atomic_bytes(path: Path, payload: bytes) -> None:
    """Write `payload` to `path` atomically via a same-directory temp file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{path.stem}.", suffix=".tmp", dir=path.parent
    )
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(payload)
        os.replace(tmp_path, path)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise


def _read_json(path: Path) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def _write_json(path: Path, payload: Any) -> None:
    text = json.dumps(payload, indent=2, sort_keys=True) + "\n"
    _write_atomic_bytes(path, text.encode("utf-8"))


def _record_entry(entry: Path, identity: artifacts.Identity) -> None:
    """Write the entry's `meta.json`, keeping `created` and refreshing `last_used`."""
    with _META_LOCK:
        try:
            meta = artifacts.read_meta(entry)
        except (OSError, ValueError):
            meta = None
        meta = dict(meta) if isinstance(meta, dict) else {}
        now = time.time()
        meta["identity"] = identity.key
        meta["kind"] = identity.kind
        meta["source"] = identity.source
        meta.setdefault("created", now)
        meta["last_used"] = now
        _write_json(entry / "meta.json", meta)


def _evict_after_job(settings: Settings, entry: Path, report: _Report) -> None:
    """Enforce `MEDIA_CACHE_CAP` now that this job's artifacts are on disk.

    The design states the cap is enforced after each job and that eviction runs
    once the current job finishes, so an in-flight job is never evicted
    underneath itself: the entry this call just wrote is protected and every
    other entry is a candidate, oldest `last_used` first. When entries were
    removed the status block's `cache:` line carries the count, so a caller can
    see that the cache shrank without running `media_cache(action="clean")`.
    """
    evicted = artifacts.evict(
        settings.cache_dir, settings.cache_cap_bytes, protect=entry
    )
    if evicted:
        report.cached.append(f"evicted {len(evicted)}")


def _local_source_path(settings: Settings, source: str) -> Path:
    """Validate a local `source` and return the path every later stage reads.

    The scheme refusal, the `MEDIA_ALLOWED_READ_ROOTS` allowlist and the
    readable-file check all run here, before anything identifies, opens or
    hashes the file.
    """
    parsed = urlparse(source)
    if parsed.scheme and len(parsed.scheme) > 1:
        raise MediaError(
            f"unsupported source scheme {parsed.scheme!r} in {source!r}: only "
            "local paths and http/https URLs are accepted"
        )
    return media.validate_source(source, settings.allowed_read_roots)


def _download_source(
    settings: Settings, source: str, entry: Path, report: _Report
) -> Path:
    """Download an http/https `source` into `entry`'s `media/` directory.

    `media.ingest` applies the private-range guard (again, after the caller's
    pre-flight check) and the byte and duration caps; the download or cache hit
    is folded into `report`, so every tool that takes a source states it in the
    same status block.
    """
    ingested = _s_get("ingest", ingest).ingest_url(
        source,
        entry,
        max_bytes=settings.max_source_bytes,
        max_seconds=settings.max_source_seconds,
        allow_private=settings.allow_private_urls,
        timeout_seconds=settings.call_timeout_seconds,
    )
    _record_ingest(report, ingested)
    return ingested.path


def _identity_for(source: str, identity: str) -> artifacts.Identity:
    """Resolve a source to its content identity, converting failures."""
    try:
        return artifacts.resolve_source(source, identity)
    except (FileNotFoundError, ValueError) as err:
        raise MediaError(f"could not identify source {source}: {err}") from err


def _record_ingest(
    report: _Report, ingested: _s_get("ingest", ingest).IngestedSource
) -> None:
    """State the URL download, or the cache hit that replaced it.

    A first download is work this call computed and names the new
    `media/<file>`; a reused one is a cache hit under the same name. When the
    child left stderr behind, its last line travels with the download, so a
    yt-dlp warning is visible without a second run.
    """
    name = f"media/{ingested.path.name}"
    if ingested.from_cache:
        report.cached.append(name)
        return
    note = f"download {name} ({ingested.bytes} bytes)"
    tail = ingested.stderr_tail.splitlines()
    if tail:
        note += f"; yt-dlp stderr: {tail[-1]}"
    report.computed.append(note)


def _entry_for(
    settings: Settings, source: str, identity: str, report: _Report
) -> tuple[artifacts.Identity, Path, Path, str | None]:
    """Resolve a source to its identity, local path, and cache entry.

    Order matters here, and tests assert it: a local path is validated (scheme
    refusal, allowlist, readability) *before* it is identified, so a refused
    path is never opened and never creates a cache entry; an http/https URL that
    is *not* already cached is guarded against private targets *before* its
    entry directory exists, while a URL that already holds a completed download
    is served without any network access (not even a DNS lookup), which is the
    cache promise a hit makes. A URL's identity is the URL itself. The fourth
    value is a note stating that an older entry for the same source with a
    different key was not reused, and why. Design section 12 requires that
    sentence whenever a source resolves to a new entry, so the detection lives
    here, at the one place every entry resolution passes through, and every tool
    body surfaces the note in its status block. `report` receives the URL
    download (or cache hit).
    """
    identity = validate_choice(identity, "sampled", _IDENTITIES, "identity")
    if _s_get("ingest", ingest).is_url(source):
        resolved = _identity_for(source, identity)
        entry = artifacts.entry_path(resolved, settings.cache_dir)
        # `cached_download` names an unreadable entry as a MediaError, which
        # `/guarded` turns into an actionable tool error.
        if _s_get("ingest", ingest).cached_download(entry) is None:
            _s_get("ingest", ingest).check_target_allowed(
                source, settings.allow_private_urls
            )
            entry = artifacts.entry_dir(resolved, settings.cache_dir)
        path = _download_source(settings, source, entry, report)
    else:
        path = _local_source_path(settings, source)
        resolved = _identity_for(str(path), identity)
        entry = artifacts.entry_dir(resolved, settings.cache_dir)
    return resolved, path, entry, _previous_entry_note(settings, entry, resolved)


def _previous_entry_note(
    settings: Settings, entry: Path, resolved: artifacts.Identity
) -> str | None:
    """Name an older entry for the same source that was not reused, or `None`.

    Only a genuinely new entry is examined: an entry that already holds a
    readable `meta.json` is this identity's own cache hit, and rescanning for a
    previous entry on every cache hit would be work with no change to report.
    Otherwise the cache is scanned for an entry whose recorded `source` (the
    resolved path it was created from) matches and whose identity differs.
    """
    try:
        own_meta = artifacts.read_meta(entry)
    except (OSError, ValueError):
        own_meta = None
    if own_meta is not None:
        return None
    entries_root = settings.cache_dir / "entries"
    if not entries_root.is_dir():
        return None
    for child in sorted(entries_root.iterdir()):
        if child == entry or not child.is_dir():
            continue
        try:
            meta = artifacts.read_meta(child)
        except (OSError, ValueError):
            continue
        if not isinstance(meta, dict) or meta.get("source") != resolved.source:
            continue
        older_key = meta.get("identity")
        if older_key == resolved.key:
            continue
        older_kind = str(meta.get("kind") or "unknown")
        older_name = str(older_key) if older_key else child.name
        return (
            f"the previous entry {older_name} ({older_kind}) for this source was "
            f"not reused because the identity changed to {resolved.key} "
            f"({resolved.kind}); a changed file sample or a different requested "
            "identity mode are the reasons a key changes"
        )
    return None


def _record_identity_note(report: _Report, note: str | None) -> None:
    """Surface an identity-change note in the response's status block."""
    if note is not None:
        report.skipped["identity"] = note


def _ensure_probe(entry: Path, path: Path, report: _Report) -> media.ProbeResult:
    """Return the probe result, from `probe.json` when it is already cached."""
    probe_path = entry / "probe.json"
    data = _read_json(probe_path)
    if isinstance(data, dict):
        try:
            result = media.ProbeResult(**data)
        except TypeError as err:
            report.skipped["probe.json"] = (
                f"cached probe.json does not match the probe shape ({err}); re-probing"
            )
        else:
            report.cached.append("probe.json")
            return result
    result = media.probe(path)
    _write_json(probe_path, asdict(result))
    report.computed.append("probe")
    return result


def _ensure_audio_events(
    entry: Path, path: Path, report: _Report
) -> list[media.AudioEvent]:
    """Return the audio events, from `audio_events.json` when cached."""
    events_path = entry / "audio_events.json"
    data = _read_json(events_path)
    if isinstance(data, list):
        try:
            events = [
                media.AudioEvent(
                    timestamp=float(item["timestamp"]),
                    kind=str(item["kind"]),
                    detail=str(item["detail"]),
                )
                for item in data
            ]
        except (KeyError, TypeError, ValueError) as err:
            report.skipped["audio_events.json"] = (
                f"cached audio_events.json is unreadable ({err}); re-detecting"
            )
        else:
            report.cached.append("audio_events.json")
            return events
    events = media.detect_audio_events(path)
    _write_json(
        events_path,
        [
            {"timestamp": event.timestamp, "kind": event.kind, "detail": event.detail}
            for event in events
        ],
    )
    report.computed.append("audio")
    return events


def _hash_extractor(
    path: Path, crop: media.Box | None, max_edge: int, report: _Report
) -> Any:
    """Build the perceptual peek `sample_candidates` uses for dedup.

    A candidate whose frame cannot be sampled keeps a stable, unique digest
    instead of collapsing into its neighbours: a failure to look at a frame is
    stated in `skipped`, never silently merged away.
    """

    def extract(timestamp: float) -> int:
        try:
            return media.diff_hash(media.extract_frame(path, timestamp, crop, max_edge))
        except MediaError as err:
            report.skipped.setdefault(
                "frames",
                f"a candidate at {_stamp(timestamp)} could not be sampled ({err}); "
                "kept rather than merged",
            )
            return media.diff_hash_of(f"unsampled:{timestamp}".encode())

    return extract


def _ensure_scene_candidates(
    entry: Path,
    path: Path,
    result: media.ProbeResult,
    threshold: float,
    budget: int,
    report: _Report,
) -> tuple[list[media.SceneScore], list[media.Candidate], dict[str, int]]:
    """Return scenes, ranked candidates, and the budget accounting.

    Everything is cached in `scenes.json`: when that file carries a candidate
    list the whole scene/rank stage is reused, so the perceptual hashing of
    stage 2 is paid once per entry.
    """
    scenes_path = entry / "scenes.json"
    events = _ensure_audio_events(entry, path, report)
    data = _read_json(scenes_path)
    if isinstance(data, dict) and "scenes" in data and "candidates" in data:
        try:
            scenes = [
                media.SceneScore(float(item["timestamp"]), float(item["score"]))
                for item in data["scenes"]
            ]
            candidates = [
                media.Candidate(
                    float(item["timestamp"]), str(item["reason"]), float(item["score"])
                )
                for item in data["candidates"]
            ]
            accounting = {
                str(key): int(value)
                for key, value in dict(data.get("accounting") or {}).items()
            }
        except (KeyError, TypeError, ValueError) as err:
            report.skipped["scenes.json"] = (
                f"cached scenes.json is unreadable ({err}); re-detecting"
            )
        else:
            report.cached.append("scenes.json")
            return scenes, candidates, accounting

    if isinstance(data, dict) and "scenes" in data:
        try:
            scenes = [
                media.SceneScore(float(item["timestamp"]), float(item["score"]))
                for item in data["scenes"]
            ]
        except (KeyError, TypeError, ValueError):
            scenes = []
        else:
            report.cached.append("scenes.json")
    else:
        scenes = media.detect_scenes(path, threshold=threshold)
        report.computed.append("scenes")

    sampled = media.sample_candidates(
        scenes,
        result.duration,
        interval=media.interval,
        dedup_distance=media.dedup_distance,
        extract=_hash_extractor(path, None, MAX_EDGE_DEFAULT, report),
    )
    candidates, accounting = media.rank_candidates(sampled, events, budget=budget)
    _write_json(
        scenes_path,
        {
            "threshold": threshold,
            "duration": result.duration,
            "scenes": [
                {"timestamp": scene.timestamp, "score": scene.score} for scene in scenes
            ],
            "candidates": [
                {
                    "timestamp": candidate.timestamp,
                    "reason": candidate.reason,
                    "score": candidate.score,
                }
                for candidate in candidates
            ],
            "accounting": accounting,
        },
    )
    return scenes, candidates, accounting


# ---------------------------------------------------------------------------
# Transcription
# ---------------------------------------------------------------------------


def _choose_tier(
    settings: Settings, model: str | None, device: str | None
) -> tuple[str, str, str]:
    """Choose the model tier and device, stating any downgrade and its reason.

    An explicit `model` or `device` is honoured exactly, precheck or not. When
    both are left to the server, free VRAM is measured once: at or above
    `MEDIA_VRAM_FLOOR` the top tier is kept; below it the tier drops to
    `medium` on CPU, and the measured free MiB is part of the reason so the
    change is never silent. An unmeasurable driver is treated as below the
    floor, because guessing upward would risk the 4 GB card.
    """
    requested_model = model if isinstance(model, str) else ""
    requested_device = device if isinstance(device, str) else ""
    model_explicit = bool(requested_model) and requested_model != "auto"
    device_choice = requested_device or settings.device
    device_explicit = bool(device_choice) and device_choice != "auto"
    tier = requested_model if model_explicit else "large-v3-turbo"
    if model_explicit or device_explicit:
        return (
            tier,
            device_choice,
            (
                f"explicit choice (model={tier!r}, device={device_choice!r}); the "
                "VRAM precheck is bypassed"
            ),
        )
    free = media.free_vram_mib()
    if free is None:
        return (
            "medium",
            "cpu",
            (
                f"free VRAM is unmeasurable and the floor is {settings.vram_floor_mib} MiB; "
                "dropped to medium on CPU"
            ),
        )
    if free < settings.vram_floor_mib:
        return (
            "medium",
            "cpu",
            (
                f"free VRAM {free} MiB is below the {settings.vram_floor_mib} MiB floor; "
                "dropped to medium on CPU"
            ),
        )
    return (
        tier,
        "auto",
        (
            f"free VRAM {free} MiB is at or above the {settings.vram_floor_mib} MiB floor; "
            f"kept {tier}"
        ),
    )
