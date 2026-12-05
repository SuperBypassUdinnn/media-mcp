"""Single-flight transcription lock management for media-mcp.

Purpose:
    Serializes heavy transcription jobs across worker processes using an
    advisory ``fcntl.flock`` file lock plus a holder metadata sidecar.

Data & Logic Flow:
    ``Settings`` -> ``acquire_transcribe_lock`` -> ``release_transcribe_lock``.

Key Components:
    - ``acquire_transcribe_lock`` / ``release_transcribe_lock``
"""

from __future__ import annotations

import fcntl
import json
import os
import threading
import time
from pathlib import Path

from media.media import MediaError
from media.server_config import _JOB_POLL_SECONDS, Settings

_LOCK_POLL_SECONDS = 0.25
_LOCK_NAME = "transcribe.lock"
_HOLDER_NAME = "transcribe.lock.holder"
_HELD_LOCKS: dict[str, int] = {}


def _lock_paths(settings: Settings) -> tuple[Path, Path]:
    locks = settings.cache_dir / "locks"
    return locks / _LOCK_NAME, locks / _HOLDER_NAME


def _read_holder(holder_path: Path) -> str:
    """Describe the holder recorded in the sidecar file, or say it is unknown."""
    try:
        data = json.loads(holder_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return "holder unknown"
    if not isinstance(data, dict):
        return "holder unknown"
    parts = []
    if "pid" in data:
        parts.append(f"pid {data['pid']}")
    if data.get("source"):
        parts.append(f"source {data['source']}")
    if data.get("started"):
        parts.append(f"since {data['started']}")
    return ", ".join(parts) if parts else "holder unknown"


def acquire_transcribe_lock(
    settings: Settings,
    source: str,
    queue: str,
    cancel: threading.Event | None = None,
    timeout_seconds: int | None = None,
) -> str | None:
    """Take the exclusive transcription lock, reporting who held it.

    `queue="fail"` returns immediately with the holder's identity when the
    lock is taken; `queue="wait"` reports the same facts and then waits, and
    its return value is a note naming the holder and the wait, which the
    caller states in its response. The lock is an exclusive `flock` on
    `<cache>/locks/transcribe.lock` with a JSON sidecar naming the holder, so
    a second process can explain the wait instead of guessing. A `cancel`
    event (or the deadline) interrupts a wait and raises `MediaError`.
    """
    lock_path, holder_path = _lock_paths(settings)
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    limit = (
        settings.call_timeout_seconds if timeout_seconds is None else timeout_seconds
    )
    deadline = time.monotonic() + max(1, int(limit))
    descriptor = os.open(lock_path, os.O_RDWR | os.O_CREAT, 0o644)
    waited = False
    held_by = "holder unknown"
    try:
        while True:
            try:
                fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except OSError:
                held_by = _read_holder(holder_path)
                if queue == "fail":
                    raise MediaError(
                        f"transcription is busy: another job holds "
                        f"{lock_path.name} ({held_by}); queue='fail' returns "
                        "immediately instead of waiting"
                    ) from None
                waited = True
                if cancel is not None and cancel.is_set():
                    raise MediaError(
                        f"cancelled while waiting for {lock_path.name} ({held_by})"
                    ) from None
                if time.monotonic() >= deadline:
                    raise MediaError(
                        f"timed out waiting for {lock_path.name} ({held_by})"
                    ) from None
                time.sleep(_JOB_POLL_SECONDS)
        _HELD_LOCKS[str(lock_path)] = descriptor
        _write_holder(
            holder_path,
            {"pid": os.getpid(), "source": source, "started": round(time.time(), 3)},
        )
    except BaseException:
        os.close(descriptor)
        raise
    if not waited:
        return None
    return f"waited for {lock_path.name}; it was held by {held_by}, then handed over"


def release_transcribe_lock(settings: Settings) -> None:
    """Release a lock this process holds; a no-op when it holds none."""
    lock_path, holder_path = _lock_paths(settings)
    descriptor = _HELD_LOCKS.pop(str(lock_path), None)
    if descriptor is None:
        return
    try:
        fcntl.flock(descriptor, fcntl.LOCK_UN)
    finally:
        os.close(descriptor)
        holder_path.unlink(missing_ok=True)


def _write_holder(holder_path: Path, payload: dict[str, object]) -> None:
    holder_path.write_text(json.dumps(payload, sort_keys=True) + "\n", encoding="utf-8")


# ---------------------------------------------------------------------------
