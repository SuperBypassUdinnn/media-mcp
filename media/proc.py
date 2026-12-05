"""Bounded subprocess runner, error types, and numeric parsing helpers.

Purpose:
    Provides ``MediaError``, ``CompletedProcess``, and process-group-isolated
    ``run_child`` with stream caps and cancellation support, plus tolerant
    numeric/path formatting helpers.

Data & Logic Flow:
    argv -> ``run_child`` (new session/process group, bounded stdout/stderr
    readers, cancel/timeout poll) -> ``CompletedProcess``.

Key Components:
    - ``MediaError`` / ``CompletedProcess``
    - ``run_child`` / ``terminate_active_children``
    - ``_as_float`` / ``_as_int`` / ``_ratio`` / ``_plain_decimal``
"""

from __future__ import annotations

import codecs
import os
import signal
import subprocess
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO

_NOT_A_NUMBER = frozenset({"N/A", "NA", "MISSING", "?", "-", ""})
_STREAM_CAPTURE_LIMIT = 8 * 1024**2
_TRUNCATION_MARKER = "...[output truncated]..."
_KILL_GRACE_SECONDS = 2.0
_POLL_SECONDS = 0.05
_READ_CHUNK_BYTES = 64 * 1024
_ACTIVE_LOCK = threading.Lock()
_ACTIVE_CHILDREN: dict[int, subprocess.Popen[bytes]] = {}


class MediaError(RuntimeError):
    """The error type every media tool raises.

    When a subprocess produced a non-zero exit, the message always ends with
    the exit code and its captured stderr, so one error message is enough to
    diagnose a failed run without re-doing it by hand. stderr content alone is
    never treated as failure: this machine's ffmpeg tools print `Fontconfig`
    noise on stderr while succeeding, so only the exit code decides.
    """


@dataclass(frozen=True)
class CompletedProcess[PayloadT_co]:
    """What one child process did, immune to post-hoc mutation.

    Fields are the brief's exactly: `returncode` in the usual Popen sense,
    `stdout`/`stderr` as captured text (each capped at
    `_STREAM_CAPTURE_LIMIT` with the `_TRUNCATION_MARKER` appended once when
    a stream exceeded the cap), and the two stop flags. A deadline stop or a
    cancellation raises `MediaError` instead of returning — its message
    reports which signal finished the group — so `timed_out` is False in
    every returned result; `killed` is true only when SIGKILL escalation was
    needed, i.e. a descendant still holding the pipes after a normal exit.
    """

    returncode: int
    stdout: str
    stderr: str
    timed_out: bool
    killed: bool


def _register_active_child(process: subprocess.Popen) -> None:
    """Record a live child so `terminate_active_children` can find it."""
    with _ACTIVE_LOCK:
        _ACTIVE_CHILDREN[process.pid] = process


def _unregister_active_child(process: subprocess.Popen) -> None:
    """Forget a child that has exited; a repeated call is harmless."""
    with _ACTIVE_LOCK:
        _ACTIVE_CHILDREN.pop(process.pid, None)


def terminate_active_children(grace: float = 2.0) -> int:
    """Stop every live child's process group; return how many it stopped.

    SIGTERM goes to each live child's process group (the group every
    `run_child` child leads, so a grandchild that inherited it dies too), then
    each survivor gets `grace` seconds before SIGKILL; the direct child is
    reaped so no zombie is left behind. This never raises: a process that is
    already gone, a group that cannot be signalled, and an empty registry are
    all normal, and the return value is the number of children that were still
    live when the call began. `main` runs it in a `finally`, so stdin EOF,
    SIGTERM and SIGINT all end with it.
    """
    with _ACTIVE_LOCK:
        processes = list(_ACTIVE_CHILDREN.values())
    stopped = 0
    try:
        live = [process for process in processes if process.poll() is None]
        stopped = len(live)
        for process in live:
            _signal_group(process.pid, signal.SIGTERM)
        deadline = time.monotonic() + max(0.0, grace)
        for process in live:
            while process.poll() is None and time.monotonic() < deadline:
                time.sleep(_POLL_SECONDS)
        for process in live:
            if process.poll() is None:
                _signal_group(process.pid, signal.SIGKILL)
        for process in live:
            try:
                process.wait(timeout=_KILL_GRACE_SECONDS)
            except (subprocess.TimeoutExpired, OSError):
                continue
    except OSError:
        pass
    return stopped


def run_child(
    argv: list[str],
    timeout_seconds: int = 900,
    cancel: threading.Event | None = None,
    stdin_bytes: bytes | None = None,
) -> CompletedProcess[str]:
    """Run `argv` in its own process group and return its bounded output.

    The child starts with `start_new_session=True`, so it leads a fresh
    process group: killing the group takes the whole process tree down, not
    just the direct child, and an orphaned ffmpeg can never outlive the call
    that started it. When the deadline passes or `cancel` is set (whichever
    comes first), SIGTERM is sent to the group, the group gets a two-second
    grace period to exit, and SIGKILL lands on anything that survives. The
    error message names `argv`, the elapsed time, and which of the two
    signals finished the group (`SIGTERM was enough` or `SIGKILL was needed
    after the SIGTERM grace period`).

    stdout and stderr are captured separately as text, each capped at
    `_STREAM_CAPTURE_LIMIT` (8 MiB) with the `_TRUNCATION_MARKER` appended
    once past the cap; overflow is drained and discarded, not buffered, so a
    chatty child cannot exhaust memory. When `stdin_bytes` is given, the
    child reads that payload from a piped stdin closed after the last byte,
    and its stdout is decoded one byte per `latin-1` code point — a strict
    bijection, so a binary stdout stream (the diff-hash gray raster) is
    recoverable exactly with `stdout.encode("latin-1")` — while stderr stays
    UTF-8 with replacements for readable diagnostics; without `stdin_bytes`
    the capture behaves exactly as before. A non-zero exit code is data and
    is returned in `returncode`; this machine's ffmpeg
    tools print `Fontconfig` noise on stderr while succeeding, so only the
    exit code decides success. `MediaError` is raised for a stop (timeout or
    cancellation) and for a process that could not start at all — a missing
    error, naming the binary and the OS error. A live child is registered so
    `terminate_active_children` can stop its group if the server goes away
    while the call is in flight.
    """
    started = time.monotonic()
    try:
        if stdin_bytes is None:
            process = subprocess.Popen(
                argv,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                start_new_session=True,
            )
        else:
            process = subprocess.Popen(
                argv,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                start_new_session=True,
            )
    except (OSError, ValueError) as err:
        raise MediaError(f"could not start {argv[0]}: {err}; argv: {argv}") from err

    _register_active_child(process)
    try:
        return _collect_child(
            process, argv, timeout_seconds, cancel, stdin_bytes, started
        )
    finally:
        _unregister_active_child(process)


def _collect_child(
    process: subprocess.Popen[str],
    argv: list[str],
    timeout_seconds: int,
    cancel: threading.Event | None,
    stdin_bytes: bytes | None,
    started: float,
) -> CompletedProcess[str]:
    """Drain, bound, and reap one already-started child.

    The body of `run_child` after the process exists: the registry wrapper
    lives there, and everything that waits on the child lives here, so the
    process can never be forgotten while it is being drained or stopped.
    """
    if stdin_bytes is None:
        stdout_stream, stderr_stream = process.stdout, process.stderr
    else:
        stdout_stream = _TextPipe(process.stdout, codec="latin-1")
        stderr_stream = _TextPipe(process.stderr, codec="utf-8")
    writer = (
        _feed_stdin(process.stdin, stdin_bytes) if stdin_bytes is not None else None
    )

    stdout_chunks: list[str] = []
    stderr_chunks: list[str] = []
    readers = [
        thread
        for stream, sink in (
            (stdout_stream, stdout_chunks),
            (stderr_stream, stderr_chunks),
        )
        if (thread := _drain(stream, sink)) is not None
    ]

    deadline = started + timeout_seconds
    trigger = ""
    while process.poll() is None:
        if cancel is not None and cancel.is_set():
            trigger = "cancelled"
            break
        if time.monotonic() >= deadline:
            trigger = "timeout"
            break
        time.sleep(_POLL_SECONDS)

    killed = False
    if trigger:
        killed = _stop_group(process)

    # The stdin feed runs alongside the child's own consumption: once the
    # child exited or the group was stopped, a pipe that is still open was
    # abandoned, the writer's next write breaks, and it closes itself out.
    if writer is not None:
        writer.join(timeout=_KILL_GRACE_SECONDS)

    for reader in readers:
        reader.join(timeout=_KILL_GRACE_SECONDS)
    # A grandchild that inherited a pipe can hold its reader open past the
    # process's exit; force the group down so the call cannot hang and no
    # stray process outlives it. The escalation is recorded in `killed`.
    if any(reader.is_alive() for reader in readers):
        killed = True
        _signal_group(process.pid, signal.SIGKILL)
        for reader in readers:
            reader.join(timeout=_KILL_GRACE_SECONDS)

    stdout, stderr = "".join(stdout_chunks), "".join(stderr_chunks)
    if trigger == "timeout":
        elapsed = time.monotonic() - started
        raise MediaError(
            f"timeout: {argv[0]} was stopped after {elapsed:.1f}s "
            f"(limit {timeout_seconds}s; {_stop_report(killed)}); argv: {argv}; "
            f"captured stderr: {stderr.strip() or '(none)'}"
        )
    if trigger == "cancelled":
        elapsed = time.monotonic() - started
        raise MediaError(
            f"cancel: {argv[0]} was stopped after {elapsed:.1f}s, before its "
            f"timeout ({_stop_report(killed)}); argv: {argv}; captured stderr: "
            f"{stderr.strip() or '(none)'}"
        )
    return CompletedProcess(
        returncode=process.returncode or 0,
        stdout=stdout,
        stderr=stderr,
        timed_out=False,
        killed=killed,
    )


def _stop_report(killed: bool) -> str:
    """Name the signal that finished the group, for the stop error message.

    The observable half of the runner's `killed` flag: since a stop raises,
    the message reports whether SIGTERM alone sufficed or SIGKILL escalation
    was needed after the grace period.
    """
    if killed:
        return "SIGKILL was needed after the SIGTERM grace period"
    return "SIGTERM was enough"


def _stop_group(process: subprocess.Popen[str]) -> bool:
    """SIGTERM `process`'s group, grace-wait, SIGKILL whatever survives.

    Returns whether SIGKILL escalation was needed; that boolean feeds the
    runner's `killed` field. The group signal binds any grandchild that
    inherited the session, so no orphan survives `run_child`.
    """
    _signal_group(process.pid, signal.SIGTERM)
    try:
        process.wait(timeout=_KILL_GRACE_SECONDS)
        return False
    except subprocess.TimeoutExpired:
        pass
    _signal_group(process.pid, signal.SIGKILL)
    try:
        process.wait(timeout=_KILL_GRACE_SECONDS)
    except subprocess.TimeoutExpired:
        pass
    return True


def _signal_group(pid: int, sig: signal.Signals) -> None:
    """Signal `pid`'s process group, ignoring an already-gone group."""
    try:
        os.killpg(pid, sig)
    except ProcessLookupError:
        pass


def _drain(stream: object, sink: list[str]) -> threading.Thread | None:
    """Spawn a reader thread appending `stream` chunks into `sink`, capped.

    Returns the started daemon thread, or None when the stream is not a text
    pipe (not expected with the pipes `run_child` opens but harmless by
    construction). Once the limit is reached, chunks are drained and discarded
    so the child never blocks on a full pipe, and the truncation marker is
    appended exactly once per stream.
    """
    if stream is None:
        return None

    def _append_capped() -> None:
        grabbed = 0
        truncated = False
        for chunk in iter(lambda: stream.read(_READ_CHUNK_BYTES), ""):
            if truncated:
                continue
            if grabbed + len(chunk) > _STREAM_CAPTURE_LIMIT:
                room = _STREAM_CAPTURE_LIMIT - grabbed
                if room:
                    sink.append(chunk[:room])
                grabbed = _STREAM_CAPTURE_LIMIT
                sink.append(_TRUNCATION_MARKER)
                truncated = True
            else:
                sink.append(chunk)
                grabbed += len(chunk)
        stream.close()

    reader = threading.Thread(target=_append_capped, daemon=True)
    reader.start()
    return reader


class _TextPipe:
    """Read a binary pipe as text so the bounded drain treats both alike.

    `run_child`'s drain loop works in text, so a binary pipe (the stdin-fed
    path) is wrapped: every chunk decodes through an incremental decoder.
    With `latin-1` the decode is a strict per-byte bijection — every byte
    becomes one code point and `text.encode("latin-1")` returns the exact
    bytes — which is how a binary stdout stream survives the text-typed
    `CompletedProcess` untouched. With `utf-8`, invalid sequences decay into
    the replacement character instead of raising at a chunk boundary, which
    keeps diagnostics readable. The incremental decoder carries a partial
    multi-byte sequence across a chunk boundary instead of failing there.
    """

    def __init__(self, raw: BinaryIO, codec: str = "utf-8") -> None:
        self._raw = raw
        self._decoder = codecs.getincrementaldecoder(codec)()

    def read(self, size: int) -> str:
        """Return the next decoded text chunk, or "" at end of stream."""
        return (
            self._decoder.decode(raw_chunk)
            if (raw_chunk := self._raw.read(size))
            else ""
        )

    def close(self) -> None:
        """Close the underlying pipe; closing twice is harmless."""
        self._raw.close()


def _feed_stdin(pipe: BinaryIO | None, payload: bytes) -> threading.Thread | None:
    """Start a daemon thread writing `payload` to the child's stdin, closing it.

    A payload larger than the pipe buffer must be written off the caller's
    thread, or the child writing its stdout and the parent filling its stdin
    can deadlock each holding a full pipe. The thread is the caller's
    joinable handle, returned for the runner's shutdown bookkeeping. A child
    that died before consuming stdin makes the next write fail; a broken or
    already-closed pipe drains the error and closes.
    """
    if pipe is None:
        return None

    def _write_and_close() -> None:
        try:
            pipe.write(payload)
        except (BrokenPipeError, OSError, ValueError):
            pass
        finally:
            try:
                pipe.close()
            except (BrokenPipeError, OSError, ValueError):
                pass

    writer = threading.Thread(target=_write_and_close, daemon=True)
    writer.start()
    return writer


def _plain_decimal(value: float) -> str:
    """Format a number as plain decimal text for a filter argument.

    Always digits, never scientific notation, so `scdet=threshold=<this>`
    reads one number everywhere a locale could disagree with an exponent:
    10.0 renders as `10`, 0.05 as `0.05`, and a huge value stays a digit
    string instead of growing an `e`.
    """
    text = f"{value:.10f}".rstrip("0")
    return text.removesuffix(".")


def _is_relative_to(child: Path, root: Path) -> bool:
    """Containment check that also works on the oldest supported pathlib."""
    try:
        child.relative_to(root)
    except ValueError:
        return False
    return True


def _as_float(value: object, default: float = 0.0) -> float:
    """Coerce an ffprobe value to float; missing, `N/A`, or bad is `default`."""
    if isinstance(value, bool):
        return default
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, str):
        text = value.strip()
        if text in _NOT_A_NUMBER:
            return default
        try:
            return float(text)
        except ValueError:
            return default
    return default


def _as_int(value: object, default: int = 0) -> int:
    """Coerce an ffprobe value to int through `_as_float`."""
    return int(_as_float(value, float(default)))


def _ratio(value: object) -> float:
    """Coerce an ffprobe frame-rate string like `30000/1001` to float.

    `0/0`, which ffprobe emits for streams with no frame rate, and any
    unparseable form decay to `0.0` rather than crashing on a division by
    zero.
    """
    if not isinstance(value, str) or "/" not in value:
        return _as_float(value)
    numerator, _, denominator = value.partition("/")
    divisor = _as_float(denominator)
    if divisor == 0.0:
        return 0.0
    return _as_float(numerator) / divisor
