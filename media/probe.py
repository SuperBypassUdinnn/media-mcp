"""Media source validation, ffprobe metadata parsing, and host limits.

Purpose:
    Validates media paths/sizes/durations against configured safety caps and
    extracts ``ProbeResult`` metadata via ``ffprobe`` JSON output.

Data & Logic Flow:
    Source string -> ``validate_source`` -> ``probe`` -> ``ProbeResult`` +
    ``av_offset_seconds`` / ``source_limits`` / ``free_vram_mib``.

Key Components:
    - ``ProbeResult``: Video/audio stream, fps, duration, and A/V offset data.
    - ``validate_source`` / ``probe`` / ``source_limits`` / ``free_vram_mib``
"""

from __future__ import annotations

import json
import os
import sys as _sys
from dataclasses import dataclass, replace
from pathlib import Path

from media.proc import (
    MediaError,
    _as_float,
    _as_int,
    _is_relative_to,
    _ratio,
    run_child,
)

MEDIA_MAX_SOURCE_BYTES = 4 * 1024**3
MEDIA_MAX_SOURCE_SECONDS = 14400.0
_WARN_FRACTION = 0.5
_PROBE_TIMEOUT_SECONDS = 300
_VRAM_QUERY_TIMEOUT_SECONDS = 30


def _f_get(name: str, default):
    mod = _sys.modules.get("media.media")
    return getattr(mod, name, default) if mod is not None else default


@dataclass(frozen=True)
class ProbeResult:
    """What one source's metadata says, parsed tolerantly from ffprobe JSON.

    `duration` and `fps` are seconds and frames per second; missing or `N/A`
    values become `0.0` rather than a crash. `audio_offset` is
    `audio.start_time - video.start_time` in seconds: positive when the audio
    stream starts later than the video, zero when there is only one stream or
    the two start together. Frame and scene tools correct positions with
    `av_offset_seconds`.

    `container` is ffprobe's `format.format_name` verbatim (for example
    `mov,mp4,m4a,3gp,3g2,mj2`), `video_start_time`/`audio_start_time` carry
    each stream's own raw `start_time` and are `None` only when that stream is
    absent, and `audio_layout` is the audio stream's `channel_layout` or the
    fallback `<n> channels`, and `""` when there is no audio stream at all.
    The raw start times are kept beside the derived offset so a reader never
    has to guess one from the other.
    """

    duration: float
    width: int
    height: int
    fps: float
    video_codec: str
    audio_codec: str
    has_video: bool
    has_audio: bool
    audio_offset: float
    size_bytes: int
    container: str = ""
    video_start_time: float | None = None
    audio_start_time: float | None = None
    audio_layout: str = ""


def validate_source(source: str, allowed_roots: list[Path] | None = None) -> Path:
    """Validate `source` as a readable local file and return it as a `Path`.

    Raises `MediaError` with an actionable message naming the path and the
    reason for: a missing path, a directory instead of a file, a symlink whose
    resolution escapes `allowed_roots`, or an unreadable file. `allowed_roots`
    is checked against `realpath` resolution, so a link cannot smuggle a read
    from outside; `None` accepts any readable path, the deliberate
    single-user-workstation default. The source file is never modified.
    """
    path = Path(source).expanduser()
    if not path.exists():
        raise MediaError(f"source not found: {path}")
    if path.is_dir():
        raise MediaError(f"source is a directory, not a media file: {path}")
    resolved = path.resolve()
    if allowed_roots is not None:
        roots = sorted({root.expanduser().resolve() for root in allowed_roots})
        if not any(
            resolved == root or _is_relative_to(resolved, root) for root in roots
        ):
            allowed = ": ".join(str(root) for root in roots) if roots else "(none)"
            raise MediaError(
                f"source resolves outside the allowed roots: {resolved} "
                f"(allowed: {allowed})"
            )
    if not os.access(resolved, os.R_OK):
        raise MediaError(f"source file is not readable (permission denied): {resolved}")
    return path


def probe(path: Path) -> ProbeResult:
    """Run ffprobe on `path` and return its parsed `ProbeResult`.

    ffprobe runs as an argument list (`ffprobe -v error -print_format json
    -show_format -show_streams`) through the bounded runner, so a hung probe
    is stopped with its process group and never outlives the call; stderr is
    captured. A missing file, a directory, or any non-zero ffprobe exit raises
    `MediaError` naming the path and ending with the exit code and the captured
    stderr; a wrong extension or corrupt file is therefore a `MediaError`,
    never a traceback from JSON parsing.
    """
    path = Path(path)
    if not path.exists():
        raise MediaError(f"probe target not found: {path}")
    if path.is_dir():
        raise MediaError(f"probe target is a directory, not a media file: {path}")
    argv = [
        "ffprobe",
        "-v",
        "error",
        "-print_format",
        "json",
        "-show_format",
        "-show_streams",
        str(path),
    ]
    try:
        done = _f_get("run_child", run_child)(
            argv, timeout_seconds=_PROBE_TIMEOUT_SECONDS
        )
    except MediaError as err:
        raise MediaError(f"ffprobe could not read {path}: {err}") from err
    if done.returncode != 0:
        stderr = done.stderr.strip()
        raise MediaError(
            f"ffprobe could not read {path}: {stderr} (exit code {done.returncode})"
        )
    return _probe_result_from_json(done.stdout)


def av_offset_seconds(result: ProbeResult) -> float:
    """Return the audio-stream start offset against the video, in seconds.

    Non-zero when the audio and video streams' `start_time` differ: positive
    means the audio starts later than the video. Zero when there is only one
    stream. This is exactly what the brief's offset test observes for an
    `-itsoffset`-delayed audio stream, which ffprobe reports as an audio
    `start_time` while the video stays at zero.
    """
    return result.audio_offset


def with_duration(result: ProbeResult, seconds: float) -> ProbeResult:
    """Return a copy of `result` carrying `seconds` as its duration.

    A pure helper so limit tests can describe long sources without a 2-hour
    fixture on disk; the original result is untouched.
    """
    return replace(result, duration=seconds)


def source_limits(result: ProbeResult) -> dict[str, bool]:
    """Classify a result against the module's source limits.

    Returns `{"warn": bool, "refuse": bool}`. `refuse` is true when either the
    duration exceeds `MEDIA_MAX_SOURCE_SECONDS` or the size exceeds
    `MEDIA_MAX_SOURCE_BYTES`; `warn` is true when either exceeds half of its
    cap. A duration beyond the warning threshold is reported, never refused;
    only crossing a hard cap refuses.
    """
    seconds_refuse = result.duration > MEDIA_MAX_SOURCE_SECONDS
    seconds_warn = result.duration > MEDIA_MAX_SOURCE_SECONDS * _WARN_FRACTION
    bytes_refuse = result.size_bytes > MEDIA_MAX_SOURCE_BYTES
    bytes_warn = result.size_bytes > MEDIA_MAX_SOURCE_BYTES * _WARN_FRACTION
    return {
        "warn": seconds_warn or bytes_warn,
        "refuse": seconds_refuse or bytes_refuse,
    }


def free_vram_mib() -> int | None:
    """Return the largest free VRAM in MiB the driver reports, or None.

    `nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits` runs
    through the bounded runner, so a wedged driver cannot hold a tool call up.
    None means the measurement is unavailable and the caller must fall back
    rather than guess: the binary is absent, it exited non-zero, the run was
    stopped, or not one line parsed as an integer. With several GPUs the
    largest free figure is the one a tier choice can trust.
    """
    argv = ["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"]
    try:
        done = _f_get("run_child", run_child)(
            argv, timeout_seconds=_VRAM_QUERY_TIMEOUT_SECONDS
        )
    except MediaError:
        return None
    if done.returncode != 0:
        return None
    values: list[int] = []
    for line in done.stdout.splitlines():
        text = line.strip()
        if not text:
            continue
        try:
            values.append(int(text))
        except ValueError:
            continue
    return max(values) if values else None


def _probe_result_from_json(stdout: str) -> ProbeResult:
    """Parse ffprobe's JSON output into a `ProbeResult`, tolerantly.

    Timestamp strings arrive in the caller's project timestamp contract
    elsewhere; here every numeric field is parsed with `_as_float`/`_as_int`
    so a missing, `N/A`, or unmeasurable value decays to zero instead of
    raising. The duration prefers the format-level measure and falls back to
    the longest stream duration; widths and frame rates come from the first
    video stream, and the A/V offset is the audio stream's `start_time` minus
    the video stream's. The container name, each stream's raw `start_time`,
    and the audio channel layout are kept too, because the probe response
    promises them beside the offset.
    """
    try:
        data = json.loads(stdout)
    except ValueError as err:
        raise MediaError(f"ffprobe returned unparseable JSON: {err}") from err
    streams = data.get("streams", []) if isinstance(data, dict) else []
    fmt = data.get("format", {}) if isinstance(data, dict) else {}

    video = next(
        (s for s in streams if isinstance(s, dict) and s.get("codec_type") == "video"),
        None,
    )
    audio = next(
        (s for s in streams if isinstance(s, dict) and s.get("codec_type") == "audio"),
        None,
    )
    has_video = video is not None
    has_audio = audio is not None

    duration = _as_float(fmt.get("duration")) if isinstance(fmt, dict) else 0.0
    if duration == 0.0:
        stream_durations = [
            _as_float(s.get("duration")) for s in streams if isinstance(s, dict)
        ]
        duration = max(stream_durations, default=0.0)

    size_bytes = _as_int(fmt.get("size")) if isinstance(fmt, dict) else 0
    container = str(fmt.get("format_name") or "") if isinstance(fmt, dict) else ""

    width = _as_int(video.get("width")) if has_video else 0
    height = _as_int(video.get("height")) if has_video else 0
    if has_video:
        fps = _ratio(video.get("r_frame_rate")) or _ratio(video.get("avg_frame_rate"))
    else:
        fps = 0.0

    video_start = _as_float(video.get("start_time")) if has_video else None
    audio_start = _as_float(audio.get("start_time")) if has_audio else None
    video_offset = video_start if video_start is not None else 0.0
    audio_offset_value = audio_start if audio_start is not None else 0.0
    if has_video and has_audio:
        audio_offset = audio_offset_value - video_offset
    else:
        audio_offset = 0.0

    return ProbeResult(
        duration=duration,
        width=width,
        height=height,
        fps=fps,
        video_codec=_codec(video),
        audio_codec=_codec(audio),
        has_video=has_video,
        has_audio=has_audio,
        audio_offset=audio_offset,
        size_bytes=size_bytes,
        container=container,
        video_start_time=video_start,
        audio_start_time=audio_start,
        audio_layout=_audio_layout(audio),
    )


def _audio_layout(stream: dict[str, object] | None) -> str:
    """Return a stream's channel layout, its channel count, or `""`.

    ffprobe's `channel_layout` is the honest answer and is used verbatim; when
    a decoder omits it, the numeric `channels` is reported as
    `<n> channels`; when there is no audio stream (or neither field is
    usable) the answer is `""` rather than an invented layout name.
    """
    if stream is None:
        return ""
    layout = stream.get("channel_layout")
    if isinstance(layout, str) and layout.strip():
        return layout.strip()
    channels = _as_int(stream.get("channels"))
    if channels > 0:
        return f"{channels} channels"
    return ""


def _codec(stream: dict[str, object] | None) -> str:
    """Return a stream's codec name, or "" when the stream is absent.

    The codec name string comes straight from ffprobe's `codec_name`, which
    ffprobe validates before its output is parsed as JSON, never by parsing
    human-readable ffprobe text.
    """
    if not stream:
        return ""
    codec = stream.get("codec_name")
    return codec if isinstance(codec, str) else ""
