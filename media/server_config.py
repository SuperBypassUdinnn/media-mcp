"""Server configuration, input validation, status formatting, and guarded execution.

Purpose:
    Loads environment-backed ``Settings``, validates tool parameters, formats
    status blocks, and executes blocking work on bounded worker threads.

Data & Logic Flow:
    Env vars -> ``load_settings`` -> ``Settings``; work closures ->
    ``_guarded`` / ``_execute`` -> cancellable worker execution.

Key Components:
    - ``Settings`` / ``load_settings`` / ``_Report`` / ``status_block``
    - ``parse_timestamp`` / ``validate_*`` / ``_execute`` / ``_guarded``
"""

from __future__ import annotations

import os
import re
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import anyio
from mcp.server.mcpserver.exceptions import ToolError

from media import artifacts, media
from media.media import MediaError

_TIMESTAMP_PARTS = re.compile(
    r"^(?:(?P<hours>\d+):)?(?P<minutes>\d{1,2}):(?P<seconds>\d{1,2}(?:\.\d+)?)$"
)
_WINDOWS_PATH = re.compile(r"^[A-Za-z]:[/\\]")
_VALID_TIERS = ("tiny", "base", "small", "medium", "large-v3", "turbo")
_TILE_MODES = ("sheet", "filmstrip", "individual")
_QUEUE_MODES = ("wait", "fail")
_SEARCH_SCOPES = ("all", "transcript", "ocr")
_IDENTITIES = ("sampled", "strict")
_JOB_POLL_SECONDS = 0.05

# The shared parameter ceilings of the design document. `count` and `fps` and
# `k` are hard caps; `timeout` has a default and a ceiling. The frame budget
# shares `count`'s default and cap (8, hard cap 60): it bounds the ranked
# candidate list a manifest hands to the visual stages, never a
# rasterization (that is `count`'s own job).
COUNT_DEFAULT = 8
COUNT_CAP = 60
# `media_frames(image_inline=true)` attaches each returned PNG to the tool
# result as image content. The frame budget's own cap is 60, and inlining 60
# PNGs is not a defensible default, so the inline route is bounded here; when
# more frames exist than this, the first `INLINE_IMAGE_CAP` are attached and
# the status block reports the cap.
INLINE_IMAGE_CAP = 8
FPS_DEFAULT = 2
FPS_CAP = 30
K_DEFAULT = 8
K_CAP = 20
TIMEOUT_DEFAULT = 900
TIMEOUT_CEILING = 21600
FRAME_BUDGET_DEFAULT = 8
SCENE_THRESHOLD_DEFAULT = 10.0
# `media_transcript`'s declared defaults: two speakers and the pipeline's own
# `auto` language choice, so a plain call diarizes and lets the pipeline detect
# the language. The manifest's transcript stage runs the same defaults.
NUM_SPEAKERS_DEFAULT = 2
LANGUAGE_DEFAULT = "auto"

# The absolute silence gate and the relative loudness margin that
# `media.audio_events` applies by default. The manifest quotes both whenever the
# loud list is empty, so a reader never mistakes "no peak cleared the rule" for
# "nothing was loud" (finding R30).
_SILENCE_GATE_DB = -30.0
_LOUD_MARGIN_DB = media._LOUD_MARGIN_DB
_LOUDNESS_QUALIFICATION = (
    f"The loudness gate is {media._plain_decimal(_SILENCE_GATE_DB)} dB and a loud peak "
    f"must clear the file's own median frame level by "
    f"{media._plain_decimal(_LOUD_MARGIN_DB)} dB, so an empty loud list means no peak "
    "cleared that rule, not no loud moment."
)
MAX_EDGE_DEFAULT = 1600
CACHE_CAP_DEFAULT = 20 * 1024**3
MAX_SOURCE_BYTES_DEFAULT = 4 * 1024**3
MAX_SOURCE_SECONDS_DEFAULT = 14400.0
VRAM_FLOOR_DEFAULT = 2800

# ``media_describe``: batch cap, per-image timeout, and detail choices. The
# batch is caller-provided (no default applies); read through the module so
# tests can monkeypatch ``DESCRIBE_BATCH_CAP``.
DESCRIBE_BATCH_CAP = 32
DESCRIBE_IMAGE_TIMEOUT_S = 300
DESCRIBE_DETAIL_DEFAULT = "detailed"
DESCRIBE_DETAIL_CHOICES = ("brief", "detailed", "more_detailed")

# `profile` presets over the six pipeline stages. A profile is the only place
# heavy work is implied; every other tool runs exactly what its parameters ask
# for. Bridging `read`/`visual` caps into `full` is what "both capped" means.
_STAGES = ("probe", "scenes", "audio", "transcript", "ocr", "frames")
PROFILES: dict[str, dict[str, bool]] = {
    "manifest": {
        "probe": True,
        "scenes": True,
        "audio": True,
        "transcript": False,
        "ocr": False,
        "frames": False,
    },
    "read": {
        "probe": True,
        "scenes": True,
        "audio": True,
        "transcript": True,
        "ocr": False,
        "frames": False,
    },
    "visual": {
        "probe": True,
        "scenes": True,
        "audio": True,
        "transcript": False,
        "ocr": True,
        "frames": True,
    },
    "full": dict.fromkeys(_STAGES, True),
}

# The timestamp forms the tools accept. The result is always rendered back
# through `artifacts.format_timestamp`, so the project has exactly one
# timestamp spelling on the wire.
_STAMPED = re.compile(r"^(?:(\d+):)?(\d+):(\d+(?:\.\d+)?)$")

# The file-name stamp of a frame: the project timestamp with the separators
# replaced (`00:00:01.000` -> `000001-000`), so a `frames/` directory sorts in
# timeline order and needs no index.
_TILE_MODES = ("sheet", "filmstrip", "individual")
_QUEUE_MODES = ("wait", "fail")
_SEARCH_SCOPES = ("all", "transcript", "ocr")
_IDENTITIES = ("sampled", "strict")

# Worker-thread poll cadence, and how long a stop path may wait.
_JOB_POLL_SECONDS = 0.05

# The one lock that serializes heavy work, relative to the cache root.
_LOCK_NAME = "transcribe.lock"
_HOLDER_NAME = "transcribe.lock.holder"

# Open descriptors of held locks, keyed by resolved lock path, so the public
# `acquire_transcribe_lock` can return a note rather than a file object while
# still keeping the lock held for the caller.
_HELD_LOCKS: dict[str, int] = {}


@dataclass(frozen=True)
class Settings:
    """The environment, resolved once per call into plain values."""

    cache_dir: Path
    cache_cap_bytes: int
    device: str
    vram_floor_mib: int
    frame_max_edge: int
    max_source_bytes: int
    max_source_seconds: float
    allowed_read_roots: list[Path] | None
    call_timeout_seconds: int
    allow_private_urls: bool


_SIZE_UNITS = {
    "": 1,
    "b": 1,
    "kib": 1024,
    "mib": 1024**2,
    "gib": 1024**3,
    "tib": 1024**4,
    "kb": 1000,
    "mb": 1000**2,
    "gb": 1000**3,
    "tb": 1000**4,
}
_SIZE = re.compile(r"^(\d+(?:\.\d+)?)\s*([a-z]*)$")


def _parse_size(text: str) -> int:
    """Parse `20 GiB` / `1 GiB` / a plain byte count into an integer."""
    match = _SIZE.fullmatch(text.strip().lower())
    if match is None or match.group(2) not in _SIZE_UNITS:
        raise ValueError(f"not a size: {text!r}")
    return int(float(match.group(1)) * _SIZE_UNITS[match.group(2)])


def _env(name: str) -> str | None:
    value = os.environ.get(name)
    return value if value is not None and value.strip() else None


def _env_int(name: str, default: int) -> int:
    value = _env(name)
    if value is None:
        return default
    try:
        return int(float(value))
    except ValueError:
        return default


def _env_size(name: str, default: int) -> int:
    value = _env(name)
    if value is None:
        return default
    try:
        return _parse_size(value)
    except ValueError:
        return default


def _env_float(name: str, default: float) -> float:
    value = _env(name)
    if value is None:
        return default
    try:
        return float(value)
    except ValueError:
        return default


def _env_flag(name: str) -> bool:
    value = _env(name)
    return value is not None and value.strip().lower() in (
        "1",
        "true",
        "yes",
        "on",
    )


def _env_roots(name: str) -> list[Path] | None:
    value = _env(name)
    if value is None:
        return None
    roots = [Path(part).expanduser() for part in value.split(":") if part.strip()]
    return roots or None


def load_settings() -> Settings:
    """Read every `MEDIA_*` setting, each call, into a frozen `Settings`.

    A value that cannot be parsed falls back to the documented default rather
    than failing every tool call: one typo in a client configuration must not
    make the whole server unusable. The per-call timeout is clamped to
    `TIMEOUT_CEILING` so an over-eager environment value cannot ask for an
    unbounded child.
    """
    timeout = _env_int("MEDIA_CALL_TIMEOUT_SECONDS", TIMEOUT_DEFAULT)
    timeout = max(1, min(timeout, TIMEOUT_CEILING))
    allowed_roots = _env_roots("MEDIA_ALLOWED_READ_ROOTS")
    return Settings(
        cache_dir=Path(
            _env("MEDIA_CACHE_DIR") or Path.home() / ".cache" / "media-mcp"
        ).expanduser(),
        cache_cap_bytes=_env_size("MEDIA_CACHE_CAP", CACHE_CAP_DEFAULT),
        device=_env("MEDIA_DEVICE") or "auto",
        vram_floor_mib=_env_int("MEDIA_VRAM_FLOOR", VRAM_FLOOR_DEFAULT),
        frame_max_edge=_env_int("MEDIA_FRAME_MAX_EDGE", MAX_EDGE_DEFAULT),
        max_source_bytes=_env_size("MEDIA_MAX_SOURCE_BYTES", MAX_SOURCE_BYTES_DEFAULT),
        max_source_seconds=_env_float(
            "MEDIA_MAX_SOURCE_SECONDS", MAX_SOURCE_SECONDS_DEFAULT
        ),
        allowed_read_roots=allowed_roots,
        call_timeout_seconds=timeout,
        allow_private_urls=_env_flag("MEDIA_ALLOW_PRIVATE_URLS"),
    )


# ---------------------------------------------------------------------------
# Shared parameter semantics
# ---------------------------------------------------------------------------


def parse_timestamp(value: object) -> float:
    """Parse `HH:MM:SS.mmm`, `MM:SS`, or plain seconds into a float.

    Negative and unparseable values raise a `MediaError` naming the offending
    value, because a timestamp the caller cannot retype is unusable. The
    result is always a non-negative number of seconds in content time.
    """
    if isinstance(value, bool):
        raise MediaError(f"a boolean is not a timestamp: {value!r}")
    if isinstance(value, (int, float)):
        seconds = float(value)
    elif isinstance(value, str):
        text = value.strip()
        match = _STAMPED.fullmatch(text)
        if match is not None:
            hours, minutes, rest = match.groups()
            seconds = int(hours or 0) * 3600 + int(minutes) * 60 + float(rest)
        else:
            try:
                seconds = float(text)
            except ValueError:
                raise MediaError(
                    f"cannot parse {value!r} as a timestamp; use HH:MM:SS.mmm, "
                    "MM:SS, or a number of seconds"
                ) from None
    else:
        raise MediaError(f"cannot parse {value!r} as a timestamp")
    if seconds < 0:
        raise MediaError(f"a timestamp may not be negative: {value!r}")
    return seconds


def _stamp(seconds: float) -> str:
    """Render a timestamp with the project's one formatter."""
    return artifacts.format_timestamp(seconds)


def _file_stamp(seconds: float) -> str:
    """Render a file-name-safe stamp for the `frames/` directory."""
    return _stamp(seconds).replace(":", "").replace(".", "-")


def _counted(count: int, noun: str) -> str:
    """Write ``<count> <noun>`` with a real plural, so prose reads as English."""
    return f"{count} {noun}{'' if count == 1 else 's'}"


def _stream_start(seconds: float | None) -> str:
    """Render a stream's raw `start_time`, or `(absent)` when it has none."""
    return "(absent)" if seconds is None else f"{seconds:.3f} s"


def validate_count(
    value: object,
    default: int = COUNT_DEFAULT,
    cap: int = COUNT_CAP,
    name: str = "count",
) -> int:
    """Validate a whole-number parameter, naming it and the cap when refused.

    `name` lets a caller with its own bounded integer (the OCR `psm` range)
    reuse this check without the refusal naming the wrong parameter.
    """
    if value is None:
        return default
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise MediaError(
            f"{name} must be a whole number between 1 and {cap}, not {value!r}"
        )
    if float(value) != int(value):
        raise MediaError(
            f"{name} must be a whole number between 1 and {cap}, not {value!r}"
        )
    number = int(value)
    if number < 1 or number > cap:
        raise MediaError(f"{name} must be between 1 and {cap}, not {value!r}")
    return number


def validate_fps(value: object, default: int = FPS_DEFAULT, cap: int = FPS_CAP) -> int:
    """Validate a `window` sampling rate against its hard cap."""
    if value is None:
        return default
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise MediaError(
            f"fps must be a whole number between 1 and {cap}, not {value!r}"
        )
    if float(value) != int(value):
        raise MediaError(
            f"fps must be a whole number between 1 and {cap}, not {value!r}"
        )
    number = int(value)
    if number < 1 or number > cap:
        raise MediaError(f"fps must be between 1 and {cap}, not {value!r}")
    return number


def validate_k(value: object, default: int = K_DEFAULT, cap: int = K_CAP) -> int:
    """Validate a search `k` against its hard cap."""
    if value is None:
        return default
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise MediaError(f"k must be a whole number between 1 and {cap}, not {value!r}")
    if float(value) != int(value):
        raise MediaError(f"k must be a whole number between 1 and {cap}, not {value!r}")
    number = int(value)
    if number < 1 or number > cap:
        raise MediaError(f"k must be between 1 and {cap}, not {value!r}")
    return number


def validate_window(at: object, window: object) -> float | None:
    """Validate the `window` parameter against the shape of `at`.

    `window` is a span in seconds around a single timestamp. A window with a
    list of timestamps, with the literal `"scenes"`, or with no timestamp at
    all is an ambiguous request and it is refused rather than silently applied
    to the first element. Returns the span, or `None` when no window was
    requested.
    """
    if window is None:
        return None
    if isinstance(window, bool) or not isinstance(window, (int, float)):
        raise MediaError(f"window must be a number of seconds, not {window!r}")
    span = float(window)
    if span <= 0:
        raise MediaError(f"window must be a positive number of seconds, not {window!r}")
    if at is None or isinstance(at, (list, tuple)):
        raise MediaError(
            "window requires a single timestamp, so it cannot be combined with a "
            f"list of timestamps or with no timestamp (at={at!r})"
        )
    if isinstance(at, str) and at.strip().lower() in {"scenes", "beats"}:
        raise MediaError(
            "window requires a single timestamp, so it cannot be combined with "
            f"at='{at.strip().lower()}'"
        )
    return span


def validate_crop(spec: object) -> object:
    """Validate a `crop` request: `None`, `"auto"`, or a complete pixel box.

    Only this layer's integrality and completeness checks live here; fitting
    the box inside the measured frame happens against the real probe, so the
    rejection can quote the frame size the file actually has.
    """
    if spec is None or spec == "auto":
        return spec
    if not isinstance(spec, dict):
        raise MediaError(
            f"crop must be None, 'auto', or a box with x/y/width/height keys, not {spec!r}"
        )
    allowed = {"x", "y", "width", "height"}
    unknown = sorted(key for key in spec if key not in allowed)
    if unknown:
        raise MediaError(
            f"crop has unknown key(s) {', '.join(repr(key) for key in unknown)}; "
            "crop accepts only x, y, width, and height"
        )
    box: dict[str, int] = {}
    for key in ("x", "y", "width", "height"):
        if key not in spec:
            raise MediaError(
                f"crop is missing the required key {key!r} (crop needs all of "
                "x, y, width, and height)"
            )
        value = spec[key]
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise MediaError(f"crop key {key!r} must be a number, not {value!r}")
        if float(value) != int(value):
            raise MediaError(f"crop key {key!r} must be a whole number, not {value!r}")
        box[key] = int(value)
    if box["width"] <= 0:
        raise MediaError(f"crop width must be positive, not {box['width']}")
    if box["height"] <= 0:
        raise MediaError(f"crop height must be positive, not {box['height']}")
    if box["x"] < 0:
        raise MediaError(f"crop x must not be negative, not {box['x']}")
    if box["y"] < 0:
        raise MediaError(f"crop y must not be negative, not {box['y']}")
    return box


def validate_choice(
    value: object, default: str, allowed: tuple[str, ...], name: str
) -> str:
    """Validate a small enumerated parameter, naming the allowed values."""
    if value is None:
        return default
    if not isinstance(value, str) or value not in allowed:
        raise MediaError(f"{name} must be one of {', '.join(allowed)}, not {value!r}")
    return value


# ---------------------------------------------------------------------------
# State honesty
# ---------------------------------------------------------------------------


def status_block(
    computed: list[str],
    cached: list[str],
    capped: list[str],
    skipped: dict[str, str],
) -> str:
    """Render the four status lines appended to every tool response.

    The four labels are always present and always in this order, so the block
    is machine-readable free text: a reader (human or agent) can see what was
    computed, what was reused from cache, what was capped, and what was
    skipped with a reason. An empty group says `(none)` rather than vanishing;
    a capped or skipped stage is always stated, never silent.
    """
    return "\n".join(
        (
            _status_line("computed", computed),
            _status_line("cache", cached),
            _status_line("capped", capped),
            _status_line("skipped", skipped),
        )
    )


def _status_line(label: str, group: object) -> str:
    if isinstance(group, dict):
        items = [f"{key}: {reason}" for key, reason in group.items()]
    else:
        items = [str(item) for item in group]  # type: ignore[union-attr]
    if not items:
        return f"{label}: (none)"
    return f"{label}: " + "; ".join(items)


@dataclass
class _Report:
    """The running account of one tool call, rendered by `status_block`."""

    computed: list[str] = field(default_factory=list)
    cached: list[str] = field(default_factory=list)
    capped: list[str] = field(default_factory=list)
    skipped: dict[str, str] = field(default_factory=dict)
    extras: list[str] = field(default_factory=list)

    def status(self) -> str:
        return status_block(self.computed, self.cached, self.capped, self.skipped)


async def _execute(work: Any) -> Any:
    """Run `work(cancel)` on a daemon thread, bounded by cancellation.

    The body is synchronous because every stage shells out through
    `media.run_child`, which blocks. Parking it on a thread leaves the event
    loop free to deliver the peer's cancellation at the `await` here; when
    that happens the cancel event is set and every live child process group is
    stopped before the cancellation propagates, so a cancelled request leaves
    no ffmpeg or whisper process behind and the connection stays usable. The
    body's own value is returned untouched, so a tool may answer with a plain
    text string or with a list of MCP content blocks.
    """
    cancel = threading.Event()
    outcome: dict[str, Any] = {}

    def runner() -> None:
        try:
            outcome["value"] = work(cancel)
        except BaseException as err:  # noqa: BLE001 - re-raised below
            outcome["error"] = err

    thread = threading.Thread(target=runner, daemon=True, name="media-job")
    thread.start()
    try:
        while thread.is_alive():
            await anyio.sleep(_JOB_POLL_SECONDS)
    except BaseException:
        cancel.set()
        media.terminate_active_children()
        raise
    if "error" in outcome:
        raise outcome["error"]
    return outcome.get("value", "")


async def _guarded(work: Any) -> Any:
    """Turn an anticipated `MediaError` into an actionable `ToolError`.

    The SDK withholds the text of any exception that is not a `ToolError`, so
    every failure a caller can act on is converted here; a cancellation is a
    `BaseException` and passes through untouched.
    """
    try:
        return await _execute(work)
    except MediaError as err:
        raise ToolError(str(err)) from err


def _yes_no(value: bool) -> str:
    return "yes" if value else "no"
