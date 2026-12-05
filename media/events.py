"""Scene-cut and audio-event detection via ffmpeg scdet, silencedetect, and astats.

Purpose:
    Scans media timelines for hard scene cuts, silence spans, and loudness
    spikes without inventing events.

Data & Logic Flow:
    Media source -> ``detect_scenes`` / ``detect_audio_events`` ->
    ``SceneScore[]`` / ``AudioEvent[]``.

Key Components:
    - ``SceneScore`` / ``AudioEvent``
    - ``detect_scenes`` / ``detect_audio_events``
"""

from __future__ import annotations

import re
import statistics
import sys as _sys
from dataclasses import dataclass
from pathlib import Path

from media.artifacts import format_timestamp
from media.probe import probe
from media.proc import MediaError, _plain_decimal, run_child


def _f_get(name: str, default):
    mod = _sys.modules.get("media.media")
    return getattr(mod, name, default) if mod is not None else default


_SCD_LINE = re.compile(
    r"lavfi\.scd\.score:\s*(?P<score>[0-9]+(?:\.[0-9]+)?(?:[eE][+-]?[0-9]+)?)"
    r"\s*,\s*lavfi\.scd\.time:\s*(?P<time>[0-9]+(?:\.[0-9]+)?(?:[eE][+-]?[0-9]+)?)"
)

# ffmpeg's silencedetect report shape on stderr: a start line and, once the
# segment closes, an end line that repeats the boundary and carries the
# measured duration. Matched as tolerantly as the scdet lines, so a changed
# banner prefix never matters.
_SILENCE_START = re.compile(r"silence_start:\s*(?P<time>-?[0-9]+(?:\.[0-9]+)?)")
_SILENCE_END = re.compile(
    r"silence_end:\s*(?P<time>-?[0-9]+(?:\.[0-9]+)?)"
    r"(?:\s*\|\s*silence_duration:\s*(?P<duration>-?[0-9]+(?:\.[0-9]+)?))?"
)

# astats' per-frame report once `ametadata=mode=print:key=...` narrows it to
# one line per frame: the frame header carries the media timestamp and the
# kept line carries the level. `-inf` is what digital silence measures.
_ASTATS_FRAME = re.compile(
    r"^frame:\d+\s+pts:\S+\s+pts_time:(?P<time>-?[0-9]+(?:\.[0-9]+)?)\s*$"
)
_ASTATS_PEAK = re.compile(
    r"^lavfi\.astats\.Overall\.Peak_level="
    r"(?P<level>-?[0-9]+(?:\.[0-9]+)?|-inf|nan)\s*$"
)
_LEVEL_NOT_A_NUMBER = frozenset({"-inf", "inf", "nan"})

# The loud-peak rule: a peak must clear the file's own median frame level by
# this margin. Measured on this host with the spike fixture: the base tone's
# per-frame sample peaks sit at -38.01..-37.32 dB (a 0.69 dB band) while the
# deliberate one-second spike peaks at -4.06 dB, 33.9 dB above the -37.99 dB
# median. Ten decibels clears the measured jitter by more than 9 dB and stays
# well below the spike, so ordinary level drift cannot invent a peak.
_LOUD_MARGIN_DB = 10.0

# astats' frame size for the loudness pass: `aresample` normalizes every
# source to 48 kHz first, so 9600 samples are 0.2 seconds at any input rate.
# Left at the incoming 1024-sample frames, astats prints about 47 frames per
# media second, which fills run_child's 8 MiB capture cap after roughly half
# an hour; 0.2-second frames keep a two-hour source near 3 MB while still
# resolving the design's one-second-scale peaks.
_ASTATS_SAMPLE_RATE = 48000
_ASTATS_FRAME_SAMPLES = 9600


@dataclass(frozen=True)
class SceneScore:
    """What ffmpeg's `scdet` filter reported for one media second.

    `timestamp` is the candidate second on the media timeline and `score` is
    the detector's raw evidence in its own units — not normalized to 0..1:
    continuous testsrc motion measured about 0.5 on this machine while a
    genuine hard cut measured 34.845. Nothing here rescales, clamps, or
    thresholds; the caller's threshold lives in the same units.
    """

    timestamp: float
    score: float


@dataclass(frozen=True)
class AudioEvent:
    """One moment of the audio timeline: a silence boundary or a loud peak.

    `timestamp` is the media-time second the event marks, and `kind` is one
    of `"silence_start"`, `"silence_end"`, or `"loud"`. `detail` carries the
    measurement in readable form without repeating the kind: the start's
    position and the end's measured span are both `HH:MM:SS.mmm` values from
    `artifacts.format_timestamp`, so a table can render them side by side; a
    loud event's detail is its level against the file's own baseline. The
    objects satisfy the shape `rank_candidates` accepts, because
    `_audio_event_timestamp` reads the `timestamp` attribute directly.
    """

    timestamp: float
    kind: str
    detail: str


def detect_scenes(path: Path, threshold: float = 10.0) -> list[SceneScore]:
    """Score the hard cuts of `path` with ffmpeg's `scdet` filter.

    Runs `ffmpeg -i <path> -vf scdet=threshold=<t> -f null -` through
    `run_child` and parses the `lavfi.scd.score: <score>, lavfi.scd.time:
    <second>` lines ffmpeg writes on stderr, tolerantly: lines with another
    shape (banners, progress, Fontconfig noise) are ignored, since stderr
    content alone is never failure. `threshold` is formatted as a plain
    decimal in the filter string, never scientific notation, and the scores
    come back untouched in the detector's own units, at most one per media
    second in ascending order. A non-zero ffmpeg exit raises `MediaError`
    naming the path; a clip with nothing above the threshold yields no
    score lines at all, and that empty result returns `[]` — legitimate,
    not an error.
    """
    path = Path(path)
    argv = [
        "ffmpeg",
        "-hide_banner",
        "-nostdin",
        "-i",
        str(path),
        "-vf",
        f"scdet=threshold={_plain_decimal(threshold)}",
        "-f",
        "null",
        "-",
    ]
    done = _f_get("run_child", run_child)(argv)
    if done.returncode != 0:
        raise MediaError(
            f"scene detection failed for {path}: ffmpeg exited "
            f"{done.returncode}; captured stderr: {done.stderr.strip() or '(none)'}"
        )
    return [
        SceneScore(
            timestamp=float(match.group("time")), score=float(match.group("score"))
        )
        for match in _SCD_LINE.finditer(done.stderr)
    ]


def detect_audio_events(
    path: Path, *, noise_db: float = -30.0, min_silence: float = 0.5
) -> list[AudioEvent]:
    """Report the silence segments and loudness peaks of `path`'s audio.

    One ffmpeg pass runs both filters over the same decode:
    `silencedetect=noise=<noise_db>dB:d=<min_silence>` writes its boundaries
    to stderr, and `aresample=48000,asetnsamples=9600:p=1` (a fixed
    0.2-second analysis frame, see `_ASTATS_FRAME_SAMPLES`) feeds
    `astats=metadata=1:reset=1`, whose per-frame peak levels
    `ametadata=mode=print:key=...` writes to stdout. Both thresholds are
    passed into silencedetect's own arguments, so a `noise_db` above the
    file's every level really removes the audio from the result instead of
    being checked cosmetically afterwards.

    Each silence segment yields a `silence_start` at its beginning and a
    `silence_end` at its end. The pair is clamped as a unit to the probed
    duration before it becomes events, because decoded audio can run past
    the container (an AAC audio-only source measured a silent tail ending at
    `4.010667` for a 4.0-second file); filtering the two boundaries
    separately would drop the end and leave a silence that never closes. A
    segment that is empty after clamping, or lies entirely past the
    duration, contributes both events or neither. A segment still open at
    end of stream closes at the probed duration, and an end line without a
    start is skipped because it cannot be placed.

    Loudness yields one `loud` event per run of consecutive analysis frames
    whose peak clears the file's own median frame level by
    `_LOUD_MARGIN_DB` and the caller's noise gate. That rule is deliberately
    conservative: because the gate is absolute, a quiet but dynamic
    recording can report no peak at all, and because the median carries the
    baseline, loud frames filling more than half the analysis frames make
    the median itself loud, so nothing clears the margin. An empty loudness
    list therefore means "no peak under this rule", not "no loud moment".

    Events are ordered by timestamp, and timestamps are non-negative and
    never beyond the probed duration. Silence details are `HH:MM:SS.mmm`
    values (the start's position, the end's span), and a loud detail carries
    its level against the baseline.

    A source with no audio stream returns `[]` before any filter runs, and
    a source with nothing to report also returns `[]` rather than raising.
    A non-zero ffmpeg exit raises `MediaError` naming the path, the exit
    code, and the captured stderr.
    """
    path = Path(path)
    result = _f_get("probe", probe)(path)
    if not result.has_audio:
        return []
    filter_graph = (
        f"silencedetect=noise={_plain_decimal(noise_db)}"
        f"dB:d={_plain_decimal(min_silence)},"
        f"aresample={_ASTATS_SAMPLE_RATE},"
        f"asetnsamples=n={_ASTATS_FRAME_SAMPLES}:p=1,"
        "astats=metadata=1:reset=1,"
        "ametadata=mode=print:key=lavfi.astats.Overall.Peak_level:file=-"
    )
    argv = [
        "ffmpeg",
        "-hide_banner",
        "-nostdin",
        "-i",
        str(path),
        "-af",
        filter_graph,
        "-vn",
        "-f",
        "null",
        "-",
    ]
    done = _f_get("run_child", run_child)(argv)
    if done.returncode != 0:
        raise MediaError(
            f"audio event detection failed for {path}: ffmpeg exited "
            f"{done.returncode}; captured stderr: {done.stderr.strip() or '(none)'}"
        )
    events = _silence_events(done.stderr, result.duration)
    events += [
        event
        for event in _loud_events(_astats_frames(done.stdout), noise_db)
        if 0.0 <= event.timestamp <= result.duration
    ]
    events.sort(key=lambda event: event.timestamp)
    return events


def _silence_events(stderr: str, duration: float) -> list[AudioEvent]:
    """Pair silencedetect's boundaries into two events per clamped segment.

    A start line is held until its matching end line arrives; the pair then
    goes through `_silence_pair`, which clamps both boundaries to the probed
    `duration` together. Clamping as a unit is what keeps a decoded tail past
    the container from losing only its end: an audio-only AAC source whose
    silent content decodes to `4.010667` seconds of a 4.0-second file still
    closes at `4.0` instead of leaving a silence that never ends. A start
    still open at end of stream is closed at `duration`, and an end without a
    start has no beginning to place and is skipped. Lines of any other shape
    (banners, progress, astats noise) are ignored.
    """
    events: list[AudioEvent] = []
    open_start: float | None = None
    for line in stderr.splitlines():
        started = _SILENCE_START.search(line)
        if started is not None:
            open_start = float(started.group("time"))
            continue
        ended = _SILENCE_END.search(line)
        if ended is None or open_start is None:
            continue
        events.extend(
            _silence_pair(
                open_start,
                float(ended.group("time")),
                ended.group("duration"),
                duration,
            )
        )
        open_start = None
    if open_start is not None:
        events.extend(_silence_pair(open_start, duration, None, duration))
    return events


def _silence_pair(
    start: float, stop: float, reported: str | None, duration: float
) -> list[AudioEvent]:
    """Clamp one silence segment to the probed duration and build its events.

    Both boundaries clamp into `[0.0, duration]` before anything is emitted,
    and a segment whose clamped stop is at or before its clamped start yields
    an empty list, so the start and end are always kept or dropped as a unit.
    The end detail prefers the filter's own `silence_duration` when clamping
    did not alter the boundaries, and the clamped span otherwise, which keeps
    a tail cut short by the container honest. Both details are
    `HH:MM:SS.mmm` positions/spans, never the kind repeated.
    """
    clamped_start = min(max(start, 0.0), duration)
    clamped_stop = min(max(stop, 0.0), duration)
    if clamped_stop <= clamped_start:
        return []
    if reported is not None and clamped_start == start and clamped_stop == stop:
        span = float(reported)
    else:
        span = clamped_stop - clamped_start
    return [
        AudioEvent(
            timestamp=clamped_start,
            kind="silence_start",
            detail=format_timestamp(clamped_start),
        ),
        AudioEvent(
            timestamp=clamped_stop,
            kind="silence_end",
            detail=format_timestamp(span),
        ),
    ]


def _astats_frames(stdout: str) -> list[tuple[float, float]]:
    """Pair astats' frame timestamps with their Overall peak levels.

    `ametadata=mode=print` writes a `frame:... pts_time:<seconds>` header
    followed by the selected metadata line; parsing walks the lines in order
    and pairs each header with the first `lavfi.astats.Overall.Peak_level`
    after it. `-inf` and `nan` (digital silence, an empty frame) are dropped
    so they can neither drag the median down nor fake a peak. Any other line
    is ignored, so a banner or a stray statistic never breaks the parse.
    """
    frames: list[tuple[float, float]] = []
    current: float | None = None
    for line in stdout.splitlines():
        header = _ASTATS_FRAME.match(line)
        if header is not None:
            current = float(header.group("time"))
            continue
        level = _ASTATS_PEAK.match(line)
        if level is None or current is None:
            continue
        value = level.group("level")
        if value not in _LEVEL_NOT_A_NUMBER:
            frames.append((current, float(value)))
        current = None
    return frames


def _loud_events(
    frames: list[tuple[float, float]], noise_db: float
) -> list[AudioEvent]:
    """Promote runs of analysis frames that stand out from the baseline.

    The baseline is the median of the finite frame levels: a minority of
    loud frames cannot drag a median up the way a mean could, so the rule
    compares against the file's own quiet level. A frame qualifies only when
    its peak clears `baseline + _LOUD_MARGIN_DB` and sits above the caller's
    `noise_db` gate, so raising the gate above a source's every level leaves
    no peak to report. Consecutive qualifying frames are one peak, reported
    at the first frame's timestamp with the run's highest level and its
    margin over the baseline in `detail`.

    Both conditions are limits on purpose: a quiet recording whose clear
    relative peak stays below the absolute gate reports nothing, and a clip
    whose loud frames fill more than half the analysis frames makes the
    median itself loud, so no frame clears the margin. An empty list is a
    result of this rule, not evidence that nothing was loud.
    """
    if not frames:
        return []
    baseline = statistics.median(level for _, level in frames)
    threshold = baseline + _LOUD_MARGIN_DB
    runs: list[list[int]] = []
    for index, (_, level) in enumerate(frames):
        if level < threshold or level <= noise_db:
            continue
        if runs and index == runs[-1][-1] + 1:
            runs[-1].append(index)
        else:
            runs.append([index])
    events: list[AudioEvent] = []
    for run in runs:
        peak = max(frames[index][1] for index in run)
        events.append(
            AudioEvent(
                timestamp=frames[run[0]][0],
                kind="loud",
                detail=(
                    f"peak {peak:.1f} dB, {peak - baseline:+.1f} dB over the "
                    f"{baseline:.1f} dB baseline"
                ),
            )
        )
    return events
