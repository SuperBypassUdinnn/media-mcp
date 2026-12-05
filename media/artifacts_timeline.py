"""Artifact timeline projection and transcript/OCR keyword search.

Purpose:
    Formats media timestamps, projects ``TimelineEvent`` entries into
    ``timeline.md``, and ranks transcript/OCR hits for ``media_search``.

Data & Logic Flow:
    ``TimelineEvent[]`` -> ``write_timeline`` -> ``timeline.md``;
    transcript + OCR artifacts -> ``search`` -> ``Hit[]``.

Key Components:
    - ``TimelineEvent`` / ``Hit``
    - ``format_timestamp`` / ``write_timeline`` / ``search``
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from media.artifacts import TIMELINE_LAYERS, stage_path

_SEARCH_K_CAP = 20
_SEARCH_SCOPES = frozenset({"all", "transcript", "ocr"})
_TIMELINE_PATTERN = re.compile(r"^\[(\d{2}:\d{2}:\d{2}\.\d{3})\] (\S+) \| (.*)$")


# A token for scoring: a run of word characters, compared lowercased.
_TOKEN_PATTERN = re.compile(r"\w+")


@dataclass(frozen=True)
class TimelineEvent:
    """One projected moment in `timeline.md`.

    `timestamp` is a float position in seconds in the source's content time;
    `layer` is one of `TIMELINE_LAYERS`; `payload` is short human-readable
    content such as a transcript segment's text or an OCR string.
    """

    timestamp: float
    layer: str
    payload: str

    def __post_init__(self) -> None:
        if self.layer not in TIMELINE_LAYERS:
            allowed = ", ".join(sorted(TIMELINE_LAYERS))
            raise ValueError(
                f"unknown timeline layer {self.layer!r} (expected one of: {allowed})"
            )


def format_timestamp(seconds: float) -> str:
    """Format seconds in the source's content time as `HH:MM:SS.mmm`.

    This is the one timestamp format of the project: the timeline writer, the
    transcript writer, and the search parser all go through it so timestamps
    read the same wherever an agent meets them. Values below zero clamp to
    zero rather than producing a negative-looking stamp.
    """
    total_ms = max(round(seconds * 1000), 0)
    hours, rest = divmod(total_ms, 3_600_000)
    minutes, rest = divmod(rest, 60_000)
    secs, millis = divmod(rest, 1000)
    return f"{hours:02d}:{minutes:02d}:{secs:02d}.{millis:03d}"


def write_timeline(entry: Path, events: list[TimelineEvent]) -> Path:
    """Write the entry's `timeline.md` as the projection of `events`.

    One line per event, sorted by timestamp (stable sort, so events at the
    same timestamp keep the caller's order), in the format
    `[HH:MM:SS.mmm] layer | payload`. Each call rewrites the whole file from
    the events it is given: identical inputs therefore produce byte-identical
    output, and a repeated projection can never accumulate duplicated lines.
    Callers that grow a timeline per stage project the entry's full event list
    each time, one stage's events per layer at a time.
    """
    ordered = sorted(events, key=lambda event: event.timestamp)
    path = stage_path(entry, "timeline.md")
    path.write_text(
        "".join(_timeline_line(event) + "\n" for event in ordered), encoding="utf-8"
    )
    return path


def _timeline_line(event: TimelineEvent) -> str:
    """Render one event line; payloads with line breaks stay on one line."""
    payload = event.payload.replace("\r", " ").replace("\n", " ")
    return f"[{format_timestamp(event.timestamp)}] {event.layer} | {payload}"


@dataclass(frozen=True)
class Hit:
    """One ranked result of `search`: a timestamp, a layer, text, a score.

    `text` is the matched line's payload. `score` is the fraction of the
    query's tokens found in it, so a full overlap is 1.0 and a single-token
    query either matches fully or not at all.
    """

    timestamp: float
    layer: str
    text: str
    score: float


def search(entry: Path, query: str, k: int = 8, scope: str = "all") -> list[Hit]:
    """Rank transcript segments and OCR records by case-insensitive token overlap.

    The search source is the brief's surface: `<entry>/transcript.json`
    segments (its `{"meta", "segments"}` shape) and every
    `<entry>/ocr/*.json` record, one candidate per record and one per
    segment. A transcript hit carries the segment's `start` as its
    timestamp, the `speech` layer, and the segment text prefixed with the
    speaker when present; an OCR hit carries the record's timestamp, the
    `ocr` layer, and the recorded text. `scope="transcript"` reads only the
    transcript, `"ocr"` only the OCR records, `"all"` (default) unions both
    and ranks them together. At most `k` hits return, hard-capped at 20;
    ordering is score descending, then earlier timestamp first, with the
    deterministic collection order (transcript segments, then OCR files in
    name order) so repeated runs are byte-identical.

    A missing artifact, malformed JSON, or a record without a usable
    timestamp is skipped and counted, never fatal, so one bad artifact can
    never suppress hits another artifact still offers. A query without
    tokens simply returns no hits.
    """
    if scope not in _SEARCH_SCOPES:
        allowed = ", ".join(sorted(_SEARCH_SCOPES))
        raise ValueError(f"unknown search scope {scope!r} (expected one of: {allowed})")
    limit = min(k, _SEARCH_K_CAP)
    if limit <= 0:
        return []
    query_tokens = _token_set(query)
    if not query_tokens:
        return []
    entry = Path(entry)
    # `skipped` records every artifact or record dropped as unreadable, so a
    # caller-visible status could always name them; the count never changes
    # the ranking of the hits that survive.
    skipped = [0]
    hits: list[Hit] = []
    if scope in ("all", "transcript"):
        hits += _transcript_hits(entry, query_tokens, skipped)
    if scope in ("all", "ocr"):
        hits += _ocr_hits(entry, query_tokens, skipped)
    hits.sort(key=lambda hit: (-hit.score, hit.timestamp))
    return hits[:limit]


def _transcript_hits(
    entry: Path, query_tokens: frozenset[str], skipped: list[int]
) -> list[Hit]:
    """Return `speech` hits from `<entry>/transcript.json`, or none of it.

    One candidate per segment, timestamped at the segment `start`. A missing
    file, unreadable JSON, a `segments` field of the wrong type, a
    non-dictionary segment, or a segment without a usable `start` counts as
    one skip. A segment whose text shares no query token simply produces no
    hit; that is a miss, not a skip.
    """
    path = entry / "transcript.json"
    if not path.is_file():
        return []
    try:
        data: Any = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        skipped[0] += 1
        return []
    segments = data.get("segments") if isinstance(data, dict) else None
    if not isinstance(segments, list):
        skipped[0] += 1
        return []
    hits: list[Hit] = []
    for segment in segments:
        if not isinstance(segment, dict):
            skipped[0] += 1
            continue
        seconds = _coerce_seconds(segment.get("start"))
        if seconds is None:
            skipped[0] += 1
            continue
        text = _segment_text(segment)
        overlap = _token_set(text) & query_tokens
        if not overlap:
            continue
        score = len(overlap) / len(query_tokens)
        hits.append(Hit(seconds, "speech", text, score))
    return hits


def _segment_text(segment: dict[str, object]) -> str:
    """Return a segment's text, prefixed with the speaker when present."""
    text = segment.get("text", "")
    text = text if isinstance(text, str) else ""
    speaker = segment.get("speaker")
    if isinstance(speaker, str) and speaker.strip():
        return f"{speaker.strip()}: {text}"
    return text


def _ocr_hits(
    entry: Path, query_tokens: frozenset[str], skipped: list[int]
) -> list[Hit]:
    """Return `ocr` hits from every `<entry>/ocr/*.json` record.

    Files are visited in sorted name order, records in file order, so the
    collection order feeding the stable sort is deterministic. An OCR file
    may hold a single record object or a list of them. A malformed file, a
    non-dictionary record, a missing or unusable timestamp, or a non-string
    text counts as one skip.
    """
    ocr_dir = entry / "ocr"
    if not ocr_dir.is_dir():
        return []
    hits: list[Hit] = []
    for path in sorted(ocr_dir.glob("*.json")):
        try:
            data: Any = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            skipped[0] += 1
            continue
        records = data if isinstance(data, list) else [data]
        for record in records:
            if not isinstance(record, dict):
                skipped[0] += 1
                continue
            seconds = _coerce_seconds(record.get("timestamp"))
            text = record.get("text", "")
            if seconds is None or not isinstance(text, str):
                skipped[0] += 1
                continue
            overlap = _token_set(text) & query_tokens
            if not overlap:
                continue
            score = len(overlap) / len(query_tokens)
            hits.append(Hit(seconds, "ocr", text, score))
    return hits


def _coerce_seconds(value: object) -> float | None:
    """Coerce an artifact's timestamp value to seconds, or None.

    Accepts epoch-style numbers and the project's `HH:MM:SS.mmm` form; a
    boolean or anything unparseable is `None`.
    """
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, str):
        stamped = _split_timeline_line(f"[{value}] layer | payload")
        if stamped is not None:
            return stamped[0]
        try:
            return float(value)
        except ValueError:
            return None
    return None


def _split_timeline_line(raw: str) -> tuple[float, str, str] | None:
    """Parse `[HH:MM:SS.mmm] layer | payload`, or None for a malformed line."""
    matched = _TIMELINE_PATTERN.match(raw.rstrip("\n"))
    if matched is None:
        return None
    seconds = _seconds_from_timestamp(matched.group(1))
    if seconds is None:
        return None
    return seconds, matched.group(2), matched.group(3)


def _seconds_from_timestamp(stamped: str) -> float | None:
    """Parse the `HH:MM:SS.mmm` form back to seconds, or None."""
    try:
        hours, minutes, rest = stamped.split(":")
        whole, fraction = rest.split(".")
    except ValueError:
        return None
    return int(hours) * 3600 + int(minutes) * 60 + int(whole) + int(fraction) / 1000


def _token_set(text: str) -> frozenset[str]:
    """Return the lowercased word-character tokens of `text`."""
    return frozenset(_TOKEN_PATTERN.findall(text.lower()))
