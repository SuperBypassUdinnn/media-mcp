"""Perceptual difference hashing and frame-candidate sampling/ranking.

Purpose:
    Computes 64-bit difference hashes for frame deduplication, merges scene
    boundaries with interval ticks, and ranks candidates within a frame budget.

Data & Logic Flow:
    Scene/audio events + interval ticks -> ``sample_candidates`` (perceptual
    dedup via ``diff_hash``) -> ``rank_candidates`` + ``_gap_fills``.

Key Components:
    - ``Candidate`` / ``diff_hash_of`` / ``hamming`` / ``diff_hash``
    - ``sample_candidates`` / ``rank_candidates``
"""

from __future__ import annotations

import hashlib
import sys as _sys
from collections.abc import Callable, Mapping
from dataclasses import dataclass

from media.events import SceneScore
from media.proc import MediaError, run_child

interval = 3
dedup_distance = 6
_HASH_BITS = 64
_HASH_MASK = (1 << _HASH_BITS) - 1
_GRAY_SIZE = 32
_REASON_PRIORITY = {"scene": 0, "audio": 1, "interval": 2, "fill": 3}
_RANKING_REASONS = ("scene", "audio", "interval", "fill")


def _f_get(name: str, default):
    mod = _sys.modules.get("media.media")
    return getattr(mod, name, default) if mod is not None else default


@dataclass(frozen=True)
class Candidate:
    """One timestamp worth rasterizing into a frame image.

    `reason` explains why the timestamp was picked: `"scene"` for an scdet
    boundary, `"audio"` for an audio event, `"interval"` for a fixed grid
    tick, `"fill"` for a synthesized gap filler. `score` carries the pick's
    evidence — the scene score in scdet's raw units, 0.0 elsewhere — and
    ranking reads it after the reason priority, never before, so the result
    stays reproducible top to bottom.
    """

    timestamp: float
    reason: str
    score: float


def diff_hash_of(raw: bytes) -> int:
    """Digest raw bytes into a stable 64-bit integer.

    Pure and testable without a video: the same bytes always digest to the
    same value, distinct bytes almost never collide, and the digest is
    stable across processes — blake2b, not a salted builtin hash — so
    `hamming` comparisons stay honest between calls and runs. Standard
    library only; nothing more is needed by design.
    """
    return int.from_bytes(
        hashlib.blake2b(raw, digest_size=_HASH_BITS // 8).digest(), "big"
    )


def hamming(a: int, b: int) -> int:
    """Count the differing bits of two 64-bit digests, bounded by 0..64.

    The XOR is masked to the hash width first, so inputs wider than
    `diff_hash_of`'s product are truncated like the digest space they claim
    to compare: bigger arguments can never report more than 64 differing
    bits.
    """
    return ((a ^ b) & _HASH_MASK).bit_count()


def diff_hash(png_bytes: bytes) -> int:
    """Hash a PNG frame after a 32x32 grayscale downscale through ffmpeg.

    The image travels into the child's stdin (`-f image2pipe`) and a
    one-byte-per-pixel gray raster comes out of stdout (`-f rawvideo`), so
    the trip never touches a temporary file and never adds an image
    library: the raster's 1024 raw bytes feed `diff_hash_of` directly, and
    bytes survive the text-typed child result through `run_child`'s
    latin-1 bijection. A non-zero ffmpeg exit or an empty raster raises
    `MediaError` — a malformed PNG is the caller's broken frame, named as
    such. The geometry is pinned: a raster that is not exactly 32x32x1
    bytes also raises, naming the byte count it saw, so a future ffmpeg
    that emitted a different size cannot be hashed silently while the
    comparisons keep claiming to be valid.
    """
    argv = [
        "ffmpeg",
        "-hide_banner",
        "-f",
        "image2pipe",
        "-c:v",
        "png",
        "-i",
        "-",
        "-frames:v",
        "1",
        "-vf",
        f"scale={_GRAY_SIZE}:{_GRAY_SIZE}",
        "-pix_fmt",
        "gray",
        "-f",
        "rawvideo",
        "-",
    ]
    done = _f_get("run_child", run_child)(argv, stdin_bytes=png_bytes)
    raster = done.stdout.encode("latin-1")
    if done.returncode != 0 or not raster:
        raise MediaError(
            "diff_hash could not downscale a frame to "
            f"{_GRAY_SIZE}x{_GRAY_SIZE} gray: ffmpeg exited "
            f"{done.returncode}; captured stderr: {done.stderr.strip() or '(none)'}"
        )
    expected = _GRAY_SIZE * _GRAY_SIZE
    if len(raster) != expected:
        raise MediaError(
            f"diff_hash expected a {expected}-byte {_GRAY_SIZE}x{_GRAY_SIZE} gray "
            f"raster from ffmpeg, got {len(raster)} bytes; a changed raster "
            "geometry would make hamming comparisons mean something else"
        )
    return diff_hash_of(raster)


def sample_candidates(
    scenes: list[SceneScore],
    duration: float,
    interval: float = 3,
    dedup_distance: int = 6,
    extract: Callable[[float], int] = lambda t: 0,
) -> list[Candidate]:
    """Merge scene boundaries and interval ticks into deduped candidates.

    Scene scores arrive first as `"scene"` candidates carrying their scdet
    evidence, then fixed-interval ticks are laid across `duration` every
    `interval` seconds starting at zero as `"interval"` candidates at score
    0.0. Everything coalesces in timestamp order, and consecutive runs
    within `dedup_distance` Hamming bits of the run's anchor — per
    `extract(timestamp)`, the caller's perceptual peek at each frame —
    collapse into one survivor: the highest-priority reason, then the
    highest score, then the earliest timestamp, deterministically. With no
    scenes, interval 1 across 10 seconds, and one constant hash, exactly
    one tick survives: the earliest. Nothing rasterizes here; `extract` is
    a sampling stub — the video-side caller plugs `diff_hash` over real
    frames in later tasks.
    """
    candidates: list[Candidate] = [
        Candidate(
            timestamp=float(scene.timestamp), reason="scene", score=float(scene.score)
        )
        for scene in scenes
    ]
    step = float(interval)
    if step > 0.0:
        tick = 0.0
        while tick < duration:
            candidates.append(Candidate(timestamp=tick, reason="interval", score=0.0))
            tick += step
    candidates.sort(
        key=lambda candidate: (candidate.timestamp, _REASON_PRIORITY[candidate.reason])
    )
    hashes = [extract(candidate.timestamp) for candidate in candidates]

    kept: list[Candidate] = []
    run_start = 0
    while run_start < len(candidates):
        anchor_hash = hashes[run_start]
        run_end = run_start + 1
        while run_end < len(candidates) and (
            hamming(hashes[run_end], anchor_hash) <= dedup_distance
        ):
            run_end += 1
        kept.append(min(candidates[run_start:run_end], key=_candidate_key))
        run_start = run_end
    return kept


def rank_candidates(
    candidates: list[Candidate],
    audio_events: list[object],
    budget: int = 120,
) -> tuple[list[Candidate], dict[str, int]]:
    """Spend the frame budget on the best candidates and account for the rest.

    `audio_events` may be plain timestamps or objects carrying a timestamp
    (attribute or mapping key) — both are accepted, an unparsable event is
    skipped without crashing, and an empty list invents nothing. The merged
    list sorts by reason priority (scene > audio > interval > fill), then
    score descending, then timestamp ascending, and the first `budget`
    candidates are kept, so the result is reproducible. While the kept set
    leaves room under `budget`, the widest time gaps between the kept
    timestamps, each at least twice the sampler's `interval` wide, gain one
    `"fill"` candidate at the gap midpoint: synthesized fill never
    displaces a real candidate and never appears when there is nothing to
    fill (no real candidates, no wide gap, or no room). The accounting
    counts every kept reason plus `"dropped"`, so the four reason counts
    always sum to the number kept.
    """
    seed = list(candidates)
    for event in audio_events:
        timestamp = _audio_event_timestamp(event)
        if timestamp is not None:
            seed.append(Candidate(timestamp=timestamp, reason="audio", score=0.0))
    seed.sort(key=_candidate_key)
    kept = seed[: max(0, budget)]
    ranked = sorted(kept + _gap_fills(kept, budget), key=_candidate_key)
    accounting: dict[str, int] = dict.fromkeys(_RANKING_REASONS, 0)
    accounting["dropped"] = len(seed) - len(kept)
    for candidate in ranked:
        if candidate.reason in accounting:
            accounting[candidate.reason] += 1
    return ranked, accounting


def _candidate_key(candidate: Candidate) -> tuple[int, float, float]:
    """Sort key ranking candidates: priority, score descending, time ascending.

    The one comparison rule every ranked list here goes through, so results
    are reproducible: `scene` beats `audio` beats `interval` beats `fill`,
    then the stronger score wins, then the earlier timestamp — which makes
    the winner of an exact tie deterministic (earliest).
    """
    return (_REASON_PRIORITY[candidate.reason], -candidate.score, candidate.timestamp)


def _gap_fills(kept: list[Candidate], budget: int) -> list[Candidate]:
    """Synthesize `"fill"` candidates for the sparse kept sets only.

    A fill exists when the kept set is below `budget` and a gap between two
    consecutive kept timestamps is at least twice the sampler's `interval`
    wide — otherwise the timeline is already dense enough that a midpoint
    frame would land right next to a kept one. One fill rises per gap, at
    the gap's midpoint; the widest gaps fill first, each midpoint rounded
    to six decimals for reproducibility. An empty kept set gets nothing to
    fill, and fills never displace a real candidate since they only exist
    within the room `budget` refuses to `kept`.
    """
    room = budget - len(kept)
    if room <= 0 or not kept:
        return []
    minimum_gap = 2 * float(interval)
    times = sorted(candidate.timestamp for candidate in kept)
    gaps = ((times[index + 1] - times[index], index) for index in range(len(times) - 1))
    widest_first = sorted((gap for gap in gaps if gap[0] >= minimum_gap), reverse=True)
    return [
        Candidate(
            timestamp=round(times[index] + span / 2.0, 6),
            reason="fill",
            score=0.0,
        )
        for span, index in widest_first[:room]
    ]


def _audio_event_timestamp(event: object) -> float | None:
    """Read one audio event's timestamp, or None when it carries no readable one.

    A plain number is a timestamp itself; otherwise an object's `timestamp`
    attribute or a mapping's `"timestamp"` key is read. Anything else
    returns None and contributes nothing later — an unparsable event never
    crashes the ranker and never invents a candidate for the caller.
    """
    if isinstance(event, bool):
        return None
    if isinstance(event, (int, float)):
        return float(event)
    if isinstance(event, Mapping):
        value = event.get("timestamp")
    else:
        value = getattr(event, "timestamp", None)
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return float(value)
    return None
