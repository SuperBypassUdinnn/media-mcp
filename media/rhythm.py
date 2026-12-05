"""Audio PCM decoding, onset detection, tempo estimation, and beat grids.

Purpose:
    Provides shared mono PCM decoding (used by rhythm, music, and vocal
    analysis) plus onset-strength peak picking and beat-grid alignment.

Data & Logic Flow:
    Media path -> ``_decode_mono_pcm`` -> ``_beat_envelope`` / ``_onset_pick``
    -> ``detect_beats`` -> ``BeatResult``.

Key Components:
    - ``BeatDetail`` / ``BeatResult``
    - ``_decode_mono_pcm`` / ``detect_beats``
"""

from __future__ import annotations

import json
import sys as _sys
import tempfile
import threading
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import numpy as np

from media.probe import probe
from media.proc import MediaError, run_child


def _f_get(name: str, default):
    mod = _sys.modules.get("media.media")
    return getattr(mod, name, default) if mod is not None else default


# ---------------------------------------------------------------------------
# Rhythm analysis: onsets, tempo, and the beat grid behind media_beats.
#
# The strong engine is the repository's rhythm/ pipeline (librosa in its own
# virtualenv, invoked through rhythm/rhythm.sh, the transcribe/ pattern). The
# pure-numpy baseline here is the fallback the grill-me verdict D2 requires:
# mono PCM through one ffmpeg pass, spectral-flux onset envelope, adaptive
# peak picking, autocorrelation tempo in the 60-180 BPM band, and a
# phase-searched beat comb. It reports engine="numpy" with degraded=True so
# callers can state plainly that the result did not come from librosa.
# ---------------------------------------------------------------------------

_BEAT_SAMPLE_RATE = 22050
_BEAT_FRAME = 1024
_BEAT_HOP = 256
_BEAT_MIN_GAP_S = 0.1
_BEAT_ONSET_K = 2.0
_BEAT_BPM_RANGE = (60.0, 180.0)


@dataclass(frozen=True)
class BeatDetail:
    """Analytical breakdown of a single beat in the audio timeline.

    `t` is the beat timestamp in media seconds. `strength` is the normalized
    local onset energy (0.0 to 1.0). `band` is the dominant spectral band:
    `"low"` (< 150 Hz), `"mid"` (150-2500 Hz), or `"high"` (> 2500 Hz).
    `is_downbeat` is True when the beat is inferred as the first beat of a
    4/4 bar, `bar_index` is the zero-based bar index along the timeline, and
    `beat_in_bar` is the 1-based beat number within the bar (1..4).
    `phrase_energy` is the moving-window average of beat strengths over an
    8-beat symmetric window, normalized to [0.0, 1.0].
    """

    t: float
    strength: float
    band: str
    is_downbeat: bool
    bar_index: int
    beat_in_bar: int
    phrase_energy: float


@dataclass(frozen=True)
class BeatResult:
    """One source's rhythm analysis, engine-honest.

    `engine` names what produced the numbers (`"librosa"` through the
    rhythm/ virtualenv, `"numpy"` through the baseline here), and `degraded`
    is True exactly when the baseline ran — the grill-me D2 flag that lets a
    response say "beat tracking is weaker than librosa-grade". `tempo` is
    the estimated BPM or None when no reliable periodicity exists, `beats`
    is the beat grid in seconds (empty without a tempo), and `onsets` is the
    measured note-boundary list. `beat_details` carries per-beat band,
    downbeat, and phrase-energy metadata. Timestamps are sorted, finite, and
    clamped to the decoded duration.
    """

    engine: str
    degraded: bool
    duration: float
    tempo: float | None
    beats: tuple[float, ...]
    onsets: tuple[float, ...]
    confidence: float | None
    beat_details: tuple[BeatDetail, ...] = ()


def _decode_mono_pcm(
    path: Path,
    *,
    scratch_dir: Path | None = None,
    cancel: threading.Event | None = None,
) -> np.ndarray:
    """Decode `path`'s audio to mono float samples in [-1, 1).

    One ffmpeg pass (`-vn -ac 1 -ar 22050 -f s16le`) writes the little-endian
    samples to `<scratch_dir>/rhythm-pcm.s16le` (or a fresh temp directory
    when `scratch_dir` is None) — a file, not stdout, because `run_child`
    only decodes binary stdout in its stdin-feeding mode and a text pipe
    would choke on raw PCM the way it chokes on raw video. The file is
    deleted before returning. A source with no audio stream, a failed ffmpeg
    run, or an empty decode raises `MediaError`.
    """
    import numpy as np

    path = Path(path)
    result = _f_get("probe", probe)(path)
    if not result.has_audio:
        raise MediaError(f"rhythm analysis needs an audio stream; {path} has none")
    scratch = Path(scratch_dir) if scratch_dir is not None else Path(tempfile.mkdtemp())
    scratch.mkdir(parents=True, exist_ok=True)
    pcm_path = scratch / "rhythm-pcm.s16le"
    argv = [
        "ffmpeg",
        "-hide_banner",
        "-nostdin",
        "-loglevel",
        "error",
        "-y",
        "-i",
        str(path),
        "-vn",
        "-ac",
        "1",
        "-ar",
        str(_BEAT_SAMPLE_RATE),
        "-f",
        "s16le",
        str(pcm_path),
    ]
    try:
        done = _f_get("run_child", run_child)(argv, cancel=cancel)
        if done.returncode != 0 or not pcm_path.is_file():
            raise MediaError(
                f"rhythm audio decode failed for {path}: ffmpeg exited "
                f"{done.returncode}; captured stderr: {done.stderr.strip() or '(none)'}"
            )
        raw = pcm_path.read_bytes()
        if not raw:
            raise MediaError(f"rhythm audio decode of {path} produced no samples")
        return np.frombuffer(raw, dtype=np.int16).astype(np.float64) / 32768.0
    finally:
        pcm_path.unlink(missing_ok=True)


def _beat_envelope(pcm: np.ndarray) -> tuple[np.ndarray, float, tuple[np.ndarray, ...]]:
    """Spectral-flux onset envelope of `pcm` and per-band flux envelopes.

    Frames of `_BEAT_FRAME` samples hop `_BEAT_HOP` samples; each frame's
    positive magnitude change against its predecessor sums into the flux.
    The envelope carries one value per hop: `seconds_per_bin = hop / rate`.
    The STFT spectrum (513 bins at 22050 Hz, ~21.53 Hz per bin) is split
    into three musical bands: low `0:7` (< 150 Hz), mid `7:117`
    (150-2500 Hz), and high `117:513` (> 2500 Hz), each reduced to its own
    spectral-flux envelope.
    """
    import numpy as np

    frame = _BEAT_FRAME
    hop = _BEAT_HOP
    if pcm.size < frame:
        pcm = np.pad(pcm, (0, frame - pcm.size))
    pad = frame - hop
    padded = np.pad(pcm, (pad, 0))  # center the first window at sample zero
    windows = np.lib.stride_tricks.sliding_window_view(padded, frame)[::hop]
    spectrum = np.abs(np.fft.rfft(windows * np.hanning(frame), axis=1))
    band_slices = (spectrum[:, 0:7], spectrum[:, 7:117], spectrum[:, 117:513])
    band_fluxes = tuple(
        np.concatenate([[0.0], np.clip(np.diff(b, axis=0), 0, None).sum(axis=1)])
        for b in band_slices
    )
    flux = band_fluxes[0] + band_fluxes[1] + band_fluxes[2]
    return flux, hop / _BEAT_SAMPLE_RATE, band_fluxes


def _onset_pick(envelope: np.ndarray, seconds_per_bin: float) -> list[float]:
    """Adaptive peak picking on an onset envelope, returning seconds.

    A bin is an onset when it is a local maximum and clears the envelope's
    median plus `_BEAT_ONSET_K` scaled median absolute deviations — the
    file's own baseline, so a quiet track keeps its onsets without a
    user-set threshold. Peaks closer than `_BEAT_MIN_GAP_S` collapse into
    the stronger one.
    """
    import numpy as np

    if envelope.size < 3:
        return []
    values = envelope.astype(np.float64)
    center = float(np.median(values))
    spread = float(np.median(np.abs(values - center))) or 1e-9
    threshold = center + _BEAT_ONSET_K * spread
    candidates = [
        index
        for index in range(1, values.size - 1)
        if values[index] > threshold
        and values[index] >= values[index - 1]
        and values[index] > values[index + 1]
    ]
    onsets: list[float] = []
    for index in candidates:
        moment = round(index * seconds_per_bin, 3)
        if onsets and moment - onsets[-1] < _BEAT_MIN_GAP_S:
            continue
        onsets.append(moment)
    return onsets


def _tempo_autocorr(envelope: np.ndarray, seconds_per_bin: float) -> float | None:
    """Estimate BPM from the onset envelope's autocorrelation, or None.

    The envelope is mean-subtracted and half-wave-rectified, its linear
    autocorrelation computed through an FFT, and the strongest lag inside
    the 60-180 BPM band wins. A flat envelope (silence, unbroken noise)
    autocorrelates to nothing distinctive; when the peak is not at least
    three times the lag band's mean, no periodicity is claimed and the
    caller gets None rather than a confident wrong number.
    """
    import numpy as np

    values = envelope.astype(np.float64)
    values = np.clip(values - values.mean(), 0, None)
    if not values.any():
        return None
    size = 1 << (2 * values.size - 1).bit_length()
    spectrum = np.fft.rfft(values, size)
    autocorr = np.fft.irfft(spectrum * np.conjugate(spectrum), size)[: values.size]
    lag_low = max(1, round((60.0 / _BEAT_BPM_RANGE[1]) / seconds_per_bin))
    lag_high = min(
        values.size - 1, round((60.0 / _BEAT_BPM_RANGE[0]) / seconds_per_bin)
    )
    if lag_high <= lag_low:
        return None
    band = autocorr[lag_low : lag_high + 1]
    if band.max() <= 3.0 * band.mean():
        return None
    # Duple preference: click tracks and beat grids autocorrelate strongly at
    # every metric level, so the band often peaks as hard at the half tempo
    # as at the true one. Among lags scoring within 90% of the peak, the
    # shortest wins - the fastest tempo the evidence still supports.
    strong = np.flatnonzero(band >= 0.9 * band.max())
    best = int(strong[0]) + lag_low
    return round(60.0 / (best * seconds_per_bin), 2)


def _beat_grid(onsets: list[float], tempo: float, duration: float) -> list[float]:
    """Lay a comb grid at `tempo`, phase-locked to the onset density.

    Every phase in [0, period) is scored by how many onsets sit within
    50 ms of a grid tooth; the best phase lays beats for the whole
    duration. This is deliberately simpler than a dynamic-programming
    tracker — the degraded baseline's beat grid is a pacing reference, not
    a transcription.
    """
    period = 60.0 / tempo
    tolerance = 0.05
    best_phase, best_score = 0.0, -1.0
    steps = max(1, int(period / 0.01))
    for step in range(steps):
        phase = step * period / steps
        score = 0
        tooth = phase
        while tooth < duration:
            score += any(abs(o - tooth) <= tolerance for o in onsets)
            tooth += period
        if score > best_score:
            best_phase, best_score = phase, score
    if best_score <= 0:
        return []
    beats: list[float] = []
    moment = best_phase
    while moment < duration:
        beats.append(round(moment, 3))
        moment += period
    return beats


def _beat_confidence(
    beats: tuple[float, ...], onsets: tuple[float, ...]
) -> float | None:
    """Share of beats with an onset within 70 ms — both engines' confidence.

    Beat-onset agreement is the one confidence measure computable identically
    from the two engines' outputs (spec section 4 names a confidence field
    without pinning an engine-specific statistic). None when there are no
    beats or no onsets to agree with.
    """
    if not beats or not onsets:
        return None
    hits = sum(
        1 for beat in beats if min(abs(beat - onset) for onset in onsets) <= 0.07
    )
    return round(hits / len(beats), 3)


def _beat_bin(seconds: float, seconds_per_bin: float, n_bins: int) -> int:
    """Clamp a media timestamp to the nearest valid envelope bin index."""
    return min(max(round(seconds / seconds_per_bin), 0), n_bins - 1)


def _beat_details(
    beats: tuple[float, ...],
    band_fluxes: tuple[np.ndarray, ...],
    seconds_per_bin: float,
) -> tuple[BeatDetail, ...]:
    """Per-beat strength, dominant band, 4/4 downbeat phase, and phrase energy.

    Each band is sampled as the local maximum within ~60 ms of the beat
    timestamp so slight beat-grid jitter never zeroes out beat energy.
    Each band's full-envelope median noise floor is subtracted (clamped at 0)
    so broadband hiss is removed without division-by-near-zero cliffs.
    Strength is the summed band excess at the beat, scaled to [0, 1] against
    the 98th percentile, and the dominant band is the channel with the
    largest excess. Downbeat phase maximizes the mean on-beat vs off-beat
    score combining low-band impact with total strength (falling back to
    total strength when sub-bass energy is negligible). Bar indices are
    non-negative, and phrase energy is the 8-beat moving average of strength
    normalized to [0, 1].
    """
    import numpy as np

    if not beats:
        return ()
    low, mid, high = band_fluxes
    bands = (low, mid, high)
    band_names = ("low", "mid", "high")
    n_bins = low.size
    n = len(beats)
    radius = max(1, round(0.06 / seconds_per_bin))

    def sample(band: np.ndarray, t: float) -> float:
        center = _beat_bin(t, seconds_per_bin, n_bins)
        lo = max(0, center - radius)
        hi = min(n_bins, center + radius + 1)
        return float(band[lo:hi].max())

    band_vals = np.array(
        [[sample(b, t) for b in bands] for t in beats], dtype=np.float64
    )

    band_medians = np.array([float(np.median(b)) for b in bands], dtype=np.float64)
    excess = np.maximum(0.0, band_vals - band_medians)
    active = excess if float(excess.max()) > 0.0 else band_vals

    totals = active.sum(axis=1)
    scale = float(np.percentile(totals, 98)) or 1.0
    strengths = np.clip(totals / scale, 0.0, 1.0)

    band_idxs = [
        int(np.argmax(active[i]))
        if float(active[i].max()) > 0.0
        else int(np.argmax(band_vals[i]))
        for i in range(n)
    ]

    low_vals = active[:, 0]
    low_scale = float(np.percentile(low_vals, 98))
    if low_scale > 0.0 and low_scale >= 0.05 * scale:
        low_norm = np.clip(low_vals / low_scale, 0.0, 1.0)
        downbeat_energy = 0.7 * low_norm + 0.3 * strengths
    else:
        downbeat_energy = strengths

    best_phase, best_score = 0, -1.0
    indices = np.arange(n)
    for p in range(min(4, n)):
        mask = indices % 4 == p
        if not mask.any():
            continue
        on_mean = float(downbeat_energy[mask].mean())
        off_mean = float(downbeat_energy[~mask].mean()) if (~mask).any() else 0.0
        score = on_mean / (off_mean + 1e-9)
        if score > best_score:
            best_score, best_phase = score, p

    phrase = np.array(
        [strengths[max(0, i - 4) : min(n, i + 4)].mean() for i in range(n)],
        dtype=np.float64,
    )
    phrase /= float(phrase.max()) or 1.0

    bar_offset = 1 if best_phase > 0 else 0
    details = []
    for i, t in enumerate(beats):
        beat_in_bar = ((i - best_phase) % 4) + 1
        bar_index = (i - best_phase) // 4 + bar_offset
        details.append(
            BeatDetail(
                t=round(float(t), 3),
                strength=round(float(strengths[i]), 3),
                band=band_names[band_idxs[i]],
                is_downbeat=bool(beat_in_bar == 1),
                bar_index=int(bar_index),
                beat_in_bar=int(beat_in_bar),
                phrase_energy=round(float(phrase[i]), 3),
            )
        )
    return tuple(details)


def detect_beats(
    path: Path,
    *,
    wrapper: Path | None = None,
    scratch_dir: Path | None = None,
    cancel: threading.Event | None = None,
) -> BeatResult:
    """Analyze `path`'s rhythm, librosa first and the numpy baseline second.

    When `wrapper` names an existing `rhythm/rhythm.sh`, one child runs it
    and its JSON stdout becomes a librosa-grade `BeatResult`. Any failure
    of that route — missing venv, non-zero exit, unparseable output — falls
    back to the pure-numpy baseline with `degraded=True`, the grill-me D2
    contract. `scratch_dir` receives the fallback's transient PCM file (the
    source's cache entry in production). No wrapper, or a source without an
    audio stream (an error either way), never silently pretends to be
    librosa.
    """
    path = Path(path)
    if wrapper is not None and Path(wrapper).is_file():
        done = _f_get("run_child", run_child)(
            ["bash", str(wrapper), str(path)], cancel=cancel
        )
        if done.returncode == 0 and done.stdout.strip():
            try:
                payload = json.loads(done.stdout)
                tempo = payload.get("tempo")
                beats = tuple(float(b) for b in payload.get("beats", []))
                onsets = tuple(float(o) for o in payload.get("onsets", []))
                confidence = payload.get("confidence")
                details_payload = payload.get("beat_details", [])
                if not isinstance(details_payload, list):
                    details_payload = []
                beat_details = tuple(
                    BeatDetail(
                        t=float(d.get("t", 0.0)),
                        strength=float(d.get("strength", 0.0)),
                        band=str(d.get("band", "mid")),
                        is_downbeat=bool(d.get("is_downbeat", False)),
                        bar_index=int(d.get("bar_index", 0)),
                        beat_in_bar=int(d.get("beat_in_bar", 1)),
                        phrase_energy=float(d.get("phrase_energy", 0.0)),
                    )
                    for d in details_payload
                    if isinstance(d, Mapping)
                )
                return BeatResult(
                    engine=str(payload.get("engine", "librosa")),
                    degraded=bool(payload.get("degraded", False)),
                    duration=float(payload.get("duration", 0.0)),
                    tempo=float(tempo) if tempo is not None else None,
                    beats=beats,
                    onsets=onsets,
                    confidence=(
                        float(confidence)
                        if confidence is not None
                        else _beat_confidence(beats, onsets)
                    ),
                    beat_details=beat_details,
                )
            except (ValueError, TypeError, AttributeError):
                pass  # unparseable stdout: fall through to the baseline
    pcm = _decode_mono_pcm(path, scratch_dir=scratch_dir, cancel=cancel)
    duration = float(pcm.size / _BEAT_SAMPLE_RATE)
    envelope, seconds_per_bin, band_fluxes = _beat_envelope(pcm)
    onsets = _onset_pick(envelope, seconds_per_bin)
    tempo = _tempo_autocorr(envelope, seconds_per_bin)
    beats = _beat_grid(onsets, tempo, duration) if tempo is not None else []
    beat_details = _beat_details(tuple(beats), band_fluxes, seconds_per_bin)
    return BeatResult(
        engine="numpy",
        degraded=True,
        duration=round(duration, 3),
        tempo=tempo,
        beats=tuple(beats),
        onsets=tuple(onsets),
        confidence=_beat_confidence(tuple(beats), tuple(onsets)),
        beat_details=beat_details,
    )
