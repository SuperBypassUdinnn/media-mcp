"""Image quality metrics and profile-calibrated quality tiers.

Purpose:
    Computes Laplacian sharpness, mean gray brightness, contrast std, and
    optional BRISQUE scores, classifying frames under ``photo``, ``ui``,
    ``motion``, or ``auto`` profiles.

Data & Logic Flow:
    Image path -> ``_image_stats`` -> ``quality_tier(metrics, profile)`` ->
    ``"poor" | "fair" | "good"``.

Key Components:
    - ``QUALITY_PROFILES`` / ``resolve_quality_profile``
    - ``_image_stats`` / ``_brisque_score`` / ``quality_tier``
"""

from __future__ import annotations

import threading
from pathlib import Path

from media.proc import MediaError

try:
    import cv2
except ImportError:
    cv2 = None

try:
    import brisque as _brisque_pkg
except ImportError:
    _brisque_pkg = None

_brisque_model = None
_BRISQUE_LOCK = threading.Lock()
_TIER_RANK = {"poor": 0, "fair": 1, "good": 2}


_BLUR_POOR = 100.0  # Laplacian variance below this is likely out of focus
_BLUR_GOOD = 500.0  # at or above this is acceptably sharp
_BRIGHT_DARK = 40.0  # mean gray below this is underexposed
_BRIGHT_BRIGHT = 210.0  # mean gray above this is overexposed
_BRIGHT_GOOD_MIN = 60.0  # good needs brightness at least this high
_BRIGHT_GOOD_MAX = 200.0  # good needs brightness at most this high
_CONTRAST_POOR_LOW = 25.0  # gray std below this is flat/low contrast
_CONTRAST_POOR_HIGH = 75.0  # gray std above this is harsh/high contrast
_CONTRAST_GOOD_MIN = 30.0  # good needs contrast at least this high
_CONTRAST_GOOD_MAX = 70.0  # good needs contrast at most this high
_BRISQUE_GOOD = 25.0  # BRISQUE score below this is good
_BRISQUE_POOR = 50.0  # BRISQUE score above this is poor

# Quality profile names accepted by `image_quality`/`media_image_quality`.
QUALITY_PROFILES = ("photo", "ui", "motion", "auto")
DEFAULT_QUALITY_PROFILE = "photo"

# Relaxed thresholds for flat-shaded UI cards and motion frames: crisp light
# (`#F4F7FC`, mean gray ~248) and dark (`#0B1020`, mean gray ~11) UI cards must
# not be penalized as photographic over/underexposure, and flat color fields
# keep their card edges sharp without needing photographic contrast bands.
_UI_BLUR_POOR = 60.0
_UI_BLUR_GOOD = 200.0
_UI_BRIGHT_DARK = 5.0
_UI_BRIGHT_BRIGHT = 250.0
_UI_BRIGHT_GOOD_MIN = 10.0
_UI_BRIGHT_GOOD_MAX = 250.0
_UI_CONTRAST_POOR_LOW = 4.0
_UI_CONTRAST_POOR_HIGH = 120.0
_UI_CONTRAST_GOOD_MIN = 8.0
_UI_CONTRAST_GOOD_MAX = 105.0


def resolve_quality_profile(metrics: dict[str, object], profile: str) -> str:
    """Resolve ``"auto"`` into ``"ui"`` or ``"photo"`` based on frame statistics."""
    if profile != "auto":
        return profile
    blur = float(metrics.get("blur_score", 0.0))
    bright = float(metrics.get("brightness", 128.0))
    if blur >= _UI_BLUR_GOOD and (bright > _BRIGHT_BRIGHT or bright < _BRIGHT_DARK):
        return "ui"
    return "photo"


def _thresholds_for(profile: str) -> dict[str, float]:
    """Return the blur/brightness/contrast thresholds for a quality profile.

    `photo` uses the photographic exposure bands; `ui` and `motion` relax them
    so crisp flat-shaded UI cards (light or dark canvas) grade on sharpness,
    clipping, and legibility instead of photographic exposure bands.
    """
    if profile in ("ui", "motion"):
        return {
            "blur_poor": _UI_BLUR_POOR,
            "blur_good": _UI_BLUR_GOOD,
            "bright_dark": _UI_BRIGHT_DARK,
            "bright_bright": _UI_BRIGHT_BRIGHT,
            "bright_good_min": _UI_BRIGHT_GOOD_MIN,
            "bright_good_max": _UI_BRIGHT_GOOD_MAX,
            "contrast_poor_low": _UI_CONTRAST_POOR_LOW,
            "contrast_poor_high": _UI_CONTRAST_POOR_HIGH,
            "contrast_good_min": _UI_CONTRAST_GOOD_MIN,
            "contrast_good_max": _UI_CONTRAST_GOOD_MAX,
        }
    return {
        "blur_poor": _BLUR_POOR,
        "blur_good": _BLUR_GOOD,
        "bright_dark": _BRIGHT_DARK,
        "bright_bright": _BRIGHT_BRIGHT,
        "bright_good_min": _BRIGHT_GOOD_MIN,
        "bright_good_max": _BRIGHT_GOOD_MAX,
        "contrast_poor_low": _CONTRAST_POOR_LOW,
        "contrast_poor_high": _CONTRAST_POOR_HIGH,
        "contrast_good_min": _CONTRAST_GOOD_MIN,
        "contrast_good_max": _CONTRAST_GOOD_MAX,
    }


def _image_stats(path: Path) -> dict[str, object]:
    """Compute quality metrics for one image file.

    Uses OpenCV's Laplacian variance as a model-free proxy for focus (blur)
    quality, plain grayscale statistics for brightness and contrast, and the
    BRISQUE no-reference IQA score (lower = better). Returns a plain dict
    consumable by both the server text renderer and unit tests without the MCP
    transport.
    """
    if cv2 is None:
        raise MediaError(
            "media_image_quality needs opencv-python-headless (cv2); install "
            "it into the server virtualenv, e.g. `uv pip install --python "
            "media/.venv/bin/python opencv-python-headless`"
        )
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        raise MediaError(f"could not decode image {path}; not an image cv2 reads")
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    blur = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    height, width = gray.shape
    channels = img.shape[2] if img.ndim == 3 else 1
    if channels == 3:
        means = [float(img[:, :, c].mean()) for c in range(3)]
    else:
        means = [float(gray.mean())]
    brightness = float(gray.mean())
    contrast = float(gray.std())
    size_bytes = path.stat().st_size if path.is_file() else 0
    fmt = path.suffix.lstrip(".").upper() or "(unknown)"
    brisque_score = _brisque_score(img)
    return {
        "width": int(width),
        "height": int(height),
        "resolution": int(width * height),
        "format": fmt,
        "size_bytes": int(size_bytes),
        "blur_score": round(blur, 2),
        "brightness": round(brightness, 2),
        "contrast": round(contrast, 2),
        "channels": [round(m, 2) for m in means],
        "brisque_score": brisque_score,
    }


def _brisque_score(img) -> float | None:
    """Compute the BRISQUE no-reference IQA score for an image array.

    Returns ``None`` when the `brisque` package is not installed or scoring
    fails, so the caller can degrade gracefully. The BRISQUE model is loaded
    once and reused across calls. Lazy model creation and every ``.score``
    call are serialized under ``_BRISQUE_LOCK`` so concurrent callers never
    initialize or query the model at the same time.
    """
    global _brisque_model
    if _brisque_pkg is None:
        return None
    with _BRISQUE_LOCK:
        if _brisque_model is None:
            _brisque_model = _brisque_pkg.BRISQUE()
        score = None
        try:
            rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            score = _brisque_model.score(rgb)
            return float(score)
        except (TypeError, ValueError):
            # `score` may return a numpy array or scalar; convert defensively.
            try:
                import numpy as np

                arr = np.asarray(score)
                return float(arr.item()) if arr.ndim == 0 else None
            except (TypeError, ValueError):
                return None
        except cv2.error:
            return None


def _blur_tier(blur: float, profile: str = DEFAULT_QUALITY_PROFILE) -> str:
    thresholds = _thresholds_for(profile)
    if blur < thresholds["blur_poor"]:
        return "poor"
    if blur >= thresholds["blur_good"]:
        return "good"
    return "fair"


def _brightness_tier(brightness: float, profile: str = DEFAULT_QUALITY_PROFILE) -> str:
    thresholds = _thresholds_for(profile)
    if (
        brightness < thresholds["bright_dark"]
        or brightness > thresholds["bright_bright"]
    ):
        return "poor"
    if thresholds["bright_good_min"] <= brightness <= thresholds["bright_good_max"]:
        return "good"
    return "fair"


def _contrast_tier(contrast: float, profile: str = DEFAULT_QUALITY_PROFILE) -> str:
    thresholds = _thresholds_for(profile)
    if (
        contrast < thresholds["contrast_poor_low"]
        or contrast > thresholds["contrast_poor_high"]
    ):
        return "poor"
    if thresholds["contrast_good_min"] <= contrast <= thresholds["contrast_good_max"]:
        return "good"
    return "fair"


def _brisque_tier(score: float | None) -> str:
    if score is None:
        return "fair"  # cannot assess, treat as neutral
    if score > _BRISQUE_POOR:
        return "poor"
    if score < _BRISQUE_GOOD:
        return "good"
    return "fair"


_TIER_RANK = {"poor": 0, "fair": 1, "good": 2}


def quality_tier(
    metrics: dict[str, object], profile: str = DEFAULT_QUALITY_PROFILE
) -> str:
    """Classify one image's quality into ``poor``, ``fair``, or ``good``.

    Each metric (blur, brightness, contrast, BRISQUE) is classified
    independently and the overall tier is the worst of them ("worst wins").
    ``poor`` when any metric is clearly bad; ``good`` when every metric is in
    a usable range; ``fair`` otherwise. A metric that cannot be measured
    (e.g. BRISQUE when the package is missing) is excluded from the worst-wins
    comparison rather than penalizing the image. `profile` selects the
    threshold set: `photo` uses photographic exposure bands, while `ui` and
    `motion` relax them (and skip natural-photo BRISQUE) for crisp UI cards.
    """
    active = resolve_quality_profile(metrics, profile)
    tiers = [
        _blur_tier(float(metrics["blur_score"]), active),
        _brightness_tier(float(metrics["brightness"]), active),
        _contrast_tier(float(metrics["contrast"]), active),
    ]
    if active == "photo" and metrics.get("brisque_score") is not None:
        tiers.append(_brisque_tier(metrics["brisque_score"]))
    return min(tiers, key=lambda t: _TIER_RANK[t])
