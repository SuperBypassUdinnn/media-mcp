"""Deterministic image-description fallback rung.

Purpose:
    Pure-OpenCV/numpy heuristics (orientation, palette, brightness, contrast,
    edge density) plus a tesseract excerpt, consumed by ``media_describe`` when
    the VLM engine is missing or broken. No torch, no network: the output is
    identical across runs on the same input.

Data & Logic Flow:
    Image path -> ``media.iqa._image_stats`` (brightness/contrast) and further
    cv2 decodes -> downscaled kmeans palette (K=3, seeded RNG) and Canny edge
    density -> ``media.ocr.ocr_png`` excerpt (confidence >= 0.6) -> one
    sentence of measured facts.
"""

from __future__ import annotations

from pathlib import Path

from media.iqa import _image_stats
from media.ocr import ocr_png
from media.proc import MediaError

try:
    import cv2
except ImportError:  # pragma: no cover - cv2 is a hard runtime dependency here
    cv2 = None

_PALETTE_SIZE = (64, 64)
_PALETTE_K = 3
_KMEANS_MAX_ITER = 50
_KMEANS_EPS = 0.1
_EDGE_LOW = 15.0
_EDGE_MEDIUM = 50.0
_TEXT_CONFIDENCE = 0.6
_EXCERPT_MAX_CHARS = 200


def _hex_from_bgr(center) -> str:
    blue, green, red = (round(float(value)) for value in center)
    return f"#{red:02X}{green:02X}{blue:02X}"


def _require_cv2() -> None:
    if cv2 is None:
        raise MediaError(
            "deterministic_description needs opencv-python-headless (cv2); "
            "install it into the server virtualenv, e.g. `uv pip install "
            "--python media/.venv/bin/python opencv-python-headless`"
        )


def _read_image(path: Path):
    """Decode one image file, raising MediaError when cv2 cannot read it."""
    _require_cv2()
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        raise MediaError(f"could not decode image {path}; not an image cv2 reads")
    return img


def _palette(path: Path) -> list[str]:
    """Dominant colors of the image: 64x64 downscale, kmeans K=3, hex uppercase."""
    img = _read_image(path)
    small = cv2.resize(img, _PALETTE_SIZE, interpolation=cv2.INTER_AREA)
    pixels = small.reshape(-1, 3).astype("float32")
    criteria = (
        cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER,
        _KMEANS_MAX_ITER,
        _KMEANS_EPS,
    )
    # KMEANS_PP_CENTERS initializes from the RNG, so pin the seed right before
    # the call and re-pin on every call: identical input => identical palette.
    cv2.setRNGSeed(0)
    _, _labels, centers = cv2.kmeans(
        pixels, _PALETTE_K, None, criteria, 1, cv2.KMEANS_PP_CENTERS
    )
    return [_hex_from_bgr(center) for center in centers]


def _edge_density(path: Path) -> str:
    """Qualitative Canny edge density: low / medium / high."""
    img = _read_image(path)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, 100, 200)
    mean = float(edges.mean())
    if mean < _EDGE_LOW:
        return "low"
    if mean < _EDGE_MEDIUM:
        return "medium"
    return "high"


def _text_excerpt(path: Path) -> tuple[str | None, str]:
    """Return (excerpt, phrase); excerpt is None when tesseract finds no
    confident text (confidence >= 0.6)."""
    try:
        result = ocr_png(path.read_bytes(), psm=6, lang="eng")
    except MediaError:
        return None, "no readable text."
    if result.confidence >= _TEXT_CONFIDENCE and result.text.strip():
        excerpt = " ".join(result.text.split())[:_EXCERPT_MAX_CHARS]
        return excerpt, "Readable text present."
    return None, "no readable text."


def deterministic_description(path: Path) -> dict[str, object]:
    """Build one deterministic, one-sentence description of an image file.

    Returns exactly ``{"source", "description", "engine", "rung", "degraded",
    "detail"}`` plus ``text_excerpt`` only when tesseract finds confident text.
    """
    path = Path(path)
    stats = _image_stats(path)
    width = int(stats["width"])
    height = int(stats["height"])
    if width > height:
        orientation = "landscape"
    elif height > width:
        orientation = "portrait"
    else:
        orientation = "square"

    palette = _palette(path)
    brightness = float(stats["brightness"]) / 255.0
    contrast = float(stats["contrast"]) / 255.0
    edge_quality = _edge_density(path)
    excerpt, text_phrase = _text_excerpt(path)

    description = (
        f"{orientation.capitalize()} photo, dominant colors "
        f"{'/'.join(palette)}, brightness {brightness:.2f}, "
        f"contrast {contrast:.2f}, {edge_quality} edge density, {text_phrase}"
    )

    record: dict[str, object] = {
        "source": str(path),
        "description": description,
        "engine": "deterministic",
        "rung": "deterministic",
        "degraded": True,
        "detail": "detailed",
    }
    if excerpt is not None:
        record["text_excerpt"] = excerpt
    return record
