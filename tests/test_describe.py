"""Tests for the deterministic description fallback rung (``media.describe``).

Fixtures are synthesized with OpenCV and analyzed with the real
``deterministic_description`` function, so the tests exercise orientation,
palette, brightness/contrast, edge density, and the tesseract excerpt without
the VLM engine.
"""

from __future__ import annotations

from pathlib import Path

import media.describe


def _write_png(
    path: Path, width: int, height: int, color: tuple[int, int, int]
) -> None:
    """Write a solid-color PNG with OpenCV (BGR)."""
    import numpy as np

    cv2 = __import__("cv2")
    img = np.full((height, width, 3), color, dtype=np.uint8)
    cv2.imwrite(str(path), img)


def _write_text_png(path: Path, text: str) -> None:
    """Write a white PNG with large black rendered text."""
    import numpy as np

    cv2 = __import__("cv2")
    img = np.full((300, 700, 3), 255, dtype=np.uint8)
    cv2.putText(img, text, (60, 170), cv2.FONT_HERSHEY_SIMPLEX, 3, (0, 0, 0), 7)
    cv2.imwrite(str(path), img)


def _core_keys() -> set[str]:
    return {"source", "description", "engine", "rung", "degraded", "detail"}


def test_deterministic_description_solid_color(tmp_path):
    path = tmp_path / "red.png"
    _write_png(path, 320, 240, (0, 0, 255))  # BGR #ff0000
    record = media.describe.deterministic_description(path)
    assert set(record.keys()) == _core_keys()
    assert record["source"] == str(path)
    assert record["description"]
    assert record["engine"] == "deterministic"
    assert record["rung"] == "deterministic"
    assert record["degraded"] is True
    assert record["detail"] == "detailed"
    assert "text_excerpt" not in record
    lowered = record["description"].lower()
    assert "landscape" in lowered
    assert "#ff0000" in lowered
    assert "low edge density" in lowered


def test_deterministic_description_orientation_portrait(tmp_path):
    path = tmp_path / "portrait.png"
    _write_png(path, 240, 320, (10, 200, 50))
    record = media.describe.deterministic_description(path)
    assert "portrait" in record["description"].lower()


def test_deterministic_description_orientation_square(tmp_path):
    path = tmp_path / "square.png"
    _write_png(path, 300, 300, (10, 200, 50))
    record = media.describe.deterministic_description(path)
    assert "square" in record["description"].lower()


def test_deterministic_description_text_excerpt(tmp_path):
    text_path = tmp_path / "sample.png"
    _write_text_png(text_path, "SAMPLE")
    record = media.describe.deterministic_description(text_path)
    assert "text_excerpt" in record
    assert "SAMPLE" in record["text_excerpt"].upper()
    assert len(record["text_excerpt"]) <= 200
    assert "Readable text present." in record["description"]

    silent_path = tmp_path / "silent.png"
    _write_png(silent_path, 200, 100, (120, 140, 160))
    silent = media.describe.deterministic_description(silent_path)
    assert "text_excerpt" not in silent
    assert "no readable text." in silent["description"].lower()


def test_deterministic_description_is_deterministic(tmp_path):
    path = tmp_path / "noise.png"
    _write_png(path, 400, 300, (70, 130, 200))
    first = media.describe.deterministic_description(path)
    second = media.describe.deterministic_description(path)
    assert first == second
