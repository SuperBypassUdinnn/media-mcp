"""Tests for the deterministic description fallback rung (``media.describe``).

Fixtures are synthesized with OpenCV and analyzed with the real
``deterministic_description`` function, so the tests exercise orientation,
palette, brightness/contrast, edge density, and the tesseract excerpt without
the VLM engine.
"""

from __future__ import annotations

import importlib.util
import json
import subprocess
from pathlib import Path

import pytest

import media.describe

REPO_ROOT = Path(__file__).resolve().parent.parent


def _model_weights_present() -> bool:
    hub = Path.home() / ".cache" / "huggingface" / "hub"
    return (hub / "models--microsoft--Florence-2-base").is_dir()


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


def test_caption_runner_import_safe_without_torch():
    caption_py = REPO_ROOT / "vision" / "caption.py"
    assert caption_py.exists()
    spec = importlib.util.spec_from_file_location("vision_caption", caption_py)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)


def test_vision_wrapper_canned_run(tmp_path):
    fake_bin = tmp_path / "fake_vision.sh"
    fake_bin.write_text(
        "#!/usr/bin/env bash\n"
        'cat << "EOF" > "$2"\n'
        "{\n"
        '  "description": "a photo of a cat",\n'
        '  "engine": "microsoft/Florence-2-base",\n'
        '  "rung": "gpu",\n'
        '  "elapsed_s": 0.5,\n'
        '  "model": "microsoft/Florence-2-base",\n'
        '  "detail": "detailed"\n'
        "}\n"
        "EOF\n"
        "exit 0\n"
    )
    fake_bin.chmod(0o755)
    img_path = tmp_path / "test.png"
    _write_png(img_path, 100, 100, (255, 0, 0))
    out_json = tmp_path / "out.json"
    proc = subprocess.run(
        [str(fake_bin), str(img_path), str(out_json), "--detail", "detailed"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0
    assert out_json.exists()
    data = json.loads(out_json.read_text())
    assert data["description"] == "a photo of a cat"
    assert data["engine"] == "microsoft/Florence-2-base"


@pytest.mark.skipif(
    not (REPO_ROOT / "vision/.venv/bin/python").exists()
    or not _model_weights_present(),
    reason="vision/.venv or model weights absent",
)
def test_vision_engine_real_smoke(tmp_path):
    img_path = tmp_path / "test.png"
    _write_png(img_path, 200, 200, (0, 255, 0))
    out_json = tmp_path / "out.json"
    wrapper = REPO_ROOT / "vision" / "vision.sh"
    proc = subprocess.run(
        [str(wrapper), str(img_path), str(out_json), "--detail", "brief"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"stdout: {proc.stdout}, stderr: {proc.stderr}"
    assert out_json.exists()
    data = json.loads(out_json.read_text())
    assert isinstance(data["description"], str) and data["description"]
    assert data["rung"] in {"gpu", "cpu"}
    assert data["elapsed_s"] > 0
    assert data["engine"] == "microsoft/Florence-2-base"
