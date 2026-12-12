"""Tests for the deterministic description fallback rung (``media.describe``).

Fixtures are synthesized with OpenCV and analyzed with the real
``deterministic_description`` function, so the tests exercise orientation,
palette, brightness/contrast, edge density, and the tesseract excerpt without
the VLM engine.
"""

from __future__ import annotations

import asyncio
import importlib.util
import json
import subprocess
from pathlib import Path

import pytest

import media.describe
import media.server
import media.server_config
import media.server_work_describe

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


def _fake_vision_bin(
    tmp_path,
    description="a photo of a cat",
    rung="gpu",
    model="microsoft/Florence-2-base",
    exit_code=0,
    malformed=False,
):
    """Write a fake vision.sh that writes canned JSON to argv[2] and exits."""
    if malformed:
        payload = "{not valid json"
    else:
        payload = (
            "{\n"
            f'  "description": "{description}",\n'
            f'  "engine": "microsoft/Florence-2-base",\n'
            f'  "rung": "{rung}",\n'
            '  "elapsed_s": 0.5,\n'
            f'  "model": "{model}",\n'
            '  "detail": "detailed"\n'
            "}\n"
        )
    fake = tmp_path / "fake_vision.sh"
    fake.write_text(
        f"#!/usr/bin/env bash\ncat > \"$2\" <<'EOF'\n{payload}EOF\nexit {exit_code}\n"
    )
    fake.chmod(0o755)
    return fake


def test_media_describe_batch_via_fake_bin(tmp_path, monkeypatch):
    cache = tmp_path / "cache"
    cache.mkdir()
    monkeypatch.setenv("MEDIA_CACHE_DIR", str(cache))
    monkeypatch.setenv("MEDIA_VISION_BIN", str(_fake_vision_bin(tmp_path)))

    img1 = tmp_path / "a.png"
    img2 = tmp_path / "b.png"
    _write_png(img1, 100, 100, (255, 0, 0))
    _write_png(img2, 100, 100, (0, 255, 0))

    result = asyncio.run(media.server.media_describe([str(img1), str(img2)]))
    assert result.startswith("# media_describe")
    assert str(img1) in result and str(img2) in result
    assert "Rung: gpu" in result
    # One descriptions.json artifact per source.
    descs = sorted(cache.rglob("descriptions.json"))
    assert len(descs) == 2
    for desc in descs:
        payload = json.loads(desc.read_text())
        assert payload["rung"] == "gpu"
        assert payload["engine"].startswith("vision/caption.py (model ")
        assert payload["key"]


def test_media_describe_mixed_batch_skips_corrupt(tmp_path, monkeypatch):
    cache = tmp_path / "cache"
    cache.mkdir()
    monkeypatch.setenv("MEDIA_CACHE_DIR", str(cache))
    monkeypatch.setenv("MEDIA_VISION_BIN", str(_fake_vision_bin(tmp_path)))

    good = tmp_path / "good.png"
    corrupt = tmp_path / "corrupt.png"
    _write_png(good, 100, 100, (255, 0, 0))
    corrupt.write_bytes(b"not an image")

    result = asyncio.run(media.server.media_describe([str(good), str(corrupt)]))
    # Tool succeeds even though one source is corrupt.
    assert result.startswith("# media_describe")
    assert str(good) in result
    assert "skipped:" in result
    assert str(corrupt) in result


def test_media_describe_deterministic_rung_without_engine(tmp_path, monkeypatch):
    cache = tmp_path / "cache"
    cache.mkdir()
    monkeypatch.setenv("MEDIA_CACHE_DIR", str(cache))
    monkeypatch.delenv("MEDIA_VISION_BIN", raising=False)
    monkeypatch.setattr(
        media.server_work_describe, "_VISION_WRAPPER", Path("/nonexistent")
    )

    img = tmp_path / "img.png"
    _write_png(img, 100, 100, (255, 0, 0))

    result = asyncio.run(media.server.media_describe([str(img)]))
    assert result.startswith("# media_describe")
    assert "Rung: deterministic" in result
    assert "skipped:" in result  # degradation note
    payload = json.loads(next(cache.rglob("descriptions.json")).read_text())
    assert payload["rung"] == "deterministic"
    assert payload["degraded"] is True


def test_media_describe_broken_engine_falls_back(tmp_path, monkeypatch):
    cache = tmp_path / "cache"
    cache.mkdir()
    monkeypatch.setenv("MEDIA_CACHE_DIR", str(cache))
    img = tmp_path / "img.png"
    _write_png(img, 100, 100, (255, 0, 0))

    # Malformed JSON, exit 0.
    monkeypatch.setenv(
        "MEDIA_VISION_BIN", str(_fake_vision_bin(tmp_path, exit_code=0, malformed=True))
    )
    result = asyncio.run(media.server.media_describe([str(img)]))
    assert result.startswith("# media_describe")
    payload = json.loads(next(cache.rglob("descriptions.json")).read_text())
    assert payload["rung"] == "deterministic"

    # Non-zero exit.
    monkeypatch.setenv("MEDIA_VISION_BIN", str(_fake_vision_bin(tmp_path, exit_code=1)))
    result = asyncio.run(media.server.media_describe([str(img)]))
    assert result.startswith("# media_describe")
    payload = json.loads(next(cache.rglob("descriptions.json")).read_text())
    assert payload["rung"] == "deterministic"


def test_media_describe_batch_cap_reported(tmp_path, monkeypatch):
    cache = tmp_path / "cache"
    cache.mkdir()
    monkeypatch.setenv("MEDIA_CACHE_DIR", str(cache))
    monkeypatch.setattr(media.server_config, "DESCRIBE_BATCH_CAP", 2)
    monkeypatch.setenv("MEDIA_VISION_BIN", str(_fake_vision_bin(tmp_path)))

    img1 = tmp_path / "a.png"
    img2 = tmp_path / "b.png"
    img3 = tmp_path / "c.png"
    _write_png(img1, 100, 100, (255, 0, 0))
    _write_png(img2, 100, 100, (0, 255, 0))
    _write_png(img3, 100, 100, (0, 0, 255))

    result = asyncio.run(media.server.media_describe([str(img1), str(img2), str(img3)]))
    assert "capped:" in result
    assert "2" in result
    descs = sorted(cache.rglob("descriptions.json"))
    assert len(descs) == 2


def test_media_describe_invalid_detail(tmp_path, monkeypatch):
    cache = tmp_path / "cache"
    cache.mkdir()
    monkeypatch.setenv("MEDIA_CACHE_DIR", str(cache))
    img = tmp_path / "img.png"
    _write_png(img, 100, 100, (255, 0, 0))
    with pytest.raises(Exception) as excinfo:
        asyncio.run(media.server.media_describe([str(img)], detail="verbose"))
    assert "detail" in str(excinfo.value).lower()


def test_media_describe_empty_sources(tmp_path, monkeypatch):
    cache = tmp_path / "cache"
    cache.mkdir()
    monkeypatch.setenv("MEDIA_CACHE_DIR", str(cache))
    with pytest.raises(Exception) as excinfo:
        asyncio.run(media.server.media_describe([]))
    assert "sources" in str(excinfo.value).lower()
