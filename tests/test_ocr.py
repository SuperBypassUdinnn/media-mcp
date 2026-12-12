"""Tests for OCR over tesseract and the value-change tracker."""

from __future__ import annotations

import asyncio
import struct
import subprocess
import zlib
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np
import pytest
from mcp.server.mcpserver.exceptions import ToolError

import media.server as server_mod
from media import media
from tests import fixtures

# Exactly as the brief writes them ------------------------------------------------


def test_ocr_recovers_burned_in_text(tmp_path):
    png = media.extract_frame(
        make_sample(tmp_path / "s.mp4", duration=4, text="LANJUT 42"), 2.0, None, 960
    )
    assert "LANJUT" in media.ocr_png(png).text.upper()


def test_tracking_finds_the_injected_jump():
    seq = [media.OcrResult(i * 0.5, "Nilai 80", 0.9) for i in range(4)]
    seq.append(media.OcrResult(2.0, "Nilai 48", 0.9))
    seq += [media.OcrResult(2.5 + i * 0.5, "Nilai 80", 0.9) for i in range(3)]
    found = media.track_values(seq)
    assert len(found) == 1
    assert found[0].timestamp == 2.0
    assert found[0].value == "48"
    assert found[0].before == "80" and found[0].after == "80"


def test_tracking_on_text_without_numbers_returns_nothing():
    seq = [media.OcrResult(i, "tidak ada angka", 0.8) for i in range(3)]
    assert media.track_values(seq) == []


def test_missing_language_pack_lists_available_languages(tmp_path):
    src = make_sample(tmp_path / "s.mp4", duration=4, text="LANJUT 42")
    png = media.extract_frame(src, 1.0, None, 320)
    with pytest.raises(media.MediaError) as err:
        media.ocr_png(png, lang="zzz")
    assert "eng" in str(err.value)


# Resolutions of the brief --------------------------------------------------------


def test_available_languages_include_eng():
    langs = media.ocr_available_langs()
    assert langs and "eng" in langs


def test_ocr_confidence_lands_in_the_unit_interval(tmp_path):
    png = media.extract_frame(
        make_sample(tmp_path / "s.mp4", duration=4, text="LANJUT 42"), 2.0, None, 960
    )
    result = media.ocr_png(png)
    assert "42" in result.text
    assert 0.0 < result.confidence <= 1.0


def test_featureless_white_frame_yields_empty_text_and_zero_confidence():
    result = media.ocr_png(_solid_png(320, 180, (255, 255, 255)))
    assert result.text == ""
    assert result.confidence == 0.0


def test_step_change_and_sequence_edges_yield_no_candidate():
    def seq(values):
        return [
            media.OcrResult(i * 0.5, f"Nilai {value}", 0.9)
            for i, value in enumerate(values)
        ]

    # A held step change equals its next neighbour, so it is no flicker.
    assert media.track_values(seq(["80", "48", "48", "48"])) == []
    # The ends are only ever neighbours, never candidates: a difference that
    # opens the sequence and one that closes it surface nothing.
    assert media.track_values(seq(["48", "80", "80", "80"])) == []
    assert media.track_values(seq(["80", "80", "80", "48"])) == []
    # With a genuine interior glitch, the ends stay out of the result.
    found = media.track_values(seq(["80", "80", "48", "80", "80"]))
    assert [(candidate.timestamp, candidate.value) for candidate in found] == [
        (1.0, "48")
    ]


def test_decimal_token_is_extracted():
    seq = [media.OcrResult(i * 0.5, "Nilai 12.5", 0.9) for i in range(3)]
    seq[1] = media.OcrResult(0.5, "Nilai 8.25", 0.9)
    found = media.track_values(seq)
    assert len(found) == 1
    assert found[0].value == "8.25"
    assert found[0].before == "12.5" and found[0].after == "12.5"


def test_value_flicker_fixture_is_found_by_real_ocr(tmp_path):
    clip = fixtures.make_value_flicker(tmp_path / "flick.mp4")
    results = []
    for timestamp in (3.5, 4.5, 5.5, 6.5):
        png = media.extract_frame(clip, timestamp, None, 960)
        # ocr_png receives only pixels; the caller stamps the real time.
        result = replace(media.ocr_png(png), timestamp=timestamp)
        assert any(ch.isdigit() for ch in result.text), (
            f"no digits OCR'd at {timestamp}s: {result.text!r}"
        )
        results.append(result)
    found = media.track_values(results)
    assert len(found) == 1
    assert found[0].timestamp == 4.5
    assert found[0].value != "80"
    assert found[0].before == "80" and found[0].after == "80"


# Standalone image resolutions of the brief ------------------------------------


def test_media_ocr_accepts_standalone_image(tmp_path, monkeypatch):
    """A source that decodes as an image is OCR'd as a single frame.

    ffprobe reports a VIDEO stream for a real PNG (png codec), so the source
    would enter the video branch and die if routing trusted `has_video` alone.
    Decode-first routing decodes the image first and OCRs it as one frame;
    the decode, the OCR, and the report rendering are all real.
    """
    png = _text_png(tmp_path / "sample.png", "LANJUT 42")

    report = asyncio.run(server_mod.media_ocr(str(png)))
    assert "LANJUT" in report.upper()


def test_media_ocr_image_rejects_timeline_params(tmp_path):
    """Explicit timeline params on a standalone image refuse with 'no timeline'."""
    png = _text_png(tmp_path / "sample.png", "LANJUT 42")

    with pytest.raises(ToolError, match="no timeline"):
        asyncio.run(server_mod.media_ocr(str(png), at=[1.0]))


def test_media_ocr_corrupt_image_names_the_file(tmp_path, monkeypatch):
    """A corrupt image raises a MediaError that names the file.

    Decode fails, so the existing video branch runs and its no-video-stream
    error names the corrupt file.
    """
    corrupt = tmp_path / "broken.png"
    corrupt.write_bytes(b"not an image")
    monkeypatch.setattr(media, "probe", _no_video_probe)

    with pytest.raises(ToolError, match="broken.png"):
        asyncio.run(server_mod.media_ocr(str(corrupt), at=None))


def test_media_ocr_real_probe_png_routes_to_image_branch(tmp_path, monkeypatch):
    """A real standalone image with the real ffprobe probe routes to the image branch.

    ffprobe reports a VIDEO stream for a real PNG (png codec), so a source
    routed on `has_video` alone would enter the video branch and die with a
    timestamp error. Decode-first routing must still OCR it as one image frame.
    """
    cache = tmp_path / "cache"
    monkeypatch.setenv("MEDIA_CACHE_DIR", str(cache))
    png = _text_png(tmp_path / "sample.png", "LANJUT 42")

    report = asyncio.run(server_mod.media_ocr(str(png)))

    assert "LANJUT" in report.upper()
    assert "a timestamp is required" not in report


def test_media_ocr_image_at_none_raises_no_timeline(tmp_path, monkeypatch):
    """`at=None` on a standalone image raises the "no timeline" MediaError.

    The image decodes successfully, so the image branch runs and
    `_refuse_image_timeline_params` rejects the explicit `at=None` before any
    timeline handling can be attempted.
    """
    cache = tmp_path / "cache"
    monkeypatch.setenv("MEDIA_CACHE_DIR", str(cache))
    png = _text_png(tmp_path / "sample.png", "LANJUT 42")

    with pytest.raises(ToolError, match="no timeline"):
        asyncio.run(server_mod.media_ocr(str(png), at=None))


# Helpers ----------------------------------------------------------------------


def _no_video_probe(path: Path) -> media.ProbeResult:
    """Probe stand-in: every source reports no video stream."""
    return media.ProbeResult(
        duration=0.0,
        width=0,
        height=0,
        fps=0.0,
        video_codec="",
        audio_codec="",
        has_video=False,
        has_audio=False,
        audio_offset=0.0,
        size_bytes=0,
    )


def _text_png(path: Path, text: str) -> Path:
    """Write a crisp PNG rendering `text` in black on white."""
    image = np.full((240, 320, 3), 255, dtype=np.uint8)
    cv2.putText(
        image,
        text,
        (30, 140),
        cv2.FONT_HERSHEY_SIMPLEX,
        1.1,
        (0, 0, 0),
        2,
        cv2.LINE_AA,
    )
    cv2.imwrite(str(path), image)
    return path


def make_sample(path: Path, **kwargs) -> Path:
    """The brief calls an unqualified `make_sample`; bind the real fixture."""
    return fixtures.make_sample(path, **kwargs)


def _solid_png(width: int, height: int, rgb: tuple[int, int, int]) -> bytes:
    """Build a solid-color PNG with the standard library alone."""

    def chunk(kind: bytes, payload: bytes) -> bytes:
        body = kind + payload
        return (
            struct.pack(">I", len(payload)) + body + struct.pack(">I", zlib.crc32(body))
        )

    header = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    row = b"\x00" + bytes(rgb) * width
    return (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", header)
        + chunk(b"IDAT", zlib.compress(row * height))
        + chunk(b"IEND", b"")
    )


def test_a_failing_language_listing_never_masks_the_original_ocr_error(monkeypatch):
    """The listing is a courtesy: its own failure is appended, not substituted.

    A missing language pack is the failure the caller has to act on, so the
    message must survive even when asking tesseract which packs exist fails too.
    """
    done = subprocess.CompletedProcess(
        args=["tesseract", "-", "-", "-l", "ind", "--psm", "6", "tsv"],
        returncode=1,
        stdout="",
        stderr="Error opening data file /usr/share/tessdata/ind.traineddata",
    )

    def boom() -> list[str]:
        raise media.MediaError("tesseract could not list its languages: exited 1")

    monkeypatch.setattr(media, "ocr_available_langs", boom)
    error = media._ocr_failure(done, "ind")

    assert isinstance(error, media.MediaError)
    message = str(error)
    assert "no language pack 'ind'" in message
    assert "Error opening data file" in message
    assert "the language listing also failed" in message
