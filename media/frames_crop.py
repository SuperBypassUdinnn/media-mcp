"""Crop geometry resolution, auto-crop detection, and tile label styling.

Purpose:
    Resolves explicit, auto-cropped, and motion-bounded frame crops plus
    compact bottom-right translucent badge labels and system font discovery.

Data & Logic Flow:
    Crop spec + ``ProbeResult`` -> ``resolve_crop`` -> ``Box``; tile labels ->
    ``_label_ass_document`` / ``_label_tile``.

Key Components:
    - ``Box`` / ``resolve_crop`` / ``resolve_font``
    - ``_label_tile`` / ``_label_ass_document``
"""

from __future__ import annotations

import math
import os
import sys as _sys
import tempfile
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

from media.probe import ProbeResult
from media.proc import MediaError, _plain_decimal, run_child

_AUTOCROP_TILE_WIDTH = 64
_AUTOCROP_MIN_TILES = 2
_AUTOCROP_MAX_TILES = 32
_AUTOCROP_DIFF_STEP = 16
_AUTOCROP_BUSY_TILES = 0.9
_LABEL_FONT_REFERENCE_WIDTH = 640
_LABEL_FONT_REFERENCE_SIZE = 24
_LABEL_FONT_SIZE_MIN = 14
_LABEL_FONT_SIZE_MAX = 28


def _f_get(name: str, default):
    mod = _sys.modules.get("media.media")
    return getattr(mod, name, default) if mod is not None else default


def _staging_dir(prefix: str, scratch_dir: Path | None) -> tempfile.TemporaryDirectory:
    """A temporary directory, under `scratch_dir` when the caller chose one."""
    if scratch_dir is None:
        return tempfile.TemporaryDirectory(prefix=prefix)
    return tempfile.TemporaryDirectory(prefix=prefix, dir=scratch_dir)


@dataclass(frozen=True)
class Box:
    """An integer rectangle in frame pixels: top-left corner and extent.

    `resolve_crop` produces these in frame coordinates (never negative,
    never past the measured frame edge) and the auto-crop mask maths
    produces tile-space boxes of the same shape for the caller to scale.
    """

    x: int
    y: int
    width: int
    height: int


def resolve_crop(
    spec: str | dict | None,
    probe: ProbeResult,
    path: Path,
    start: float,
    end: float,
    fps: float,
    pad: int = 8,
) -> Box | None:
    """Resolve a crop request into a `Box` in frame pixels, or None for none.

    `None` means the whole frame stays. An explicit mapping must carry every
    one of the `x`, `y`, `width`, `height` keys — a missing key is a
    `MediaError` naming it — and the box must fit inside the frame probe
    measured, with that measured size in the rejection message. The string
    `"auto"` runs one ffmpeg pass over the clamped window (clamping past-the-
    end windows is what keeps the tile grid exactly filled, because `tile`
    pads an under-filled grid with black and the difference mask would then
    see motion that is only padding): it downscales the window to
    `_AUTOCROP_TILE_WIDTH`-wide gray tiles, marks the cells whose values move
    more than `_AUTOCROP_DIFF_STEP` across the tiles, and scales the marked
    bounding box back to frame pixels padded by `pad` and clamped. A
    motionless window, and one where 90 percent or more of all cells move
    (frame-filling motion or black padding), resolves to None so the design's
    full-frame fallback applies. Anything other string is a `MediaError`.
    """
    if spec is None:
        return None
    if isinstance(spec, Mapping):
        return _explicit_box(spec, probe)
    if spec == "auto":
        return _auto_box(probe, Path(path), start, end, fps, pad)
    raise MediaError(
        f"crop spec must be None, 'auto', or a mapping with x/y/width/height "
        f"keys, not {spec!r}"
    )


def resolve_font() -> Path | None:
    """Find a font file for burned-in labels, or None when nothing qualifies.

    `MEDIA_FONT_FILE` wins when it is set — the set-but-missing case returns
    None on purpose, honouring the owner's miss rather than second-guessing
    it. Otherwise `fc-match monospace` decides, and its file returns only if
    it exists. A missing fontconfig binary, a failed match, or a reported
    path that does not exist are all None with no exception: the design
    forbids losing a frame set to a font. This is the one environment read
    in this module, and it reads only `MEDIA_FONT_FILE`.
    """
    env_value = os.environ.get("MEDIA_FONT_FILE")
    if env_value:
        path = Path(env_value)
        return path if path.exists() else None
    try:
        done = run_child(
            ["fc-match", "monospace", "--format", "%{file}\t%{family}\n"],
            timeout_seconds=30,
        )
    except MediaError:
        return None
    if done.returncode != 0:
        return None
    first = next((line for line in done.stdout.splitlines() if line.strip()), "")
    reported = first.split("\t")[0].strip()
    if not reported:
        return None
    path = Path(reported)
    return path if path.is_file() else None


def _explicit_box(spec: Mapping, probe: ProbeResult) -> Box:
    """Validate an explicit crop mapping against the probe's measured frame.

    Every key is required and named when missing; values must be plain
    numbers (integer-valued is enough, so `128.0` is accepted); and the
    resulting rectangle must lie inside the frame, with the measured frame
    size quoted in the rejection so the caller can correct the spec against
    the file that actually exists.
    """
    values: dict[str, int] = {}
    for key in ("x", "y", "width", "height"):
        if key not in spec:
            raise MediaError(
                f"crop dict is missing the required key '{key}' (crop needs "
                f"all of x, y, width, height)"
            )
        value = spec[key]
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise MediaError(f"crop key '{key}' must be a number, not {value!r}")
        values[key] = int(value)
    box = Box(values["x"], values["y"], values["width"], values["height"])
    if (
        box.x < 0
        or box.y < 0
        or box.width <= 0
        or box.height <= 0
        or box.x + box.width > probe.width
        or box.y + box.height > probe.height
    ):
        raise MediaError(
            f"crop box (x={box.x}, y={box.y}, width={box.width}, "
            f"height={box.height}) does not fit inside the measured frame "
            f"{probe.width}x{probe.height} of the source"
        )
    return box


def _auto_box(
    probe: ProbeResult,
    path: Path,
    start: float,
    end: float,
    fps: float,
    pad: int,
) -> Box | None:
    """Measure one tiled pass over the window and scale its motion box back.

    The raw read must be exactly `tiles * tw * th` gray bytes — a shorter or
    longer payload is a truncated (or corrupted) pipeline read and a
    `MediaError`, naming the path and both byte counts. Grid geometry comes
    from the probe's own measured width and height so the scale back is
    faithful.
    """
    if not probe.has_video or probe.width <= 0 or probe.height <= 0:
        raise MediaError(f"auto crop has no measured frame to work from for {path}")
    start = max(0.0, float(start))
    end = min(float(end), probe.duration)
    span = end - start
    if span <= 0.0:
        return None
    tiles = max(_AUTOCROP_MIN_TILES, min(round(span * float(fps)), _AUTOCROP_MAX_TILES))
    tw = _AUTOCROP_TILE_WIDTH
    th = max(2, (tw * probe.height // probe.width) & ~1)
    argv = [
        "ffmpeg",
        "-hide_banner",
        "-nostdin",
        "-ss",
        _plain_decimal(start),
        "-t",
        _plain_decimal(span),
        "-i",
        str(path),
        "-vf",
        (
            f"fps={_plain_decimal(float(fps))},trim=end_frame={tiles},"
            f"scale={tw}:{th},tile={tiles}x1"
        ),
        "-frames:v",
        "1",
        "-pix_fmt",
        "gray",
        "-f",
        "rawvideo",
        "-",
    ]
    done = _f_get("run_child", run_child)(argv, stdin_bytes=b"")
    raster = done.stdout.encode("latin-1")
    expected = tiles * tw * th
    if done.returncode != 0 or len(raster) != expected:
        raise MediaError(
            f"auto crop over window [{start}, {end}] of {path} measured "
            f"{len(raster)} raw gray bytes where {expected} were required "
            f"for a {tiles}-tile {tw}x{th} grid (exit code {done.returncode})"
        )
    tile_box = _motion_box(raster, tw, th, tiles)
    if tile_box is None:
        return None
    return _scale_tile_box_back(tile_box, probe.width, probe.height, tw, th, pad)


def _motion_box(
    raster: bytes, tile_width: int, tile_height: int, tiles: int
) -> Box | None:
    """Locate the moving cells of a tiled gray raster and shrink them to a box.

    Pure maths on the bytes, unit-testable without ffmpeg: the grid is
    `tiles` `tile_width`x`tile_height` tiles side by side exactly as ffmpeg's
    `tile=<n>x1` emits them, so cell `(dy, dx)` of tile `t` is
    `raster[dy * stride + t * tile_width + dx]`. A cell is marked when its
    value span across the tiles exceeds `_AUTOCROP_DIFF_STEP`; the marked
    cells' bounding box comes back in tile coordinates. No marked cell means
    nothing moved (None), and 90 percent or more of all cells marked means
    the result is either frame-filling motion or a black-padded grid — both
    poison for a crop, both resolving to None.
    """
    stride = tile_width * tiles
    marked: list[tuple[int, int]] = []
    for dy in range(tile_height):
        row_base = dy * stride
        for dx in range(tile_width):
            values = [raster[row_base + t * tile_width + dx] for t in range(tiles)]
            if max(values) - min(values) > _AUTOCROP_DIFF_STEP:
                marked.append((dy, dx))
    if not marked:
        return None
    if len(marked) >= _AUTOCROP_BUSY_TILES * (tile_height * tile_width):
        # All or nearly all cells moving is the black-padding poison detector
        # just as much as an honest frame-filling motion: no crop result.
        return None
    xs = [dx for _, dx in marked]
    ys = [dy for dy, _ in marked]
    return Box(
        x=min(xs),
        y=min(ys),
        width=max(xs) - min(xs) + 1,
        height=max(ys) - min(ys) + 1,
    )


def _scale_tile_box_back(
    tile_box: Box, width: int, height: int, tw: int, th: int, pad: int
) -> Box:
    """Scale a tile-space box back to frame pixels, pad it, and clamp it.

    `sx` and `sy` come from the probe's measured frame over the measured
    grid, the box grows by `pad` on every side, and the clamps keep the
    result a legal rectangle: non-negative corner, positive extent, and
    inside the frame.
    """
    sx = width / tw
    sy = height / th
    x0 = int(tile_box.x * sx)
    y0 = int(tile_box.y * sy)
    x1 = math.ceil((tile_box.x + tile_box.width) * sx)
    y1 = math.ceil((tile_box.y + tile_box.height) * sy)
    x0 = max(0, x0 - pad)
    y0 = max(0, y0 - pad)
    x1 = min(width, x1 + pad)
    y1 = min(height, y1 + pad)
    return Box(x0, y0, max(1, x1 - x0), max(1, y1 - y0))


def _label_font_size(width: int) -> int:
    """Compute a restrained badge font size for a tile of pixel `width`."""
    scaled = round(width * _LABEL_FONT_REFERENCE_SIZE / _LABEL_FONT_REFERENCE_WIDTH)
    return min(_LABEL_FONT_SIZE_MAX, max(_LABEL_FONT_SIZE_MIN, scaled))


def _label_tile(
    frame: bytes,
    timestamp: float,
    dimensions: tuple[int, int],
    family: str,
    font: Path,
    scratch_dir: Path | None = None,
) -> bytes:
    """Burn `HH:MM:SS.mmm` into one frame's bottom-right corner through `ass`.

    One ASS document per tile because the text differs per tile; `fontsdir`
    points at the font's own directory so a resolved family always loads.
    The glyph size scales with the tile width and is clamped to
    `[_LABEL_FONT_SIZE_MIN, _LABEL_FONT_SIZE_MAX]`, keeping labels legible on
    contact sheets and unobtrusive on 1280px+ individual frames. Fontconfig
    noise on stderr is not failure: only the exit code and an empty payload
    decide. `scratch_dir` selects where the ASS document is staged, exactly
    as `render_sheet` documents it.
    """
    width, height = dimensions
    size = _label_font_size(width)
    with _staging_dir("media-ass-", scratch_dir) as scratch:
        document = Path(scratch) / "label.ass"
        document.write_text(
            _label_ass_document(
                width,
                height,
                _timestamp_label(timestamp),
                family,
                size,
            ),
            encoding="utf-8",
        )
        argv = [
            "ffmpeg",
            "-hide_banner",
            "-nostdin",
            "-f",
            "image2pipe",
            "-vcodec",
            "mjpeg"
            if _f_get("sniff_image_format", lambda _b: "png")(frame) == "jpeg"
            else "png",
            "-i",
            "-",
            "-frames:v",
            "1",
            "-vf",
            (f"ass={_filter_quote(document)}:fontsdir={_filter_quote(font.parent)}"),
            "-f",
            "image2pipe",
            "-vcodec",
            "png",
            "-",
        ]
        done = run_child(argv, stdin_bytes=frame)
        labelled = done.stdout.encode("latin-1")
        if done.returncode != 0 or not labelled:
            raise MediaError(
                f"label burn for the tile at {timestamp}s failed: ffmpeg "
                f"exited {done.returncode}; captured stderr: "
                f"{done.stderr.strip() or '(none)'}"
            )
        return labelled


def _label_ass_document(
    width: int, height: int, text: str, family: str, size: int
) -> str:
    """Generate the ASS document carrying one bottom-right timestamp badge.

    `PlayResX`/`PlayResY` match the tile so coordinates stay honest.
    `Alignment=3` anchors the badge at the bottom-right margin so top-left
    headlines and icons remain unobstructed, while `BorderStyle=3` renders a
    compact translucent dark pill (`OutlineColour=&H55000000`,
    `BackColour=&H99000000`, `Outline=4`, `Shadow=0`) behind crisp white text
    for contrast on both light and dark frames.
    """
    return (
        "[Script Info]\n"
        "ScriptType: v4.00+\n"
        f"PlayResX: {width}\n"
        f"PlayResY: {height}\n"
        "ScaledBorderAndShadow: yes\n"
        "WrapStyle: 2\n"
        "\n"
        "[V4+ Styles]\n"
        "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour"
        ", OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX"
        ", ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment"
        ", MarginL, MarginR, MarginV, Encoding\n"
        "Style: Label,"
        f"{family},{size}"
        ",&H00FFFFFF,&H00000000,&H55000000,&H99000000"
        ",0,0,0,0,100,100,0,0,3,4,0,3,12,12,10,1\n"
        "\n"
        "[Events]\n"
        "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV"
        ", Effect, Text\n"
        f"Dialogue: 0,0:00:00.00,9:59:59.99,Label,,0,0,0,,{text}\n"
    )


def _timestamp_label(seconds: float) -> str:
    """Format a media timestamp as `HH:MM:SS.mmm`, the design's label shape."""
    total_ms = max(0, round(float(seconds) * 1000))
    hours, rest = divmod(total_ms, 3_600_000)
    minutes, rest = divmod(rest, 60_000)
    secs, millis = divmod(rest, 1000)
    return f"{hours:02d}:{minutes:02d}:{secs:02d}.{millis:03d}"


def _font_family(font: Path) -> str | None:
    """Read a font file's family with fc-scan; None when that lookup fails.

    The family goes into the ASS style line; libass needs the real name, and
    a failed lookup means the caller falls back to the literal `monospace`
    family with `fontsdir` still set.
    """
    try:
        done = run_child(
            ["fc-scan", "--format", "%{family}\n", str(font)],
            timeout_seconds=30,
        )
    except MediaError:
        return None
    if done.returncode != 0:
        return None
    first = next((line for line in done.stdout.splitlines() if line.strip()), "")
    family = first.strip()
    return family or None


def _filter_quote(value: Path) -> str:
    """Quote a filesystem path for use inside an ffmpeg filter argument."""
    escaped = str(value).replace("\\", "\\\\").replace("'", "\\'")
    return f"'{escaped}'"
