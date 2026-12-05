"""Frame extraction, contact sheets, filmstrips, and JPEG fallback sizing.

Purpose:
    Extracts still frames through crop/scale graphs, renders labelled tiled
    contact sheets and horizontal filmstrips, and enforces size caps.

Data & Logic Flow:
    Video source + timestamps -> ``extract_frame`` / ``render_sheet`` /
    ``render_filmstrip`` -> ``FrameRef`` (PNG or fallback JPEG).

Key Components:
    - ``FrameRef`` / ``sniff_image_format``
    - ``extract_frame`` / ``render_sheet`` / ``render_filmstrip``
"""

from __future__ import annotations

import math
import struct
import sys as _sys
from dataclasses import dataclass
from pathlib import Path

from media.frames_crop import (
    Box,
    _font_family,
    _label_tile,
    _staging_dir,
    _timestamp_label,
    resolve_font,
)
from media.probe import probe
from media.proc import MediaError, _plain_decimal, run_child

JPEG_FALLBACK_BYTES = 2 * 1024 * 1024


def _f_get(name: str, default):
    mod = _sys.modules.get("media.media")
    return getattr(mod, name, default) if mod is not None else default


@dataclass(frozen=True)
class FrameRef:
    """One extracted frame with where it stands on the timeline.

    `timestamp` is the media-time second the frame represents, `path` is
    where the frame image persists (the caller's decision, never written
    by extraction itself, which works in bytes only), and the dimensions
    are the frame's own measured extents after crop and scale.
    """

    timestamp: float
    path: Path
    width: int
    height: int


def sniff_image_format(data: bytes) -> str:
    """Return `"png"` or `"jpeg"` for the image format of `data`.

    Magic bytes decide: the 8-byte PNG signature or the `ff d8 ff` JPEG
    start marker. The JPEG fallback path (see `JPEG_FALLBACK_BYTES`) must
    be observably reported, so an unidentifiable payload is a `MediaError`
    here rather than a silent guess that a consumer would trust.
    """
    if data[:8] == b"\x89PNG\r\n\x1a\n":
        return "png"
    if data[:3] == b"\xff\xd8\xff":
        return "jpeg"
    raise MediaError(
        f"unrecognized image format: a payload of {len(data)} bytes carries "
        "neither a PNG signature nor JPEG magic"
    )


def extract_frame(
    path: Path, timestamp: float, crop: Box | None, max_edge: int
) -> bytes:
    """Extract one still of `path` at `timestamp` seconds as PNG bytes.

    Probing comes first, so a source without video fails with `no video
    stream` in the message instead of letting an ffmpeg error be the only
    signal. When `crop` is given, a `crop` filter runs before the bounded
    scale (`-vf crop=...,scale='if(gt(iw,ih),min(iw,MAX),-2)':'if(gt(iw,ih),
    -2,min(ih,MAX))'`); the still comes back over an image pipe as PNG. An
    empty or non-zero-exit run is a `MediaError` naming the path, the
    timestamp, and ffmpeg's captured stderr; and when the encoded PNG
    exceeds `_f_get("JPEG_FALLBACK_BYTES", JPEG_FALLBACK_BYTES)` the frame is re-encoded to mjpeg — the
    fallback both limits are reported against, and the caller can tell it
    happened through `sniff_image_format`.
    """
    path = Path(path)
    result = _f_get("probe", probe)(path)
    if not result.has_video:
        raise MediaError(f"{path} has no video stream, so no frame can be extracted")
    if max_edge < 1:
        raise MediaError(
            f"extract_frame needs a max_edge of at least 1, not {max_edge}"
        )
    argv = [
        "ffmpeg",
        "-hide_banner",
        "-nostdin",
        "-ss",
        _plain_decimal(float(timestamp)),
        "-i",
        str(path),
        "-vf",
        ",".join(_frame_filters(crop, max_edge)),
        "-frames:v",
        "1",
        "-f",
        "image2pipe",
        "-vcodec",
        "png",
        "-",
    ]
    done = _f_get("run_child", run_child)(argv, stdin_bytes=b"")
    frame = done.stdout.encode("latin-1")
    if done.returncode != 0 or not frame:
        raise MediaError(
            f"frame extraction from {path} at {timestamp}s failed: ffmpeg "
            f"exited {done.returncode}; captured stderr: "
            f"{done.stderr.strip() or '(none)'}"
        )
    if len(frame) > _f_get("JPEG_FALLBACK_BYTES", JPEG_FALLBACK_BYTES):
        return _reencode_as_mjpeg(frame, f"the frame from {path} at {timestamp}s")
    return frame


def render_sheet(
    pngs: list[tuple[float, bytes]],
    labels: bool,
    max_edge: int,
    scratch_dir: Path | None = None,
    notes: list[str] | None = None,
) -> bytes:
    """Composite frames into one labelled contact sheet, PNG bytes.

    Frames arrive as `(timestamp, image_bytes)` already rasterized; the
    sheet scales each to a `max_edge // cols`-wide tile (`cols` grows with
    the square root of the frame count), stacks them with one `xstack`
    filter, and burns `HH:MM:SS.mmm` per tile in the bottom-right corner when
    `labels` is true and a font is resolvable. A missing font yields
    unlabelled tiles and no error — a label is decoration, never a
    precondition. The sheet's width stays under `max_edge` by construction.
    One tile's label failing is equally non-fatal: that tile is returned
    unlabelled and the reason is appended to `notes`, so a caller can state
    the degradation instead of hiding it.

    `scratch_dir` is the root for the intermediate tile and ASS files: the
    caller passes a directory on the output filesystem (the cache entry it
    already owns) so intermediates never land in the OS temp directory, and
    `None` keeps the OS temp directory as the default.
    """
    return _render_composite(pngs, labels, max_edge, "sheet", scratch_dir, notes)


def render_filmstrip(
    pngs: list[tuple[float, bytes]],
    labels: bool,
    max_edge: int,
    scratch_dir: Path | None = None,
    notes: list[str] | None = None,
) -> bytes:
    """Composite frames into one vertical filmstrip, PNG bytes.

    One `vstack` filter stacks the frames, so every input is scaled to the
    smallest width among them capped at `max_edge` (even, because vstack
    demands equal widths); each frame keeps whatever crop it already
    carried when it was extracted, and its aspect survives the scale.
    Labels follow the same rule as the sheet, and `scratch_dir` selects the
    staging root exactly as `render_sheet` documents it.
    """
    return _render_composite(pngs, labels, max_edge, "filmstrip", scratch_dir, notes)


def _frame_filters(crop: Box | None, max_edge: int) -> list[str]:
    """The per-frame still filters: crop when a box is given, then the scale.

    The scale expression keeps the long edge at or under `max_edge` and the
    short edge at an even width or height (`-2`), so consumers that expect
    even chroma dimensions stay happy without a second pass.
    """
    filters = []
    if crop is not None:
        filters.append(f"crop=w={crop.width}:h={crop.height}:x={crop.x}:y={crop.y}")
    filters.append(
        f"scale='if(gt(iw,ih),min(iw,{int(max_edge)}),-2)':"
        f"'if(gt(iw,ih),-2,min(ih,{int(max_edge)}))'"
    )
    return filters


def _render_composite(
    pngs: list[tuple[float, bytes]],
    labels: bool,
    max_edge: int,
    mode: str,
    scratch_dir: Path | None = None,
    notes: list[str] | None = None,
) -> bytes:
    """Stack frames into one image through a single ffmpeg filter graph.

    The per-tile work happens first (label burn through one `ass` filter per
    distinct text, one ASS document per tile written to a scratch directory
    the OS cleans up — or `scratch_dir`, the caller's chosen root), the
    labelled tiles land as files so one compositing ffmpeg can read them as
    inputs, and the stacking itself is one graph — `xstack` for the sheet,
    `vstack` for the filmstrip. A missing font turns labels off silently and
    a per-tile burn failure degrades that tile to unlabelled (its reason
    appended to `notes`); the compositing itself still raises on failure.
    """
    if not pngs:
        raise MediaError(f"{mode} render received no frames to composite")
    if max_edge < 1:
        raise MediaError(
            f"{mode} render needs a max_edge of at least 1, not {max_edge}"
        )
    frames = [frame for _, frame in pngs]
    dimensions = [_image_dimensions(frame) for frame in frames]
    with _staging_dir("media-tiles-", scratch_dir) as scratch:
        root = Path(scratch)
        tiles = [root / f"{index:04d}.png" for index in range(len(frames))]
        for tile_path, frame in zip(tiles, frames):
            tile_path.write_bytes(frame)
        if labels:
            font = resolve_font()
            if font is not None:
                family = _font_family(font) or "monospace"
                for index, (timestamp, frame) in enumerate(pngs):
                    try:
                        labelled = _f_get("_label_tile", _label_tile)(
                            frame,
                            timestamp,
                            dimensions[index],
                            family,
                            font,
                            scratch_dir,
                        )
                    except MediaError as err:
                        if notes is not None:
                            notes.append(
                                f"the label for the tile at "
                                f"{_timestamp_label(timestamp)} could not be "
                                f"burned ({err}); that tile is unlabelled"
                            )
                        continue
                    tiles[index].write_bytes(labelled)
        graph = _composite_graph(mode, max_edge, dimensions)
        argv = ["ffmpeg", "-hide_banner", "-nostdin"]
        for tile_path in tiles:
            argv += ["-i", str(tile_path)]
        argv += [
            "-filter_complex",
            graph,
            "-map",
            "[out]",
            "-frames:v",
            "1",
            "-f",
            "image2pipe",
            "-vcodec",
            "png",
            "-",
        ]
        done = _f_get("run_child", run_child)(argv, stdin_bytes=b"")
        composite = done.stdout.encode("latin-1")
        if done.returncode != 0 or not composite:
            raise MediaError(
                f"{mode} compositing of {len(pngs)} frames failed: ffmpeg "
                f"exited {done.returncode}; captured stderr: "
                f"{done.stderr.strip() or '(none)'}"
            )
    if len(composite) > _f_get("JPEG_FALLBACK_BYTES", JPEG_FALLBACK_BYTES):
        return _reencode_as_mjpeg(
            composite, f"the {mode} composite of {len(pngs)} frames"
        )
    return composite


def _composite_graph(mode: str, max_edge: int, dimensions: list) -> str:
    """Build the one ffmpeg filter graph that stacks the scaled tiles.

    Sheet mode scales each input to `max_edge // cols` wide (aspect kept,
    heights recomputed per tile from its own measured box) and lays out a
    regular grid left-to-right, top-to-bottom, one row offset per grid row
    so overlapping tiles are impossible. Filmstrip mode scales every input
    to one shared even width — the smallest measured width capped by
    `max_edge` — because vstack demands equal widths. A single frame needs
    no stack at all.
    """
    count = len(dimensions)
    chains: list[str] = []
    if mode == "sheet":
        cols = max(1, math.ceil(math.sqrt(count)))
        tile_w = max(1, max_edge // cols)
        if count == 1:
            chains.append(f"[0:v]scale={tile_w}:-2[out]")
            return ";".join(chains)
        heights = [_even_up(tile_w * section[1] / section[0]) for section in dimensions]
        row_y = 0
        layout_parts: list[str] = []
        for index in range(count):
            if index % cols == 0:
                row_y = sum(
                    max(
                        heights[row * cols + col]
                        for col in range(cols)
                        if row * cols + col < count
                    )
                    for row in range(index // cols)
                )
            layout_parts.append(f"{(index % cols) * tile_w}_{row_y}")
        chains += [f"[{index}:v]scale={tile_w}:-2[s{index}]" for index in range(count)]
        chains.append(
            "".join(f"[s{index}]" for index in range(count))
            + f"xstack=inputs={count}:layout={_stack_layout(layout_parts)}[out]"
        )
        return ";".join(chains)
    # Filmstrip: one shared even width, capped by max_edge.
    narrowest = min(width for width, _ in dimensions)
    strip_w = max(2, min(narrowest, max_edge) & ~1)
    if count == 1:
        chains.append(f"[0:v]scale={strip_w}:-2[out]")
        return ";".join(chains)
    chains += [f"[{index}:v]scale={strip_w}:-2[s{index}]" for index in range(count)]
    chains.append(
        "".join(f"[s{index}]" for index in range(count)) + f"vstack=inputs={count}[out]"
    )
    return ";".join(chains)


def _stack_layout(parts: list[str]) -> str:
    """Join `x_y` position strings the way xstack's layout wants."""
    return "|".join(parts)


def _even_up(value: float) -> int:
    """Round up to an even integer, for heights recomputed per tile."""
    return math.ceil(value / 2.0) * 2


def _reencode_as_mjpeg(payload: bytes, what: str) -> bytes:
    """Re-encode an oversized PNG to mjpeg and return those bytes.

    ffmpeg's mjpeg encoder exposes qscale, not a quality percentage, so
    `-q:v 3` is the closest documented stand-in for the design's quality 85;
    this is the fallback the design demands be reported (via
    `sniff_image_format`), never a silent format switch.
    """
    argv = [
        "ffmpeg",
        "-hide_banner",
        "-nostdin",
        "-f",
        "image2pipe",
        "-c:v",
        "png",
        "-i",
        "-",
        "-frames:v",
        "1",
        "-q:v",
        "3",
        "-f",
        "image2pipe",
        "-vcodec",
        "mjpeg",
        "-",
    ]
    done = _f_get("run_child", run_child)(argv, stdin_bytes=payload)
    jpeg = done.stdout.encode("latin-1")
    if done.returncode != 0 or not jpeg:
        raise MediaError(
            f"jpeg fallback re-encode of {what} failed: ffmpeg exited "
            f"{done.returncode}; captured stderr: "
            f"{done.stderr.strip() or '(none)'}"
        )
    return jpeg


def _image_dimensions(data: bytes) -> tuple[int, int]:
    """Measure an already-encoded image stream, standard library only.

    PNG goes through its IHDR; JPEG through its start-of-frame marker. The
    renderers need each tile's box to lay out the stack and to scale the
    label font, and a producer may have delivered the mjpeg fallback form,
    so both formats are read here. Anything else is a `MediaError`, the same
    rule `sniff_image_format` applies.
    """
    if data[:8] == b"\x89PNG\r\n\x1a\n":
        if data[12:16] != b"IHDR":
            raise MediaError(f"PNG stream of {len(data)} bytes carries no IHDR chunk")
        width, height = struct.unpack(">II", data[16:24])
        return width, height
    if data[:3] == b"\xff\xd8\xff":
        return _jpeg_dimensions(data)
    raise MediaError(
        f"cannot measure image dimensions: a payload of {len(data)} bytes is "
        "neither PNG nor JPEG"
    )


def _jpeg_dimensions(data: bytes) -> tuple[int, int]:
    """Walk JPEG marker segments for the first start-of-frame marker.

    Only the markers a real encoder emits need walking: standalone markers
    carry no length, everything else does, and any format-signed width and
    height after the marker are big-endian. No start-of-frame marker at all
    is a malformed stream and a `MediaError`.
    """
    index = 2
    limit = len(data)
    while index + 1 < limit:
        if data[index] != 0xFF:
            raise MediaError(
                f"malformed JPEG stream of {len(data)} bytes: expected a "
                f"marker at byte {index}"
            )
        while index < limit and data[index] == 0xFF:
            index += 1
        if index >= limit:
            break
        marker = data[index]
        if marker in (0x01, 0xD8) or 0xD0 <= marker <= 0xD7:
            # Standalone markers carry no length segment.
            index += 1
            continue
        if index + 3 > limit:
            break
        seg_len = (data[index + 1] << 8) | data[index + 2]
        if 0xC0 <= marker <= 0xCF and marker not in (0xC4, 0xC8, 0xCC):
            if index + 8 > limit:
                break
            height, width = struct.unpack(">HH", data[index + 4 : index + 8])
            return width, height
        index += 1 + seg_len
    raise MediaError(
        f"malformed JPEG stream of {len(data)} bytes: no start-of-frame marker"
    )
