"""FastMCP server entrypoint and backward-compatible facade for media-mcp.

Purpose:
    Exposes the 13 MCP tools (``media_probe`` through ``media_cache``) via
    ``build_server`` and ``main``, delegating validation, caching, pipeline
    orchestration, and tool workers to focused ``server_*`` modules.

Data & Logic Flow:
    MCP tool call -> parameter validation -> ``_guarded`` worker dispatch in
    ``server_work_*`` -> Markdown / ContentBlock response.

Key Components:
    - ``media_*`` async MCP tool wrappers
    - ``build_server`` / ``main``
"""

from __future__ import annotations

import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from mcp.server import MCPServer
from mcp_types import ContentBlock

from media import artifacts, contracts, ingest, media
from media.media import MediaError
from media.server_cache import (
    _choose_tier,
    _ensure_audio_events,
    _ensure_probe,
    _ensure_scene_candidates,
    _entry_for,
)
from media.server_config import (
    COUNT_CAP,
    COUNT_DEFAULT,
    FRAME_BUDGET_DEFAULT,
    INLINE_IMAGE_CAP,
    K_CAP,
    K_DEFAULT,
    LANGUAGE_DEFAULT,
    MAX_EDGE_DEFAULT,
    NUM_SPEAKERS_DEFAULT,
    PROFILES,
    SCENE_THRESHOLD_DEFAULT,
    TIMEOUT_CEILING,
    TIMEOUT_DEFAULT,
    Settings,
    _execute,
    _guarded,
    _Report,
    load_settings,
    parse_timestamp,
    status_block,
    validate_choice,
    validate_count,
    validate_crop,
    validate_fps,
    validate_k,
    validate_window,
)
from media.server_descriptions import _TOOL_DESCRIPTIONS
from media.server_locks import acquire_transcribe_lock, release_transcribe_lock
from media.server_pipeline import (
    _candidate_timestamps,
    _ensure_transcript,
    _record_ocr_changes,
    _timeline_events,
    _visual_stage,
)
from media.server_work_audio import (
    _avsync_work,
    _beats_work,
    _music_work,
)
from media.server_work_core import _frames_work, _manifest_work, _probe_work
from media.server_work_describe import _describe_work
from media.server_work_iqa import _motion_work, _quality_work, _sort_work
from media.server_work_text import (
    _cache_work,
    _ocr_work,
    _search_work,
    _transcript_work,
)


async def media_probe(source: str, identity: str = "sampled") -> str:
    """Measure a media source, local path or http/https URL, and cache the probe."""
    return await _guarded(
        lambda cancel: _probe_work(load_settings(), source, identity, cancel)
    )


async def media_manifest(
    source: str,
    profile: str = "manifest",
    scene_threshold: float = SCENE_THRESHOLD_DEFAULT,
    frame_budget: int = FRAME_BUDGET_DEFAULT,
    identity: str = "sampled",
) -> str:
    """Assemble a Markdown digest, running only the profile's stages."""
    return await _guarded(
        lambda cancel: _manifest_work(
            load_settings(),
            source,
            profile,
            scene_threshold,
            frame_budget,
            identity,
            cancel,
        )
    )


async def media_frames(
    source: str,
    at: list | str | float | None = "scenes",
    window: float | None = None,
    fps: int | None = None,
    count: int | None = None,
    tile: str | None = None,
    crop: dict | str | None = None,
    labels: bool = True,
    image_inline: bool = False,
    max_edge: int | None = None,
    identity: str = "sampled",
) -> str | list[ContentBlock]:
    """Extract frames at given timestamps and write PNG artifacts."""
    return await _guarded(
        lambda cancel: _frames_work(
            load_settings(),
            source,
            at,
            window,
            fps,
            count,
            tile,
            crop,
            labels,
            image_inline,
            max_edge,
            identity,
            cancel,
        )
    )


async def media_ocr(
    source: str,
    at: list | str | float | None = "scenes",
    window: float | None = None,
    fps: int | None = None,
    count: int | None = None,
    crop: dict | str | None = None,
    track: bool = False,
    psm: int = 6,
    lang: str = "eng",
    identity: str = "sampled",
) -> str:
    """Recognize on-screen text at given timestamps."""
    return await _guarded(
        lambda cancel: _ocr_work(
            load_settings(),
            source,
            at,
            window,
            fps,
            count,
            crop,
            track,
            psm,
            lang,
            identity,
            cancel,
        )
    )


async def media_transcript(
    source: str,
    model: str = "auto",
    num_speakers: int = NUM_SPEAKERS_DEFAULT,
    language: str = LANGUAGE_DEFAULT,
    device: str | None = None,
    queue: str = "wait",
    identity: str = "sampled",
) -> str:
    """Transcribe speech by delegating to the MEDIA_TRANSCRIBE_BIN pipeline."""
    return await _guarded(
        lambda cancel: _transcript_work(
            load_settings(),
            source,
            model,
            num_speakers,
            language,
            device,
            queue,
            identity,
            cancel,
        )
    )


async def media_search(
    source: str,
    query: str,
    k: int | None = None,
    scope: str = "all",
    identity: str = "sampled",
) -> str:
    """Rank cached transcript and OCR moments for a query."""
    return await _guarded(
        lambda cancel: _search_work(
            load_settings(), source, query, k, scope, identity, cancel
        )
    )


async def media_image_quality(
    source: str,
    identity: str = "sampled",
    flag_poor: bool = False,
    profile: str = "photo",
) -> str:
    """Assess one image's quality: blur, brightness, contrast, resolution, tier.

    `profile` selects the threshold set: `photo` uses photographic exposure
    bands, while `ui` and `motion` relax them for crisp flat-shaded UI cards.
    The chosen profile is echoed in the result payload.
    """
    profile = validate_choice(profile, "photo", media.QUALITY_PROFILES, "profile")
    return await _guarded(
        lambda cancel: _quality_work(
            load_settings(), source, identity, cancel, flag_poor, profile
        )
    )


async def media_describe(
    sources: list,
    detail: str = "detailed",
    identity: str = "sampled",
) -> str:
    """Describe every image in `sources` with per-image records.

    Each source is captioned by the vision/ engine (``vision/caption.py`` via
    ``vision.sh``, overridable with ``MEDIA_VISION_BIN``) and the result is
    cached as ``descriptions.json`` in the source's entry. When the engine is
    absent or broken, the deterministic rung runs instead (marked degraded).
    Corrupt images are skipped. The batch is capped at
    ``DESCRIBE_BATCH_CAP``.
    """
    return await _guarded(
        lambda cancel: _describe_work(
            load_settings(), sources, detail, identity, cancel
        )
    )


async def media_image_sort(
    sources: list,
    by: str = "quality",
    order: str = "desc",
    min_quality: str | None = None,
    identity: str = "sampled",
    output: str | None = None,
) -> str:
    """Rank a list of images by a quality metric, with optional filtering.

    The ranking is also written to a JSON file — `output` when given, or a
    timestamped file under ``<cache>/sorts/`` by default — so the result
    survives conversation compaction. The response names the artifact path.
    """
    return await _guarded(
        lambda cancel: _sort_work(
            load_settings(), sources, by, order, min_quality, identity, cancel, output
        )
    )


async def media_motion(
    source: str,
    analysis_fps: float = 10.0,
    width: int = 320,
    identity: str = "sampled",
) -> str:
    """Analyze a video's motion: bursts, holds, transitions, keyframes.

    The curve and events are written to `motion.json` plus a
    `motion-curve.tsv` sidecar in the source's cache entry, both named in
    the response so the result survives context compaction.
    """
    return await _guarded(
        lambda cancel: _motion_work(
            load_settings(), source, analysis_fps, width, identity, cancel
        )
    )


async def media_beats(source: str, identity: str = "sampled") -> str:
    """Analyze a source's rhythm: onsets, tempo, and a beat grid.

    The analysis is written to `beats.json` in the source's cache entry and
    its path is named in the response so the result survives compaction.
    """
    return await _guarded(
        lambda cancel: _beats_work(load_settings(), source, identity, cancel)
    )


async def media_music(
    source: str,
    sfx_manifest: str | None = None,
    with_vocals: bool = False,
    identity: str = "sampled",
) -> str:
    """Analyze a source's musicality and character.

    Runs the rhythm/ `music.sh` pipeline (librosa in its own virtualenv) and
    falls back to the pure-numpy baseline marked `degraded` when it is
    unavailable. Writes `music.json` in the source's cache entry and names it
    in the response. `sfx_manifest` opts into mix scoring (validated here;
    scored in a later task), and `with_vocals=true` opts into the vocal
    ladder (a later task).
    """
    return await _guarded(
        lambda cancel: _music_work(
            load_settings(), source, sfx_manifest, with_vocals, identity, cancel
        )
    )


async def media_avsync(
    source: str,
    tolerance: float = 0.1,
    identity: str = "sampled",
    cuts: list[float] | None = None,
) -> str:
    """Correlate a source's visual cuts with its audio onsets.

    Reads the cached scene cuts (or uses caller-supplied `cuts`), the cached
    beats.json (run media_beats first; a missing one is an error naming it,
    never an implicit audio decode), and the probe's A/V offset - zero decodes
    when the cache is warm. Writes sync.json in the source's entry and names it
    in the response.
    """
    return await _guarded(
        lambda cancel: _avsync_work(
            load_settings(), source, tolerance, identity, cancel, cuts=cuts
        )
    )


async def media_cache(action: str = "list") -> str:
    """Report the artifact cache: entries, cap, dependencies, eviction."""
    return await _guarded(lambda cancel: _cache_work(load_settings(), action, cancel))


def build_server() -> MCPServer:
    """Create the MCP server and register the media tools.

    Registration goes through the SDK's `tool(...)` decorator, which is what
    `mcp.server.MCPServer` (the class `FastMCP` became in mcp 2.x) exposes for
    this; `structured_output=False` keeps every response the Markdown text the
    design specifies rather than a JSON envelope.
    """
    server = MCPServer("media")
    for fn in (
        media_probe,
        media_manifest,
        media_frames,
        media_ocr,
        media_transcript,
        media_search,
        media_image_quality,
        media_describe,
        media_image_sort,
        media_motion,
        media_beats,
        media_music,
        media_avsync,
        media_cache,
    ):
        server.tool(
            name=fn.__name__,
            description=_TOOL_DESCRIPTIONS[fn.__name__],
            structured_output=False,
        )(fn)
    return server


def main() -> None:
    """Serve the media tools over stdio, stopping every child on the way out."""
    server = build_server()
    try:
        server.run(transport="stdio")
    finally:
        media.terminate_active_children()


__all__ = [
    "COUNT_CAP",
    "COUNT_DEFAULT",
    "FRAME_BUDGET_DEFAULT",
    "INLINE_IMAGE_CAP",
    "K_CAP",
    "K_DEFAULT",
    "LANGUAGE_DEFAULT",
    "MAX_EDGE_DEFAULT",
    "NUM_SPEAKERS_DEFAULT",
    "PROFILES",
    "SCENE_THRESHOLD_DEFAULT",
    "TIMEOUT_CEILING",
    "TIMEOUT_DEFAULT",
    "_TOOL_DESCRIPTIONS",
    "ContentBlock",
    "MCPServer",
    "MediaError",
    "Path",
    "Settings",
    "_Report",
    "_avsync_work",
    "_beats_work",
    "_cache_work",
    "_candidate_timestamps",
    "_choose_tier",
    "_ensure_audio_events",
    "_ensure_probe",
    "_ensure_scene_candidates",
    "_ensure_transcript",
    "_entry_for",
    "_execute",
    "_frames_work",
    "_guarded",
    "_manifest_work",
    "_motion_work",
    "_music_work",
    "_ocr_work",
    "_probe_work",
    "_quality_work",
    "_record_ocr_changes",
    "_search_work",
    "_sort_work",
    "_timeline_events",
    "_transcript_work",
    "_visual_stage",
    "acquire_transcribe_lock",
    "annotations",
    "artifacts",
    "build_server",
    "contracts",
    "ingest",
    "load_settings",
    "main",
    "media",
    "media_avsync",
    "media_beats",
    "media_cache",
    "media_describe",
    "media_frames",
    "media_image_quality",
    "media_image_sort",
    "media_manifest",
    "media_motion",
    "media_music",
    "media_ocr",
    "media_probe",
    "media_search",
    "media_transcript",
    "parse_timestamp",
    "release_transcribe_lock",
    "status_block",
    "validate_choice",
    "validate_count",
    "validate_crop",
    "validate_fps",
    "validate_k",
    "validate_window",
]


if __name__ == "__main__":
    main()
