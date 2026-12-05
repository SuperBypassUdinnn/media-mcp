"""Compatibility snapshot tests for the public media-mcp module surface."""

from __future__ import annotations

import media
from media import artifacts, contracts, ingest, server
from media import media as media_mod


def test_public_media_and_server_surface_imports() -> None:
    expected_media = (
        "MediaError",
        "ProbeResult",
        "SceneScore",
        "AudioEvent",
        "Candidate",
        "CompletedProcess",
        "MotionCurvePoint",
        "MotionEvent",
        "BeatDetail",
        "BeatResult",
        "MusicResult",
        "VocalResult",
        "SyncResult",
        "Box",
        "FrameRef",
        "OcrResult",
        "ChangeCandidate",
        "QUALITY_PROFILES",
        "DEFAULT_QUALITY_PROFILE",
        "resolve_quality_profile",
        "validate_source",
        "probe",
        "av_offset_seconds",
        "with_duration",
        "source_limits",
        "free_vram_mib",
        "detect_scenes",
        "detect_audio_events",
        "diff_hash_of",
        "hamming",
        "diff_hash",
        "motion_curve",
        "motion_events",
        "detect_beats",
        "detect_music",
        "mix_score_music",
        "vocal_analysis",
        "align_cuts_to_onsets",
        "sample_candidates",
        "rank_candidates",
        "run_child",
        "terminate_active_children",
        "sniff_image_format",
        "resolve_crop",
        "extract_frame",
        "render_sheet",
        "render_filmstrip",
        "resolve_font",
        "ocr_available_langs",
        "ocr_png",
        "track_values",
        "quality_tier",
    )
    for name in expected_media:
        assert hasattr(media_mod, name), f"media.media missing {name}"

    expected_server = (
        "Settings",
        "load_settings",
        "parse_timestamp",
        "validate_count",
        "validate_fps",
        "validate_k",
        "validate_window",
        "validate_crop",
        "validate_choice",
        "status_block",
        "media_probe",
        "media_manifest",
        "media_frames",
        "media_ocr",
        "media_transcript",
        "media_search",
        "media_image_quality",
        "media_image_sort",
        "media_motion",
        "media_beats",
        "media_music",
        "media_avsync",
        "media_cache",
        "build_server",
        "main",
    )
    for name in expected_server:
        assert hasattr(server, name), f"media.server missing {name}"

    assert hasattr(media, "__file__")
    assert hasattr(artifacts, "__file__")
    assert hasattr(contracts, "__file__")
    assert hasattr(ingest, "__file__")
