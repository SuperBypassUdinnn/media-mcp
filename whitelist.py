"""Vulture whitelist - deliberate false positives, one rationale per entry.

Purpose:
    Names consumed outside static analysis reach (serialization, framework
    callbacks, deliberate no-op parameters) are listed here so vulture does
    not report them as dead code.

Data & Logic Flow:
    ``scripts/verify_pipeline.py`` passes this file to vulture; each bare
    name below marks that symbol as live.

Key Components:
    - ``tolerance_s``: dataclass field serialized via ``dataclasses.asdict()``
    - ``queue_flag``: documented no-op parameter of ``build_argv``
    - ``log_message``: ``http.server`` callback invoked by the framework
"""

# media/avsync.py: dataclass field copied into the sync report payload that
# server_work_audio serializes (manual dict literal), never read by attribute.
tolerance_s

# media/contracts.py: deliberate no-op parameter of build_argv; the pipeline
# parser must never receive it (documented in the build_argv docstring).
queue_flag

# tests/test_ingest.py: http.server callback invoked by the framework, not by
# test code.
log_message
