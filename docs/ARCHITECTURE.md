# media-mcp Architecture

media-mcp is a local MCP (Model Context Protocol) server that exposes media
analysis and processing tools over stdio JSON-RPC. It bundles no daemons and no
REST API: one process, one stdio transport, subprocesses for the heavy tools.

## Topology

```text
stdio (JSON-RPC) -> media/server.py (facade)
                      |-- server_config.py      env, paths, feature flags
                      |-- server_locks.py       per-project advisory locks
                      |-- server_cache.py       artifact cache + reuse keys
                      |-- server_descriptions.py tool metadata / descriptions
                      |-- server_pipeline.py    pipeline orchestration
                      |-- server_work_*.py      tool work handlers (core/audio/iqa/text/describe)
                      |-- media.py              public re-export facade
                      |-- proc.py               subprocess runner (CompletedProcess)
                      |-- probe.py / ocr.py / ingest.py / contracts.py
                      |-- frames.py + frames_crop.py    frame extraction + crops
                      |-- avsync.py / motion.py / rhythm.py / music*.py / vocal.py
                      |-- iqa.py / describe.py / artifacts*.py / events.py / candidates.py
rhythm/            standalone beat analysis CLI (librosa venv, rhythm/.venv)
separators/        stem separation runners (roformer)
vision/            image captioning runner (Florence-2, vision/.venv, torch stack)
transcribe/        transcription pipeline (own optional .venv, torch stack)
tests/             pytest suite incl. the stdio contract test
```

## Key Invariants

1. **Module ceiling**: every module under `media/` stays under 600 lines
   (checked by the parent repository's `scripts/check_module_loc.py --strict`).
2. **Stdio contract**: the MCP session must not write anything into the
   repository; `tests/test_stdio_contract.py` guards this.
3. **Subprocess hygiene**: `media/proc.py` is the single subprocess boundary;
   stderr noise from ffmpeg (for example `Fontconfig` lines) is never treated
   as failure by itself - only the exit code decides.
4. **Facade stability**: `media/media.py`, `media/server.py`, and
   `media/artifacts.py` re-export the split modules so existing import paths
   and monkeypatch targets keep working.
5. **Optional heavy stacks**: transcription (torch/faster-whisper) and rhythm
   (librosa) live in their own virtualenvs and are skipped gracefully when
   absent; CI builds the rhythm venv from its pinned manifest.
6. **BRISQUE thread-safety**: ``media/iqa.py`` serializes lazy ``_brisque_model``
   creation and every ``.score`` call under ``_BRISQUE_LOCK`` (a
   ``threading.Lock``) so concurrent ``_image_stats`` callers never initialize
   or query the BRISQUE model at the same time.

## Virtualenvs

| Venv | Python | Purpose |
| :--- | :--- | :--- |
| `media/.venv` | 3.14 | Server runtime + test suite (`media/requirements.txt`) |
| `rhythm/.venv` | 3.12 | Real librosa beat engine (`rhythm/requirements.txt`) |
| `transcribe/.venv` | 3.12 | Optional transcription stack (not built in CI) |

## Governance

- `AGENTS.md` - canonical agent governance contract.
- `CODING_STANDARDS.md` - judgement-call coding standards (Standards axis).
- `.agents/rules/` - architectural rules; `.agents/skills/` - workflows.
- `docs/contracts/doc-contracts.json` + `scripts/doc_drift_check.py` - drift gate.
- `scripts/verify_pipeline.py` - ruff, pytest, vulture dead-code gate, drift gate.
