#!/usr/bin/env python3
"""Fail when the real Coqui import leaves this service's INFO lines hidden.

The Dockerfile runs it, so a library that silences the log fails the build.
Add --speak to load the voice and make a clip first (needs the model files).
"""
from __future__ import annotations

import logging
import sys
from pathlib import Path

SERVICE_ROOT = Path(__file__).resolve().parents[1]
if str(SERVICE_ROOT) not in sys.path:
    sys.path.insert(0, str(SERVICE_ROOT))


def main() -> int:
    # Same call as app/main.py. Not imported from there: it needs the live settings.
    logging.basicConfig(level=logging.INFO)
    from app.tts import TTSEngine, _import_coqui

    _import_coqui()
    # The voice's own model code, loaded later than the API.
    import TTS.tts.models.xtts  # noqa: F401

    if "--speak" in sys.argv[1:]:
        TTSEngine().synthesize_to_b64("Yes.")

    root = logging.getLogger()
    worker = logging.getLogger("orion-whisper-tts.worker")
    ok = worker.isEnabledFor(logging.INFO) and bool(root.handlers) and not worker.disabled
    print(f"log_after_coqui ok={ok} root_level={root.level} handlers={len(root.handlers)}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
