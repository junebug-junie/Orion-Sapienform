"""Importing Coqui must not silence the service's own log (2026-12-24)."""

from __future__ import annotations

import logging
import sys
from pathlib import Path

SERVICE_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = SERVICE_ROOT.parents[1]
for p in (str(REPO_ROOT), str(SERVICE_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

import pytest  # noqa: E402

from app.tts import _import_coqui  # noqa: E402


@pytest.mark.parametrize("level_before", [logging.INFO, logging.WARNING])
def test_importing_coqui_leaves_the_log_at_info(tmp_path, monkeypatch, level_before) -> None:
    # WARNING before: something else silenced the root first (Orion, PR #5912).
    # A stand-in that does what the real package does on import.
    package = tmp_path / "TTS"
    package.mkdir()
    (package / "__init__.py").write_text("import logging\nlogging.getLogger().setLevel(logging.WARNING)\n")
    (package / "api.py").write_text("class TTS: pass\n")
    monkeypatch.syspath_prepend(str(tmp_path))
    for name in ("TTS", "TTS.api"):
        monkeypatch.delitem(sys.modules, name, raising=False)
    root = logging.getLogger()
    before = root.level
    root.setLevel(level_before)
    try:
        assert _import_coqui().__name__ == "TTS"
        assert root.level == logging.INFO
    finally:
        root.setLevel(before)
        for name in ("TTS", "TTS.api"):
            sys.modules.pop(name, None)
