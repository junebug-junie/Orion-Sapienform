from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
HUB_ROOT = Path(__file__).resolve().parents[1]


def _ensure_hub_scripts_import_path() -> None:
    for key in list(sys.modules):
        if key == "scripts" or key.startswith("scripts."):
            del sys.modules[key]
    for p in (str(REPO_ROOT), str(HUB_ROOT)):
        try:
            sys.path.remove(p)
        except ValueError:
            pass
    sys.path.insert(0, str(REPO_ROOT))
    sys.path.insert(0, str(HUB_ROOT))


_ensure_hub_scripts_import_path()

from scripts import hub_presence  # noqa: E402


def test_record_browse_updates_snapshot() -> None:
    hub_presence.reset()
    hub_presence.record_browse("/#inner-sky", now=1000.0)
    # Browse alone must write a presence row (Orion PR #4627 r2 q6).
    snap = hub_presence.presence_snapshot(1010.0)
    assert snap is not None
    assert snap.get("connection_health") == "browse_only"
    assert snap.get("last_browse_age_sec") == 10.0
    assert snap.get("browse_path") == "/#inner-sky"
    hub_presence.record_turn(now=1000.0)
    snap = hub_presence.presence_snapshot(1010.0)
    assert snap is not None
    assert snap.get("connection_health") == "active"
    assert snap.get("last_browse_age_sec") == 10.0
    assert snap.get("browse_path") == "/#inner-sky"
