"""scripts/core_page_guard_replay.py stays runnable: its pure replay over made-up versions."""
from __future__ import annotations

import importlib.util
from datetime import datetime, timedelta, timezone
from pathlib import Path

from orion.memory.pages.guard import PageVersion

REPO = Path(__file__).resolve().parents[4]
T0 = datetime(2026, 11, 15, 8, tzinfo=timezone.utc)


def _load():
    spec = importlib.util.spec_from_file_location("core_page_guard_replay", REPO / "scripts" / "core_page_guard_replay.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_replay_reports_counts_and_flags_per_version():
    mod = _load()
    full = ("Juniper uses she/her [person_fact:f1]. Biscuit is her dog [episode_memory:m1]. "
            'She says "the garden is where I think best" [episode_memory:m4].')
    versions = [PageVersion(1, full, T0), PageVersion(2, full, T0 + timedelta(days=1)),
                PageVersion(3, "Juniper uses she/her [person_fact:f1]. Biscuit is her dog [episode_memory:m1].",
                            T0 + timedelta(days=2))]
    rows = mod.replay_page("page:juniper", versions, {}, None)
    assert [r["version"] for r in rows] == [1, 2, 3]
    # No record text known, so no record holds the quote: released, never rejected. v2 kept it, so no
    # flag (the flag fires only on the fold the quote leaves, Orion #4105 round 2 Q7); v3 dropped it.
    assert rows[1]["flags"] == [] and rows[1]["pin_verdict"] == "released"
    assert "pinned_quote_released" in rows[2]["flags"]
    assert "uncorrected_cite_loss" in rows[2]["flags"] and rows[2]["anchor_claims_missing"] == 1
    assert all("garden" not in str(v) for r in rows for v in r.values())
