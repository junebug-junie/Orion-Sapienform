"""The live handoff smoke's safe parts: it refuses without --yes, and the page it writes
passes the control plane's own page check with exactly one new tangent."""

from __future__ import annotations

import importlib.util
from pathlib import Path

from orion.dev_universe.control import handoff as handoff_mod

SMOKE = Path(__file__).resolve().parents[1] / "evals" / "handoff_live_smoke.py"


def _load():
    spec = importlib.util.spec_from_file_location("handoff_live_smoke", SMOKE)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_the_smoke_refuses_without_yes(capsys):
    assert _load().main([]) == 2
    assert "Pass --yes" in capsys.readouterr().err


def test_the_smoke_page_is_valid_with_one_new_tangent():
    template = handoff_mod.render_template(lineage="smoke-pred-abc", from_session="smoke-pred-abc",
                                           written_at="2026-12-09T00:00:00+00:00", worktree="/tmp/x", prs=[],
                                           open_tangents=[])
    page = handoff_mod.validate(_load().fill_page(template, "Smoke tangent abc"))
    assert [(t["op"], t["title"]) for t in page["tangents"]] == [("new", "Smoke tangent abc")]
    assert "Do nothing" in "\n".join(page["sections"]["Doing"])
