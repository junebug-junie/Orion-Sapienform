"""A finding on Prime's agenda as one experience, and the guard on what it may claim (issue #5158, task D4)."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from orion.integration.organs import load_organs
from orion.prime import agenda
from orion.temporal_self import sources as S
from orion.temporal_self.arcs import event_available_at
from orion.temporal_self.sentinel_guard import refusal

T = datetime(2026, 12, 16, 12, tzinfo=timezone.utc)
REPO = Path(__file__).resolve().parents[3]
GRADED = {"forecast": {}, "graded": {"test": "silence", "from": "a", "to": "b"}, "inputs": [{"writer": "x"}], "acts": [], "untraced_acts": [],
          "acts_checked": 3, "acts_found": 0, "acts_untraced": 0, "reason": "3 particular acts checked"}
LOOK = {"independent": True, "grading_json": GRADED}


def row(**kw):
    return {"finding_id": "f1", "label": "reading went quiet for 5 h", "available_at": T + timedelta(hours=2), "kind": "deviation",
            "found_at": T, "surprise_nats": 3.1, "independent": True, "acts_checked": 3} | kw


def test_a_finding_is_its_id_and_label_and_only_a_deviation_has_a_surprise():
    e = S.exploration_finding(row())
    assert (e.event_id, e.source_table, e.source_ref, e.label) == (
        "exploration_finding:f1", "exploration_finding", "f1", "reading went quiet for 5 h")
    assert {k: v for k, v in e.payload.items() if k != "available_at"} == {
        "finding_id": "f1", "surprise_kind": "surprisal", "surprise_nats": 3.1, "independent": True}
    assert e.occurred_at == T and event_available_at(e) == T + timedelta(hours=2)
    for kind in ("connection", "bridge", "convergence", "contradiction", "gap"):
        assert set(S.exploration_finding(row(kind=kind)).payload) == {"available_at", "finding_id"}


def test_what_the_look_did_not_show_stays_unknown_and_nothing_checked_is_marked():
    assert S.exploration_finding(row(independent=None, acts_checked=None)).payload["independent"] is None       # the look is gone
    assert S.exploration_finding(row(independent=False)).payload["independent"] is False
    unchecked = S.exploration_finding(row(acts_checked=0)).payload
    assert (unchecked["independent"], unchecked["independent_unchecked"]) == (False, True)
    assert "surprise_kind" not in S.exploration_finding(row(surprise_nats=None)).payload


def test_a_row_that_holds_no_finding_is_no_experience():
    for gone in ({"finding_id": None}, {"label": "  "}, {"found_at": None}):
        assert S.exploration_finding(row(**gone)) is None


def test_the_organ_owns_it_and_no_arc_folds_it():
    assert load_organs(REPO / "config/integration/organs.yaml").organ_of["exploration_finding"] == "exploration"
    assert "exploration_finding" in S.EXPERIENCE_ONLY_KINDS & S.EXPERIENCE_ONLY_TABLES


def test_the_guard_passes_what_the_adapter_makes():
    for r in (row(), row(independent=None), row(independent=False), row(acts_checked=0), row(kind="gap")):
        e = S.exploration_finding(r)
        assert refusal(e.source_kind, e.payload, LOOK) is None


@pytest.mark.parametrize("look, why", [
    (None, "no stored look"),
    (LOOK | {"independent": None}, "not graded independent"),
    (LOOK | {"independent": False}, "not graded independent"),
    (LOOK | {"grading_json": None}, "not complete"),
    (LOOK | {"grading_json": {"forecast": {}, "reason": "the acts could not be read"}}, "not complete"),
    (LOOK | {"grading_json": GRADED | {"inputs": []}}, "not complete: inputs"),
    (LOOK | {"grading_json": GRADED | {"acts_untraced": 1}}, "nobody could trace"),
    (LOOK | {"grading_json": GRADED | {"acts_checked": 0}}, "no act to check"),
    *((LOOK | {"grading_json": {k: v for k, v in GRADED.items() if k != part}}, f"not complete: {part}")
      for part in GRADED if part != "forecast"),
])
def test_independent_needs_a_look_that_shows_it(look, why):
    claims = {"surprise_kind": "surprisal", "independent": True}
    assert why in refusal("exploration_finding", claims, look)
    assert refusal("exploration_finding", claims | {"independent": False}, look) is None
    assert refusal("action_outcome", claims, None) is None                        # another writer's row is not judged here


def test_a_surprise_in_another_unit_is_refused_for_every_writer():
    for kind in ("action_outcome", "exploration_finding"):
        assert "'bits'" in refusal(kind, {"surprise_kind": "bits"}, LOOK)
        for ok in ("surprisal", "kl", None):
            assert refusal(kind, {"surprise_kind": ok}, LOOK) is None
    assert "'yes'" in refusal("exploration_finding", {"independent": "yes"}, LOOK)


def test_the_guard_and_the_agenda_agree_on_a_change_with_no_act_to_check():
    """The guard cannot import the agenda (the check runs without pydantic). Whoever flips the agenda's constant changes the guard too."""
    assert agenda.hunger_grading(True, 0)["independent"] is False and agenda.UNCHECKED_MAY_WAKE_PRIME is False
