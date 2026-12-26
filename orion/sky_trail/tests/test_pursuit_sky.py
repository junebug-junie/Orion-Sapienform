"""A pursuit's moment on the Inner Sky: what it was, what the pursuit is after, and whose choice it was."""
from __future__ import annotations

from typing import get_args

import pytest

from orion.schemas.orion_pursuit import PursuitVerdict
from orion.sky_trail.hops import HOPS, pursuit_moment_hop
from orion.sky_trail.tests.fakes import FakeDb, denied, pk, rows
from orion.sky_trail.verdicts import severity_of, verdict_is_classified

EV = {"event_id": "pursuit_moment:pmoment_1", "source_kind": "pursuit_moment", "source_table": "orion_pursuit_moment", "source_ref": "pmoment_1",
      "correlation_id": None, "subject_ref": None, "related_refs": []}
PURSUIT = {"words": "a map\n of the garden", "state": "let_go", "want_id": "want_0123456789ab"}


def _hop(moment, pursuit=rows(PURSUIT), ends=({"turn_no": 1, "outside_sources": []}, {"turn_no": 2, "outside_sources": []})):
    row = {"moment_id": "pmoment_1", "pursuit_id": "pursuit_0123456789ab", "turn_no": 2, "verdict": "opened", "said_by": "orion", "because": None, "act_id": None, **moment}
    return pursuit_moment_hop(EV, FakeDb([pk("moment_id"), ("verdict = 'turn_ended'", rows(*ends)), ("FROM public.orion_pursuit_moment", rows(row)), ("FROM public.orion_pursuit ", pursuit)]))


def test_the_moment_opens_its_pursuit_its_reason_and_its_act():
    assert HOPS["orion_pursuit_moment"] is pursuit_moment_hop
    out = _hop({"verdict": "let_go", "because": "it was \n enough", "act_id": "act_00000001"})
    assert " ".join(out.plain) == 'A pursuit of Orion\'s: "a map of the garden". Orion let it go. That is a full ending.'
    assert out.detail == "it was enough"
    facts = {f.name: f.value for f in out.facts}
    assert facts["where it stands now"] == "let go" and facts["the want it serves"] == "want_0123456789ab"
    assert [h.relation for h in out.trail] == ["its pursuit", "filed as an act"] and "dig pursue show pursuit_0123456789ab" in out.trail[0].label


@pytest.mark.parametrize("moment, says", [
    ({"verdict": "starved", "held_by": "rest", "held_sec": 86400.0}, "Orion did not choose this"),
    ({"verdict": "paused"}, "ended with no choice"),
    ({"verdict": "stopped", "said_by": "juniper"}, "stopped by juniper"),
    ({"verdict": "waiting", "next_kind": "wait", "wait_ref": "juniper_chat"}, "Orion chose to wait for juniper_chat"),
    ({"verdict": "turn_ended", "ran": False}, "Turn 2 never got its place"),
])
def test_what_orion_did_not_choose_is_not_told_as_a_choice(moment, says):
    said = _hop(moment).plain[-1]
    assert says in said
    assert ("Orion chose" in said) == (moment["verdict"] == "waiting")


@pytest.mark.parametrize("sources, says", [(None, "nobody knows, so it counts as marked"), ([], "none"), (["web:WebFetch"], "web:WebFetch")])
def test_an_unknown_mark_is_not_a_clean_one(sources, says):
    facts = {f.name: f.value for f in _hop({"verdict": "turn_ended", "outside_sources": sources}).facts}
    assert facts["outside content in that turn"] == says


@pytest.mark.parametrize("sources", [None, ["web:WebFetch"]])
def test_words_that_followed_outside_content_are_told_as_such(sources):
    out = _hop({"because": "it said so"}, ends=({"turn_no": 1, "outside_sources": sources},))
    assert out.plain[0].startswith("A pursuit of Orion's (written after outside content") and out.detail.startswith("(written after outside content")
    assert _hop({"because": "mine"}).detail == "mine"


def test_a_pursuit_that_cannot_be_read_is_a_gap():
    out = _hop({}, denied("orion_pursuit"))
    assert any("orion_pursuit" in g for g in out.gaps) and not any(h.relation == "its pursuit" for h in out.trail)


def test_every_verdict_is_sorted_and_only_starving_is_coloured():
    verdicts = get_args(PursuitVerdict)
    assert verdicts and all(verdict_is_classified(v) for v in verdicts)
    assert {v: severity_of(v) for v in verdicts if severity_of(v)} == {"starved": "amber"}
