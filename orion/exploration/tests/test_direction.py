"""What an explorer does with Prime's answer (orion/exploration/direction.py, issue #5158)."""

from __future__ import annotations

import random
from datetime import datetime, timedelta, timezone

from orion.exploration import direction as dr
from orion.exploration.rules import Start, pick_start
from orion.exploration.trail import Opened, StoredLink, Trail
from orion.schemas.agenda import AgendaDirectionV1, CommissionedLookV1, PrimeAgendaV1

T0 = datetime(2026, 12, 16, 12, tzinfo=timezone.utc)
H = timedelta(hours=1)
NAMES = dr.look_names("want:charger", chain_id="c1")


def domain_of(ref):
    return {"memory": "memory", "referent": "graph"}.get(ref.split(":")[0], "organ")


def said(action="narrow", at=T0, about=("want:charger",), **kw):
    return AgendaDirectionV1(action=action, at=at, by="prime", applies_to=list(about), **kw)


def agenda(*directions, looks=()):
    return PrimeAgendaV1(epoch="e", as_of=T0, directions=list(directions), looks=list(looks))


def trail():
    t = Trail("want:charger")
    ends = ["referent:charger", "referent:dock", "memory:1"]
    t.add(Opened("want:charger", links=[StoredLink("want:charger", e, f"rec:{e}") for e in ends]))
    return t


def step(direction, *, t=None, named_at=None, opened_at=None, visits=None, skip=()):
    return dr.next_step(t or trail(), visits or {}, direction, named_at=named_at or {}, opened_at=opened_at or {}, domain_of=domain_of, skip=skip)


def test_with_no_direction_the_next_step_is_the_trails_own():
    none = dr.direction_for(agenda(), NAMES)
    for visits in ({}, {"memory:1": 3}, {"memory:1": 2, "referent:charger": 1}):
        assert step(none, visits=visits) == trail().next_step(visits)
    assert dr.direction_for(None, NAMES) == dr.Direction() and none.allows("graph")


def test_this_is_the_dock_not_the_charger():
    d = dr.direction_for(agenda(said("set_aside", avoid_refs=["referent:charger"], prefer_refs=["referent:dock"], reason="this is the dock")), NAMES)
    assert trail().next_step({}) == "memory:1" and step(d) == "referent:dock" and d.stop is None
    assert step(d, opened_at={"referent:dock": T0 + H}) == "memory:1"  # once, and then it is an ordinary option
    assert step(d, opened_at={"referent:dock": T0 - H}) == "referent:dock"  # opened before the answer does not count
    assert step(d, opened_at={"referent:dock": T0 + H}, skip=["memory:1"]) == "referent:dock"
    assert step(d, skip=["memory:1", "referent:dock"]) is None  # the charger is never taken


def test_a_preferred_thing_this_look_has_opened_or_could_not_open_is_not_taken_again():
    d = dr.direction_for(agenda(said(prefer_refs=["memory:9"])), NAMES)
    t = trail()
    assert step(d, t=t) == "memory:9"  # also when nothing joins it to the start
    assert step(d, t=t, skip=["memory:9"]) == "memory:1"
    t.add(Opened("memory:9"))
    assert step(d, t=t) == "memory:1"


def test_an_avoided_thing_comes_back_only_for_a_record_newer_than_the_answer():
    d = dr.direction_for(agenda(said(avoid_refs=["memory:1"])), NAMES)
    assert step(d) == step(d, named_at={"memory:1": T0}) == step(d, named_at={"memory:1": None}) == "referent:charger"
    assert step(d, named_at={"memory:1": T0 + H}) == "memory:1"
    options, _ = trail().options("want:charger", {})
    kept = dr.allowed_options(options, d, named_at={}, domain_of=domain_of)
    assert [o.ref for o in kept] == ["referent:charger", "referent:dock"]


def test_the_newest_answer_that_names_a_thing_decides():
    a, b = said(avoid_refs=["memory:1"]), said(at=T0 + H, prefer_refs=["memory:1"])
    for order in ((a, b), (b, a)):
        d = dr.direction_for(agenda(*order), NAMES)
        assert not d.avoid and list(d.prefer) == ["memory:1"]
    d = dr.direction_for(agenda(b, said(at=T0 + 2 * H, avoid_refs=["memory:1"])), NAMES)
    assert not d.prefer and d.avoid == {"memory:1": T0 + 2 * H}


def test_domains_leave_the_others_out_until_prime_widens():
    narrow = said(domains=["graph"])
    d = dr.direction_for(agenda(narrow), NAMES)
    assert step(d) == "referent:charger" and step(d, skip=["referent:charger", "referent:dock"]) is None
    assert {o.ref for o in dr.allowed_options(trail().options("want:charger", {})[0], d, named_at={}, domain_of=domain_of)} == {
        "referent:charger", "referent:dock"}
    only = dr.direction_for(agenda(said(domains=["graph"], prefer_refs=["memory:1"])), NAMES)
    assert step(only) == "referent:charger"
    assert step(dr.direction_for(agenda(narrow, said("widen", at=T0 + H)), NAMES)) == "memory:1"


def test_an_answer_reaches_only_the_looks_it_is_about():
    d = said(avoid_refs=["memory:1"])
    assert dr.direction_for(agenda(d), dr.look_names("want:other", chain_id="c2")) == dr.Direction()
    for names in (dr.look_names("want:charger"), dr.look_names("scout_look:9", region_id="want:charger")):
        assert dr.direction_for(agenda(d), names).avoid
    stop = agenda(said("stop", about=["work_chain:c1"], reason="enough of this"))
    assert dr.direction_for(stop, NAMES).stop == "enough of this"
    assert dr.direction_for(stop, dr.look_names("want:charger", chain_id="c2")).stop is None


def test_a_commissioned_look_brings_its_own_wishes_and_a_later_answer_goes_over_them():
    look = CommissionedLookV1(request_id="r1", start_ref="want:charger", domain="memory", why="w", prefer_refs=["referent:dock"],
                              avoid_refs=["memory:1"], domains=["graph"], asked_at=T0, thought_id="t")
    names = dr.look_names("want:charger", request_id="r1")
    d = dr.direction_for(agenda(looks=[look]), names)
    assert (d.domains, list(d.avoid), list(d.prefer)) == ({"graph"}, ["memory:1"], ["referent:dock"])
    assert dr.direction_for(agenda(looks=[look]), NAMES) == dr.Direction()
    assert not dr.direction_for(agenda(said("widen", at=T0 + H, about=["prime_request:r1"]), looks=[look]), names).domains


def test_the_choice_of_a_start():
    starts = [Start("want:charger", "intention", T0 - 90 * H, T0), Start("referent:dock", "graph", T0 - H, T0), Start("memory:1", "memory", T0 - H, T0)]
    a = agenda(said("set_aside", avoid_refs=["want:charger"], prefer_refs=["referent:dock"], reason="r"))
    assert dr.preferred_start(a, starts, {}).ref == "referent:dock"
    assert dr.preferred_start(a, starts, {"referent:dock": T0 + H}) is None
    assert dr.preferred_start(a, starts, {}, skip=["referent:dock"]) is None
    assert [s.ref for s in dr.allowed_starts(a, starts, named_at={})] == ["referent:dock", "memory:1"]
    assert len(dr.allowed_starts(a, starts, named_at={"want:charger": T0 + H})) == 3
    draw = lambda pool: pick_start("due", pool, {}, {}, T0, random.Random(1)).ref  # noqa: E731
    assert draw(starts) == "want:charger" != draw(dr.allowed_starts(a, starts, named_at={}))
    elsewhere = agenda(said(avoid_refs=["memory:1"]))
    assert len(dr.allowed_starts(elsewhere, starts, named_at={})) == 3  # "not from the charger" is not "never"
    assert [s.ref for s in dr.allowed_starts(agenda(said(domains=["graph"])), starts, named_at={})] == ["referent:dock", "memory:1"]
    newest = agenda(said(prefer_refs=["memory:1"]), said(at=T0 + H, prefer_refs=["referent:dock"]))
    assert dr.preferred_start(newest, starts, {}).ref == "referent:dock"
    wish = said(about=["want:a"], prefer_refs=["memory:1"])
    for other, keeps in ((said(at=T0 + H, about=["want:b"], avoid_refs=["memory:1"]), True), (said(at=T0 + H, about=["want:a"], avoid_refs=["memory:1"]), False),
                         (said(at=T0 + H, about=["memory:1"], avoid_refs=["memory:1"]), False), (said(at=T0 - H, about=["memory:1"], avoid_refs=["memory:1"]), True)):
        assert (dr.preferred_start(agenda(wish, other), starts, {}) is not None) == keeps
    assert dr.preferred_start(None, starts, {}) is None and dr.allowed_starts(None, starts, named_at={}) == starts


def test_a_failed_read_keeps_the_last_agenda_and_says_so():
    first = dr.AgendaRead()
    assert not first.known and first.error
    down = dr.read_agenda(first, None, T0, failed="timeout")
    assert not down.known and down.error == "timeout"  # nobody knows, so no look starts
    never = dr.read_agenda(down, None, T0)
    assert never.known and never.agenda is None and never.error is None
    good = dr.read_agenda(never, agenda(said(avoid_refs=["memory:1"])).model_dump_json(), T0)
    for bad in (dr.read_agenda(good, None, T0 + H, failed="timeout"), dr.read_agenda(good, None, T0 + H), dr.read_agenda(good, "{", T0 + H)):
        assert bad.agenda == good.agenda and bad.read_at == T0 and bad.known and bad.error
    assert dr.read_agenda(dr.AgendaRead(), "{", T0).known is False
    assert dr.read_agenda(bad, agenda().model_dump_json(), T0 + H).error is None


def test_a_set_aside_finding_is_named_for_the_caller():
    a = agenda(said("set_aside", reason="r", finding_ids=["f1", "f2"]), said("narrow", domains=["graph"], finding_ids=["f3"]))
    assert dr.set_aside_findings(a) == {"f1", "f2"} and dr.set_aside_findings(None) == frozenset()
