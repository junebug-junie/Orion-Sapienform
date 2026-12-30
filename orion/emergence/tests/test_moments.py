"""Moments: sightings put back together as stories. Every word in here is made up."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from orion.emergence.moments import GROUPS, KINDS, ORDER_RULE, build_moments, clean, merge_routine, refs_to_read, who_prompted

BROWSER = {"source": "chat", "surface_context": {"surface": "hub_desktop"}}


def _s(invariant: str, *refs: str, at: str = "2026-12-01T00:00:00Z", verified: Any = None) -> dict[str, Any]:
    return {"sighting_id": "ems_" + "|".join((invariant, *refs)), "invariant": invariant, "seed_ref": refs[0], "path_refs": list(refs),
            "observed_at": at, "scaffolding_account": "a raw setup line", "surplus_summary": "a raw surplus line", "epistemic_verified": verified}


def _want(wid: str, at: str, *, action: str = "spoke", turn: str = "t1", words: str = "I want to learn the names of birds", **more: Any) -> dict[str, Any]:
    return {"event_id": f"{wid}-{at}", "want_id": wid, "action": action, "words": words, "because": "they come by each day", "status": "active",
            "at": at, "stored_at": at, "turn_corr": turn, **more}


def _pursuit(pid: str, at: str, *, turn: str = "t2", want: str | None = None, state: str = "finished") -> dict[str, Any]:
    return {"pursuit_id": pid, "words": f"make the bird list ({pid})", "why": "so I can name them", "opened_turn_id": turn, "want_id": want, "state": state, "opened_at": at}


def _step(sid: str, pid: str, at: str, *, turn: str = "t2", **more: Any) -> dict[str, Any]:
    return {"step_id": sid, "pursuit_id": pid, "turn_id": turn, "kind": "try", "words": "wrote ten names", "result": "ten names", "at": at, **more}


def _moment(pid: str, at: str, verdict: str, by: str = "orion", turn: str = "t3") -> dict[str, Any]:
    return {"moment_id": f"{pid}-{at}-{verdict}", "pursuit_id": pid, "turn_id": turn, "verdict": verdict, "said_by": by, "because": "it is done", "at": at}


def test_a_want_its_pursuit_its_steps_and_its_turn_are_one_story_told_in_order() -> None:
    out = build_moments(
        [_s("diachronic_reach", "want:w", "pursuit:p", "pursuit_step:s"), _s("diachronic_reach", "pursuit:p", "pursuit_step:s", "turn:t2"),
         _s("topology_divergence", "prime_thought:x", "orion_want:w-2026-12-01T00:00:00Z", at="2026-12-04T00:00:00Z"),
         _s("unprompted_drilldown", "turn:t2", "table:bird_log", at="2026-12-02T01:00:00Z", verified=True)],
        want_events=[_want("w", "2026-12-01T00:00:00Z")], pursuits=[_pursuit("p", "2026-12-02T00:00:00Z", want="w")],
        steps=[_step("s", "p", "2026-12-02T02:00:00Z")],
        pursuit_moments=[_moment("p", "2026-12-02T03:00:00Z", "waiting"), _moment("p", "2026-12-03T00:00:00Z", "picked_up", by="code"),
                         _moment("p", "2026-12-03T01:00:00Z", "finished"), _moment("p", "2026-12-03T01:00:00Z", "turn_ended", by="code")],
        turns={"t1": BROWSER},
    )
    assert out["routine"] == [] and len(out["stories"]) == 1
    s = out["stories"][0]
    assert (s["group"], s["about"], s["title"]) == ("carried", "A want that became a pursuit", "I want to learn the names of birds")
    assert [i["what"] for i in s["trail"]] == [
        "Orion said a want", "Orion took it up", "In one of these turns, Orion opened 1 stored record directly: bird_log", "Orion tried something",
        "Orion set it aside for later", "The house opened a turn to go on with it", "Orion finished it", "Later, a thought of Orion's named this want as something it used"]
    assert s["trail"][3]["words"] == "wrote ten names" and s["trail"][3]["result"] == "ten names"
    # The house's own act is never told as Orion's.
    assert [i["by"] for i in s["trail"]].count("house") == 1 and s["trail"][5]["by"] == "house"
    assert s["prompted"]["label"] == "Juniper wrote first" and s["checked"]["key"] == "yes"
    assert s["ended"] == "Orion finished it." and s["why_here"] == (
        "Orion said a want, took it up and wrote 1 step in 1 turn, over 2 days. It was also named once by later thoughts or runs, the last one 3 days on.")
    assert s["kinds"] == ["diachronic_reach", "unprompted_drilldown", "topology_divergence"]
    assert len(s["details"]) == 4 and s["seed_ref"] == "pursuit:p"


def test_two_pursuits_opened_in_one_turn_stay_two_stories() -> None:
    out = build_moments(
        [_s("diachronic_reach", "pursuit:a", "pursuit_step:sa"), _s("diachronic_reach", "pursuit:b", "pursuit_step:sb")],
        pursuits=[_pursuit("a", "2026-12-02T00:00:00Z"), _pursuit("b", "2026-12-02T00:01:00Z")],
        steps=[_step("sa", "a", "2026-12-02T02:00:00Z"), _step("sb", "b", "2026-12-02T02:00:00Z")])
    assert {s["key"] for s in out["stories"]} == {"pursuit:a", "pursuit:b"}


def test_a_want_named_by_a_step_joins_that_pursuit_and_the_story_is_hidden_when_both_are() -> None:
    kw: dict[str, Any] = dict(
        want_events=[_want("w", "2026-12-01T00:00:00Z")], pursuits=[_pursuit("p", "2026-12-02T00:00:00Z")],
        steps=[_step("s", "p", "2026-12-02T02:00:00Z", refs=["orion_want:w-2026-12-01T00:00:00Z"])])
    seen = [_s("diachronic_reach", "pursuit:p", "pursuit_step:s")]
    assert [s["title"] for s in build_moments(seen, **kw)["stories"]] == ["I want to learn the names of birds"]
    for hidden, left in ((["want:w"], False), (["pursuit:p"], False), (["want:w", "pursuit:p"], True)):
        out = build_moments(seen, hidden=[*hidden, "want:other"], **kw)
        # Marked, not removed. The names it was hidden under come back, so showing it again clears those.
        assert [(s["hidden"], s["hidden_as"], s["hide_as"]) for s in out["stories"]] == [(left, sorted(hidden) if left else [], ["pursuit:p", "want:w"])]


def test_the_order_is_the_rule_the_page_states() -> None:
    wants = [
        _want("new_short", "2026-12-20T00:00:00Z"), _want("new_short", "2026-12-20T03:00:00Z", action="held"),
        _want("old_long", "2026-12-01T00:00:00Z"), _want("old_long", "2026-12-03T00:00:00Z", action="changed"),
        _want("a_older_long", "2026-11-01T00:00:00Z"), _want("a_older_long", "2026-11-09T00:00:00Z", action="held"),
        _want("named", "2026-12-21T00:00:00Z", turn="t9"),
    ]
    seen = [_s("topology_divergence", f"prime_thought:{w}", f"orion_want:{w}-{at}", at="2026-12-22T00:00:00Z") for w, at in
            (("named", "2026-12-21T00:00:00Z"),)] + [_s("diachronic_reach", f"want:{w}", "turn:x") for w in ("a_older_long", "new_short", "old_long")]
    seen.append(_s("unprompted_drilldown", "turn:look", "table:bird_log", at="2026-12-23T00:00:00Z"))
    out = build_moments(seen, want_events=wants)["stories"]
    # Group first, then a day or longer, then newest. The newest of all comes last: it is in the last group.
    assert [s["key"] for s in out] == ["want:old_long", "want:a_older_long", "want:new_short", "want:named", "turn:look"]
    assert [s["group"] for s in out] == ["carried"] * 3 + ["came_back", "checked"] == [g for g in (x["key"] for x in GROUPS) for _ in range({"carried": 3}.get(g, 1))]
    assert out[0]["marks"] == ["Changed or corrected"] and out[2]["marks"] == []
    assert "a day or longer come first, then the newest" in ORDER_RULE


def test_a_link_with_no_story_is_routine_and_one_link_is_one_row() -> None:
    link = ("prime_thought:x", "day_letter:1")
    out = build_moments([_s("topology_divergence", *link), _s("cross_surface_bridge", *link), _s("topology_divergence", "prime_thought:y", "day_letter:1"),
                         _s("topology_divergence", "prime_thought:z", "orion_want:w-2026-12-01T00:00:00Z", at="2026-12-01T00:10:00Z")],
                        want_events=[_want("w", "2026-12-01T00:00:00Z")])
    assert out["stories"] == []  # a want said once and named ten minutes later is not something Orion came back to
    rows = {tuple(r["refs"]): r for g in out["routine"] for r in g["rows"]}
    assert len(rows) == 3 == sum(g["count"] for g in out["routine"]) and rows[link]["code_names"] == ["topology_divergence", "cross_surface_bridge"]


def test_a_run_that_said_a_want_and_names_it_at_its_end_did_not_come_back_to_it() -> None:
    from uuid import NAMESPACE_URL, uuid5
    own = str(uuid5(NAMESPACE_URL, "curiosity_investigation:run1"))
    seen = [_s("topology_divergence", "curiosity_run:run1", "orion_want:w-2026-12-01T00:00:00Z", at="2026-12-01T05:00:00Z")]
    assert build_moments(seen, want_events=[_want("w", "2026-12-01T00:00:00Z", turn=own)])["stories"] == []
    assert len(build_moments(seen, want_events=[_want("w", "2026-12-01T00:00:00Z", turn="other")])["stories"]) == 1


def test_a_page_counts_only_when_rewritten_or_opened_well_after_it_was_saved() -> None:
    seen = [_s("diachronic_reach", "wiki:birds", "turn:t5")]
    page = {"title": "Birds", "body": "a list", "updated_at": "2026-12-01T00:00:00Z", "turn_id": "t4", "versions": []}

    def told(at: str | None, **more: Any) -> list[dict[str, Any]]:
        return build_moments(seen, pages={"birds": {**page, **more}}, turns={"t5": {"at": at}} if at else {})["stories"]

    assert told("2026-12-01T00:05:00Z") == [] and told(None) == []
    assert [s["group"] for s in told("2026-12-02T00:00:00Z")] == ["came_back"]
    assert [s["group"] for s in told(None, versions=[{"version": 1, "written_at": "2026-11-30T00:00:00Z"}])] == ["carried"]
    assert build_moments(seen)["stories"] == [] and build_moments(seen)["routine"][0]["count"] == 1  # the page is gone


def test_more_in_the_same_sitting_is_not_carried_forward() -> None:
    def groups(**kw: Any) -> list[str]:
        return [s["group"] for s in build_moments([_s("diachronic_reach", "pursuit:p", "pursuit_step:s"), _s("diachronic_reach", "want:w", "turn:x")], **kw)["stories"]]

    opened = _pursuit("p", "2026-12-02T00:00:00Z", state="open")
    assert groups(pursuits=[opened], steps=[_step("s", "p", "2026-12-02T00:01:00Z")]) == []
    assert groups(pursuits=[opened], steps=[_step("s", "p", "2026-12-02T00:01:00Z", turn="t7")]) == ["carried"]  # another turn
    assert groups(pursuits=[opened], steps=[_step("s", "p", "2026-12-02T01:00:00Z")]) == ["carried"]  # an hour on
    assert groups(want_events=[_want("w", "2026-12-01T00:00:00Z"), _want("w", "2026-12-01T00:00:30Z", action="held")]) == []
    # The house opening a turn for it is not Orion going on with it.
    assert groups(pursuits=[opened], pursuit_moments=[_moment("p", "2026-12-05T00:00:00Z", "picked_up", by="code")]) == []


def test_the_sentence_says_only_what_the_records_show() -> None:
    named = _s("topology_divergence", "prime_thought:x", "orion_want:w-2026-12-01T00:00:00Z", at="2026-12-06T00:00:00Z")
    held_at_once = [_want("w", "2026-12-01T00:00:00Z"), _want("w", "2026-12-01T00:10:00Z", action="held")]
    s = build_moments([named], want_events=held_at_once)["stories"][0]
    assert (s["group"], s["why_here"]) == ("came_back", "After Orion said this want, 1 later thought or run named it as something they used, the last one 5 days on.")
    s = build_moments([_s("topology_divergence", "prime_thought:x", "pursuit:p", at="2026-12-06T00:00:00Z")], pursuits=[_pursuit("p", "2026-12-01T00:00:00Z", state="open")])["stories"][0]
    assert s["why_here"] == "Orion took this up. It was also named once by later thoughts or runs, the last one 5 days on."


def test_a_page_opened_later_moves_the_dates_of_the_story_it_joins() -> None:
    out = build_moments(
        [_s("diachronic_reach", "want:w", "turn:x"), _s("diachronic_reach", "wiki:birds", "turn:t5")],
        want_events=[_want("w", "2026-12-01T00:00:00Z"), _want("w", "2026-12-01T02:00:00Z", action="held")],
        pages={"birds": {"title": "Birds", "body": "a list", "updated_at": "2026-12-01T00:05:00Z", "turn_id": "t1", "versions": []}},
        turns={"t5": {"at": "2026-12-09T00:00:00Z"}})
    assert [(s["last_at"][:10], s["ran_a_day"], s["span"]) for s in out["stories"]] == [("2026-12-09", True, "8 days")]


def test_a_rewritten_page_does_not_say_who_started_it() -> None:
    page = {"title": "Birds", "body": "a list", "updated_at": "2026-12-05T00:00:00Z", "turn_id": "t4"}

    def who(**more: Any) -> str:
        return build_moments([_s("diachronic_reach", "wiki:birds", "turn:t5")], pages={"birds": {**page, **more}},
                             turns={"t4": BROWSER, "t5": {"at": "2026-12-08T00:00:00Z"}})["stories"][0]["prompted"]["key"]

    assert who(versions=[]) == "juniper" and who(versions=[{"version": 1, "written_at": "2026-12-01T00:00:00Z"}]) == "unknown"


def test_a_question_looked_into_at_once_or_at_no_known_time_is_routine() -> None:
    for ended in ("2026-12-01T00:05:00Z", None):
        out = build_moments([_s("self_modeling_cycle", "curiosity_run:r", "reverie_question:q")],
                            questions=[{"question_id": "q", "question": "Do birds rest?", "created_at": "2026-12-01T00:00:00Z", "outcome_at": ended}])
        assert out["stories"] == [] and out["routine"][0]["count"] == 1


def test_a_question_and_the_run_that_named_it_are_one_story() -> None:
    out = build_moments([_s("self_modeling_cycle", "curiosity_run:r", "reverie_question:q", "curiosity_run:r")],
                        questions=[{"question_id": "q", "question": "Do birds rest?", "why": "I never see it", "created_at": "2026-12-01T00:00:00Z",
                                    "outcome_at": "2026-12-01T04:00:00Z", "outcome": {"continue_note": "They do, at noon."}}])
    s = out["stories"][0]
    assert (s["key"], s["group"], s["trail"][1]["words"]) == ("question:q", "came_back", "They do, at noon.")
    assert s["trail"][1]["house"] == "The house handed the question to the run."


def test_who_started_it_is_said_only_when_a_record_says_it() -> None:
    assert who_prompted(BROWSER)["key"] == "juniper"
    assert who_prompted({"source": "endogenous_outreach"})["key"] == "orion" == who_prompted({"source": "intention_carry:1"})["key"]
    for turn in (None, {}, {"source": ""}, {"source": "curiosity_investigation"}, {"source": "curiosity_self_inquiry"}, {"source": "chat"}, {"source": "chat", "surface_context": {}},
                 {"source": "chat", "surface_context": {"surface": "operator_review"}}, {**BROWSER, "chat_history_source": "retro_guest"},
                 {"source": "consult_orion_turn:t1"}, {"source": "something_new"}, {"prompt": "words with no first line"}):
        assert who_prompted(turn)["key"] == "unknown", turn


def test_checked_says_the_weakest_true_thing() -> None:
    def state(*vals: Any) -> str:
        return build_moments([_s("unprompted_drilldown", "turn:t", f"table:x{i}", verified=v) for i, v in enumerate(vals)])["stories"][0]["checked"]["key"]
    assert (state(True), state(True, None), state(True, False), state(None)) == ("yes", "unknown", "no", "unknown")


def test_blind_rows_and_blind_words_never_reach_the_page() -> None:
    out = build_moments(
        [_s("diachronic_reach", "want:w", "turn:x"), _s("topology_divergence", "curiosity_run:r", "curiosity_replica_plan:p")],
        want_events=[_want("w", "2026-12-01T00:00:00Z"), _want("w", "2026-12-03T00:00:00Z", action="held", words="I want birds. This run was the holdback.")])
    assert out["blind_left_out"] == 1 and out["routine"] == []
    assert "holdback" not in str(out) and "I want birds." in out["stories"][0]["title"]
    assert clean("  ") is None and clean(None) is None and len(clean("x " * 2000, 50) or "") <= 51


def test_orion_may_look_up_the_hide_list_and_nothing_puts_it_in_front_of_them() -> None:
    from orion.blind_registry import EXPERIMENTS
    from orion.emergence.door import _sanitize_text
    closed = next(e for e in EXPERIMENTS if e.name == "emergence_locked_door").hidden
    assert sorted(closed) == ["emergence_invitation", "emergence_projector_run", "emergence_sighting", "emergence_unlock"]
    assert "emergence_moment_hidden" in _sanitize_text("read emergence_moment_hidden today")[0]
    # Lookup only: Juniper's page is the one place in the code that reads or writes it. A prompt file, a config, a cue or a dig that names it fails here.
    root = Path(__file__).resolve().parents[3]
    names_it = {str(p.relative_to(root)) for top in ("orion", "services") for p in (root / top).rglob("*")
                if p.suffix in {".py", ".j2", ".yaml", ".yml"} and "tests" not in p.parts and p.is_file() and "emergence_moment_hidden" in p.read_text(encoding="utf-8", errors="replace")}
    assert names_it == {"orion/blind_registry.py", "services/orion-hub/scripts/emergence_moments.py", "services/orion-hub/scripts/emergence_routes.py"}


def test_only_ids_a_sighting_names_are_read_and_a_blind_row_names_none() -> None:
    ids = refs_to_read([_s("topology_divergence", "prime_thought:x", "chat_turn:c"), _s("diachronic_reach", "want:w", "turn:t"),
                        _s("unprompted_drilldown", "turn:look", "table:x"), _s("topology_divergence", "want:hidden", "curiosity_replica_plan:p")])
    assert {k: list(v) for k, v in ids.items() if v} == {"want": ["w"], "turn": ["look"]}
    # In the order of the sightings, newest first: a limit on ids then drops the oldest, and never by the letters of an id.
    assert list(refs_to_read([_s("diachronic_reach", f"want:{w}", "turn:t") for w in ("z", "a", "z", "m")])["want"]) == ["z", "a", "m"]


def test_every_kind_has_a_plain_title_and_says_what_it_does_not_prove() -> None:
    from typing import get_args
    from orion.schemas.emergence import EmergenceInvariantKind
    assert set(KINDS) == set(get_args(EmergenceInvariantKind))
    for entry in (*KINDS.values(), *GROUPS):
        assert all(entry[k].strip() for k in ("title", "means", "matters", "not_proof"))
        assert "_" not in " ".join(entry[k] for k in ("title", "means", "matters", "not_proof"))


def test_a_long_tail_of_routine_kinds_is_one_list_that_keeps_its_count() -> None:
    rows = [_s("topology_divergence", f"kind{i}:a", "chat_turn:c") for i in range(4)] + [_s("topology_divergence", f"prime_thought:{i}", "day_letter:1") for i in range(12)]
    out = merge_routine(rows, per_kind=5)
    assert [(g["label"], g["count"], len(g["rows"])) for g in out] == [("A thought of Orion's points at a daily letter", 12, 5), ("Everything else", 4, 4)]
    assert all(r["label"] for r in out[1]["rows"])


def test_a_hidden_page_does_not_hide_a_larger_story_it_becomes_part_of_and_is_hidden_again_alone() -> None:
    """Juniper judged the page, not the want it turned out to belong to. Her row keeps its name, so it works again when the page stands alone."""
    seen = [_s("diachronic_reach", "wiki:birds", "turn:t5")]
    kw: dict[str, Any] = dict(pages={"birds": {"title": "Birds", "body": "a list", "updated_at": "2026-12-01T00:05:00Z", "turn_id": "t1", "versions": []}},
                              turns={"t5": {"at": "2026-12-09T00:00:00Z"}}, hidden=["wiki:birds"])
    alone = build_moments(seen, **kw)["stories"]
    joined = build_moments([*seen, _s("diachronic_reach", "want:w", "turn:x")], **kw, want_events=[
        _want("w", "2026-12-01T00:00:00Z"), _want("w", "2026-12-01T02:00:00Z", action="held")])["stories"]
    assert [(s["key"], s["hidden"]) for s in alone] == [("wiki:birds", True)]
    assert [(s["key"], s["hidden"]) for s in joined] == [("want:w", False)]
    # The other way a page joins: a step of a pursuit names it.
    cited = build_moments([*seen, _s("diachronic_reach", "pursuit:p", "turn:t5")], **kw,
                          pursuits=[{"pursuit_id": "p", "words": "Learn the birds", "opened_at": "2026-12-02T00:00:00Z"}],
                          steps=[{"pursuit_id": "p", "step_id": "s1", "kind": "note", "at": "2026-12-02T01:00:00Z", "refs": ["page:birds@v1"]}])["stories"]
    assert [(s["key"], s["hidden"], s["hidden_as"]) for s in cited] == [("pursuit:p", False, [])]
    assert "wiki:birds" in cited[0]["names"]


def _told(hidden: list[str], *pursuits: dict[str, Any], names: tuple[str, str] | None = None, wants: str = "ab") -> dict[str, dict[str, Any]]:
    """Stories by key. ``names``: a step of this pursuit names this want."""
    said = [_want(w, f"2026-12-01T0{i}:00:00Z") for i, w in enumerate(wants)]
    steps = [_step("s1", names[0], "2026-12-05T00:00:00Z", turn="t3", refs=[f"orion_want:{names[1]}-2026-12-01T00:00:00Z"])] if names else []
    seen = [_s("diachronic_reach", f"pursuit:{p['pursuit_id']}", f"turn:{p['pursuit_id']}") for p in pursuits]
    return {s["key"]: s for s in build_moments(seen, want_events=said, pursuits=pursuits, steps=steps, hidden=hidden)["stories"]}


def _for(pid: str, want: str | None) -> dict[str, Any]:
    return _pursuit(pid, "2026-12-03T00:00:00Z", want=want)


def test_a_hidden_want_hides_the_pursuit_that_serves_it_but_not_a_story_that_only_names_it() -> None:
    """A want and its pursuit are one thing going on. A step of another pursuit naming the want joins the stories, and Juniper did not judge that one."""
    def told(hidden: list[str], names: tuple[str, str] | None = ("p", "a")) -> list[tuple[str, bool, list[str]]]:
        return [(k, s["hidden"], s["hidden_as"]) for k, s in _told(hidden, _for("p", "b"), names=names).items()]

    assert told(["want:b"], None) == [("pursuit:p", True, ["want:b"])]
    assert told(["want:a"]) == told(["want:b"]) == told(["pursuit:p"]) == [("pursuit:p", False, [])]
    assert told(["want:a", "want:b"]) == [("pursuit:p", True, ["want:a", "want:b"])]
    assert told(["want:a", "pursuit:p"]) == [("pursuit:p", True, ["pursuit:p", "want:a"])]  # want b is hidden through its pursuit
    # A pursuit that serves no want it can be read with is a part by itself.
    for want in (None, "unread"):
        assert [s["hidden"] for s in _told(["want:a"], _for("p", want), names=("p", "a"), wants="a").values()] == [False]


@pytest.mark.parametrize("pid", ["p1", "p9"])
def test_what_the_page_hides_does_not_reach_another_wants_story_however_the_ids_sort(pid: str) -> None:
    """The page sends ``hide_as``. The story of want a is hidden, then a step of the other want's pursuit names want a."""
    hide = _told([], _for(pid, "a"), _for("p5", "b"))[f"pursuit:{pid}"]["hide_as"]
    assert hide == [f"pursuit:{pid}", "want:a"]
    assert {k: s["hidden"] for k, s in _told(hide, _for(pid, "a"), _for("p5", "b")).items()} == {f"pursuit:{pid}": True, "pursuit:p5": False}
    assert [s["hidden"] for s in _told(hide, _for(pid, "a"), _for("p5", "b"), names=("p5", "a")).values()] == [False]


def test_a_hidden_story_stays_hidden_when_its_key_changes() -> None:
    joined = _told([], _for("p5", "b"), names=("p5", "a"))
    hide = joined["pursuit:p5"]["hide_as"]
    assert hide == ["pursuit:p5", "want:a", "want:b"]
    # A new pursuit of the same want sorts first, and is the key now.
    later = _told(hide, _for("p5", "b"), _for("p1", "b"), names=("p5", "a"))
    assert {k: (s["hidden"], s["hidden_as"]) for k, s in later.items()} == {"pursuit:p1": (True, hide)}
    # The pursuit is not read any more: the want stands alone.
    alone = build_moments([_s("diachronic_reach", "want:b", "turn:x")], hidden=hide, want_events=[
        _want("b", "2026-12-01T00:00:00Z"), _want("b", "2026-12-01T02:00:00Z", action="held")])["stories"]
    assert [(s["key"], s["hidden"]) for s in alone] == [("want:b", True)]


def test_hiding_a_story_does_not_judge_the_pages_it_names() -> None:
    [story] = build_moments([_s("diachronic_reach", "pursuit:p", "turn:t5")], pursuits=[_for("p", None)], steps=[
        _step("s1", "p", "2026-12-05T00:00:00Z", refs=["page:birds@v1"])],
        pages={"birds": {"title": "Birds", "body": "a list", "updated_at": "2026-12-01T00:05:00Z", "turn_id": "t1", "versions": []}})["stories"]
    assert "wiki:birds" in story["names"] and story["hide_as"] == ["pursuit:p"]
