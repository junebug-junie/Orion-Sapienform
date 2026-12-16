"""The grading record: whose doing was it? (issue #5157, task C4). Design: docs/superpowers/specs/2026-12-15-mesh-sentinels-design.md."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest

from app.scouts import grading as gr

from tests.test_scout_forecast import KIND, WHO, look, steady

NOW = datetime(2026, 12, 16, 12, 0, tzinfo=timezone.utc)
H = timedelta(hours=1)
START = NOW - 6 * H


def act(**kw):
    return {"id": "act_1", "actor": "prime", "verb": "ask", "object_ref": "curiosity_focus:f1", "opened_at": NOW - 3 * H,
            "closed_at": NOW - H, "focus_found": True, "offered_run_id": "run1"} | kw


def regulated(**kw):
    return act(verb="regulate", object_ref="physiology_family:durable.curiosity_investigate", focus_found=False,
               offered_run_id=None, **kw)


def row(**kw):
    return {"event_id": "e1", "source_kind": "curiosity_run", "source_table": "curiosity_run_outcomes", "source_ref": "other",
            "correlation_id": None, "related_refs": [], "act_id": None, "run_id": None, "names_work": True} | kw


def record(rows, acts, *, kind="curiosity_run", table="curiosity_run_outcomes", test="count", start=START, expected=None,
           seen=gr.ActHabits(named_kinds=frozenset({"curiosity_run"}))):
    return gr.grading_record(kind=kind, source_table=table, rows=rows, test=test, forecast={"observable": "x"}, start=start, end=NOW,
                             acts=acts, seen=seen, who=WHO, expected=expected or {})


def test_the_same_kind_is_independent_in_one_window_and_not_in_another():
    got, independent = record([row()], [act()])
    assert independent is True and got["acts_checked"] == 1 and not got["acts"]
    got, independent = record([row(), row(event_id="e2", source_ref="run1")], [act()])
    assert independent is False
    assert got["acts"] == [{"id": "act_1", "actor": "prime", "verb": "ask", "object_ref": "curiosity_focus:f1", "run": "run1",
                            "opened_at": (NOW - 3 * H).isoformat(), "closed_at": (NOW - H).isoformat(),
                            "path": "temporal_self_event:e2 names run1", "expected_effect": "none"}]


def test_a_finished_record_is_one_the_chronicles_guard_calls_complete():
    """orion/temporal_self/sentinel_guard.py lists the parts by name: a part renamed here must not refuse every finding there."""
    from orion.temporal_self.sentinel_guard import GRADING_PARTS, refusal

    got, independent = record([row()], [act()])
    assert set(GRADING_PARTS) == set(got) - {"forecast"}
    assert refusal("exploration_finding", {"independent": True}, {"independent": independent, "grading_json": got}) is None


@pytest.mark.parametrize("named", [dict(source_ref="run1"), dict(correlation_id="run1"), dict(related_refs=["durable_run:run1"]),
                                   dict(act_id="act_1"), dict(run_id="run1")])
def test_every_column_that_can_name_the_work_is_read(named):
    assert record([row(**named)], [act()])[1] is False


def test_what_prime_took_on_runs_under_its_concern():
    took_on = act(verb="make", object_ref="intention:c9", focus_found=False, offered_run_id=None)
    assert record([row(related_refs=["durable_run:intention-c9"])], [took_on])[1] is False


def test_an_act_closed_2_hours_before_the_window_counts_only_with_a_stored_path():
    before = act(opened_at=START - 4 * H, closed_at=START - 2 * H)
    assert record([row(source_ref="run1")], [before])[1] is False
    assert record([row()], [before])[1] is True
    long_ago = act(opened_at=START - 30 * H, closed_at=START - 7 * H)
    assert record([row(source_ref="run1")], [long_ago])[1] is True                # past the look-back of one window


def test_a_measured_look_back_replaces_the_six_hours_only_with_20_cases():
    def measured(n):
        acts = [act(id=f"a{i}", offered_run_id=f"r{i}", closed_at=NOW - 100 * H) for i in range(n)]
        return gr.habits(acts, [row(source_ref=f"r{i}", ingested_at=NOW - 80 * H) for i in range(n)], [])
    assert measured(19).look_back == {} and measured(19).back(act()) == 6 * H
    assert measured(20).back(act()) == 20 * H
    assert measured(1).writes == {"prime:ask:curiosity_focus": frozenset({"curiosity_run"})}
    old = act(opened_at=START - 20 * H, closed_at=START - 15 * H)
    seen = measured(20)
    assert record([row(source_ref="run1")], [old], seen=seen)[1] is False


def test_rows_that_name_no_work_are_unknown_next_to_a_run_prime_started():
    blind = row(source_kind="vision_percept", source_table="vision_events", names_work=False)
    got, independent = record([blind], [act()], kind="vision_percept", table="vision_events")
    assert independent is None and got["acts_untraced"] == 1 and "run1" in got["reason"]
    assert record([blind], [], kind="vision_percept", table="vision_events")[1] is True
    assert record([blind], [act(offered_run_id=None)], kind="vision_percept", table="vision_events")[1] is True      # no run took it
    lost = act(focus_found=False, offered_run_id=None)
    assert record([blind], [lost], kind="vision_percept", table="vision_events")[1] is None


def test_a_look_orion_chose_at_the_same_organ_is_unknown_when_the_rows_name_no_work():
    """It starts no run, so nothing can say which of the camera's rows it made. A silence already counts it."""
    chose = act(actor="orion.look", verb="look", object_ref=None, focus_found=False, offered_run_id=None)
    kind = dict(kind="vision_percept", table="vision_events")
    blind = row(source_kind="vision_percept", source_table="vision_events", names_work=False)
    assert WHO.aim(chose) == WHO.by_kind["vision_percept"]
    got, independent = record([blind], [chose], **kind)
    assert independent is None and "aimed at" in got["reason"]
    assert record([], [chose], test="silence", **kind)[1] is False
    assert record([row()], [chose])[1] is True                                    # another organ's rows


def test_a_source_with_no_writer_on_record_is_unknown():
    got, independent = record([row(source_table="who_knows")], [])
    assert independent is None and "who_knows" in got["reason"]


def test_the_record_names_the_writer_and_the_service_that_published():
    got, _ = record([row(source_kind="vision_percept", source_table="vision_events")], [], kind="vision_percept")
    assert got["inputs"] == [{"source_kind": "vision_percept", "source_table": "vision_events", "writer": "orion-sql-writer",
                              "published_by": ["orion-vision-scribe"], "rows": 1, "from_sentinel": 0}]


def test_a_sentinels_own_finding_among_the_rows_is_never_independent():
    assert record([row(related_refs=["scout_look:abc"])], [])[1] is False
    assert record([row(source_kind="exploration_finding")], [])[1] is False


def test_a_regulation_makes_the_silence_that_follows_not_independent_also_30_hours_later():
    quieted = regulated(opened_at=NOW - 32 * H, closed_at=NOW - 30 * H)
    got, independent = record([], [quieted], test="silence", start=NOW - 30 * H)
    assert independent is False and got["acts"][0]["path"] == "it aimed at curiosity"
    assert record([], [quieted], test="silence", kind="vision_percept", table="vision_events", start=NOW - 30 * H)[1] is True
    unreadable = regulated() | {"object_ref": "physiology_family:nobody"}
    assert record([], [unreadable], test="silence")[1] is None


def test_a_silence_counts_runs_that_have_written_this_kind_and_is_unknown_for_a_kind_that_names_nothing():
    wrote = gr.ActHabits(writes={"prime:ask:curiosity_focus": frozenset({"memory_episode"})}, named_kinds=frozenset({"reading_turn"}))
    for kind, table, want in (("memory_episode", "episode_memory", False), ("reading_turn", "grammar_acts", True),
                              ("vision_percept", "vision_events", None)):
        assert record([], [act()], test="silence", kind=kind, table=table, seen=wrote)[1] is want


def test_an_act_whose_effect_was_in_the_forecast_does_not_spoil_it():
    got, independent = record([row(source_ref="run1")], [act()], expected={"act_1": 3.0})
    assert independent is True and got["acts"][0]["expected_effect"] == 3.0


# --- through a whole look ---------------------------------------------------------------------------------------------------------
def test_a_graded_look_carries_the_whole_record_and_the_forecast_was_stored_before_the_read():
    got = look(steady(NOW))
    assert got.status == "stable" and got.independent is True
    assert set(got.grading_json) >= {"forecast", "graded", "inputs", "acts", "reason"}
    assert got.grading_json["forecast"]["stored_at"] == got.forecast_at.isoformat() and got.forecast_at <= got.read_at


def test_an_organ_gone_quiet_with_no_act_to_explain_it_is_independent_and_with_one_it_is_not():
    gone = steady(NOW - 7 * H)
    assert look(gone).independent is True
    slowed = regulated(opened_at=NOW - 10 * H, closed_at=NOW - 8 * H) | {"object_ref": "physiology_family:hub.world_pulse_read"}
    got = look(gone, acts=[slowed])
    assert got.status == "changed" and got.independent is False and got.grading_json["acts"][0]["id"] == "act_1"


def test_acts_that_cannot_be_read_leave_the_grade_and_make_it_unknown():
    got = look(steady(NOW), broken="acts")
    assert got.status == "stable" and got.independent is None and "could not be read" in got.grading_json["reason"]


def test_every_source_table_the_chronicle_counts_can_be_traced():
    for table in ("substrate_attention_schema", "prediction_exceedance", "vision_events", "substrate_action_outcomes", "gpu_pool_events",
                  "orion_metacog", "physiology", "field_dominance_run", "grammar_acts", "hub", "regulation", "chat_history_log",
                  "episode_memory", "attention_salience_trace", "self_monitor", "curiosity_run_outcomes", "personality_evidence",
                  "body_change_review_event", "reverie_visual_chain", "attention_loop_outcome"):
        src = WHO.source(table)
        assert src["writer"] and (src["writer"] != gr.WRITER_OF_OTHERS or src["published_by"]), table
    assert WHO.by_kind[KIND] == "reading"
