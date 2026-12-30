"""Source adapters: filters, subjects, casts, and no prose."""

from __future__ import annotations

import ast
from datetime import datetime, timezone
from pathlib import Path

import pytest

from orion.schemas.registry import resolve
from orion.schemas.temporal_self import TemporalSelfEventV1, TemporalSelfFrameV1
from orion.temporal_self import sources as S
from orion.temporal_self.body import summarize_body
from orion.temporal_self.broadcast import tick_from_log_row

T = datetime(2026, 10, 9, 15, 0, tzinfo=timezone.utc)


def test_gpu_wait_uses_the_admission_cue_predicate_exactly():
    base = {"event_id": "g", "generated_at": T, "priority": "background", "holder": "orion-mind"}
    assert S.gpu_wait({**base, "event": "granted", "waited_ms": 500.0}) is not None
    assert S.gpu_wait({**base, "event": "granted", "waited_ms": 499.9}) is None
    assert S.gpu_wait({**base, "event": "unavailable", "waited_ms": None}).verdict == "unavailable"
    assert S.gpu_wait({**base, "event": "granted", "waited_ms": 900.0, "holder": "http:town"}) is None
    assert S.gpu_wait({**base, "event": "granted", "waited_ms": 900.0, "priority": "interactive"}) is None


def test_metacog_only_degraded_or_critical():
    assert S.metacog_observation({"id": "m", "severity": "nominal", "timestamp": T.isoformat()}) is None
    e = S.metacog_observation({"id": "m", "severity": "critical", "timestamp": T.isoformat(), "trigger_kind": "transport",
                               "summary": "PROSE", "mantra": "PROSE"})
    assert e.verdict == "critical" and "PROSE" not in e.model_dump_json()


def test_concern_raise_requires_a_real_chat_turn():
    row = {"trace_id": "t", "loop_id": "l", "scope": "chat", "created_at": T, "description": "her words", "target_type": "plan"}
    assert S.attention_loop_raised(row) is None  # scorer re-emission, not a raise
    e = S.attention_loop_raised({**row, "chat_turn": True})
    assert e.subject_ref == "l" and e.privacy_class == "juniper_chat"
    assert S.attention_loop_raised({**row, "chat_turn": True, "scope": "reverie"}) is None
    assert e.label == "her words"


@pytest.mark.parametrize("target_type,in_prompt,label", [
    ("activity", False, "fan speed"), ("concept", True, "fan speed"), ("concept", False, ""), ("anomaly", None, ""),
    ("a_new_type", False, ""), (None, False, "")])
def test_a_loop_from_orions_insides_is_not_named_as_her_words(target_type, in_prompt, label):
    e = S.attention_loop_raised({"trace_id": "t", "loop_id": "l", "scope": "chat", "created_at": T, "chat_turn": True,
                                 "description": "fan speed", "target_type": target_type, "words_in_prompt": in_prompt})
    assert e.label == label and e.subject_ref == "l"


def test_only_the_chat_detector_may_use_the_types_named_as_her_words():
    """A detector that writes one of CHAT_LOOP_TYPES by itself would have its items named as Juniper's words. "other" is
    the one known exception (see the comment there). The chat detector passes its type in a variable, so it has no literal."""
    root = Path(S.__file__).resolve().parents[1] / "substrate"
    written = {}
    for path in root.rglob("*.py"):
        if "tests" in path.parts:
            continue
        for node in ast.walk(ast.parse(path.read_text())):
            if isinstance(node, ast.keyword) and node.arg == "target_type_hint":
                for c in ast.walk(node.value):
                    if isinstance(c, ast.Constant) and c.value in S.CHAT_LOOP_TYPES - {"other"}:
                        written[path.name] = c.value
    assert not written, f"{written}: these would be named as Juniper's words"


def test_a_deeper_reply_is_orions_and_points_at_the_first_one():
    row = {"id": "2", "session_id": "s", "created_at": T, "has_prompt": False, "turn_depth": "thin_then_deep",
           "parent_correlation_id": "first", "revises_parent": "true"}
    e = S.chat_turn(row)
    assert e.payload["speaker"] == "orion" and e.subject_ref is None, "it never reads as her speaking"
    assert (e.payload["parent_correlation_id"], e.payload["revises_parent"]) == ("first", True)
    assert "chat_turn:first" in e.related_refs
    assert "revises_parent" not in S.chat_turn({**row, "revises_parent": None}).payload
    first = S.chat_turn({**row, "id": "first", "has_prompt": True, "parent_correlation_id": None, "revises_parent": None})
    assert first.payload["speaker"] == "juniper" and "parent_correlation_id" not in first.payload
    assert "turn_depth" not in S.chat_turn({**row, "turn_depth": None}).payload


def test_the_timeline_says_which_answer_was_revised():
    from orion.temporal_self.now import _deeper_words

    assert _deeper_words({}) == ""
    assert "revises" not in _deeper_words({"parent_correlation_id": "p", "revises_parent": False})
    assert "revises" in _deeper_words({"parent_correlation_id": "p", "revises_parent": True})


def test_chat_turn_copies_no_text():
    e = S.chat_turn({"id": "1", "session_id": "s", "created_at": T, "prompt": "SECRET", "response": "SECRET",
                     "correlation_id": "c"})
    assert e.subject_ref == "s" and "SECRET" not in e.model_dump_json()


def test_incomplete_processes_are_not_emitted():
    assert S.curiosity_run({"run_id": "r", "turn_started_at": T, "completed_at": None}) is None
    assert S.dream_cycle({"cycle_id": "c", "status": "running", "started_at": T, "ended_at": None}) is None


def test_curiosity_run_carries_offered_priors_and_its_interval():
    e = S.curiosity_run({"run_id": "r", "turn_started_at": T, "completed_at": T.replace(hour=16),
                         "offered": [{"prior_id": "b"}, {"prior_id": "a"}]})
    assert e.related_refs == ["a", "b"] and e.ended_at.hour == 16 and e.subject_ref == "r"


def _rq(**kw):
    base = {"question_id": "q1", "thread_id": "th1", "seed_kind": "lost_bet", "created_at": T,
            "seed_refs": ["self_bet_bin:more_steps_than_usual:0.1-0.2"], "question": "Why do I miss long turns?",
            "none_reason": None, "refused_reason": None, "routed_to": "none", "correlation_id": "c1"}
    return {**base, **kw}


def test_reverie_question_accepted_is_asked_with_the_question_as_label():
    e = S.reverie_question(_rq(routed_to="focus:f9"))
    assert e.event_id == "reverie_question:q1" and e.source_table == "reverie_question"
    assert e.verdict == "asked" and e.label == "Why do I miss long turns?" and e.subject_ref is None
    assert e.related_refs == ["self_bet_bin:more_steps_than_usual:0.1-0.2", "focus:f9"]
    assert e.payload == {"seed_kind": "lost_bet", "thread_id": "th1", "routed_to": "focus:f9", "refused_reason": None}


def test_reverie_question_none_and_refused():
    none = S.reverie_question(_rq(question=None, none_reason="the gap is noise"))
    assert none.verdict == "none" and none.label == "no question: the gap is noise"
    refused = S.reverie_question(_rq(refused_reason="near_duplicate"))
    assert refused.verdict == "refused" and refused.label == "refused (near_duplicate)"
    assert "Why do I" not in refused.label  # a refused question is never shown as a question
    assert S.reverie_question(_rq(created_at=None)) is None


def test_visual_deferral_keeps_the_sources_own_word():
    assert S.visual_deferral({"attempt_id": "a", "started_at": T, "outcome": "produced"}) is None
    e = S.visual_deferral({"attempt_id": "a", "started_at": T, "outcome": "abandoned",
                           "result_json": {"reason": "run_abandoned", "detail": {"state": "normal"}}})
    assert e.verdict == "abandoned" and e.payload["reason"] == "run_abandoned"


def test_vision_percept_room_only_entities_only_no_narrative():
    row = {"event_id": "v", "stream_id": "cam0", "created_at": T, "entities": ["person"], "narrative": "PROSE"}
    assert S.vision_percept(row).payload["entities"] == ["person"]
    assert "PROSE" not in S.vision_percept(row).model_dump_json()
    assert S.vision_percept({**row, "entities": []}) is None
    assert S.vision_percept({**row, "stream_id": "walkway"}) is None


def test_dream_hypothesis_and_episode_copy_no_prose():
    h = S.dream_hypothesis({"hypothesis_id": "h", "cycle_id": "c", "created_at": T, "claim": "PROSE", "why": "PROSE",
                            "expires_at": T})
    m = S.memory_episode({"memory_id": "m", "episode_id": "e", "occurred_at": T, "purpose": "happened", "statement": "PROSE"})
    assert "PROSE" not in h.model_dump_json() + m.model_dump_json()
    assert h.related_refs == ["c"]


def test_painting_dream_retro_stamp_act_correlation_id():
    """issue #4317: experiences carry the same correlation_id as their acts (path (a) join)."""
    from orion.dream.correlation import cycle_correlation_id
    from orion.temporal_self.sources import RETRO_LOOK_HOLDS

    paint = S.visual_run({"chain_id": "ch1", "created_at": T, "theme_key": "sky",
                          "attempt_started_at": T, "act_correlation_id": "paint-act-1"})
    assert paint is not None and paint.correlation_id == "paint-act-1"

    cycle = S.dream_cycle({"cycle_id": "dc-1", "status": "completed", "started_at": T,
                           "ended_at": T.replace(hour=16), "trigger": "pressure"})
    assert cycle is not None and cycle.correlation_id == cycle_correlation_id("dc-1")

    hyp = S.dream_hypothesis({"hypothesis_id": "h1", "cycle_id": "dc-1", "created_at": T})
    assert hyp is not None and hyp.correlation_id == cycle_correlation_id("dc-1")

    day = S.dream_day({"day": "2026-12-04", "created_at": T, "run_id": "dream-day-2026-12-04",
                       "produced": True, "memory_ids": [], "act_correlation_id": "day-act-1"})
    assert day is not None and day.correlation_id == "day-act-1"

    look = S.retro_look({"look_id": "look-act-1", "sitting_id": "sit1", "note": "a torch",
                         "verdict": RETRO_LOOK_HOLDS, "outcome": "stored", "settled_at": T})
    assert look is not None and look.correlation_id == "look-act-1"

    dream_mem = S.memory_episode({"memory_id": "dm1", "episode_id": "ep-d", "occurred_at": T,
                                  "purpose": "happened", "act_correlation_id": "day-act-1"})
    assert dream_mem is not None and dream_mem.correlation_id == "day-act-1"
    chat_mem = S.memory_episode({"memory_id": "cm1", "episode_id": "ep-c", "occurred_at": T,
                                 "purpose": "happened"})
    assert chat_mem is not None and chat_mem.correlation_id is None


def test_action_outcome_verdict_words():
    assert S.action_outcome({"id": 1, "observed_at": T, "claim_upheld": None,
                             "dispatch_kind": "act:make"}).verdict == "claim_upheld=null"
    assert S.action_outcome({"id": 2, "observed_at": T, "claim_upheld": False,
                             "dispatch_kind": "self_regulate"}).verdict == "claim_upheld=false"


def test_action_outcome_reads_act_rows_only():
    """Ladder retirement PR 6 (2026-11-07): the dispatch ladder's kinds stopped. The pure adapter drops
    them too, so the replay over stored fixtures and the live SQL read the same events."""
    for kind in ("summarize", "maintain", "inspect", None, ""):
        assert S.action_outcome({"id": 3, "observed_at": T, "claim_upheld": True, "dispatch_kind": kind}) is None
    assert S.action_outcome({"id": 4, "observed_at": T, "claim_upheld": True, "dispatch_kind": "act:look"})


def test_action_outcome_names_its_act_so_a_wake_can_be_looked_up():
    """Orion's review of #4086, question 3: the grade row carries the act's id (an act row's dispatch_id is its
    grammar_acts.act_id) and signal; the now's label shows the id. The cooling act's dispatch_id is not an act id."""
    from orion.temporal_self.now import now_label

    e = S.action_outcome({"id": 5, "observed_at": T, "claim_upheld": True, "dispatch_kind": "act:make",
                          "target_id": "actions.journal", "dispatch_id": "act_abc", "signal_id": "sig_1"})
    assert e.payload["act_id"] == "act_abc" and e.payload["signal_id"] == "sig_1"
    assert now_label("action_outcome", e.label, None, e.payload) == (
        "act outcome actions.journal (act:make), act_id act_abc")
    cool = S.action_outcome({"id": 6, "observed_at": T, "claim_upheld": True, "dispatch_kind": "self_regulate",
                             "dispatch_id": "reg_1"})
    assert "act_id" not in cool.payload and "signal_id" not in cool.payload


def test_action_outcome_label_names_the_surprise_unit_and_its_basis():
    """Orion's review of #4103, questions 5 and 7: KL rows (before the switch, the cooling act) and surprisal rows
    must not sit unlabeled side by side, and a surprisal names what its chance rests on (a pooled estimate)."""
    from orion.temporal_self.now import now_label

    base = {"id": 7, "observed_at": T, "claim_upheld": False, "dispatch_kind": "act:look",
            "target_id": "hub.retro_watch", "surprise_nats": 3.0}
    lab = lambda r: now_label("action_outcome", None, None, S.action_outcome(r).payload)
    assert lab({**base, "surprise_kind": "surprisal", "posterior_n": 282, "baseline": 0.0}).endswith(
        "; surprise = -ln chance (pooled, n=282)")
    assert lab({**base, "surprise_kind": "surprisal", "posterior_n": 1}).endswith("(cold start)")
    assert lab({**base, "surprise_kind": "surprisal"}).endswith("; surprise = -ln chance")
    # Outreach: the chance is Juniper's usual reply rate for the hour (the row's baseline), not a pooled estimate.
    assert lab({**base, "surprise_kind": "surprisal", "posterior_n": 40, "baseline": 0.31}).endswith(
        "(her usual reply rate this hour)")
    long_id = {**base, "surprise_kind": "surprisal", "posterior_n": 12345, "target_id": "hub.retro_commentary",
               "dispatch_id": "act_" + "f" * 32}
    assert len(now_label("action_outcome", None, "claim_upheld=false", S.action_outcome(long_id).payload)) < 200
    assert lab(base).endswith("; surprise = KL of a belief update")  # before the switch: no kind, KL
    assert lab({**base, "surprise_kind": "kl"}).endswith("; surprise = KL of a belief update")
    no_number = {k: v for k, v in base.items() if k != "surprise_nats"}
    assert lab(no_number) == "act outcome hub.retro_watch (act:look)"
    cool = S.action_outcome({**base, "dispatch_kind": "self_regulate", "posterior_n": 5})
    assert "posterior_n" not in cool.payload  # the cooling act's n is not an act family's


def test_act_carrying_kinds_copy_surprise_kind_only_when_the_row_has_one():
    """B0: the act close's surprise_kind rides in the payload (hunger reads only 'surprisal'); a row written before
    the column has none, and its payload stays byte-identical."""
    act = {"act_id": "a1", "opened_at": T, "closed_at": T, "outcome_value": 1.0, "surprise_nats": 0.36,
           "object_ref": "intention:c1", "outcome_note": "carried"}
    builders = [
        lambda r: S.action_outcome({"id": 9, "observed_at": T, "claim_upheld": True, "dispatch_kind": "act:make", **r}),
        S.reading_turn, S.prime_thought, S.intention_close]
    for build in builders:
        old = build(dict(act))
        assert "surprise_kind" not in old.payload
        assert build({**act, "surprise_kind": None}).payload == old.payload
        assert build({**act, "surprise_kind": "surprisal"}).payload == {**old.payload, "surprise_kind": "surprisal"}


def test_event_ids_are_deterministic_and_validated():
    e = S.field_dominance_run({"run_id": "r", "target_id": "x", "started_at": T, "ended_at": T, "tick_count": 3,
                               "min_streak_at_run": 3})
    assert e.event_id == "field_dominance_run:r"
    with pytest.raises(ValueError):
        TemporalSelfEventV1(event_id="wrong", day_id="2026-10-09", occurred_at=T, source_kind="gpu_wait",
                            source_table="gpu_pool_events", source_ref="g")


def test_broadcast_tick_subject_is_the_selected_loops_first_source_ref():
    row = {"log_id": "l", "generated_at": T, "projection_json": {
        "selected_open_loop_id": "open-loop-1",
        "attended_node_ids": ["IGNORED"], "dwell_ticks": 99,
        "frame": {"open_loops": [{"id": "open-loop-0", "source_refs": ["nope"]},
                                 {"id": "open-loop-1", "source_refs": ["node:substrate.chat", "x"], "description": "Chat"}]}}}
    tick = tick_from_log_row(row)
    assert tick.ref == "node:substrate.chat" and tick.label == "Chat"
    none = tick_from_log_row({"log_id": "m", "generated_at": T, "projection_json": '{"frame": {"open_loops": []}}'})
    assert none.ref is None  # a no-winner frame is never invented into a subject


def test_body_summary_from_rows_and_rest_values():
    hot = S.visual_deferral({"attempt_id": "a", "started_at": T, "outcome": "deferred_thermal",
                             "result_json": {"detail": {"state": "hot"}, "refused": True}})
    busy = S.visual_deferral({"attempt_id": "b", "started_at": T, "outcome": "deferred_resource",
                              "result_json": {"detail": {"state": "elevated"}}})
    b = summarize_body(
        [{"chassis_watts": 100, "peak_pressure": 0.2}, {"chassis_watts": 300, "peak_pressure": 1.0}],
        [{"cabinet_temp_c": 27.5}, {"cabinet_temp_c": 29.0}],
        [{}, {}],
        [hot, busy],
    )
    assert (b.chassis_watts_mean, b.cabinet_temp_c_min, b.cabinet_temp_c_max) == (200.0, 27.5, 29.0)
    assert (b.ambient_spike_count, b.thermal_refusals, b.cluster_sample_count) == (2, 1, 2)
    empty = summarize_body()
    assert empty.cluster_sample_count == 0 and empty.chassis_watts_mean is None and empty.thermal_refusals == 0
    # Gate failures are not fields: they cannot be filled by accident.
    assert "peak_pressure_max" not in type(b).model_fields and "cooling_switch_changes" not in type(b).model_fields


def test_schemas_resolve_through_the_registry():
    for name in ("TemporalSelfEventV1", "TemporalSelfArcV1", "TemporalSelfFrameV1", "TemporalSelfDayV1",
                 "TemporalSelfStateV1", "ArcSummaryV1", "OpenThreadV1", "ExpectationRefV1",
                 "ArcAttentionSummaryV1", "ArcBodySummaryV1"):
        assert resolve(name).__module__ == "orion.schemas.temporal_self"
    assert resolve("TemporalSelfFrameV1") is TemporalSelfFrameV1


def test_project_step_is_produced_or_not_from_the_step_row():
    """Swing B slice 2: the produced column is the verdict. A missing close time or step id emits nothing."""
    from orion.integration.organs import load_organs

    row = {"step_id": "step_abc", "project_id": "proj_aaaaaaaaaaaa", "correlation_id": "corr-1",
           "produced": 1, "artifact": "bbb222ccc333", "note": None, "closed_at": T}
    e = S.project_step(row)
    assert e.source_kind == "project_step" and e.event_id == "project_step:step_abc"
    assert e.source_table == "orion_project_step" and e.verdict == "produced" and e.subject_ref == "project:proj_aaaaaaaaaaaa"
    assert e.occurred_at == T and e.label == "commit bbb222ccc333"
    assert e.related_refs == ["project:proj_aaaaaaaaaaaa", "correlation:corr-1", "commit:bbb222ccc333"]
    assert e.payload["produced"] == 1 and e.payload["artifact"] == "bbb222ccc333"
    assert "workdir" not in e.payload
    folder = "/mnt/orion-fcc/projects/proj_aaaaaaaaaaaa"
    with_dir = S.project_step({**row, "workdir": folder})
    assert with_dir.payload["workdir"] == folder
    quiet = S.project_step({**row, "produced": 0, "artifact": None, "note": "no lasting trace"})
    assert quiet.verdict == "not_produced" and quiet.label == "no lasting trace"
    assert quiet.payload["produced"] == 0 and quiet.payload["artifact"] is None
    assert "commit:" not in " ".join(quiet.related_refs)
    noted = S.project_step({**row, "note": "left the folder one commit ahead"})
    assert noted.label == "left the folder one commit ahead" and noted.verdict == "produced"
    named = S.project_step({
        **row, "project_title": "Ridge map", "project_why": "the next ridge is unmapped",
    })
    assert named.label == "Ridge map (the next ridge is unmapped): commit bbb222ccc333"
    assert named.label != "commit bbb222ccc333"
    chronicle = (Path(__file__).resolve().parents[3]
                 / "services/orion-durable-runs/app/temporal_self_sources.py").read_text()
    assert "p.title AS project_title" in chronicle and "p.why AS project_why" in chronicle
    assert S.project_step({**row, "closed_at": None}) is None
    assert S.project_step({**row, "step_id": ""}) is None
    assert "project_step" not in S.EXPERIENCE_ONLY_KINDS and "orion_project_step" not in S.EXPERIENCE_ONLY_TABLES
    organs = load_organs()
    assert organs.organ_of["project_step"] == "projects"
    assert "project_step" not in organs.magnitude_rule


def test_rhythm_measure_is_one_census_per_window():
    from datetime import datetime, timezone

    at = datetime(2026, 12, 6, 7, 0, tzinfo=timezone.utc)
    event = S.rhythm_measure({
        "window_end": at,
        "clock_count": 2,
        "measured_count": 2,
        "burst_count": 1,
        "skipped_count": 0,
        "load_holds_ge_10m": 4,
        "clocks": [
            {
                "clock_id": "orion-mind.prime_tick",
                "last_event_phase": 0.2,
                "rate_period_sec": 90,
                "hourly_tick_shares": [0.0] * 24,
                "tick_count": 40,
            },
            {"id": "orion-hub.chat_turn", "last_event_phase": None, "burst": True},
        ],
    })
    assert event is not None
    assert event.source_kind == "rhythm_measure"
    assert event.source_table == "rhythm_clock_measure"
    assert event.event_id == "rhythm_measure:20261206T070000Z"
    assert event.occurred_at == at
    assert "2 measured" in event.label
    assert "1 with a phase" in event.label
    assert event.payload["regular_count"] == 1
    assert event.payload["load_holds_ge_10m"] == 4
    clock = event.payload["clocks"][0]
    assert clock["id"] == "orion-mind.prime_tick"
    assert set(clock) == {
        "id", "rate_period_sec", "median_tick_gap_sec", "spread",
        "last_event_phase", "burst", "skip_reason",
    }
    assert "hourly_tick_shares" not in clock
    assert "tick_count" not in clock
    assert S.rhythm_measure({"window_end": None}) is None
    empty = S.rhythm_measure({
        "window_end": at, "clock_count": 19, "measured_count": 0,
        "burst_count": 0, "skipped_count": 19, "clocks": [],
    })
    assert empty is None
    assert S.rhythm_measure({**event.payload, "window_end": at, "measured_count": "nope"}) is None
    from orion.integration.organs import load_organs

    organs = load_organs()
    assert organs.organ_of["rhythm_measure"] == "rhythm"
    assert "rhythm_measure" not in organs.magnitude_rule
    chronicle = (Path(__file__).resolve().parents[3]
                 / "services/orion-durable-runs/app/temporal_self_sources.py").read_text()
    assert 'SourceQuery("rhythm_measure"' in chronicle
    assert 'optional_table="rhythm_clock_measure"' in chronicle
    assert "burst AND skip_reason IS NULL" in chronicle
    assert "HAVING count(*) FILTER (WHERE skip_reason IS NULL) > 0" in chronicle
    assert "'id', clock_id" in chronicle
    assert "median_tick_gap_sec" in chronicle
    snippet = chronicle.split('SourceQuery("rhythm_measure"')[1].split("SourceQuery")[0]
    assert "hourly_tick_shares" not in snippet
    assert "GROUP BY window_end" in snippet
    assert "window_length_sec" in snippet
    assert "source_first_tick_at" in snippet
    assert "source_coverage_sec" in snippet
    assert "phase_carried_from" in snippet


def test_rhythm_census_names_a_carried_phase_and_keeps_the_span():
    from datetime import datetime, timedelta, timezone

    at = datetime(2026, 12, 6, 7, 0, tzinfo=timezone.utc)
    origin = at - timedelta(days=1)
    event = S.rhythm_measure({
        "window_end": at,
        "clock_count": 1,
        "measured_count": 1,
        "burst_count": 0,
        "skipped_count": 0,
        "clocks": [{
            "id": "orion-mind.prime_tick",
            "last_event_phase": 0.2,
            "phase_carried_from": origin.isoformat(),
            "source_first_tick_at": (at - timedelta(days=10)).isoformat(),
            "source_coverage_sec": 864000.0,
        }],
    })
    assert event is not None
    assert event.event_id == "rhythm_measure:20261206T070000Z"
    assert "1 carried" in event.label
    clock = event.payload["clocks"][0]
    assert clock["phase_carried"] is True
    assert clock["phase_carry_age_days"] == 1
    assert clock["source_coverage_sec"] == 864000.0
    assert "source_first_tick_at" in clock


def test_rhythm_census_says_a_skip_with_no_verified_source_is_unwired_not_dark():
    """Orion's review of PR #4859, question 4: 18 of 46 clocks skip as unverified_source (the registry names no
    table yet). The label says so, so the census does not read as "most of my clocks are dark"."""
    from datetime import datetime, timezone

    at = datetime(2026, 12, 9, 7, 0, tzinfo=timezone.utc)
    event = S.rhythm_measure({
        "window_end": at, "clock_count": 3, "measured_count": 1, "burst_count": 0, "skipped_count": 2,
        "clocks": [{"id": "a", "last_event_phase": 0.1},
                   {"id": "b", "skip_reason": "unverified_source"},
                   {"id": "c", "skip_reason": "statement_timeout"}],
    })
    assert event is not None
    assert event.label.endswith("2 skipped (1 with no verified source yet, 1 statement_timeout)")
    assert event.payload["skip_reasons"] == {"statement_timeout": 1, "unverified_source": 1}
    plain = S.rhythm_measure({
        "window_end": at, "clock_count": 2, "measured_count": 1, "burst_count": 0, "skipped_count": 1,
        "clocks": [{"id": "a", "last_event_phase": 0.1}, {"id": "c", "skip_reason": "statement_timeout"}],
    })
    assert plain is not None and plain.label.endswith("1 skipped (1 statement_timeout)")
    assert plain.payload["skip_reasons"] == {"statement_timeout": 1}


def test_rhythm_census_carries_each_clock_band_verdict_and_counts_it():
    """Orion's review of PR #4859, round 3, question 3: the band verdict reaches the now, not only the log."""
    from datetime import datetime, timezone

    at = datetime(2026, 12, 9, 7, 0, tzinfo=timezone.utc)
    event = S.rhythm_measure({
        "window_end": at, "clock_count": 4, "measured_count": 3, "burst_count": 0, "skipped_count": 1,
        "clocks": [{"id": "a", "last_event_phase": 0.1, "band_verdict": "above_band"},
                   {"id": "b", "last_event_phase": 0.1, "band_verdict": "source_mismatch"},
                   {"id": "c", "last_event_phase": 0.1},
                   {"id": "d", "skip_reason": "unverified_source"}],
    })
    assert event is not None
    assert "3 measured" in event.label and "1 out of band, 1 source mismatch" in event.label
    assert event.payload["out_of_band_count"] == 1 and event.payload["source_mismatch_count"] == 1
    by_id = {c["id"]: c for c in event.payload["clocks"]}
    assert by_id["a"]["band_verdict"] == "above_band" and "band_verdict" not in by_id["c"]
    quiet = S.rhythm_measure({
        "window_end": at, "clock_count": 1, "measured_count": 1, "burst_count": 0, "skipped_count": 0,
        "clocks": [{"id": "c", "last_event_phase": 0.1}],
    })
    assert quiet is not None and "out of band" not in quiet.label


def test_rhythm_census_marks_partial_coverage_and_counts_it():
    """Issues #4998 and #5010 in the chronicle experience: short coverage is flagged and no_rows stays a real skip."""
    from datetime import datetime, timezone

    at = datetime(2026, 12, 11, 7, 0, tzinfo=timezone.utc)
    window_sec = 14 * 86400.0
    event = S.rhythm_measure({
        "window_end": at,
        "clock_count": 4,
        "measured_count": 3,
        "burst_count": 1,
        "skipped_count": 1,
        "clocks": [
            {
                "id": "orion-attention-runtime.attention_frames",
                "window_length_sec": window_sec,
                "source_coverage_sec": 262206.0,
                "burst": False,
                "last_event_phase": None,
            },
            {
                "id": "orion-mind.prime_tick",
                "window_length_sec": window_sec,
                "source_coverage_sec": 1150000.0,
                "burst": False,
                "last_event_phase": 0.3,
            },
            {
                "id": "orion-mind.rare_clock",
                "window_length_sec": window_sec,
                "source_coverage_sec": 0.0,
                "burst": True,
                "last_event_phase": None,
            },
            {
                "id": "orion-actions.daily_pulse",
                "window_length_sec": window_sec,
                "source_coverage_sec": None,
                "burst": True,
                "skip_reason": "no_rows",
                "last_event_phase": None,
            },
        ],
    })
    assert event is not None
    assert event.payload["partial_coverage_count"] == 1
    assert event.payload["no_rows_count"] == 1
    assert "1 partial coverage" in event.label
    assert event.label.endswith("1 skipped (1 with no rows)")
    by_id = {c["id"]: c for c in event.payload["clocks"]}
    attn = by_id["orion-attention-runtime.attention_frames"]
    assert attn["partial_coverage"] is True
    assert attn["coverage_share"] == pytest.approx(262206.0 / window_sec)
    prime = by_id["orion-mind.prime_tick"]
    assert "partial_coverage" not in prime
    assert prime["coverage_share"] == pytest.approx(1150000.0 / window_sec)
    rare = by_id["orion-mind.rare_clock"]
    assert "partial_coverage" not in rare
    assert rare["coverage_share"] == pytest.approx(0.0)
    stopped = by_id["orion-actions.daily_pulse"]
    assert stopped["skip_reason"] == "no_rows"
    assert "partial_coverage" not in stopped

    # Mixed skips (unwired + zero-row real table + failed query) name every skip kind in label and payload.
    mixed = S.rhythm_measure({
        "window_end": at,
        "clock_count": 4,
        "measured_count": 1,
        "burst_count": 0,
        "skipped_count": 3,
        "clocks": [
            {
                "id": "orion-mind.prime_tick",
                "window_length_sec": window_sec,
                "source_coverage_sec": 1150000.0,
                "burst": False,
                "last_event_phase": 0.3,
            },
            {
                "id": "orion-heartbeat.tick",
                "window_length_sec": window_sec,
                "source_coverage_sec": None,
                "burst": True,
                "skip_reason": "unverified_source",
                "last_event_phase": None,
            },
            {
                "id": "orion-actions.daily_pulse",
                "window_length_sec": window_sec,
                "source_coverage_sec": None,
                "burst": True,
                "skip_reason": "no_rows",
                "last_event_phase": None,
            },
            {
                "id": "orion-durable-runs.reminiscence",
                "window_length_sec": window_sec,
                "source_coverage_sec": None,
                "burst": True,
                "skip_reason": "measure_failed",
                "last_event_phase": None,
            },
        ],
    })
    assert mixed is not None
    assert mixed.payload["skipped_count"] == 3
    assert mixed.payload["no_rows_count"] == 1
    assert mixed.payload["skip_reasons"] == {
        "measure_failed": 1,
        "no_rows": 1,
        "unverified_source": 1,
    }
    assert mixed.label.endswith(
        "3 skipped (1 with no verified source yet, 1 with no rows, 1 measure_failed)"
    )


def test_every_source_kind_has_an_adapter_and_no_dead_kind_is_declared():
    from typing import get_args

    from orion.schemas.temporal_self import TemporalSourceKind

    assert set(get_args(TemporalSourceKind)) == set(S.ADAPTERS) | S.RETIRED_KINDS
    assert not (S.RETIRED_KINDS & set(S.ADAPTERS))  # a retired kind has no reader
    for dead in ("town_exchange", "prior_revision", "peer_ask", "situation_revision"):
        assert dead not in S.ADAPTERS


def test_reducer_package_does_no_io():
    # System One's observational questions are guarded repo-wide by
    # tests/test_system_one_observational_no_consumers.py, which covers this package too.
    root = Path(__file__).resolve().parents[1]
    banned_imports = {"sqlalchemy", "asyncpg", "psycopg", "psycopg2", "redis", "requests", "httpx", "socket", "urllib",
                      "subprocess", "os", "shutil", "pathlib"}
    for path in root.glob("*.py"):
        text = path.read_text()
        tree = ast.parse(text)
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                names = [a.name.split(".")[0] for a in node.names]
            elif isinstance(node, ast.ImportFrom):
                names = [(node.module or "").split(".")[0]]
            else:
                continue
            assert not banned_imports.intersection(names), f"{path.name} imports I/O: {names}"
        assert "open(" not in text, f"{path.name} opens a file"


def test_exceedance_surprisal_needs_enough_paths_to_be_an_estimate():
    """Orion's review of #4086, question 2: with 0 paths a p of 0 that came true read -ln 1e-6 = 13.8 nats, past
    Prime hunger's ln 10 bar. Below MIN_EXCEEDANCE_PATHS there is no surprisal at all; at live sizes nothing moves."""
    import math

    for n in (None, 0, 1, 4, S.MIN_EXCEEDANCE_PATHS - 1, "x"):
        assert S.exceedance_surprisal(0.0, n, True) is None
    assert S.exceedance_surprisal(0.0, 40, True) == pytest.approx(math.log(82))  # Jeffreys: (0 + 0.5) / 41
    assert S.exceedance_surprisal(0.0, 40, False) == pytest.approx(-math.log(1 - 0.5 / 41))
    row = {"exceedance_id": 7, "scored_at": datetime(2026, 12, 1, tzinfo=timezone.utc), "hit_raw": True,
           "probability": 0.0, "n_paths": 0, "series_id": "s", "name": "n", "threshold": 1.0}
    e = S.prediction_surprise(row)
    assert e is not None and e.payload["surprise_nats"] is None


def _queried_kinds(tree: ast.AST) -> set[str]:
    return {n.args[0].value for n in ast.walk(tree)
            if isinstance(n, ast.Call) and getattr(n.func, "id", "") == "SourceQuery"
            and n.args and isinstance(n.args[0], ast.Constant)}


def test_every_active_source_kind_has_a_query_in_the_chronicle():
    """A kind with an adapter and no query is never read: the row is written and nobody sees it."""
    from typing import get_args

    from orion.schemas.temporal_self import TemporalSourceKind

    path = Path(__file__).resolve().parents[3] / "services/orion-durable-runs/app/temporal_self_sources.py"
    src = path.read_text(encoding="utf-8")
    queried = _queried_kinds(ast.parse(src))
    # File-backed kinds read directly in SourceReader.read() rather than via a SQL SourceQuery.
    file_backed = {"way_moment"} if "read_way_moments" in src else set()
    assert set(get_args(TemporalSourceKind)) - S.RETIRED_KINDS - queried - file_backed == set()
