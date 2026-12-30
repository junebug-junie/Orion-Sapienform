"""Arc rules per lane (spec "Arc rules, stated so a test can pin them")."""

from __future__ import annotations

from datetime import timedelta

from orion.temporal_self import ReducerConfig, advance_clock, build_frame, fold, initial_state
from orion.temporal_self.tests.fixtures import T0, at, attention_row, chat, ev, metacog, run, ticks

CFG = ReducerConfig()
A, B = "node:substrate.bus_synaptic", "node:substrate.biometrics"


def arcs_of(state, kind):
    return sorted((a for a in state.arcs.values() if a.kind == kind), key=lambda a: a.began_at)


# ---------------------------------------------------------------- attention (broadcast)


def test_k_ticks_open_an_attention_arc_and_fewer_do_not():
    s = fold(initial_state(), ticks([A, A]), cfg=CFG)
    assert arcs_of(s, "attention") == []
    s = fold(initial_state(), ticks([A, A, A]), cfg=CFG)
    (arc,) = arcs_of(s, "attention")
    assert arc.subject_ref == A and arc.status == "open"
    assert arc.began_at == T0  # backdated to the first tick of the streak
    assert arc.cumulative_dwell_sec == 60.0
    assert len(arc.evidence_refs) == 3


def test_flicker_below_k_does_not_suspend_and_is_not_evidence():
    s = fold(initial_state(), ticks([A, A, A, B, B, A, A]), cfg=CFG)
    (arc,) = arcs_of(s, "attention")
    assert arc.status == "open" and arc.attention_returns == 0
    assert all(r.endswith(("L00000", "L00001", "L00002", "L00005", "L00006")) for r in arc.evidence_refs)
    # Dwell counts only time actually held: 0->60 s, then 150->180 s (B's ticks are not A's).
    assert arc.cumulative_dwell_sec == 90.0


def test_switch_suspends_records_interruption_and_return_within_r_resumes():
    s = fold(initial_state(), ticks([A] * 4 + [B] * 4 + [A] * 3), cfg=CFG)
    a_arc, b_arc = arcs_of(s, "attention")
    assert a_arc.subject_ref == A and b_arc.subject_ref == B
    assert a_arc.status == "open" and a_arc.attention_returns == 1
    assert a_arc.interruptions == [b_arc.arc_id]
    assert b_arc.status == "suspended" and b_arc.interruptions == [a_arc.arc_id]
    assert len(a_arc.segments) == 2
    assert a_arc.cumulative_dwell_sec == 90.0 + 60.0


def test_suspended_arc_closes_after_return_window():
    s = fold(initial_state(), ticks([A] * 3 + [B] * 3), cfg=CFG)
    a_arc = arcs_of(s, "attention")[0]
    s = advance_clock(s, a_arc.last_seen_at + timedelta(seconds=CFG.return_window_sec + 1), CFG)
    a_arc = s.arcs[a_arc.arc_id]
    assert a_arc.status == "closed" and a_arc.closed_reason == "return_window_expired"
    assert a_arc.ended_at == a_arc.last_seen_at
    # A later win opens a NEW arc, not a return.
    late = ticks([A] * 3, start=a_arc.last_seen_at + timedelta(hours=1), prefix="M")
    s = fold(s, late, cfg=CFG)
    assert len(arcs_of(s, "attention")) == 3


def test_no_winner_ticks_suspend_to_a_rest_state():
    s = fold(initial_state(), ticks([A] * 3 + [None] * 3), cfg=CFG)
    (arc,) = arcs_of(s, "attention")
    assert arc.status == "suspended" and arc.interruptions == []
    frame = build_frame(s, at(5), CFG)
    assert frame.active_arc is None
    assert frame.model_validate(frame.model_dump()) == frame


def test_quiet_window_yields_rest_frame_that_still_validates_and_moves_cursors():
    s = fold(initial_state(), ticks([None] * 20), cfg=CFG)
    frame = build_frame(s, at(15), CFG)
    assert frame.active_arc is None and frame.arcs_today == []
    assert "broadcast_tick" in frame.source_cursors
    assert all(a.attention_returns == 0 for a in s.arcs.values())


def test_unchanged_winner_all_day_is_one_arc_with_a_warning():
    s = fold(initial_state(), ticks([A] * 150), cfg=CFG)
    assert len(arcs_of(s, "attention")) == 1
    assert any("unchanged all day" in w for w in build_frame(s, at(80), CFG).warnings)


def test_label_change_on_the_same_ref_does_not_split_the_arc():
    tk = ticks([A] * 6)
    relabelled = [t.__class__(t.log_id, t.generated_at, t.ref, label=f"label {i}") for i, t in enumerate(tk)]
    s = fold(initial_state(), relabelled, cfg=CFG)
    assert len(arcs_of(s, "attention")) == 1


def test_broadcast_gap_suspends_without_accruing_dwell_and_resume_is_one_arc():
    before = ticks([A] * 4)
    after = ticks([A] * 3, start=before[-1].generated_at + timedelta(minutes=10), prefix="R")
    s = fold(initial_state(), before + after, cfg=CFG)
    (arc,) = arcs_of(s, "attention")
    assert s.tick_source_gaps_today == 1
    # A recorder outage is not attention: coming back from it is not a return.
    assert arc.attention_returns == 0 and arc.source_gap_resumes == 1
    assert arc.cumulative_dwell_sec == 90.0 + 60.0  # the 10 minute outage is not dwell


def test_gap_then_another_subject_then_return_is_a_real_return():
    before = ticks([A] * 4)
    after = ticks([B] * 3 + [A] * 3, start=before[-1].generated_at + timedelta(minutes=10), prefix="R")
    s = fold(initial_state(), before + after, cfg=CFG)
    a_arc = [a for a in arcs_of(s, "attention") if a.subject_ref == A][0]
    assert a_arc.attention_returns == 1 and a_arc.source_gap_resumes == 0


def test_context_while_another_subject_builds_is_not_credited_to_two_arcs():
    # A holds, then B wins 3 ticks (opens backdated to its first tick). A metacog row 5 s
    # after B's first tick belongs to B only.
    tk = ticks([A] * 4 + [B] * 3)
    m = metacog("m1", tk[4].generated_at + timedelta(seconds=5))
    s = fold(initial_state(), tk, [m], cfg=CFG)
    a_arc, b_arc = arcs_of(s, "attention")
    assert a_arc.context_event_ids == [] and b_arc.context_event_ids == ["metacog_observation:m1"]


def test_flicker_minutes_belong_to_no_attention_arc():
    tk = ticks([A] * 4 + [B] + [A] * 2)
    m = metacog("m1", tk[4].generated_at + timedelta(seconds=5))
    s = fold(initial_state(), tk, [m], cfg=CFG)
    (arc,) = arcs_of(s, "attention")
    assert arc.context_event_ids == []
    s = advance_clock(s, at(7 * 60), CFG)
    assert "metacog_observation:m1" in s.day_context_event_ids


def test_segments_are_capped_and_merges_counted():
    s = fold(initial_state(), ticks([A] * 3 + [A, B] * 400), cfg=CFG)
    (arc,) = arcs_of(s, "attention")
    assert len(arc.segments) == 256 and arc.segments_merged > 0
    type(arc).model_validate_json(arc.model_dump_json())


def test_expectation_overflow_is_counted_on_the_arc():
    cycle = ev("dream_cycle", "cy1", at(0), ended=at(1), subject="cy1", table="dream_cycle")
    hyps = [ev("dream_hypothesis", f"h{i:03d}", at(2), table="dream_hypothesis", related_refs=["cy1"]) for i in range(70)]
    (arc,) = arcs_of(fold(initial_state(), events=[cycle, *hyps], cfg=CFG), "sleep")
    assert len(arc.expectation_event_ids) == 64 and arc.expectation_overflow == 6


def test_juniper_derived_arcs_carry_the_outward_privacy_mark():
    raised = ev("attention_loop_raised", "t1", at(0), subject="loop-1", table="attention_salience_trace",
                label="her words", privacy_class="juniper_chat")
    s = fold(initial_state(), events=[raised, chat("1", "s1", at(1))], cfg=CFG)
    assert {a.kind: a.privacy_class for a in s.arcs.values()} == {"concern": "juniper_chat", "conversation": "juniper_chat"}
    assert all(a.privacy_class == "orion_internal" for a in fold(initial_state(), ticks([A] * 3), cfg=CFG).arcs.values())


# ---------------------------------------------------------------- interoception


def test_run_below_minimum_streak_is_ignored():
    s = fold(initial_state(), events=[run("r1", A, T0, 1, ticks_=2, bar=3)], cfg=CFG)
    assert arcs_of(s, "interoception") == []


def test_interoception_returns_and_dwell_sum_over_runs():
    evs = [run("r1", A, at(0), 5), run("r2", B, at(5), 5), run("r3", A, at(10), 5)]
    s = fold(initial_state(), events=evs, cfg=CFG)
    a_arc, b_arc = arcs_of(s, "interoception")
    assert a_arc.subject_ref == A and a_arc.attention_returns == 1
    assert a_arc.cumulative_dwell_sec == 600.0
    assert a_arc.evidence_refs == ["field_dominance_run:r1", "field_dominance_run:r3"]
    assert a_arc.interruptions == [b_arc.arc_id]


def test_nine_hour_single_run_is_one_arc_with_stuck_warning():
    s = fold(initial_state(), events=[run("r1", A, at(0), 9 * 60, ticks_=16000)], cfg=CFG)
    (arc,) = arcs_of(s, "interoception")
    assert arc.warnings and "stuck" in arc.warnings[0]
    assert any("stuck" in w for w in build_frame(s, at(9 * 60), CFG).warnings)


# ---------------------------------------------------------------- conversation


def test_conversation_idle_suspends_and_return_within_three_hours_resumes():
    evs = [chat("1", "s1", at(0)), chat("2", "s1", at(5)), chat("3", "s1", at(120))]
    s = fold(initial_state(), events=evs, cfg=CFG)
    (arc,) = arcs_of(s, "conversation")
    assert arc.attention_returns == 1 and arc.cumulative_dwell_sec == 300.0
    assert len(arc.evidence_refs) == 3


def test_conversation_after_return_window_is_a_new_arc():
    s = fold(initial_state(), events=[chat("1", "s1", at(0)), chat("2", "s1", at(4 * 60))], cfg=CFG)
    first, second = arcs_of(s, "conversation")
    assert first.closed_reason == "return_window_expired" and second.attention_returns == 0


def test_chat_turn_without_session_opens_nothing():
    e = chat("1", "s1", at(0)).model_copy(update={"subject_ref": None})
    assert fold(initial_state(), events=[e], cfg=CFG).arcs == {}


# ---------------------------------------------------------------- concern


def test_a_wordless_open_concern_gets_its_words_at_a_later_raise():
    def raised(ref, minute, label):
        return ev("attention_loop_raised", ref, at(minute), subject="loop-1", table="attention_salience_trace", label=label)
    s = fold(initial_state(), events=[raised("t1", 0, ""), raised("t2", 1, "ferry times"), raised("t3", 2, "")], cfg=CFG)
    (arc,) = arcs_of(s, "concern")
    assert arc.subject_label == "ferry times" and arc.status == "open"


def test_concern_opens_on_chat_raise_and_closes_on_verdict():
    raised = ev("attention_loop_raised", "t1", at(0), subject="loop-1", table="attention_salience_trace", label="x")
    verdict = ev("attention_loop_verdict", "o1", at(30), subject="loop-1", table="attention_loop_outcome", verdict="resolved")
    s = fold(initial_state(), events=[raised, verdict], cfg=CFG)
    (arc,) = arcs_of(s, "concern")
    assert arc.status == "closed" and arc.closed_reason == "verdict"
    assert arc.evidence_refs == ["attention_salience_trace:t1", "attention_loop_outcome:o1"]


def test_verdict_for_a_loop_never_raised_in_chat_makes_no_arc():
    verdict = ev("attention_loop_verdict", "o1", at(30), subject="loop-9", table="attention_loop_outcome", verdict="decayed_unattended")
    assert fold(initial_state(), events=[verdict], cfg=CFG).arcs == {}


def test_concern_open_thread_in_frame():
    raised = ev("attention_loop_raised", "t1", at(0), subject="loop-1", table="attention_salience_trace", label="a worry")
    s = fold(initial_state(), events=[raised], cfg=CFG)
    (thread,) = build_frame(s, at(10), CFG).open_threads
    assert thread.subject_ref == "loop-1" and thread.subject_label == "a worry"
    # The thread carries its concern arc's id, so readers cite it even off arcs_today's cap.
    assert thread.arc_id == arcs_of(s, "concern")[0].arc_id


# ---------------------------------------------------------------- process arcs and binding


def test_process_arcs_are_born_closed_and_bind_context_inside_them():
    m = metacog("m1", at(10))
    cur = ev("curiosity_run", "run1", at(0), ended=at(30), subject="run1", table="curiosity_run_outcomes",
             related_refs=["prior:a"])
    s = fold(initial_state(), events=[m, cur], cfg=CFG)
    (arc,) = arcs_of(s, "curiosity")
    assert arc.status == "closed" and arc.closed_reason == "process_ended"
    assert arc.related_refs == ["prior:a"]
    assert arc.context_event_ids == ["metacog_observation:m1"]
    assert arc.cumulative_dwell_sec == 1800.0


def test_long_process_is_flagged():
    cur = ev("curiosity_run", "run1", at(0), ended=at(20 * 60), subject="run1", table="curiosity_run_outcomes")
    (arc,) = arcs_of(fold(initial_state(), events=[cur], cfg=CFG), "curiosity")
    assert arc.warnings


def test_context_outside_every_arc_lands_in_the_day():
    s = fold(initial_state(), events=[metacog("m1", at(0))], cfg=CFG)
    s = advance_clock(s, at(7 * 60), CFG)
    assert "metacog_observation:m1" in s.day_context_event_ids
    assert "metacog_observation:m1" in build_frame(s, at(7 * 60), CFG).unbound_context_event_ids


def test_context_binds_to_every_lane_open_at_that_time():
    s = fold(initial_state(), ticks([A] * 4), [chat("1", "s1", at(0)), metacog("m1", at(1))], cfg=CFG)
    for kind in ("attention", "conversation"):
        assert arcs_of(s, kind)[0].context_event_ids == ["metacog_observation:m1"]


def test_context_during_a_broadcast_outage_does_not_bind_to_the_silent_arc():
    s = fold(initial_state(), ticks([A] * 4), [metacog("m1", at(30))], cfg=CFG)
    assert arcs_of(s, "attention")[0].context_event_ids == []


def test_attention_rows_fold_into_lane_counts_not_context():
    rows = [attention_row(f"a{i}", at(0.5 + i * 0.1)) for i in range(3)]
    s = fold(initial_state(), ticks([A] * 5), rows, cfg=CFG)
    (arc,) = arcs_of(s, "attention")
    assert arc.attention.rows_by_lane == {"substrate_attention": 3}
    assert arc.attention.reasons_by_lane == {"substrate_attention": ["bottom_up_salience"]}
    assert arc.context_event_ids == []


def test_reverie_attention_rows_bind_by_correlation_not_by_time():
    own = attention_row("a1", at(1), process="reverie", reason="self_generated", corr="thought-corr-1")
    other = attention_row("a2", at(1), process="reverie", reason="self_generated", corr="someone-else")
    chain = ev("reverie_chain", "ch1", at(0), ended=at(2), subject="ch1", table="substrate_reverie_chain",
               related_refs=["thought-corr-1"], payload={"thought_ids": ["t1"]})
    s = fold(initial_state(), events=[own, other, chain], cfg=CFG)
    (arc,) = arcs_of(s, "reverie")
    assert arc.attention.rows_by_lane == {"reverie": 1}
    assert arc.evidence_refs == ["substrate_reverie_chain:ch1", "substrate_reverie_thought:t1"]


def test_retro_and_forward_binding_never_double_count():
    rows = [attention_row("a1", at(1)), attention_row("a2", at(4))]
    evs = rows + [run("r1", A, at(0), 2), run("r2", A, at(2), 3)]
    (arc,) = arcs_of(fold(initial_state(), events=evs, cfg=CFG), "interoception")
    assert arc.attention.rows_by_lane == {"substrate_attention": 2}


# ---------------------------------------------------------------- late evidence


def test_late_reverie_verdict_attaches_by_id_and_does_not_reopen():
    chain = ev("reverie_chain", "ch1", at(0), ended=at(1), subject="ch1", table="substrate_reverie_chain",
               payload={"thought_ids": ["t1"]})
    verdict = ev("expectation_verdict", "t1", at(45), table="substrate_reverie_thought", verdict="confirmed",
                 related_refs=["ch1"], payload={"committed_at": at(0).isoformat()})
    s = fold(initial_state(), events=[chain, verdict], cfg=CFG)
    (arc,) = arcs_of(s, "reverie")
    assert arc.status == "closed" and arc.ended_at == at(1)
    assert arc.expectation_event_ids == ["expectation_verdict:t1"]
    frame = build_frame(s, at(50), CFG)
    assert [x.verdict for x in frame.expectations_resolved_today] == ["confirmed"]
    assert "expectation_verdict:t1" in frame.self_change_event_ids


def test_dream_hypothesis_attaches_to_its_sleep_arc_by_cycle_and_is_pending_until_expiry():
    cycle = ev("dream_cycle", "cy1", at(0), ended=at(1), subject="cy1", table="dream_cycle")
    hyp = ev("dream_hypothesis", "h1", at(1), table="dream_hypothesis", related_refs=["cy1"],
             payload={"expires_at": at(72 * 60).isoformat()})
    s = fold(initial_state(), events=[cycle, hyp], cfg=CFG)
    (arc,) = arcs_of(s, "sleep")
    assert arc.expectation_event_ids == ["dream_hypothesis:h1"]
    frame = build_frame(s, at(2), CFG)
    assert [x.event_id for x in frame.expectations_pending] == ["dream_hypothesis:h1"]
    assert frame.sleep_arc_ids == [arc.arc_id]


def test_constraints_reach_the_frame_and_the_arc_open_at_the_time():
    wait = ev("gpu_wait", "g1", at(1), table="gpu_pool_events", verdict="granted", payload={"waited_ms": 900.0})
    s = fold(initial_state(), ticks([A] * 4), [wait], cfg=CFG)
    assert arcs_of(s, "attention")[0].constraint_event_ids == ["gpu_wait:g1"]
    assert build_frame(s, at(2), CFG).constraint_event_ids == ["gpu_wait:g1"]


def test_evidence_and_context_caps_count_overflow():
    s = fold(initial_state(), ticks([A] * 300), [metacog(f"m{i}", at(0.1 + i * 0.01)) for i in range(70)], cfg=CFG)
    (arc,) = arcs_of(s, "attention")
    assert len(arc.evidence_refs) == 256 and arc.evidence_overflow == 44
    assert len(arc.context_event_ids) == 64 and arc.context_overflow == 6


def test_frame_active_and_previous_arcs():
    s = fold(initial_state(), ticks([A] * 3 + [B] * 3), [chat("1", "s1", at(0))], cfg=CFG)
    frame = build_frame(s, at(3), CFG)
    assert frame.active_arc.subject_ref == B
    assert frame.previous_arc.subject_ref == A
    assert set(frame.active_by_kind) == {"attention", "conversation"}


def test_unscored_reverie_verdict_is_resolved_but_not_a_self_change():
    v = ev("expectation_verdict", "t9", at(5), table="substrate_reverie_thought", verdict="unscored",
           payload={"committed_at": at(0).isoformat()})
    frame = build_frame(fold(initial_state(), events=[v], cfg=CFG), at(6), CFG)
    assert [x.verdict for x in frame.expectations_resolved_today] == ["unscored"]
    assert frame.self_change_event_ids == [] and frame.expectations_resolved_total == 1


def test_hypothesis_written_before_its_cycle_row_completes_still_attaches():
    # Live 10-09: dream_hypothesis.created_at is ~5 s before dream_cycle.ended_at, so the
    # hypothesis is folded first. The link is parked and claimed when the sleep arc appears.
    hyp = ev("dream_hypothesis", "h1", at(0.5), table="dream_hypothesis", related_refs=["cy1"],
             payload={"expires_at": at(72 * 60).isoformat()})
    cycle = ev("dream_cycle", "cy1", at(0), ended=at(1), subject="cy1", table="dream_cycle")
    s = fold(initial_state(), events=[hyp, cycle], cfg=CFG)
    (arc,) = arcs_of(s, "sleep")
    assert arc.expectation_event_ids == ["dream_hypothesis:h1"]
    assert s.awaiting_arc == {}


def test_every_declared_arc_folded_and_experience_only_kind_matches_fold_event():
    """Behavioral contract closing Rule 10: every kind declared in ARC_SOURCE_KINDS,
    FOLDED_SOURCE_KINDS, and EXPERIENCE_ONLY_KINDS must actually behave that way when fed
    through ``fold()`` (preventing ``ARC_SOURCE_KINDS``/``FOLDED_SOURCE_KINDS`` from drifting
    away from ``_fold_event``)."""
    from orion.temporal_self.arcs import ARC_SOURCE_KINDS, FOLDED_SOURCE_KINDS
    from orion.temporal_self.sources import EXPERIENCE_ONLY_KINDS, adapt
    from orion.temporal_self.tests.test_pursuit_moment_source import _row as pursuit_row

    # 1. Every ARC_SOURCE_KINDS entry must produce or mutate an arc of its declared ArcKind.
    arc_samples = {
        "arousal_transition": [
            ev("arousal_transition", "st1", at(0), subject="orion:arousal", table="arousal_transitions",
               payload={"to": "strained", "causes": ["gpu_hot"], "since": at(0).isoformat()}),
        ],
        "attention_loop_raised": [
            ev("attention_loop_raised", "lp1", at(0), subject="loop:1", label="open question", table="attention_loops"),
        ],
        "attention_loop_verdict": [
            ev("attention_loop_raised", "lp2", at(0), subject="loop:2", label="open question", table="attention_loops"),
            ev("attention_loop_verdict", "lpv2", at(1), subject="loop:2", label="closed", table="attention_loop_outcome"),
        ],
        "body_binding": [
            ev("body_binding", "bd1", at(0), subject="orion:body:vram", label="vram", table="body_binding",
               payload={"row": "onset", "constraint": "vram", "bind_state": "binding", "began_at": at(0).isoformat()}),
        ],
        "body_change_review": [
            ev("body_change_review", "rb:4781:aaa", at(0), ended=at(1), subject="pr:4781",
               label="Reviewed body change on PR #4781: docs only", table="body_change_review_event",
               payload={"pr_number": 4781, "round_index": 1}),
        ],
        "chat_turn": [
            ev("chat_turn", "ch1", at(0), subject="session:1", table="chat_history_log"),
        ],
        "chore": [
            ev("chore", "2026-10-09:42:taken", at(0), subject="chore:42", verdict="taken",
               label="took issue #42", table="hub", payload={"issue": 42, "verdict": "taken"}),
        ],
        "curiosity_run": [
            ev("curiosity_run", "cr1", at(0), ended=at(2), subject="cur:1", label="investigated x", table="curiosity_runs"),
        ],
        "dream_cycle": [
            ev("dream_cycle", "dr1", at(0), ended=at(5), subject="cy:1", label="sleep", table="dream_cycle"),
        ],
        "embodied_action": [
            ev("embodied_action", "act1", at(0), ended=at(1), subject="body_drive:act1", verdict="completed",
               label="drove forward", table="embodied_action", payload={"source": "orion", "status": "completed"}),
        ],
        "embodied_roam": [
            ev("embodied_roam", "roam1", at(0), ended=at(2), subject="roam:roam1", verdict="time_up",
               label="roamed for 2 min", table="embodied_roam_segment", payload={"roam_id": "roam1"}),
        ],
        "faculty_status_changed": [
            ev("faculty_status_changed", "fc1", at(0), subject="faculty:recall", label="recall", table="faculty_status",
               payload={"faculty": "recall", "to": "unreliable", "since": at(0).isoformat()}),
        ],
        "field_dominance_run": [
            ev("field_dominance_run", "fd1", at(0), ended=at(2), subject="field:calm", label="calm", table="field_runs",
               payload={"tick_count": 5, "min_streak_at_run": 3}),
        ],
        "intention_close": [
            ev("intention_close", "ic1", at(0), ended=at(5), subject="intention:c1", verdict="produced",
               label="carried: answered", table="grammar_acts", payload={"concern_id": "c1"}),
        ],
        "letter_chore": [
            ev("letter_chore", "2026-10-09:done", at(0), subject="letter_chore:2026-10-09", verdict="done",
               label="fixed letter item", table="hub", payload={"day": "2026-10-09", "verdict": "done"}),
        ],
        "office_session": [
            ev("presence_transition", "pr_os1", at(0), subject="cam:office", table="vision_presence_transition",
               payload={"to_state": "present", "from_state": "absent"}),
            ev("presence_transition", "pr_os2", at(4.5), subject="cam:office", table="vision_presence_transition",
               payload={"to_state": "absent", "from_state": "present"}),
            ev("office_session", "os1", at(0), ended=at(5), subject="cam:office", label="Juniper in the office: coding",
               table="vision_office_session", payload={"place": "the office", "activities": "coding"}),
        ],
        "presence_transition": [
            ev("presence_transition", "pr1", at(0), subject="cam:office", table="vision_presence_transition",
               payload={"to_state": "present", "from_state": "absent"}),
        ],
        "project_step": [
            ev("project_step", "ps1", at(0), subject="project_step:ps1", verdict="produced",
               label="Ridge map: commit abc", table="orion_project_step", payload={"produced": 1}),
        ],
        "pursuit_moment": adapt("pursuit_moment", [pursuit_row(at=at(0))]),   # real adapter: the reducer reads its payload
        "retro_look": [
            ev("retro_look", "rl1", at(0), subject="sit:1", label="Saw on the game screen: Link", table="retro_watch_look"),
        ],
        "retro_play": [
            ev("retro_play", "rp1", at(0), ended=at(5), subject="game:zelda", label="Zelda", table="retro_play_sessions"),
        ],
        "street_event": [
            ev("street_event", "se1", at(0), ended=at(1), subject="cam:street:1", label="Outside (street): walker",
               table="vision_handoff"),
        ],
        "visual_run": [
            ev("visual_run", "vr1", at(0), ended=at(1), subject="vis:1", label="sketch", table="reverie_visual_attempt"),
        ],
    }
    assert set(arc_samples) == set(ARC_SOURCE_KINDS)
    for kind, expected_arc_kind in ARC_SOURCE_KINDS.items():
        s = fold(initial_state(), events=arc_samples[kind], cfg=CFG)
        produced = arcs_of(s, expected_arc_kind)
        assert produced, f"{kind} did not produce an arc of kind {expected_arc_kind!r}"
        if kind == "attention_loop_verdict":
            assert produced[0].status == "closed" and produced[0].closed_reason == "verdict"
        elif kind == "office_session":
            assert any(r.startswith("vision_office_session:") for r in produced[0].related_refs)

    # 2. Every FOLDED_SOURCE_KINDS entry must actually mutate context, constraints, or expectations (no arc).
    for kind, role in FOLDED_SOURCE_KINDS.items():
        sample = ev(kind, f"f_{kind}", at(1), table=f"tbl_{kind}", verdict="held" if role == "expectation" else None)
        s = fold(initial_state(), events=[sample], cfg=CFG)
        assert s.arcs == {}, f"folded kind {kind} unexpectedly created an arc"
        if role == "context":
            if kind == "consolidation_window_close":
                assert f"{kind}:f_{kind}" in s.day_context_event_ids
            else:
                assert any(i.event_id == f"{kind}:f_{kind}" for i in s.context_buffer), f"{kind} was not buffered"
        elif role == "constraint":
            assert f"{kind}:f_{kind}" in s.constraint_event_ids
            assert any(i.event_id == f"{kind}:f_{kind}" for i in s.context_buffer)
        elif role == "expectation":
            assert f"{kind}:f_{kind}" in s.expectations
            if kind == "expectation_result":
                assert f"{kind}:f_{kind}" not in s.self_change_event_ids

    # 3. Every EXPERIENCE_ONLY_KINDS entry must leave arcs, context, constraints, and expectations untouched.
    for kind in sorted(EXPERIENCE_ONLY_KINDS):
        sample = ev(kind, f"e_{kind}", at(1), subject=f"subj:{kind}", label=f"label {kind}", table=f"tbl_{kind}")
        s = fold(initial_state(), events=[sample], cfg=CFG)
        assert s.arcs == {}, f"experience_only kind {kind} unexpectedly created an arc"
        assert s.context_buffer == [] and s.day_context_event_ids == []
        assert s.constraint_event_ids == [] and s.expectations == {}


# ------------------------------------------------------------ PR 2 expanded chronology arcs


def test_review_arcs_merge_same_day_rounds_and_handle_out_of_order_available_at():
    r2 = ev("body_change_review", "rb:6003:r2", at(10), ended=at(12), subject="pr:6003",
            label="Reviewed body change on PR #6003: round 2 verdict", table="body_change_review_event",
            payload={"pr_number": 6003, "round_index": 2, "available_at": at(12).isoformat()})
    r1_late = ev("body_change_review", "rb:6003:r1", at(2), ended=at(4), subject="pr:6003",
                 label="Reviewed body change on PR #6003: round 1 verdict", table="body_change_review_event",
                 payload={"pr_number": 6003, "round_index": 1, "available_at": at(15).isoformat()})
    s = fold(initial_state(), events=[r2, r1_late], cfg=CFG)
    (arc,) = arcs_of(s, "review")
    assert arc.subject_ref == "pr:6003" and arc.began_at == at(2) and arc.ended_at == at(12)
    assert arc.attention_returns == 1 and len(arc.evidence_refs) == 2
    assert arc.subject_label.endswith("round 2 verdict")  # earlier out-of-order round never overwrites newer label


def test_roam_filters_human_or_rejected_drives_merges_same_outing_and_falls_back_when_toggle_off():
    # Two Orion drive commands 2 min apart merge into one body_drive outing; a later command >30 min away opens a second.
    orion_drive_1 = ev("embodied_action", "a1", at(0), ended=at(1), subject="body_drive:a1", verdict="completed",
                       label="drove forward", table="embodied_action",
                       payload={"source": "orion", "status": "completed", "body_id": "orion-body"})
    orion_drive_2 = ev("embodied_action", "a1b", at(2), ended=at(3), subject=None, verdict="completed",
                       label="spun left", table="embodied_action",
                       payload={"source": "orion", "status": "completed", "body_id": "orion-body"})
    human_drive = ev("embodied_action", "a2", at(2), ended=at(3), subject=None, verdict="completed",
                     label="human drove", table="embodied_action", payload={"source": "human", "status": "completed"})
    rejected = ev("embodied_action", "a3", at(4), ended=at(5), subject=None, verdict="rejected",
                  label="gate refused", table="embodied_action", payload={"source": "orion", "status": "rejected"})
    # Two embodied_roam restarts sharing one lease_id merge into a single roam outing arc.
    roam_a = ev("embodied_roam", "rm1", at(6), ended=at(8), subject=None, verdict="stuck",
                label="roamed room part 1", table="embodied_roam_segment",
                payload={"roam_id": "rm1", "lease_id": "window:juniper:L1"})
    roam_b = ev("embodied_roam", "rm2", at(9), ended=at(11), subject=None, verdict="time_up",
                label="roamed room part 2", table="embodied_roam_segment",
                payload={"roam_id": "rm2", "lease_id": "window:juniper:L1"})
    s = fold(initial_state(), events=[orion_drive_1, orion_drive_2, human_drive, rejected, roam_a, roam_b], cfg=CFG)
    roams = arcs_of(s, "roam")
    assert len(roams) == 2  # 1 merged body_drive outing + 1 merged lease_id roam outing
    lease_arc = next(a for a in roams if a.subject_ref == "roam:window:juniper:L1")
    drive_arc = next(a for a in roams if a.subject_ref == "body_drive:a1")
    assert lease_arc.attention_returns == 1 and len(lease_arc.evidence_refs) == 2 and lease_arc.subject_label == "roamed room part 2"
    assert drive_arc.attention_returns == 1 and len(drive_arc.evidence_refs) == 2 and drive_arc.subject_label == "spun left"
    buffered_ids = {i.event_id for i in s.context_buffer}
    assert buffered_ids == {"embodied_action:a2", "embodied_action:a3"}

    # Toggle off: embodied_roam and Orion embodied_action fall back to _buffer(), producing zero roam arcs.
    off_cfg = ReducerConfig(expanded_arcs_enabled=False)
    s_off = fold(initial_state(), events=[orion_drive_1, roam_a], cfg=off_cfg)
    assert arcs_of(s_off, "roam") == []
    assert {i.event_id for i in s_off.context_buffer} == {"embodied_action:a1", "embodied_roam:rm1"}


def test_carry_uses_verdict_allowlist_canonicalizes_legacy_subjects_and_avoids_stuck_warning():
    # Allowlist: offered, refused, verify_offered, verify_refused, nothing_to_fix, unclear, still_broken, blocked are skipped.
    skipped = [
        ev("chore", "2026-10-09:99:offered", at(0), subject="orion:chores", verdict="offered",
           label="offered issue #99", table="hub", payload={"issue": 99, "verdict": "offered"}),
        ev("chore", "2026-10-09:98:refused", at(1), subject="orion:chores", verdict="refused",
           label="refused issue #98", table="hub", payload={"issue": 98, "verdict": "refused"}),
        ev("letter_chore", "2026-10-09:refused", at(2), subject="orion:letter_chore", verdict="refused",
           label="said no to 2026-10-09", table="hub", payload={"day": "2026-10-09", "verdict": "refused"}),
        ev("letter_chore", "2026-10-09:nothing_to_fix", at(3), subject="orion:letter_chore", verdict="nothing_to_fix",
           label="found nothing to fix", table="hub", payload={"day": "2026-10-09", "verdict": "nothing_to_fix"}),
        ev("letter_chore", "2026-10-09:unclear", at(4), subject="orion:letter_chore", verdict="unclear",
           label="ended unclear", table="hub", payload={"day": "2026-10-09", "verdict": "unclear"}),
        ev("letter_chore", "2026-10-09:still_broken", at(5), subject="orion:letter_chore", verdict="still_broken",
           label="did not fix it", table="hub", payload={"day": "2026-10-09", "verdict": "still_broken"}),
        ev("intention_close", "ic_fail", at(6), ended=at(7), subject=None, verdict="not_produced",
           label="not carried: failed run", table="grammar_acts", payload={"concern_id": "c_fail"}),
        ev("project_step", "ps_fail", at(7), subject=None, verdict="not_produced",
           label="no lasting trace", table="orion_project_step", payload={"project_id": "p1", "produced": 0}),
    ]
    assert arcs_of(fold(initial_state(), events=skipped, cfg=CFG), "carry") == []

    # Legacy subject_ref='orion:chores' / 'orion:letter_chore' / NULL canonicalize to per-issue / per-day / per-intention
    # / per-project subjects so historical rows never collapse wrongly, and same-day steps of one project merge.
    taken_99 = ev("chore", "2026-10-09:99:taken", at(5), subject="orion:chores", verdict="taken",
                  label="took issue #99", table="hub", payload={"issue": 99, "verdict": "taken"})
    done_99 = ev("chore", "2026-10-09:99:done", at(20), subject="chore:99", verdict="done",
                 label="finished issue #99", table="hub", payload={"issue": 99, "verdict": "done"})
    taken_100 = ev("chore", "2026-10-09:100:taken", at(6), subject="orion:chores", verdict="taken",
                   label="took issue #100", table="hub", payload={"issue": 100, "verdict": "taken"})
    long_intent = ev("intention_close", "ic72", at(-72 * 60), ended=at(10), subject=None,
                     verdict="produced", label="carried intention", table="grammar_acts",
                     payload={"concern_id": "c72"})
    ps1 = ev("project_step", "ps1", at(8), subject=None, verdict="produced",
             label="My Town: step 1", table="orion_project_step", payload={"project_id": "proj_town", "produced": 1})
    ps2 = ev("project_step", "ps2", at(15), subject=None, verdict="produced",
             label="My Town: step 2", table="orion_project_step", payload={"project_id": "proj_town", "produced": 1})
    s = fold(initial_state(), events=skipped + [taken_99, done_99, taken_100, long_intent, ps1, ps2], cfg=CFG)
    carries = arcs_of(s, "carry")
    assert sorted(a.subject_ref for a in carries) == ["chore:100", "chore:99", "intention:c72", "project:proj_town"]
    chore_arc = next(a for a in carries if a.subject_ref == "chore:99")
    assert chore_arc.attention_returns == 1 and chore_arc.subject_label == "finished issue #99"
    proj_arc = next(a for a in carries if a.subject_ref == "project:proj_town")
    assert proj_arc.attention_returns == 1 and proj_arc.subject_label == "My Town: step 2"
    intent_arc = next(a for a in carries if a.subject_ref == "intention:c72")
    assert intent_arc.warnings == []  # 72 h take-act horizon must not trigger 4 h stuck-segment warning


def test_expectation_result_skips_act_linked_and_toggle_off_stops_folding():
    act_exp = ev("expectation_result", "er_act", at(3), verdict="happened", table="mind_expectation_result",
                 payload={"act_id": "act-123"})
    standalone_exp = ev("expectation_result", "er_ok", at(4), verdict="did_not_happen", table="mind_expectation_result",
                        payload={"act_id": None, "opened_at": at(0).isoformat()})
    s = fold(initial_state(), events=[act_exp, standalone_exp], cfg=CFG)
    assert list(s.expectations.keys()) == ["expectation_result:er_ok"]
    assert s.self_change_event_ids == []  # never graded by _upheld() in temporal_core.py

    # Toggle off stops expectation_result folding cleanly.
    s_off = fold(initial_state(), events=[standalone_exp], cfg=ReducerConfig(expanded_arcs_enabled=False))
    assert s_off.expectations == {}


def test_frame_previous_kinds_and_recent_arcs_review_carry_caps():
    from orion.temporal_self.citation_truth import check_sentence
    from orion.temporal_self.day_block import render_closed_day_block
    from orion.temporal_self.frame import PREVIOUS_KINDS
    from orion.temporal_self.recent_arcs import project_recent_arcs

    assert "roam" in PREVIOUS_KINDS
    for excluded in ("review", "pursuit", "carry"):
        assert excluded not in PREVIOUS_KINDS

    reviews = [
        ev("body_change_review", f"rb:{6000 + i}:r1", at(i), ended=at(i + 1), subject=f"pr:{6000 + i}",
           label=f"Reviewed body change on PR #{6000 + i}: ok", table="body_change_review_event",
           payload={"pr_number": 6000 + i})
        for i in range(6)
    ]
    roam = ev("embodied_roam", "rm1", at(20), ended=at(22), subject="roam:rm1", verdict="time_up",
              label="roamed office", table="embodied_roam_segment", payload={"roam_id": "rm1"})
    s = fold(initial_state(), events=reviews + [roam], cfg=CFG)
    frame = build_frame(s, at(25), CFG)
    assert frame.previous_arc is not None and frame.previous_arc.kind == "roam"
    rec = project_recent_arcs(frame, at(25), limit=5)
    assert rec.text.count("PR review:") == 1  # capped at 1 review line so reverie is never flooded
    assert "car roam:" in rec.text

    s = advance_clock(s, at(24 * 60), CFG)
    blk = render_closed_day_block(s.pending_closed_days[0])
    assert "PR reviews (6 today, latest 2):" in blk.text and "Car roams (1):" in blk.text
    # Citation truth recognizes the new renderer templates
    from orion.temporal_self.citation_truth import ArcFacts

    roam_arc = next(a for a in s.pending_closed_days[0].arcs if a.kind == "roam")
    facts = {roam_arc.arc_id: ArcFacts.from_row(roam_arc.model_dump(mode="json"))}
    res = check_sentence(
        f"Before that: a car roam [arc:{roam_arc.arc_id}].",
        source="chat", at=at(25), cited=[roam_arc.arc_id], attribution="inline", arcs=facts,
    )
    assert res.outcome == "match"


def test_review_fixes_verify_offered_overlap_dwell_citation_truth_day_block_and_adapters():
    from orion.chores import letter_chore as lc
    from orion.temporal_self import sources
    from orion.temporal_self.citation_truth import ArcFacts, check_sentence
    from orion.temporal_self.day_block import render_closed_day_block

    # Finding #1: letter_chore verify_offered is skipped (0 carry arcs); verify_taken creates a carry arc.
    v_off = ev("letter_chore", "2026-10-09:verify_offered", at(0), subject="letter_chore:2026-10-09",
               verdict="verify_offered", label="offered to verify 2026-10-09", table="hub",
               payload={"day": "2026-10-09", "verdict": "verify_offered"})
    v_take = ev("letter_chore", "2026-10-09:verify_taken", at(5), subject="letter_chore:2026-10-09",
                verdict="verify_taken", label="took verification for 2026-10-09", table="hub",
                payload={"day": "2026-10-09", "verdict": "verify_taken"})
    assert arcs_of(fold(initial_state(), events=[v_off], cfg=CFG), "carry") == []
    s_lc = fold(initial_state(), events=[v_off, v_take], cfg=CFG)
    assert [a.subject_ref for a in arcs_of(s_lc, "carry")] == ["letter_chore:2026-10-09"]

    # Finding #6: _merge_day_closed_arc computes interval-union dwell (no double-count) and keeps label on equal end.
    r_a = ev("body_change_review", "rb:6010:r1", at(0), ended=at(10), subject="pr:6010",
             label="Reviewed PR #6010: first label", table="body_change_review_event", payload={"pr_number": 6010})
    r_b = ev("body_change_review", "rb:6010:r2", at(5), ended=at(10), subject="pr:6010",
             label="Reviewed PR #6010: tie end label", table="body_change_review_event", payload={"pr_number": 6010})
    (merged,) = arcs_of(fold(initial_state(), events=[r_a, r_b], cfg=CFG), "review")
    assert merged.cumulative_dwell_sec == 600.0  # [0,10] union [5,10] == 10 min, not 15 min
    assert merged.subject_label == "Reviewed PR #6010: first label"

    # Finding #7: ordinary English prose mentioning "pursuit" must not false-mismatch a curiosity arc;
    # the structured renderer form "Pursuits (1): ..." still matches a pursuit arc.
    cur_ev = ev("curiosity_run", "c1", at(0), ended=at(20), subject="topic:x", label="topic x",
                table="curiosity_run", verdict="completed")
    pur_ev = ev("pursuit_moment", "pm1", at(1), subject=None, verdict="opened", label="I took something up: fix tests",
                table="orion_pursuit_moment", payload={"pursuit_id": "p1", "verdict": "opened", "words": "fix tests"})
    s_ct = fold(initial_state(), events=[cur_ev, pur_ev], cfg=CFG)
    cur_arc = arcs_of(s_ct, "curiosity")[0]
    pur_arc = arcs_of(s_ct, "pursuit")[0]
    facts = {
        cur_arc.arc_id: ArcFacts.from_row(cur_arc.model_dump(mode="json")),
        pur_arc.arc_id: ArcFacts.from_row(pur_arc.model_dump(mode="json")),
    }
    prose = check_sentence(
        f"Spent 20 min on that pursuit [arc:{cur_arc.arc_id}].",
        source="chat", at=at(25), cited=[cur_arc.arc_id], attribution="inline", arcs=facts,
    )
    assert prose.outcome == "undecidable"
    rendered = check_sentence(
        f"Pursuits (1): fix tests [arc:{pur_arc.arc_id}].",
        source="chat", at=at(25), cited=[pur_arc.arc_id], attribution="inline", arcs=facts,
    )
    assert rendered.outcome == "match"

    # Finding #9: day_block clips >90-char work labels and keeps Track record (broken faculty) ahead of work lines.
    long_label = "Reviewed body change on PR #6099: " + ("very long rationale words " * 8)
    rev_long = ev("body_change_review", "rb:6099:r1", at(1), ended=at(2), subject="pr:6099",
                  label=long_label, table="body_change_review_event", payload={"pr_number": 6099})
    fac_bad = ev("faculty_status_changed", "f_bad", at(3), subject="faculty:camera_sight", label="camera_sight",
                 verdict="broken", table="self_monitor",
                 payload={"faculty": "camera_sight", "to": "broken", "since": at(3).isoformat()})
    s_blk = advance_clock(fold(initial_state(), events=[rev_long, fac_bad], cfg=CFG), at(24 * 60), CFG)
    full_blk = render_closed_day_block(s_blk.pending_closed_days[0])
    assert "Track record:" in full_blk.text and "PR reviews (1):" in full_blk.text
    assert full_blk.text.index("Track record:") < full_blk.text.index("PR reviews (1):")
    assert "…" in [ln for ln in full_blk.text.splitlines() if ln.startswith("PR reviews")][0]
    tight_blk = render_closed_day_block(s_blk.pending_closed_days[0], max_chars=380)
    assert "Track record:" in tight_blk.text and "PR reviews (1):" not in tight_blk.text
    assert "(1 line cut to fit: PR reviews)" in tight_blk.text

    # Finding #11: direct adapter coverage for chore and letter_chore canonical subject_ref.
    ch_ev = sources.chore({
        "event_id": "chore:2026-10-09:42:taken", "occurred_at": at(1), "label": "took issue #42",
        "payload_json": {"issue": 42, "verdict": "taken", "day": "2026-10-09"},
    })
    assert ch_ev is not None and ch_ev.subject_ref == "chore:42"
    lc_ev = sources.letter_chore({
        "event_id": lc.event_id("2026-10-09", "taken"), "occurred_at": at(2),
        "payload_json": {"day": "2026-10-09", "verdict": "taken"},
    })
    assert lc_ev is not None and lc_ev.subject_ref == "letter_chore:2026-10-09"
