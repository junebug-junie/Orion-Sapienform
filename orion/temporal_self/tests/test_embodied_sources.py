"""Body car Phase 4 experience kinds (spec 2026-12-08-body-car-phase4-experience-spec.md section 4.3), and the
Phase 6 rule for Orion's own moves (spec 2026-12-09-body-car-phase6-command-mode-spec.md section 6.5, decision D4)."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest

from orion.temporal_self import sources as S
from orion.temporal_self.arcs import AVAILABLE_AT_KINDS, CONTEXT_KINDS, _DAY_CONTEXT_KINDS, event_available_at
from orion.temporal_self.now import MAGNITUDE_RULES, magnitude, now_label

T = datetime(2026, 12, 8, 18, 0, tzinfo=timezone.utc)


def _action(status="completed", **kw):
    row = {"action_id": "attended-1", "body_id": "hermes-car", "node": "hermes", "source": "attended_operator",
           "who": "hermes", "correlation_id": "c1", "requested": {"left": 40, "right": 40, "ttl_ms": 200},
           "applied": {"left": 40, "right": 40}, "status": status, "reason": "r", "motion_observed": None,
           "witness_reason": None, "started_at": T, "ended_at": T + timedelta(milliseconds=300),
           "stored_at": T + timedelta(seconds=2)}
    row.update(kw)
    return row


def _body(kind, to=None, frm=None, detail=None):
    return {"event_id": f"pbs-{kind}", "body_id": "hermes-car", "node": "hermes", "kind": kind, "from_value": frm,
            "to_value": to, "detail": detail or {}, "observed_at": T, "stored_at": T + timedelta(seconds=1)}


def test_a_completed_unwitnessed_drive_emits_nothing():
    assert S.embodied_action(_action()) is None
    assert S.embodied_action(_action(witness_reason="policy_off")) is None
    assert S.embodied_action(_action(status="applied")) is None  # not terminal


def test_attended_refusals_stay_out_but_an_orion_gate_refusal_is_felt():
    refused = dict(status="rejected", reason="gate:link_not_ready", applied={})
    assert S.embodied_action(_action(**refused)) is None
    ev = S.embodied_action(_action(source="orion", **refused))
    assert ev is not None and ev.verdict == "rejected"


def test_consequential_terminals_emit_with_a_witness_honest_label():
    for status in ("failed", "timeout", "stopped_by_safety", "interrupted_manual_takeover"):
        ev = S.embodied_action(_action(status=status))
        assert ev is not None and ev.source_kind == "embodied_action" and ev.source_table == "embodied_action"
        assert "motion not observed" in ev.label and "moved" not in ev.label
    stuck = S.embodied_action(_action(motion_observed=False, witness_reason="witnessed"))
    assert stuck is not None and "witness saw no motion" in stuck.label
    moved = S.embodied_action(_action(motion_observed=True, witness_reason="witnessed"))
    assert moved.label == ("drove 0.2 s at 40/40 — applied, motion witnessed"
                           " (attended nudge; operator claimed: hermes, not verified, issue #4511)")
    assert moved.event_id == "embodied_action:attended-1" and moved.related_refs == ["body:hermes-car"]


def test_the_spec_label_shape_for_an_unwitnessed_drive():
    assert S.embodied_action_label(_action()) == (
        "drive 0.2 s at 40/40 — applied, motion not observed"
        " (attended nudge; operator claimed: hermes, not verified, issue #4511)")


def test_label_never_says_drove_without_witnessed_motion():
    for kw in ({}, {"motion_observed": False, "witness_reason": "witnessed"},
               {"witness_reason": "weak_pair"}, {"witness_reason": "uncalibrated"}, {"witness_reason": "late_pair"}):
        label = S.embodied_action_label(_action(**kw))
        assert not label.startswith("drove") and "moved" not in label, label
    assert S.embodied_action_label(_action(motion_observed=True, witness_reason="witnessed")).startswith("drove ")


def test_body_events_only_now_worthy_kinds_emit():
    assert S.embodied_body_event(_body("link_lost")) is not None
    assert S.embodied_body_event(_body("fault", to="0x04")) is not None
    assert S.embodied_body_event(_body("control_changed", to="RC_CONTROL", frm="SAFE_IDLE")) is not None
    assert S.embodied_body_event(_body("control_changed", to="E_STOP", frm="HUB_MANUAL")) is not None
    assert S.embodied_body_event(_body("control_changed", to="SAFE_IDLE", frm="RC_CONTROL")) is None
    back = S.embodied_body_event(_body("link_restored", detail={"down_s": 12.34}))
    assert back is not None and back.label == "car link to the motor board restored, down up to 12.3 s (serial back)"
    plain = S.embodied_body_event(_body("link_restored"))
    assert plain is not None and plain.label == "car link to the motor board restored (serial back)"
    assert S.embodied_body_event(_body("session_opened", detail={"session_open_fault": 0, "fw": "v2"})) is None
    assert S.embodied_body_event(_body("session_opened", detail={"session_open_fault": "0x00"})) is None
    faulted = S.embodied_body_event(_body("session_opened", detail={"session_open_fault": "0x02", "fw": "v2"}))
    assert faulted is not None and faulted.verdict == "session_opened" and "fault" in faulted.label


def test_registrations_context_day_and_available_at():
    assert "embodied_body_event" in CONTEXT_KINDS and "embodied_action" not in CONTEXT_KINDS
    assert "embodied_body_event" in _DAY_CONTEXT_KINDS and "embodied_action" not in _DAY_CONTEXT_KINDS
    assert {"embodied_action", "embodied_body_event"} <= AVAILABLE_AT_KINDS
    assert not ({"embodied_action", "embodied_body_event"} & S.EXPERIENCE_ONLY_KINDS)
    # A row stored late (outbox replay) is ordered by its store time, so it still folds.
    ev = S.embodied_action(_action(status="failed", stored_at=T + timedelta(hours=1)))
    assert event_available_at(ev) == T + timedelta(hours=1)


def _mag(rule, ev):
    return magnitude(rule, {"payload": ev.payload, "verdict": ev.verdict})


def test_magnitude_rules_rank_body_rows_against_each_other():
    assert {"action_outcome_magnitude", "body_event_magnitude"} <= set(MAGNITUDE_RULES)
    a = "action_outcome_magnitude"
    assert _mag(a, S.embodied_action(_action(status="stopped_by_safety"))) == 3.0
    assert _mag(a, S.embodied_action(_action(status="interrupted_manual_takeover"))) == 3.0
    assert _mag(a, S.embodied_action(_action(status="timeout"))) == 2.0
    assert _mag(a, S.embodied_action(_action(motion_observed=True, witness_reason="witnessed"))) == 1.0
    b = "body_event_magnitude"
    assert _mag(b, S.embodied_body_event(_body("fault", to="0x04"))) == 3.0
    assert _mag(b, S.embodied_body_event(_body("control_changed", to="E_STOP"))) == 3.0
    assert _mag(b, S.embodied_body_event(_body("control_changed", to="RC_CONTROL"))) == 2.0
    assert _mag(b, S.embodied_body_event(_body("link_lost"))) == 1.0
    # A recovery ranks with the loss it answers, never NULLS LAST below it (PR #4797 review, question 7).
    assert _mag(b, S.embodied_body_event(_body("link_restored", detail={"down_s": 3.0}))) == 1.0


def test_now_label_and_template_never_claim_motion_without_a_witness():
    ev = S.embodied_action(_action(status="failed"))
    assert now_label("embodied_action", ev.label, ev.verdict, ev.payload).startswith("embodied action: drive 0.2 s")
    assert "motion not observed" in now_label("embodied_action", "", "completed", {"status": "completed"})
    assert "motion witnessed" in now_label("embodied_action", "", None,
                                           {"status": "completed", "motion_observed": True,
                                            "witness_reason": "witnessed"})


def test_attended_who_is_a_claim_never_a_person():
    """Orion review 10 on PR #4763: an attended nudge's who is ORION_BODY_OPERATOR or the Unix user
    (services/orion-body-runtime/app/cli.py), unverified (issue #4511). The label says so plainly."""
    label = S.embodied_action_label(_action(status="failed", who="hermes"))
    assert "operator claimed: hermes, not verified" in label and "attended by" not in label
    assert "operator not stated" in S.embodied_action_label(_action(status="failed", who=""))
    # Phase 6: Orion's own move is told in the first person; no operator claim is attached to it.
    own = S.embodied_action_label(_action(status="failed", source="orion", who="orion"))
    assert own.startswith("I asked to move forward, low, 0.2 s: failed (r)") and "operator" not in own
    assert "RC; operator claimed: juniper, not verified" in S.embodied_action_label(
        _action(status="failed", source="rc", who="juniper"))


def test_late_witness_makes_an_unwitnessed_completed_row_consequential_once():
    """Orion review 2 on PR #4763: the completed row is stored first with no witness (no event); the witness
    follow-up updates the same row (new stored_at) and the row is emitted then, under one event id."""
    first = _action(stored_at=T + timedelta(seconds=2))
    assert S.embodied_action(first) is None
    later = _action(stored_at=T + timedelta(seconds=5), motion_observed=True, witness_reason="witnessed")
    ev = S.embodied_action(later)
    assert ev is not None and ev.event_id == "embodied_action:attended-1" and ev.label.startswith("drove ")
    assert event_available_at(ev) == T + timedelta(seconds=5)


def test_pi_clock_ahead_is_clamped_to_stored_at_for_both_kinds():
    """Orion review 8 on PR #4763: a Pi clock hours ahead of Athena never puts a body row in the future."""
    ahead = timedelta(hours=3)
    stored = T + timedelta(seconds=2)
    ev = S.embodied_action(_action(status="failed", started_at=T + ahead, ended_at=T + ahead + timedelta(seconds=1),
                                   stored_at=stored))
    assert ev.occurred_at == stored and ev.ended_at == stored and event_available_at(ev) == stored
    body = dict(_body("link_lost"), observed_at=T + ahead, stored_at=stored)
    bev = S.embodied_body_event(body)
    assert bev.occurred_at == stored and event_available_at(bev) == stored


def test_pi_clock_behind_keeps_the_pi_time_and_orders_by_stored_at():
    behind = timedelta(hours=3)
    stored = T + timedelta(seconds=2)
    ev = S.embodied_action(_action(status="failed", started_at=T - behind, ended_at=T - behind + timedelta(seconds=1),
                                   stored_at=stored))
    assert ev.occurred_at == T - behind and event_available_at(ev) == stored
    bev = S.embodied_body_event(dict(_body("link_lost"), observed_at=T - behind, stored_at=stored))
    assert bev.occurred_at == T - behind and event_available_at(bev) == stored


def _timeline(*statuses):
    return [{"status": s, "reason": None, "observed_at": f"2026-12-08T18:00:0{i}+00:00", "event_id": f"e{i}"}
            for i, s in enumerate(statuses)]


def test_a_late_ack_after_a_timeout_still_emits_and_says_so():
    """PR #4797 review, question 2: sql-writer turns a stored timeout into completed when a late ack lands. The
    unwitnessed completed row must still emit (same event id) so the store can replace the timeout words."""
    first = S.embodied_action(_action(status="timeout", timeline=_timeline("accepted", "timeout")))
    late = S.embodied_action(_action(status="completed", reason="applied_output_ttl_elapsed",
                                     timeline=_timeline("accepted", "timeout", "completed")))
    assert first is not None and late is not None and late.event_id == first.event_id
    assert late.verdict == "completed" and "applied after timeout" in late.label
    assert late.payload["earlier_outcomes"] == ["timeout"]
    assert "drove" not in late.label  # still no witness
    # A clean completed drive with no consequential past still emits nothing.
    assert S.embodied_action(_action(timeline=_timeline("accepted", "applied", "completed"))) is None
    # The timeline may arrive as JSON text from the driver.
    import json
    assert S.embodied_action(_action(timeline=json.dumps(_timeline("failed", "completed")))) is not None


def test_now_label_marks_a_revised_row():
    """PR #4797 review, question 3: a rewritten row is shown as a revision of the same drive."""
    plain = now_label("embodied_action", "drive 0.2 s at 40/40 — timeout", "timeout", {})
    revised = now_label("embodied_action", "drive 0.2 s at 40/40 — timeout, witness saw no motion", "timeout",
                        {"supersedes": [{"label": "drive 0.2 s at 40/40 — timeout", "verdict": "timeout"}]})
    assert not plain.startswith("revised:") and revised.startswith("revised: embodied action: ")


def test_a_long_revised_label_keeps_the_witness_words_in_the_now():
    """PR #4797 review, question 7: kind word + "revised: " + a ~190-character takeover-after-timeout label + the
    "[interrupted_manual_takeover]" verdict now_label appends must not cut the witness words. The operator claim
    sits last (before the verdict), so a cut at NOW_LABEL_MAX takes the claim and the verdict instead."""
    from orion.schemas.temporal_self import NOW_LABEL_MAX

    row = _action(status="interrupted_manual_takeover", reason="no_ack_from_uno", motion_observed=True,
                  witness_reason="witnessed", who="hermes-attended-operator-console",
                  timeline=_timeline("timeout", "interrupted_manual_takeover"))
    ev = S.embodied_action(row)
    assert 185 <= len(ev.label) <= 200, len(ev.label)
    shown = now_label("embodied_action", ev.label, ev.verdict,
                      {**ev.payload, "supersedes": [{"label": "old", "verdict": "timeout"}]})
    assert len(shown) == NOW_LABEL_MAX and shown.endswith("…")  # the cut happened
    assert shown.startswith("revised: embodied action: drive 0.2 s at 40/40 — interrupted manual takeover")
    assert "after timeout, motion witnessed" in shown


def test_fair_order_puts_a_revised_row_first_in_its_kind_whatever_its_salience():
    """PR #4797 review, question 4, without Postgres: the revised drive is the oldest AND has a lower first-store
    salience than the two newer drives; it still takes one of the NOW_MAX_PER_ORGAN seats, and the other goes to
    the best of the rest."""
    from datetime import datetime, timedelta, timezone

    from orion.integration.organs import load_organs
    from orion.temporal_self.now import build_now

    t = datetime(2026, 12, 9, 1, 0, tzinfo=timezone.utc)

    def row(aid, minutes, salience, ranked=None, sup=False):
        return {"event_id": f"embodied_action:{aid}", "source_kind": "embodied_action",
                "occurred_at": t + timedelta(minutes=minutes), "label": aid, "verdict": "failed",
                "related_refs": [], "payload": {"supersedes": [{"label": "x"}]} if sup else {},
                "salience": salience, "surprise_nats": None, "ranked_at": ranked}

    rows = [row("old", 0, 0.1, ranked=t + timedelta(minutes=10), sup=True), row("mid", 1, 0.8), row("new", 2, 0.9)]
    shown = build_now(rows, "prime", since=t, as_of=t + timedelta(minutes=11), shown_id="s", registry=load_organs())
    ids = [i.event_id for i in shown.items if i.source_kind == "embodied_action"]
    assert ids == ["embodied_action:old", "embodied_action:new"]


# ------------------------------------------------------------------ Phase 6: Orion's own moves (decision D4)
def _orion(status="completed", **kw):
    """An embodied_action row of an Orion move (seam 1): requested speeds from the motion table, why on the row."""
    base = dict(action_id="orion-m1", source="orion", who="orion", requested={"left": 40, "right": 40, "ttl_ms": 500},
                why="I want to see what is behind the lamp", status=status,
                reason="applied_output_ttl_elapsed" if status == "completed" else "r")
    base.update(kw)
    return _action(**base)


def test_d4_an_admitted_orion_move_is_felt_even_with_no_witness():
    """Decision D4. Phase 4 dropped a completed drive with motion_observed NULL; for Orion's own move it is felt."""
    for witness in (None, "uncalibrated", "late_pair", "device_down", "weak_pair"):
        ev = S.embodied_action(_orion(witness_reason=witness))
        assert ev is not None and ev.verdict == "completed" and ev.event_id == "embodied_action:orion-m1", witness
        assert ev.payload["motion_observed"] is None and ev.payload["source"] == "orion"
    # The same row from the attended operator or from RC stays out (Phase 4 rule; they are Juniper's acts).
    for source in ("attended_operator", "rc"):
        assert S.embodied_action(_orion(source=source, witness_reason="uncalibrated")) is None, source
    # Every terminal status of an admitted move is felt; a row that is not terminal yet is not.
    for status in ("completed", "failed", "timeout", "stopped_by_safety", "interrupted_manual_takeover", "unknown"):
        assert S.embodied_action(_orion(status)) is not None, status
    assert S.embodied_action(_orion("rejected", reason="uno_nak:range", applied={})) is not None
    for status in ("accepted", "applied", "started"):
        assert S.embodied_action(_orion(status)) is None, status


def test_d4_an_admission_refusal_never_reaches_the_now_but_a_gate_refusal_does():
    from orion.schemas.physical_body import ADMISSION_REASON_PREFIX

    assert S.EMBODIED_ADMISSION_REASON_PREFIX == ADMISSION_REASON_PREFIX
    for word in ("request_invalid", "request_stale", "lease_unknown", "lease_ended", "lease_expired",
                 "lease_moves_used", "rc_proof_stale", "too_soon", "effort_not_allowed"):
        row = _orion("rejected", reason=f"admission:{word}", applied={})
        assert S.embodied_admission_refusal(row) and S.embodied_action(row) is None, word
    # Not even one with a consequential past in its timeline or a witness verdict on it.
    assert S.embodied_action(_orion("rejected", reason="admission:too_soon", applied={},
                                    timeline=_timeline("failed", "rejected"))) is None
    assert S.embodied_action(_orion("rejected", reason="admission:too_soon", applied={}, motion_observed=False,
                                    witness_reason="witnessed")) is None
    # The body itself said no: felt, as in Phase 4.
    for reason in ("gate:rc_owns_motors", "gate:estop_latched", "gate:busy", "gate:link_not_ready"):
        ev = S.embodied_action(_orion("rejected", reason=reason, applied={}))
        assert ev is not None and ev.verdict == "rejected" and f"rejected ({reason})" in ev.label, reason


def test_orion_label_is_first_person_from_the_one_motion_table():
    from orion.embodiment.body_motion_table import SPEEDS

    label = S.embodied_action_label(_orion(witness_reason="uncalibrated"))
    assert label == ("I asked to move forward, low, 0.5 s: Uno applied it; motion not observed (uncalibrated)"
                     " (why: I want to see what is behind the lamp)")
    # Every cell of the table reads back as its own words: the label can never name a move the Pi did not make.
    seen = set()
    for (motion, effort), (left, right) in SPEEDS.items():
        text = S.embodied_action_label(_orion(requested={"left": left, "right": right, "ttl_ms": 1000}))
        phrase = motion.replace("_", " ")
        want = f"I asked to {phrase if phrase.startswith('spin') else 'move ' + phrase}, {effort}, 1.0 s: "
        assert text.startswith(want), (motion, effort, text)
        seen.add(text.split(":")[0])
    assert len(seen) == len(SPEEDS) == 8
    # Speeds that are not a table cell are printed as numbers; a word is never guessed.
    odd = S.embodied_action_label(_orion(requested={"left": 41, "right": 40, "ttl_ms": 500}))
    assert odd.startswith("I asked to move at 41/40, 0.5 s: ") and "forward" not in odd and "low" not in odd
    # "Uno applied it" is never motion: no "drove", no "moved" without a witness.
    assert "drove" not in label and "moved" not in label
    seen_moving = S.embodied_action_label(_orion(motion_observed=True, witness_reason="witnessed"))
    assert "Uno applied it; motion witnessed" in seen_moving
    takeover = S.embodied_action_label(_orion("interrupted_manual_takeover", reason="rc sticks took over"))
    assert takeover.startswith("I asked to move forward, low, 0.5 s: interrupted manual takeover (rc sticks took over); ")
    # A row with no why (an older writer) has no why-clause, and is still told.
    assert S.embodied_action_label(_orion(why=None)).endswith("motion not observed")


@pytest.mark.parametrize("cut", [80, 160, 200, 300, 500])
def test_why_text_never_survives_a_cut_without_its_why_mark(cut):
    """Orion's review of PR #4941, round 2, question 3. Three stores copy this label by code, each with a cut from
    the right: dream_day.material (the now label, 200), the day letter (orion/dig/organs.py QUOTE_CHARS, 160) and
    episode_memory_evidence.quote (orion/memory/dream_day.py, 500 after a 'kind: ' prefix). The why-clause is the
    last thing in the label and starts with its mark, so a cut from the right can drop Orion's reason but can
    never keep the reason and lose the mark. A reader that cuts from the left or the middle breaks this."""
    why = ("I want to see what is behind the lamp, because the light changed twice this morning and I could not "
           "tell which of us did it") * 2
    why = why[:280]
    label = S.embodied_action(_orion(why=why, witness_reason="uncalibrated")).label
    mark = "(why: "
    assert label.count(mark) == 1 and label.index(mark) + len(mark) == label.index(why[:20])
    assert why[:20] not in label[:label.index(mark)], "no part of the reason sits before its mark"
    for text in (label[:cut], f"embodied_action: {label}"[:cut]):
        if why[:8] in text:
            assert mark in text and text.index(mark) < text.index(why[:8])


def test_orion_why_is_verbatim_capped_and_kept_whole_in_the_payload():
    from orion.schemas.temporal_self import LABEL_MAX

    why = "Because the lamp moved, and I want to know: did I do that? " * 5
    why280 = why[:280]
    ev = S.embodied_action(_orion(why=why280, witness_reason="uncalibrated"))
    assert ev.payload["why"] == " ".join(why280.split()) and len(ev.payload["why"]) <= S.EMBODIED_WHY_MAX
    assert len(ev.label) <= LABEL_MAX and "(why: Because the lamp moved, and I want to know: did I do that?" in ev.label
    # Longer than the request schema allows (a writer bug): capped at 280, never the whole text.
    long = S.embodied_action(_orion(why="x" * 400))
    assert len(long.payload["why"]) == S.EMBODIED_WHY_MAX
    # Juniper's drives carry no why, in the label or the payload, even if the column held one.
    theirs = S.embodied_action(_action(status="failed", why="not Orion's"))
    assert "why" not in theirs.payload and "why" not in theirs.label


def test_6f_a_revised_uncalibrated_orion_row_keeps_uncalibrated_in_the_shown_label():
    """Acceptance check 6f, now-label half. The move is stored (completed, no witness yet) and shown; the witness
    follow-up lands (uncalibrated, issue #4744) and the store revises the row. The shown label is cut at
    NOW_LABEL_MAX after "revised: embodied action: " is added, and why is 280 characters: the cut must take
    Orion's reason, never the witness words (PR #4797 rule)."""
    from orion.schemas.temporal_self import NOW_LABEL_MAX

    why = ("I want to see what is behind the lamp, because the light changed twice this morning and I could not "
           "tell from the office camera whether something moved there or whether it was only the sun. " * 2)[:280]
    assert len(why) == 280
    first = S.embodied_action(_orion(why=why))                                   # stored before the witness
    revised = S.embodied_action(_orion(why=why, witness_reason="uncalibrated"))  # the follow-up
    assert revised.event_id == first.event_id
    assert revised.payload["witness_reason"] != first.payload["witness_reason"], "the store's revision test fires"
    shown = now_label("embodied_action", revised.label, revised.verdict,
                      {**revised.payload, "supersedes": [{"label": first.label, "verdict": first.verdict}]})
    assert len(shown) == NOW_LABEL_MAX and shown.endswith("…"), "the cut happened"
    assert shown.startswith("revised: embodied action: I asked to move forward, low, 0.5 s: Uno applied it; "
                            "motion not observed (uncalibrated) (why: I want to see")
    assert "uncalibrated" in shown
    # The worst case for length: a takeover after a timeout, on the longest move words.
    worst = S.embodied_action(_orion("interrupted_manual_takeover", reason="rc sticks took over", why=why,
                                     requested={"left": 60, "right": -60, "ttl_ms": 1000},
                                     witness_reason="uncalibrated",
                                     timeline=_timeline("timeout", "interrupted_manual_takeover")))
    shown = now_label("embodied_action", worst.label, worst.verdict,
                      {**worst.payload, "supersedes": [{"label": "old", "verdict": "timeout"}]})
    assert "after timeout; motion not observed (uncalibrated)" in shown and len(shown) == NOW_LABEL_MAX


def test_orion_move_magnitude_never_sorts_nulls_last():
    """An unwitnessed Orion move has a rank (never NULLS LAST) but below a camera-witnessed drive: its only
    evidence is the command path reporting on itself (Orion's review of PR #4941, question 3). A nudge of
    Juniper's has no rank."""
    a = "action_outcome_magnitude"
    witnessed = _mag(a, S.embodied_action(_action(motion_observed=True, witness_reason="witnessed")))
    assert _mag(a, S.embodied_action(_orion(witness_reason="uncalibrated"))) == 0.5 < witnessed
    assert _mag(a, S.embodied_action(_orion("unknown"))) == 0.5 < witnessed
    assert _mag(a, S.embodied_action(_orion(motion_observed=True, witness_reason="witnessed"))) == witnessed
    assert _mag(a, S.embodied_action(_orion("rejected", reason="gate:rc_owns_motors", applied={}))) == 2.0
    assert _mag(a, S.embodied_action(_orion("interrupted_manual_takeover"))) == 3.0
    assert magnitude(a, {"payload": {"status": "completed", "source": "attended_operator"}}) is None


def test_session_ended_is_not_now_worthy_and_an_rc_demonstration_keeps_the_phase4_rule():
    ended = _body("session_ended", to="trouble:failed",
                  detail={"lease_id": "session:juniper:abc", "who": "juniper", "moves_used": 3, "moves_max": 10})
    assert not S.embodied_body_event_now_worthy(ended) and S.embodied_body_event(ended) is None
    demo = dict(source="rc", who="juniper", reason="rc_demonstration", requested={}, applied={"left": 55, "right": 60},
                action_id="rc-session:juniper:abc-1")
    assert S.embodied_action(_action(**demo)) is None                               # unwitnessed: not felt
    assert S.embodied_action(_action(**demo, witness_reason="late_pair")) is None
    seen = S.embodied_action(_action(**demo, motion_observed=True, witness_reason="witnessed"))
    assert seen is not None and "I asked" not in seen.label and "why" not in seen.payload
    assert seen.label.endswith("(RC; operator claimed: juniper, not verified, issue #4511)")
    lost = S.embodied_action(_action(**{**demo, "reason": "serial_disconnect"}, status="failed"))
    assert lost is not None and lost.verdict == "failed"


def test_an_rc_demonstration_label_never_prints_a_request_it_does_not_have():
    """Nobody requested an RC drive, so its row has no requested speeds or ttl. The Phase 4 label would read
    'drove ? s at ?/?', which looks like lost data. It says whose sticks, and how long when the row knows:
    first mode=rc sample (applied.applied_at, as sql-writer stores it: ISO text) to the last (ended_at)."""
    end = T + timedelta(seconds=3)
    demo = dict(source="rc", who="juniper", reason="rc_demonstration", requested={}, ended_at=end,
                applied={"left": 55, "right": 60, "applied_at": T.isoformat()}, action_id="rc-session:juniper:abc-1")
    seen = S.embodied_action_label(_action(**demo, motion_observed=True, witness_reason="witnessed"))
    assert seen == ("drove 3.0 s under the RC sticks — applied, motion witnessed"
                    " (RC; operator claimed: juniper, not verified, issue #4511)")
    lost = S.embodied_action_label(_action(**{**demo, "reason": "serial_disconnect"}, status="failed"))
    assert lost.startswith("drive 3.0 s under the RC sticks — failed (serial_disconnect), motion not observed (RC; ")
    # No start time on the row (an older writer): the length is left out, never guessed.
    bare = S.embodied_action_label(_action(**{**demo, "applied": {"left": 55, "right": 60}}, status="failed"))
    assert bare.startswith("drive under the RC sticks — failed")
    for label in (seen, lost, bare):
        assert "?" not in label and " at " not in label, label
    # An attended nudge keeps its Phase 4 words.
    assert S.embodied_action_label(_action(status="failed")).startswith("drive 0.2 s at 40/40 — failed")
