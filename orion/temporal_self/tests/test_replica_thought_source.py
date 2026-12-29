"""A curiosity-replica thought becomes one replica_thought experience (issue #4257), so Orion can see the replica's
thoughts in its now, not only their grades. Two blind experiments are kept: plans (they name the replica arm of the
three-arm curiosity test, issue #3183) and held-back answers (they must never reach Prime) are never experiences."""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path

from orion.integration.organs import load_organs
from orion.schemas.temporal_self import TemporalNowItemV1
from orion.sky_trail.verdicts import verdict_is_classified
from orion.temporal_self import sources as S

T = datetime(2026, 12, 8, 9, 33, tzinfo=timezone.utc)
REPO = Path(__file__).resolve().parents[3]
REPLY_NOTE = ("woke: Prime's new focus ae70fb33 (act act_a04a) | answered Prime's focus ae70fb33: "
              "support (treated, delivered)")


def _row(actor="curiosity.replica", **kw):
    base = {"act_id": "act_a1", "actor": actor, "verb": "infer", "object_ref": "curiosity_replica_reply:2dc0639a",
            "correlation_id": None, "opened_at": T, "closed_at": T + timedelta(seconds=7), "outcome_value": 1.0,
            "outcome_note": REPLY_NOTE, "surprise_nats": 0.01, "surprise_kind": "surprisal", "test_before": None}
    base.update(kw)
    return base


def _answer(**kw):
    base = {"verb": "ask", "object_ref": "curiosity_focus:ae70fb33", "test_before": "holdback:treated",
            "outcome_note": "support: The question addresses a concrete ambiguity | focus ae70fb33 | recorded"}
    return _row("curiosity.replica.answer", **{**base, **kw})


def test_a_reply_thought_is_one_experience_without_its_arm():
    e = S.replica_thought(_row())
    assert e.source_kind == "replica_thought" and e.event_id == "replica_thought:act_a1"
    assert e.source_table == "grammar_acts" and e.source_ref == "act_a1"
    assert e.subject_ref == "curiosity_replica_reply:2dc0639a"
    assert e.related_refs == ["act:act_a1", "curiosity_replica_reply:2dc0639a"]
    assert e.label.endswith("answered Prime's focus ae70fb33: support") and "treated" not in e.label
    assert e.verdict is None and e.payload["actor"] == "curiosity.replica"


def test_a_treated_answer_carries_its_stance_as_verdict():
    e = S.replica_thought(_answer())
    assert e.verdict == "support" and e.subject_ref == "curiosity_focus:ae70fb33"
    assert verdict_is_classified(e.verdict)
    assert all(verdict_is_classified(v) for v in S.REPLICA_STANCES)
    assert S.replica_thought(_answer(outcome_note="unsure: x")).verdict is None


def test_a_plan_never_becomes_an_experience():
    """A plan exists only for replica_order runs: in the now it would name the run's arm (issue #3183)."""
    plan = _row(object_ref="curiosity_replica_plan:548187f4",
                outcome_note="plan for run 2e37aa210bd0 | the run moved 0.005 nats in all")
    assert S.replica_thought(plan) is None


def test_a_held_back_answer_and_its_reply_thought_never_reach_the_now():
    note = "challenge: weak | focus ae70fb33 | held back (control): not shown to Prime"
    assert S.replica_thought(_answer(test_before="holdback:control", outcome_note=note)) is None
    reply = REPLY_NOTE.replace("support (treated, delivered)", "challenge (control)")
    assert S.replica_thought(_row(outcome_note=reply)) is None


def test_open_acts_other_actors_and_empty_notes_are_not_replica_thoughts():
    assert S.replica_thought(_row(closed_at=None)) is None
    assert S.replica_thought(_row(actor="prime")) is None
    assert S.replica_thought(_row(outcome_note=None)) is None  # no note, no thought: never an empty experience
    assert S.replica_thought(_row(outcome_note="  ")) is None


def test_the_now_accepts_the_new_kind():
    """TemporalNowItemV1 forbids unknown kinds: the reader rebuild must carry replica_thought before the writer."""
    assert "replica_thought" in TemporalNowItemV1.model_fields["source_kind"].annotation.__args__


def test_registered_on_the_curiosity_organ_and_read_by_the_chronicle():
    organs = load_organs()
    assert organs.organ_of["replica_thought"] == "curiosity"
    # replica_thought stays experience-only; grammar_acts is now shared with intention_close (carry arc).
    assert "replica_thought" in S.EXPERIENCE_ONLY_KINDS and "grammar_acts" not in S.EXPERIENCE_ONLY_TABLES
    reader = (REPO / "services/orion-durable-runs/app/temporal_self_sources.py").read_text()
    q = reader.split('SourceQuery("replica_thought"')[1].split("SourceQuery(")[0]
    assert "actor IN ('curiosity.replica', 'curiosity.replica.answer')" in q
    assert "object_ref NOT LIKE 'curiosity_replica_plan:%%'" in q
    assert "coalesce(test_before, '') <> 'holdback:control'" in q
    assert "object_ref NOT LIKE 'curiosity_replica_reply:%%'" in q
    assert "coalesce(test_before, '') = 'holdback:treated'" in q
    assert "outcome_note LIKE '%% (treated)%%'" in q
    assert "outcome_note LIKE '%% (treated, delivered)%%'" in q
    assert "NOT LIKE '%%answered Prime''s %%: support%%'" in q
    assert "NOT LIKE '%%answered Prime''s %%: challenge%%'" in q
    assert "NOT LIKE '%%answered Prime''s %%: refuse%%'" in q
    assert "curiosity_offer_plans" not in q  # pick reasons never reach Orion's prompt
    assert "slack=timedelta(days=2)" in q and "interval '2 days'" in q


def test_a_note_that_still_names_an_arm_after_the_strip_is_dropped():
    """Drift guard: the reply wording changes and the arm text survives. The thought is dropped, not shown."""
    for drifted in ("answered Prime's focus ae70fb33: support [arm=treated]",
                    "answered Prime's focus ae70fb33: support (treated; delivered)",
                    "answered Prime's focus ae70fb33: support (control arm)",
                    "challenge: too vague | focus ae70fb33 | holdback treated"):
        # Stamped treated, so the drop is the arm guard, not the missing-stamp rule.
        assert S.replica_thought(_row(outcome_note=drifted, test_before="holdback:treated")) is None, drifted


def test_the_real_answer_note_writer_passes_treated_and_drops_control():
    """Pins the shared writer (orion/curiosity/replica/answers.py answer_note) against the adapter."""
    from orion.curiosity.replica.answers import AnswerRecordV1, answer_note
    def note(arm, stance="challenge", delivered=True):
        return answer_note(AnswerRecordV1(answer_act_id="a", prime_act_id="p", kind="focus", target_id="ae70fb33",
                                          stance=stance, reason="the question is vague", arm=arm,
                                          delivered=delivered, at=T))
    treated = S.replica_thought(_answer(outcome_note=note("treated")))
    assert treated is not None and treated.verdict == "challenge"
    for stance in REPLICA_STANCES_ALL:
        assert S.replica_thought(_answer(outcome_note=note("control", stance), test_before=None)) is None, stance


REPLICA_STANCES_ALL = ("support", "challenge", "refuse")


def test_a_new_reply_note_does_not_name_the_arm_and_old_notes_still_strip():
    """Issue #4882. A new reply note has no arm word. A control reply with test_before holdback:control is not a
    replica_thought even when the note is clean. Old notes that still say (treated) or (control) keep the strip.
    A clean note with no stamp is the restart-skew window and is not a thought."""
    src = (REPO / "services/orion-mind/app/replica_loop.py").read_text()
    assert 'f"{record.stance} ({record.arm}' not in src
    conclude = src.split("async def _conclude")[1].split("async def _deliver_plan_stances")[0]
    assert "(treated" not in conclude and "(control" not in conclude
    assert "reply_close_note(" in conclude
    assert 'f"answered Prime\'s {kind} {target_id}: {what}"' in src
    answer_at = src.index("curiosity_replica_answer prime_act")
    assert "arm=%s" not in src[answer_at:answer_at + 400]
    assert "note=%s" not in src[answer_at:answer_at + 400]
    for arm in ("treated", "control"):
        for delivered in ("", ", delivered"):
            raw = f"answered Prime's focus f1: challenge ({arm}{delivered})"
            e = S.replica_thought(_row(outcome_note=raw))
            assert (e is None) if arm == "control" else (e.label == "answered Prime's focus f1: challenge")
    clean = "answered Prime's focus f1: challenge, delivered"
    assert S.replica_thought(_row(outcome_note=clean, test_before="holdback:control")) is None
    assert S.replica_thought(_row(outcome_note=clean)) is None
    assert S.replica_thought(_row(outcome_note=clean, test_before="")) is None
    failed = "woke: Prime's new focus 82d8e2a1 (act act_41) | failed: invalid_answer"
    failed_row = S.replica_thought(_row(outcome_note=failed))
    assert failed_row is not None and "invalid_answer" in failed_row.label
    no_answer = "woke: Prime's new focus f1 (act act_p) | answered Prime's focus f1: no answer made (see notes)"
    assert S.replica_thought(_row(outcome_note=no_answer)) is not None
    shown = S.replica_thought(_row(outcome_note=clean, test_before="holdback:treated"))
    assert shown is not None and shown.label == clean
    assert "treated" not in shown.label and "control" not in shown.label and "holdback" not in shown.label


def test_an_answer_reason_that_says_control_is_still_shown():
    """The reader stays parenthesis-anchored. A reason may contain the word control. That is not an arm leak."""
    note = "challenge: the control group is too small | focus ae70fb33 | delivered"
    e = S.replica_thought(_answer(outcome_note=note, test_before="holdback:treated"))
    assert e is not None and e.verdict == "challenge" and "control" in e.label
