"""Shared bet primitives Patch C: the series break inside a faculty is derived from the data.

A faculty key (act.<actor>.<verb>[.<name>]) has no signal in it. When a family switches what it bets on
(artifact_produced -> output_used, #3953 Patch 1b), the new bets carry a new belief_key. The grade keeps
reading the older key until the newest key has SERIES_CUTOVER graded answers, then reads only the newest.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

from orion.schemas.self_monitor import SettledBetV1
from orion.self_monitor import adapters
from orion.self_monitor.record import BROKEN_STREAK, SERIES_CUTOVER, reduce_bets, reduce_faculty, series_break

NOW = datetime(2026, 12, 1, 12, 0, tzinfo=timezone.utc)
FACULTY = "act.actions.journal.make.walkway_grade"
OLD = "grammar_acts:make|actions.journal|artifact_produced"
NEW = "grammar_acts:make|actions.journal|output_used"


def _bet(i: int, outcome: str, key: str, age_h: float, *, settled_by: str = "world", stated: float = 0.9,
         faculty: str = FACULTY) -> SettledBetV1:
    at = NOW - timedelta(hours=age_h)
    return SettledBetV1(bet_id=f"t:{key}:{i}", faculty=faculty, source="grammar_acts", belief_key=key,
                        made_at=at - timedelta(minutes=10), settled_at=at, claim_kind="success", stated=stated,
                        outcome=outcome, settled_by=settled_by, evidence_ref=f"t:{i}")


def _old(n: int = 40, hit: float = 0.95) -> list[SettledBetV1]:
    """Old key: n bets settled 100..(100+n) h ago, hit share ~= hit."""
    hits = round(n * hit)
    return [_bet(i, "upheld" if i < hits else "refuted", OLD, 100 + i) for i in range(n)]


def _new(n: int, hit: float = 0.3, start: int = 0) -> list[SettledBetV1]:
    """New key: n graded bets settled in the last n hours, every 10th bet a hit -> ~hit share."""
    hits = round(n * hit)
    return [_bet(start + i, "upheld" if i < hits else "refuted", NEW, 1 + i * 0.5) for i in range(n)]


def _record(bets):
    (rec,) = [r for r in reduce_bets(bets, now=NOW) if r.faculty == FACULTY]
    return rec


def test_blend_does_not_flip_until_the_new_key_has_30_graded_bets_then_reads_new_only() -> None:
    old = _old()
    old_only = _record(old)
    assert old_only.candidate_status == "reliable" and old_only.reliability > 0.9
    for n in (1, 10, SERIES_CUTOVER - 1):
        rec = _record(old + _new(n))
        assert rec.candidate_status == "reliable", (n, rec.reasons)
        # the grade is the old key's alone: same share, same graded count
        assert rec.reliability == old_only.reliability and rec.n_graded == old_only.n_graded, n
        assert rec.n_bets == len(old) + n
        assert any(r.startswith(f"series break: {NEW}") and f"{n}/{SERIES_CUTOVER}" in r for r in rec.reasons)
    cut = _record(old + _new(SERIES_CUTOVER))
    assert cut.n_graded == SERIES_CUTOVER
    assert abs(cut.reliability - 0.3) < 0.02  # new key only (decay weights are near-equal)
    assert cut.candidate_status == "unreliable", cut.reasons
    assert any("grading new key only" in r for r in cut.reasons)


def test_a_single_key_faculty_reduces_exactly_as_before() -> None:
    bets = _old(25, 0.6)
    (rec,) = reduce_bets(bets, now=NOW)
    plain = reduce_faculty(FACULTY, bets, now=NOW)
    assert rec.model_dump() == plain.model_dump()
    assert not any(r.startswith("series break") for r in rec.reasons)
    assert series_break(bets, now=NOW, window_days=7) == (frozenset(), None)


def test_void_and_ungraded_new_bets_do_not_count_toward_the_cutover() -> None:
    old = _old()
    new = _new(SERIES_CUTOVER - 1)
    extra = [_bet(500 + i, "no_change", NEW, 2) for i in range(10)]
    extra += [_bet(600 + i, "expired_unsettled", NEW, 2) for i in range(10)]
    extra += [_bet(700 + i, "upheld", NEW, 2, settled_by="self") for i in range(10)]
    extra += [_bet(800 + i, "refuted", NEW, 2, settled_by="timer") for i in range(10)]
    rec = _record(old + new + extra)
    assert rec.candidate_status == "reliable" and rec.n_graded == len(old)
    assert any(f"{SERIES_CUTOVER - 1}/{SERIES_CUTOVER}" in r for r in rec.reasons)
    # a void close is no bet at all: the adapter drops it before the reducer sees it
    void_row = {"act_id": "v1", "actor": "actions.journal", "verb": "make", "signal_id": "output_used",
                "object_ref": "journal_trigger:walkway_grade", "predicted": 0.9, "opened_at": NOW - timedelta(hours=3),
                "closed_at": NOW - timedelta(hours=2), "outcome_value": None, "outcome_source": "resolver",
                "outcome_note": "void:unobservable"}
    assert adapters.grammar_act(void_row) is None


def test_new_key_acts_that_fail_to_run_still_mark_the_faculty_broken_before_the_cutover() -> None:
    old = _old(20, 1.0)
    failing = [_bet(900 + i, "failed_to_execute", NEW, 1 + i) for i in range(BROKEN_STREAK)]
    rec = _record(old + failing)
    assert rec.candidate_status == "broken", rec.reasons
    assert rec.n_failed_to_execute == BROKEN_STREAK


def test_held_out_bets_still_count_as_executed_attempts() -> None:
    # 20 old graded, 20 new graded that ran, 3 failures: the failed share is 3 of 43 attempts, not 3 of 23
    rec = _record(_old(20, 1.0) + _new(20, 1.0) + [_bet(950 + i, "failed_to_execute", NEW, 30 + i) for i in range(3)])
    assert rec.n_graded == 20
    assert abs(rec.execution_failure - 3 / 43) < 0.02


def test_the_newest_key_is_the_one_first_opened_last_inside_the_window() -> None:
    # A third, older key aged out of the window never counts; the key opened last is the new series.
    stale = [_bet(i, "upheld", "grammar_acts:make|actions.journal|gone", 24 * 9) for i in range(5)]
    bets = stale + _old() + _new(5)
    held, note = series_break(bets, now=NOW, window_days=7)
    assert note is not None and note.startswith(f"series break: {NEW}")
    assert held == frozenset(b.bet_id for b in _new(5))


def test_keys_that_keep_opening_side_by_side_are_not_a_switch() -> None:
    # live 2026-12-01, act.hub.retro_commentary.say: lines to Juniper bet juniper_replied (~10% hit), lines to a
    # guest bet artifact_produced (100%), interleaved. #4098 now grades those two apart (adapters
    # SIGNAL_FACULTY_NAMES); this keeps the fallback for concurrent families nobody has listed. A cut-over after 30 guest lines would drop every Juniper
    # line from the grade, so concurrent keys blend exactly as before.
    jr = "grammar_acts:say|hub.retro_commentary|juniper_replied"
    ap = "grammar_acts:say|hub.retro_commentary|artifact_produced"
    f = "act.hub.retro_commentary.say"
    bets = [_bet(i, "upheld" if i % 10 == 0 else "refuted", jr, 120 - i, faculty=f) for i in range(100)]
    bets += [_bet(i, "upheld", ap, 60 - i, faculty=f) for i in range(SERIES_CUTOVER + 5)]
    held, note = series_break(bets, now=NOW, window_days=7)
    assert held == frozenset() and note.startswith("belief keys open side by side, blended")
    (rec,) = reduce_bets(bets, now=NOW)
    plain = reduce_faculty(f, bets, now=NOW).model_dump()
    assert rec.n_graded == len(bets)
    assert rec.model_dump() == {**plain, "reasons": [*plain["reasons"], note]}


def test_thin_old_keys_blend_instead_of_going_unknown_before_the_cutover() -> None:
    # review 2026-12-01: 4 old graded + 25 new graded read "unknown" (too few) for days in a slow faculty
    old = _old(4, 1.0)
    new = _new(25, 0.3)
    rec = _record(old + new)
    assert rec.gradeability == "graded" and rec.n_graded == 29
    assert any("older keys down to 4 graded, blended" in r for r in rec.reasons)
    # once the new key has its 30, it is graded alone as usual
    assert _record(old + _new(SERIES_CUTOVER, 0.3)).n_graded == SERIES_CUTOVER


def test_other_faculties_are_untouched_by_one_faculty_switching() -> None:
    other = [_bet(i, "upheld", "grammar_acts:say|hub.outreach|juniper_replied", 1 + i, faculty="act.hub.outreach.say")
             for i in range(15)]
    records = {r.faculty: r for r in reduce_bets(_old() + _new(5) + other, now=NOW)}
    alone = {r.faculty: r for r in reduce_bets(other, now=NOW)}
    assert records["act.hub.outreach.say"].model_dump() == alone["act.hub.outreach.say"].model_dump()


def test_the_cutover_counts_answers_not_bets() -> None:
    # Orion's review of #4100: 60 new bets that share 6 answers (answer_key) are 6 answers. Cutting over to them
    # would read "too few" (MIN_GRADED counts answers), so the grade stays on the older key.
    new = [_bet(i, "refuted", NEW, 1 + i * 0.5).model_copy(update={"answer_key": f"bill:{i % 6}"}) for i in range(60)]
    rec = _record(_old() + new)
    assert rec.candidate_status == "reliable" and rec.gradeability == "graded"
    assert any(f"6/{SERIES_CUTOVER} new graded answers" in r for r in rec.reasons), rec.reasons
