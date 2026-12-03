"""Orion's review of #4137, round 2: follow-ups on the retro game-line split.

Q2: the graded side of a split faculty can go dark; the reasons say so. Q3: Patch 1b (#3953) must not move a split doer
to output_used without moving its split entry. Q4: the gate on the split doer, with a signal, without one, and from
the act itself. Q5: a faculty that appears while the organ runs writes a row; juniper.reachable's name says what the
record shows.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from orion.grammar.acts import build_act
from orion.schemas.self_monitor import FacultyRecordV1, SelfMonitorStateV1
from orion.self_monitor import adapters
from orion.self_monitor.collect import _count_masked, adapt_rows
from orion.self_monitor.gate import SPLIT_WITHOUT_SIGNAL_REASON, ActGate
from orion.self_monitor.host import evaluate, mark_recorded
from orion.self_monitor.names import plain_name
from orion.self_monitor.record import reduce_bets
from orion.self_monitor.view import SelfMonitorView

NOW = datetime(2026, 12, 2, 12, 0, tzinfo=timezone.utc)
JUNIPER_LINES = "act.hub.retro_commentary.say"
DELIVERED_LINES = "act.hub.retro_commentary.say.delivered"
REF = "retro_sitting:3f1c2a9e-0000-4000-8000-000000000000"
REPO = Path(__file__).resolve().parents[3]
OUTPUT_USED_FAMILIES = REPO / "config" / "grammar" / "output_used_families.yaml"


def _row(i: int, signal: str, value: float, age_h: float) -> dict:
    closed = NOW - timedelta(hours=age_h)
    juniper = signal == "juniper_replied"
    return {
        "act_id": f"line-{signal}-{i}", "actor": "hub.retro_commentary", "verb": "say", "object_ref": REF,
        "signal_id": signal, "predicted": 0.14 if juniper else 0.95,
        "opened_at": closed - timedelta(minutes=5 if juniper else 0), "closed_at": closed, "outcome_value": value,
        "outcome_source": "resolver" if juniper else "producer",
        "outcome_note": "no thumb, no reply" if juniper and value < 0.5 else "line delivered: hi",
    }


def _records(rows: list[dict]) -> dict[str, FacultyRecordV1]:
    masked: dict = {}
    bets, err = adapt_rows("grammar_acts", rows, adapters.grammar_act, masked)
    assert err is None
    return {r.faculty: r for r in _count_masked(reduce_bets(bets, now=NOW), masked, now=NOW, window_days=7.0)}


# --- Q2: the graded side going dark ---------------------------------------------------------------------------------


def test_the_receipt_reason_names_a_sitting_nobody_announced() -> None:
    why = adapters.RECEIPT_SPLITS[("hub.retro_commentary", "say", "artifact_produced")]
    assert "a guest" in why and "nobody announced" in why and "nobody named" not in why


def test_todays_shape_adds_no_dark_line() -> None:
    rows = [_row(i, "juniper_replied", 1.0 if i % 10 == 0 else 0.0, 1 + i) for i in range(142)]
    rows += [_row(i, "artifact_produced", 1.0, 2 + i * 11) for i in range(13)]
    jl = _records(rows)[JUNIPER_LINES]
    assert jl.n_graded == 142 and not any("more receipts than graded bets" in r for r in jl.reasons), jl.reasons


def test_more_left_out_than_graded_says_the_graded_side_is_going_dark() -> None:
    rows = [_row(i, "juniper_replied", 0.0, 1 + i) for i in range(12)]
    rows += [_row(i, "artifact_produced", 1.0, 2 + i) for i in range(30)]
    jl = _records(rows)[JUNIPER_LINES]
    assert "more receipts than graded bets: 12 graded, 30 receipts" in jl.reasons, jl.reasons


def test_a_non_split_mask_never_reads_as_going_dark() -> None:
    # juniper.reachable leaves out hours the activity model did not run; that is not a split's receipts.
    masked = {("prediction_reachable_forecast", "juniper.reachable", "hours the activity model did not run"): [30, 42, 0]}
    reachable = FacultyRecordV1(
        faculty="juniper.reachable", sources=["prediction_reachable_forecast"], gradeability="graded",
        window_start=NOW - timedelta(days=7), window_end=NOW, n_bets=12, n_graded=12, n_failed_to_execute=0,
        n_expired=0, weight_graded=8.0, candidate_status="reliable", status="reliable", candidate_held=1, reasons=[])
    out = _count_masked([reachable], masked, now=NOW, window_days=7.0)[0]
    assert "left out 30 of 42 settled rows: hours the activity model did not run" in out.reasons
    assert not any("more receipts than graded bets" in r for r in out.reasons), out.reasons


def test_a_reworded_receipt_reason_still_counts_toward_going_dark(monkeypatch) -> None:
    # Orion's review of #4218, Q3: the count used to match the mask's reason text, so rewording the text in
    # RECEIPT_SPLITS silently stopped the "going dark" line. The receipt flag on Masked is the key now.
    key = ("hub.retro_commentary", "say", "artifact_produced")
    monkeypatch.setitem(adapters.RECEIPT_SPLITS, key, "reworded receipt reason")
    rows = [_row(i, "juniper_replied", 0.0, 1 + i) for i in range(12)]
    rows += [_row(i, "artifact_produced", 1.0, 2 + i) for i in range(30)]
    jl = _records(rows)[JUNIPER_LINES]
    assert "left out 30 of 42 settled rows: reworded receipt reason" in jl.reasons, jl.reasons
    assert "more receipts than graded bets: 12 graded, 30 receipts" in jl.reasons, jl.reasons


def test_every_row_left_out_reads_unknown_and_says_why() -> None:
    jl = _records([_row(i, "artifact_produced", 1.0, 2 + i) for i in range(5)])[JUNIPER_LINES]
    assert jl.status == "unknown" and jl.n_graded == 0
    assert "more receipts than graded bets: 0 graded, 5 receipts" in jl.reasons, jl.reasons


# --- Q3: Patch 1b cannot silently re-blend the split ----------------------------------------------------------------


def _split_actors() -> set[str]:
    return {a for a, _, _ in (*adapters.SIGNAL_FACULTY_NAMES, *adapters.RECEIPT_SPLITS)}


def _overlap(listed: set[str]) -> set[str]:
    # Substring, so "hub.retro_commentary", "hub.retro_commentary.say" and "act.hub.retro_commentary.say" all match.
    return {s for s in listed for actor in _split_actors() if actor in s}


def _strings(node) -> set[str]:
    if isinstance(node, str):
        return {node.strip()}
    if isinstance(node, dict):
        return set().union(*(_strings(k) | _strings(v) for k, v in node.items())) if node else set()
    if isinstance(node, (list, tuple, set)):
        return set().union(*(_strings(x) for x in node)) if node else set()
    return set()


def test_no_split_doer_switches_to_output_used() -> None:
    # #3953 Patch 1b moves the families named in this file from artifact_produced to output_used. A split doer moved
    # there stops matching SIGNAL_FACULTY_NAMES and RECEIPT_SPLITS (both keyed on artifact_produced), so its guest
    # lines would land back on the graded Juniper faculty: the blend #4098 split apart. Moving one needs its split
    # entries moved in the same patch. The file does not exist before Patch 1b; then there is nothing to check.
    if not OUTPUT_USED_FAMILIES.exists():
        pytest.skip("config/grammar/output_used_families.yaml does not exist yet (#3953 Patch 1b)")
    import yaml

    listed = _strings(yaml.safe_load(OUTPUT_USED_FAMILIES.read_text()))
    assert not _overlap(listed), sorted(_overlap(listed))


def test_the_overlap_check_sees_an_actor_in_any_yaml_shape() -> None:
    assert "hub.retro_commentary" in _split_actors()
    for shape in (["hub.retro_commentary"], {"families": ["hub.retro_commentary"]},
                  {"families": [{"actor": "hub.retro_commentary", "verb": "say"}]},
                  {"hub.retro_commentary": {"horizon_sec": 86400}}, ["hub.retro_commentary.say"],
                  ["act.hub.retro_commentary.say"]):
        assert _overlap(_strings(shape)), shape
    assert not _overlap(_strings({"families": ["thought.painting", "dream.cycle", "hub.retro_leisure"]}))


# --- Q4: the gate on the split doer ---------------------------------------------------------------------------------


def _unreliable_juniper_view() -> SelfMonitorView:
    rows = [_row(i, "juniper_replied", 1.0 if i % 10 == 0 else 0.0, 1 + i) for i in range(144)]
    record = _records(rows)[JUNIPER_LINES]
    assert record.status == "unreliable"
    return SelfMonitorView(known=True, reason="ok", faculties={JUNIPER_LINES: record})


def _gate(calls: list) -> ActGate:
    view = _unreliable_juniper_view()
    # A Juniper line opened 10 minutes ago: inside the 6 h probe interval, so a gated Juniper line is refused.
    rows = [{"object_ref": REF, "opened_at": NOW - timedelta(minutes=10), "signal_id": "juniper_replied"}]

    def ledger(actor, verb, secs):
        calls.append((actor, verb))
        return rows

    return ActGate(enabled=True, probe_interval_sec=6 * 3600.0, read_view=lambda _n: view, ledger_rows=ledger)


def test_a_juniper_line_is_gated_on_the_juniper_record() -> None:
    calls: list = []
    d = _gate(calls).decide("hub.retro_commentary", "say", REF, now=NOW, signal_id="juniper_replied")
    assert d.faculty == JUNIPER_LINES and not d.admit and d.status == "unreliable" and calls


def test_a_guest_line_with_its_signal_is_admitted_as_an_ungraded_receipt() -> None:
    calls: list = []
    d = _gate(calls).decide("hub.retro_commentary", "say", REF, now=NOW, signal_id="artifact_produced")
    assert d.faculty == DELIVERED_LINES and d.admit and not d.probe and d.status == "unknown"
    assert calls == []  # no ledger read: nothing failing to look up


def test_no_signal_on_a_split_doer_is_admitted_never_judged_on_the_juniper_record() -> None:
    calls: list = []
    d = _gate(calls).decide("hub.retro_commentary", "say", REF, now=NOW)
    assert d.admit and not d.probe and d.status == "unknown" and d.reason == f"unknown:{SPLIT_WITHOUT_SIGNAL_REASON}"
    assert calls == []
    # a doer that is not split still gates without a signal, as before
    assert not adapters.is_split_doer("thought.painting", "make")
    assert _gate([]).decide("hub.retro_commentary", "say", REF, now=NOW, signal_id="").reason == \
        f"unknown:{SPLIT_WITHOUT_SIGNAL_REASON}"


def test_decide_act_reads_the_faculty_from_the_act_being_opened() -> None:
    def line(signal: str):
        return build_act(actor="hub.retro_commentary", verb="say", key="11111111-2222-3333-4444-555555555555",
                         signal_id=signal, horizon_sec=300.0, basis="test", object_ref=REF)

    gate = _gate([])
    juniper = gate.decide_act(line("juniper_replied"), now=NOW)
    assert juniper.faculty == JUNIPER_LINES and not juniper.admit
    guest = gate.decide_act(line("artifact_produced"), now=NOW)
    assert guest.faculty == DELIVERED_LINES and guest.admit and guest.status == "unknown"


def test_an_act_with_no_expect_on_a_split_doer_is_admitted_fail_open() -> None:
    # Orion's review of #4218, round 2, Q2: ActV1.expect is optional at metabolic level, so an act with no signal
    # reaches the gate. It is admitted as unknown even though the Juniper record reads unreliable: pinned, not hidden.
    from orion.schemas.grammar import ActV1

    calls: list = []
    act = ActV1(act_id="act-no-expect", level="metabolic", actor="hub.retro_commentary", verb="say", object_ref=REF)
    assert act.expect is None
    d = _gate(calls).decide_act(act, now=NOW)
    assert d.admit and not d.probe and d.status == "unknown" and d.reason == f"unknown:{SPLIT_WITHOUT_SIGNAL_REASON}"
    assert calls == []  # the Juniper record was never read


# --- Q5: a faculty that appears; juniper.reachable's name ------------------------------------------------------------


def _rec(faculty: str, status: str) -> FacultyRecordV1:
    return FacultyRecordV1(
        faculty=faculty, sources=["prediction_reachable_forecast"], gradeability="graded",
        window_start=NOW - timedelta(days=7), window_end=NOW, n_bets=12, n_graded=12, n_failed_to_execute=0,
        n_expired=0, weight_graded=8.0, candidate_status=status, status=status, candidate_held=1, reasons=[status],
    )


def _state(*records: FacultyRecordV1) -> SelfMonitorStateV1:
    return SelfMonitorStateV1(computed_at=NOW, window_days=7.0, faculties=list(records), source_errors=[])


def test_a_faculty_that_appears_while_the_organ_runs_writes_a_row() -> None:
    carry = evaluate(_state(_rec("turn.self.steps", "reliable")), None, now=NOW).carry
    ev = evaluate(_state(_rec("turn.self.steps", "reliable"), _rec("juniper.reachable", "reliable"),
                         _rec("act.new.thing", "unknown")), carry, now=NOW + timedelta(hours=1))
    assert [(c.faculty, c.from_status, c.to_status) for c in ev.changes] == [("juniper.reachable", None, "reliable")]


def test_a_quiet_faculty_that_left_and_comes_back_says_it_appeared_once() -> None:
    carry = evaluate(_state(_rec("turn.self.steps", "reliable"), _rec("juniper.reachable", "reliable")), None,
                     now=NOW).carry
    gone = evaluate(_state(_rec("turn.self.steps", "reliable")), carry, now=NOW + timedelta(hours=1))
    assert gone.changes == [] and "juniper.reachable" not in gone.carry  # a quiet faculty leaves silently
    back = evaluate(_state(_rec("turn.self.steps", "reliable"), _rec("juniper.reachable", "reliable")), gone.carry,
                    now=NOW + timedelta(hours=2))
    assert [(c.faculty, c.from_status, c.to_status) for c in back.changes] == [("juniper.reachable", None, "reliable")]
    written = mark_recorded(back.carry, back.changes, now=NOW + timedelta(hours=2))  # the host writes, then marks
    again = evaluate(_state(_rec("turn.self.steps", "reliable"), _rec("juniper.reachable", "reliable")), written,
                     now=NOW + timedelta(hours=3))
    assert again.changes == [], "the row is written once, not every hour"


def test_the_first_evaluation_stays_quiet_for_quiet_statuses() -> None:
    ev = evaluate(_state(_rec("turn.self.steps", "reliable"), _rec("juniper.reachable", "reliable")), None, now=NOW)
    assert ev.changes == []


def test_reachable_name_says_what_the_record_shows() -> None:
    # The settle counts any non-Orion chat message; nothing in the row says Juniper wrote it (#4130).
    assert plain_name("juniper.reachable") == "guesses that a non-Orion chat message arrives within the hour"


def test_the_deploy_and_a_restart_write_no_burst() -> None:
    # Orion's review of #4218, round 2, Q4. The checkpoint's carry holds an entry for every faculty of the last
    # evaluation (host.evaluate writes out[faculty] for each one), so the first evaluation after this deploy, and
    # an evaluation resumed from the checkpoint after a restart, write rows only for faculties that are new since.
    faculties = [_rec("turn.self.steps", "reliable"), _rec("juniper.reachable", "reliable"),
                 _rec("act.thought.painting.make", "unreliable"), _rec("act.new.thing", "unknown")]
    first = evaluate(_state(*faculties), None, now=NOW)
    live_carry = mark_recorded(first.carry, first.changes, now=NOW)  # what the checkpoint holds before the deploy
    deploy = evaluate(_state(*faculties), live_carry, now=NOW + timedelta(hours=1))
    assert deploy.changes == []
    resumed = evaluate(_state(*faculties), dict(live_carry), now=NOW + timedelta(hours=1))  # restart: same checkpoint
    assert resumed.changes == []
    # A carry written before the "recorded" field existed stays quiet too (prev is not None).
    old = {k: {kk: vv for kk, vv in v.items() if kk not in ("recorded", "row_at")} for k, v in live_carry.items()}
    assert [c.faculty for c in evaluate(_state(*faculties), old, now=NOW + timedelta(hours=1)).changes] == [
        "act.thought.painting.make"]  # only the notable one, as before this PR


# --- Round 3, Q2: a split doer's act with no signal never reaches the Juniper record --------------------------------


def test_a_split_doer_act_with_no_signal_never_enters_the_juniper_grade() -> None:
    rows = [_row(i, "juniper_replied", 1.0 if i % 10 == 0 else 0.0, 1 + i) for i in range(20)]
    nosig = [{**_row(i, "juniper_replied", 1.0, 30 + i), "act_id": f"line-nosig-{i}", "signal_id": None}
             for i in range(7)]
    jl = _records(rows + nosig)[JUNIPER_LINES]
    assert jl.n_graded == 20 and jl.n_bets == 20, (jl.n_graded, jl.n_bets)
    assert f"left out 7 of 27 settled rows: {adapters.SPLIT_WITHOUT_SIGNAL_WHY}" in jl.reasons, jl.reasons
    # Not a receipt: a missing signal is not a shift of lines off her record.
    assert not any("more receipts than graded bets" in r for r in jl.reasons), jl.reasons
