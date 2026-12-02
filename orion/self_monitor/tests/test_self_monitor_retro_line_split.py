"""#4098 / Orion's review of #4137: a game line said to Juniper is a bet; a line said to a guest is a receipt.

Live 2026-12-01 (7 days): hub.retro_commentary say opened 144 ``juniper_replied`` acts (did Juniper thumb up or
answer the line inside 5 minutes, ~10% hit) and 13 ``artifact_produced`` acts (closed as delivered the moment
they opened: 30 days, 19 of 19, 0.0 s from open to close). Under one faculty key they blended into one reliability
number (157 graded, works 15%). The Juniper lines are graded alone; the delivered lines cannot miss, so they are
masked and counted on the Juniper faculty's reasons, never graded as a perfect record.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

from orion.self_monitor import adapters
from orion.self_monitor.collect import adapt_rows, _count_masked
from orion.self_monitor.cue import sentence
from orion.self_monitor.gate import ActGate, last_attempt_sql, latest_attempt_at
from orion.self_monitor.names import plain_name
from orion.self_monitor.record import reduce_bets
from orion.self_monitor.view import SelfMonitorView

NOW = datetime(2026, 12, 1, 12, 0, tzinfo=timezone.utc)
JUNIPER_LINES = "act.hub.retro_commentary.say"
DELIVERED_LINES = "act.hub.retro_commentary.say.delivered"
REF = "retro_sitting:3f1c2a9e-0000-4000-8000-000000000000"


def _row(i: int, signal: str, value: float, age_h: float) -> dict:
    closed = NOW - timedelta(hours=age_h)
    juniper = signal == "juniper_replied"
    return {
        "act_id": f"line-{signal}-{i}", "actor": "hub.retro_commentary", "verb": "say",
        "object_ref": REF, "signal_id": signal,
        "predicted": 0.14 if juniper else 0.95, "opened_at": closed - timedelta(minutes=5 if juniper else 0),
        "closed_at": closed, "outcome_value": value, "outcome_source": "resolver" if juniper else "producer",
        "outcome_note": "no thumb, no reply" if juniper and value < 0.5 else "line delivered: hi",
    }


def _live_shape() -> list[dict]:
    # 144 Juniper lines, every 10th one answered; 13 guest lines, all delivered; interleaved over the week.
    rows = [_row(i, "juniper_replied", 1.0 if i % 10 == 0 else 0.0, 1 + i) for i in range(144)]
    rows += [_row(i, "artifact_produced", 1.0, 2 + i * 11) for i in range(13)]
    return rows


def _records() -> dict:
    masked: dict = {}
    bets, err = adapt_rows("grammar_acts", _live_shape(), adapters.grammar_act, masked)
    assert err is None
    records = _count_masked(reduce_bets(bets, now=NOW), masked, now=NOW, window_days=7.0)
    return {r.faculty: r for r in records}


def test_the_signal_splits_the_faculty_only_where_listed() -> None:
    f = adapters.act_faculty
    assert f("hub.retro_commentary", "say", REF, "juniper_replied") == JUNIPER_LINES
    assert f("hub.retro_commentary", "say", REF, "artifact_produced") == DELIVERED_LINES
    assert f("hub.retro_commentary", "say", REF) == JUNIPER_LINES
    # every other doer is untouched by a signal, and a plain name still comes before the split
    assert f("thought.painting", "make", "durable_run:3f1c2a9e-0000", "artifact_produced") == \
        "act.thought.painting.make"
    assert f("actions.journal", "make", "journal_trigger:walkway_grade", "artifact_produced") == \
        "act.actions.journal.make.walkway_grade"
    assert f("hub.outreach", "say", "juniper", "juniper_replied") == "act.hub.outreach.say"


def test_every_receipt_split_is_also_a_named_split() -> None:
    # The gate keeps receipts out of the doer's attempts only through SIGNAL_FACULTY_NAMES; a receipt without a name
    # would be masked by the grade but counted by the gate, the mismatch Orion's review of #4137 named.
    assert set(adapters.RECEIPT_SPLITS) <= set(adapters.SIGNAL_FACULTY_NAMES)


def test_a_delivered_line_is_a_counted_receipt_not_a_bet() -> None:
    masked = adapters.grammar_act(_row(0, "artifact_produced", 1.0, 1))
    assert isinstance(masked, adapters.Masked) and masked.faculty == JUNIPER_LINES
    # a receipt that failed would still be masked: it is the signal, not the outcome, that makes it a receipt
    assert isinstance(adapters.grammar_act(_row(1, "artifact_produced", 0.0, 1)), adapters.Masked)
    # artifact_produced on any other doer stays a bet (a painting can fail)
    painting = {**_row(2, "artifact_produced", 1.0, 1), "actor": "thought.painting", "verb": "make"}
    assert adapters.grammar_act(painting).faculty == "act.thought.painting.make"


def test_juniper_lines_are_graded_alone_and_the_receipts_are_counted() -> None:
    records = _records()
    assert DELIVERED_LINES not in records  # no perfect record handed out for nothing
    jl = records[JUNIPER_LINES]
    assert jl.n_graded == 144
    assert not any("side by side" in r for r in jl.reasons), jl.reasons
    assert jl.reliability is not None and jl.reliability < 0.15 and jl.status == "unreliable"
    assert f"left out 13 of 157 settled rows: {adapters.RECEIPT_SPLITS[('hub.retro_commentary', 'say', 'artifact_produced')]}" \
        in jl.reasons
    # apart from the count line, graded exactly as if the guest lines never existed
    alone = {r.faculty: r for r in reduce_bets(
        [b for b in (adapters.grammar_act(r) for r in _live_shape()) if not isinstance(b, adapters.Masked)],
        now=NOW)}[JUNIPER_LINES]
    assert jl.model_copy(update={"reasons": alone.reasons}).model_dump() == alone.model_dump()


def test_the_cue_says_what_the_grade_measures() -> None:
    assert plain_name(JUNIPER_LINES) == "tries to get a thumbs-up or a reply from Juniper to a game line"
    line = sentence(_records()[JUNIPER_LINES])
    assert line is not None and line.startswith(
        f"My tries to get a thumbs-up or a reply from Juniper to a game line ({JUNIPER_LINES}) work ")
    assert "(144 tries" in line


def test_the_gate_counts_the_attempts_the_grade_reads() -> None:
    # A guest line an hour ago is not an attempt at Juniper's faculty; a Juniper line 3 h ago is.
    rows = [
        {"object_ref": REF, "opened_at": NOW - timedelta(hours=1), "signal_id": "artifact_produced"},
        {"object_ref": REF, "opened_at": NOW - timedelta(hours=3), "signal_id": "juniper_replied"},
    ]
    assert latest_attempt_at(rows, actor="hub.retro_commentary", verb="say", faculty=JUNIPER_LINES) == \
        NOW - timedelta(hours=3)
    # the ledger read every caller runs selects the signal, so the rows above are what callers really get
    for style in ("sqlalchemy", "pyformat", "asyncpg"):
        assert "signal_id" in last_attempt_sql(style)


def test_a_gate_on_the_split_doer_reads_one_population() -> None:
    # Held unreliable, and a Juniper line opened 7 h ago (past the 6 h probe interval): the next Juniper line is the
    # window's probe even though guest lines were said since. Before the fix the guest line made it a refusal.
    record = _records()[JUNIPER_LINES]
    assert record.status == "unreliable"
    view = SelfMonitorView(known=True, reason="ok", faculties={JUNIPER_LINES: record})
    rows = [
        {"object_ref": REF, "opened_at": NOW - timedelta(hours=7), "signal_id": "juniper_replied"},
        {"object_ref": REF, "opened_at": NOW - timedelta(minutes=10), "signal_id": "artifact_produced"},
    ]
    gate = ActGate(enabled=True, probe_interval_sec=6 * 3600.0, read_view=lambda _n: view,
                   ledger_rows=lambda actor, verb, secs: rows)
    d = gate.decide("hub.retro_commentary", "say", REF, now=NOW, signal_id="juniper_replied")
    assert d.faculty == JUNIPER_LINES and d.admit and d.probe
