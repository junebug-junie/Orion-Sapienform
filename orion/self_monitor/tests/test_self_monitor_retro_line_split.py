"""#4098: a game line said to Juniper and one said to a guest are two bets, graded as two faculties.

Live 2026-12-01 (7 days): hub.retro_commentary say opened 144 ``juniper_replied`` acts (did Juniper react, ~10% hit)
and 13 ``artifact_produced`` acts (was a guest line delivered, 100%). Under one faculty key they blended into one
reliability number (157 graded, works 15%). The adapter now splits them by the act's signal column.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

from orion.self_monitor import adapters
from orion.self_monitor.cue import sentence
from orion.self_monitor.gate import latest_attempt_at
from orion.self_monitor.names import named, plain_name
from orion.self_monitor.record import reduce_bets

NOW = datetime(2026, 12, 1, 12, 0, tzinfo=timezone.utc)
JUNIPER_LINES = "act.hub.retro_commentary.say"
DELIVERED_LINES = "act.hub.retro_commentary.say.delivered"


def _row(i: int, signal: str, value: float, age_h: float) -> dict:
    closed = NOW - timedelta(hours=age_h)
    juniper = signal == "juniper_replied"
    return {
        "act_id": f"line-{signal}-{i}", "actor": "hub.retro_commentary", "verb": "say",
        "object_ref": "retro_sitting:3f1c2a9e-0000-4000-8000-000000000000", "signal_id": signal,
        "predicted": 0.14 if juniper else 0.95, "opened_at": closed - timedelta(minutes=5 if juniper else 0),
        "closed_at": closed, "outcome_value": value, "outcome_source": "resolver" if juniper else "producer",
        "outcome_note": "no thumb, no reply" if juniper and value < 0.5 else "line delivered: hi",
    }


def _live_shape() -> list[dict]:
    # 144 Juniper lines, every 10th one answered; 13 guest lines, all delivered; interleaved over the week.
    rows = [_row(i, "juniper_replied", 1.0 if i % 10 == 0 else 0.0, 1 + i) for i in range(144)]
    rows += [_row(i, "artifact_produced", 1.0, 2 + i * 11) for i in range(13)]
    return rows


def test_the_signal_splits_the_faculty_only_where_listed() -> None:
    f = adapters.act_faculty
    ref = "retro_sitting:3f1c2a9e-0000-4000-8000-000000000000"
    assert f("hub.retro_commentary", "say", ref, "juniper_replied") == JUNIPER_LINES
    assert f("hub.retro_commentary", "say", ref, "artifact_produced") == DELIVERED_LINES
    # no signal (the act gate's ledger read): the unsplit faculty, exactly as before
    assert f("hub.retro_commentary", "say", ref) == JUNIPER_LINES
    # every other doer is untouched by a signal, and a plain name still comes before the split
    assert f("thought.painting", "make", "durable_run:3f1c2a9e-0000", "artifact_produced") == \
        "act.thought.painting.make"
    assert f("actions.journal", "make", "journal_trigger:walkway_grade", "artifact_produced") == \
        "act.actions.journal.make.walkway_grade"
    assert f("hub.outreach", "say", "juniper", "juniper_replied") == "act.hub.outreach.say"


def test_juniper_lines_are_graded_without_the_guest_hits() -> None:
    bets = [b for b in (adapters.grammar_act(r) for r in _live_shape()) if b is not None]
    assert len(bets) == 157
    records = {r.faculty: r for r in reduce_bets(bets, now=NOW)}
    jl, dl = records[JUNIPER_LINES], records[DELIVERED_LINES]
    assert jl.n_graded == 144 and dl.n_graded == 13
    # no blend left inside either faculty
    assert not any("side by side" in r for r in jl.reasons + dl.reasons), jl.reasons
    assert jl.reliability is not None and jl.reliability < 0.15
    assert jl.status == "unreliable"
    assert dl.reliability == 1.0
    # the Juniper faculty is graded exactly as if the guest lines never existed
    alone = {r.faculty: r for r in reduce_bets(
        [b for b in bets if b.faculty == JUNIPER_LINES], now=NOW)}
    assert jl.model_dump() == alone[JUNIPER_LINES].model_dump()


def test_the_cue_names_each_faculty_in_plain_words() -> None:
    assert plain_name(JUNIPER_LINES) == "game lines I say to Juniper"
    assert plain_name(DELIVERED_LINES) == "game lines delivered to a guest or an unnamed player"
    assert named(DELIVERED_LINES).endswith(f"({DELIVERED_LINES})")
    bets = [b for b in (adapters.grammar_act(r) for r in _live_shape()) if b is not None]
    (jl,) = [r for r in reduce_bets(bets, now=NOW) if r.faculty == JUNIPER_LINES]
    line = sentence(jl)
    assert line is not None and line.startswith(f"My game lines I say to Juniper ({JUNIPER_LINES}) work ")
    assert "(144 tries" in line


def test_the_gate_still_reads_the_unsplit_faculty() -> None:
    # gate.py's ledger read carries no signal: every line counts as an attempt of the Juniper-line faculty, as before
    rows = [{"object_ref": "retro_sitting:3f1c2a9e-0000-4000-8000-000000000000", "opened_at": NOW - timedelta(hours=1)}]
    assert latest_attempt_at(rows, actor="hub.retro_commentary", verb="say", faculty=JUNIPER_LINES) == \
        NOW - timedelta(hours=1)
