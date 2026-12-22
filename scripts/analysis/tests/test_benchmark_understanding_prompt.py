from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone

import pytest

from orion.understanding.evidence import ALLOWED_KINDS, EVIDENCE_RULES
from scripts.analysis import benchmark_understanding_prompt as bench

NOW = datetime(2026, 12, 22, 12, 0, tzinfo=timezone.utc)


def row(event_id, kind="prime_thought", label="the fan order is late again", minutes=60, **extra):
    return {"event_id": event_id, "source_kind": kind, "occurred_at": NOW - timedelta(minutes=minutes),
            "ingested_at": NOW - timedelta(minutes=minutes), "label": label, "verdict": None, "payload_json": {},
            "source_ref": event_id, "correlation_id": event_id, "subject_ref": None, "related_refs": [], "salience": None,
            "surprise_nats": None, **extra}


class Result(list):
    def fetchall(self):
        return list(self)


class Conn:
    """The replay's statements, answered from a list of events. Windows are cut the way the real statement cuts them."""

    def __init__(self, events):
        self.events, self.windows = events, []

    def execute(self, sql, params):
        if sql == bench.WINDOW_EVENTS_SQL:
            self.windows.append((params["since"], params["as_of"]))
            return Result(e for e in self.events if params["since"] < e["ingested_at"] <= params["as_of"])
        if sql == bench.EVENTS_BY_ID_SQL:
            return Result(e for e in self.events if e["event_id"] in params["ids"])
        return Result()


def concern(cid, opened, **extra):
    return {"concern_id": cid, "text": f"concern {cid}", "opened_at": opened, "last_evidence_at": opened, **extra}


def kind_entry(report, kind):
    return next(k for k in report if k["kind"] == kind)


def test_one_unreadable_newest_row_does_not_fail_a_kind_but_none_readable_does():
    rows = [row("r1", "reading_turn", minutes=1), row("r2", "reading_turn", minutes=9), row("c1", "chat_turn", "")]
    report = bench.kind_report(rows, {"r2": {"body": "I liked the bit on tides"}})
    reading = kind_entry(report, "reading_turn")
    assert reading["ok"] and (reading["readable"], reading["rows"]) == (1, 2) and "tides" in reading["text"]
    assert not kind_entry(report, "chat_turn")["ok"]
    assert not kind_entry(report, "chore")["ok"]  # no row at all proves nothing
    assert {k["kind"] for k in report} == ALLOWED_KINDS
    assert all(k["ok"] for k in report if EVIDENCE_RULES[k["kind"]].source == "none")


def test_concerns_are_the_ones_held_then():
    ago = lambda h: (NOW - timedelta(hours=h)).isoformat()  # noqa: E731
    closed = {"text": "x", "end": "faded", "produced": False}
    state = {"concerns": [concern("open", ago(9), arc_id="a1"), concern("later", ago(1))],
             "concern_record": [{"concern_id": "gone", "opened_at": ago(9), "closed_at": ago(5), **closed},
                                {"concern_id": "still", "opened_at": ago(9), "closed_at": ago(2), **closed}]}
    got, held, known = bench.concerns_at(state, NOW - timedelta(hours=3))
    assert known
    assert [c.concern_id for c in got] == ["open", "still"]
    assert held == ["arc:a1", "prime_concern:open", "prime_concern:still"]
    # before the oldest close on record, a concern may have fallen off it: "none" is not known there
    assert bench.concerns_at(state, NOW - timedelta(hours=6))[2] is False and bench.concerns_at({}, NOW)[2] is False


def reply(body, finish="stop"):
    return {"text": body if isinstance(body, str) else json.dumps(body), "model": "m", "finish_reason": finish,
            "latency_ms": 900, "usage": {"completion_tokens": 7}}


def handle(prompt, words):
    """The handle the prompt gave the event with these words."""
    return next(line.split()[0] for line in prompt.splitlines() if words in line and line.startswith("E"))


def test_a_chain_carries_its_picture_and_its_window():
    events = [row("fan", minutes=600), row("dream", "dream_day", "a quiet workshop", minutes=590),
              row("late", label="the shop wrote back", minutes=120), row("copy", label="a second letter came", minutes=30)]
    turns = [{"event_id": f"t{m}", "ingested_at": NOW - timedelta(minutes=m)} for m in (500, 400, 300, 100, 20)]
    claim = "Juniper is waiting on a part before the next run."
    prompts = []

    def ask(prompt, corr):
        prompts.append(prompt)
        n = len(prompts)
        if n == 1:
            return reply({"claims": [{"text": claim, "evidence": [handle(prompt, "fan order"), handle(prompt, "workshop")]}]})
        if n == 2:  # the same evidence in other words
            return reply({"claims": [{"text": "A part Juniper needs has not come yet.", "evidence": ["E1", "E2"], "replaces": "P1"}]})
        if n == 3:
            return reply('{"claims": [', finish="length")
        if n == 4:
            return reply({"keep": ["P1"], "claims": [
                {"text": "The shop wrote back", "evidence": [handle(prompt, "shop wrote back")]},
                {"text": "The part is now on its way to Juniper.", "evidence": [handle(prompt, "shop wrote back")]}]})
        return reply({"nothing_changed": True})

    conn = Conn(events)
    runs = bench.replay(conn, turns, {}, ask, lambda line: None)
    assert [r.outcome for r in runs] == ["version", "wording_only", "model_error", "version", "nothing_changed"]
    assert "cut off" in runs[2].error
    first, fourth = turns[0]["ingested_at"], turns[3]["ingested_at"]
    # only a stored version moves the window: a miss leaves its events for the next run
    assert conn.windows == [(first - timedelta(hours=24), first), *((first, t["ingested_at"]) for t in turns[1:4]),
                            (fourth, turns[4]["ingested_at"])]
    assert claim in prompts[3] and "not come yet" not in prompts[3]
    assert (runs[3].previous, runs[3].new_claims, runs[3].kept, runs[3].refused_new) == (1, 2, 2, {"restatement_only": 1})

    seats = bench.seats_by_call([
        {"corr": runs[0].correlation_id, "event": "granted", "role": "fast", "waited_ms": 5.0, "held_ms": None},
        {"corr": runs[0].correlation_id, "event": "released", "role": "fast", "waited_ms": None, "held_ms": 4000.0},
        {"corr": runs[1].correlation_id, "event": "granted", "role": "fast", "waited_ms": 9.0, "held_ms": None}])
    got = bench.summarize(runs, seats)
    assert got["seat_ms"] == {"n": 1, "unmeasured": 4, "median": 4000.0, "p95": 4000.0, "max": 4000.0}
    assert got["valid_new_claims"] == {"count": 3, "of": 4, "rate": 0.75}
    assert got["restated"] == {"count": 1, "of": 4, "rate": 0.25}
    assert got["wording_only"] == {"count": 1, "of": 3, "rate": 0.333}  # runs that answered and had a picture before


def test_a_failed_call_is_counted_and_the_chain_goes_on():
    def ask(prompt, corr):
        raise TimeoutError("no seat")

    turns = [{"event_id": "t", "ingested_at": NOW}] * 2
    runs = bench.replay(Conn([row("a")]), turns, {}, ask, lambda line: None)
    assert [r.outcome for r in runs] == ["model_error"] * 2 and runs[0].error == "TimeoutError: no seat"
    got = bench.summarize(runs, {})
    assert got["valid_new_claims"]["rate"] is None and got["seat_ms"]["median"] is None and got["seat_ms"]["unmeasured"] == 2


@pytest.mark.parametrize("q,want", [(0.5, 10), (0.95, 19), (1.0, 20)])
def test_percentile_is_a_measured_value(q, want):
    assert bench.percentile(range(1, 21), q) == want


def test_the_saved_file_is_private(tmp_path):
    out = tmp_path / "deep" / "b.json"
    bench.write_private(str(out), "{}")
    assert out.stat().st_mode & 0o777 == 0o600 and out.read_text() == "{}"
