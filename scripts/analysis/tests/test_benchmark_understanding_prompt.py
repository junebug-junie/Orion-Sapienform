from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone

import pytest

from orion.understanding.evidence import ALLOWED_KINDS, EVIDENCE_RULES
from orion.understanding.verify import NOT_RETURNED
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
    # An explorer's finding has no words here, as with its switch off.
    assert kind_entry(bench.kind_report([row("f1", "exploration_finding", minutes=1)], {}), "exploration_finding")["ok"]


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
    turns = [{"event_id": f"t{m}", "ingested_at": NOW - timedelta(minutes=m)} for m in (500, 400, 300, 100, 20, 10, 5)]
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
        if n == 6:  # a drop and nothing else: no version, but the claim is gone
            return reply({"dropped": [{"claim": "P2", "reason": "resolved", "detail": "the part came"}]})
        return reply({"nothing_changed": True})

    conn = Conn(events)
    runs = bench.replay(conn, turns, {}, ask, lambda line: None)
    assert [r.outcome for r in runs] == ["version", "wording_only", "model_error", "version", "nothing_changed",
                                         "no_valid_claims", "nothing_changed"]
    assert "cut off" in runs[2].error
    first, fourth = turns[0]["ingested_at"], turns[3]["ingested_at"]
    # only a stored version moves the window: a miss leaves its events for the next run
    assert conn.windows == [(first - timedelta(hours=24), first), *((first, t["ingested_at"]) for t in turns[1:4]),
                            *((fourth, t["ingested_at"]) for t in turns[4:])]
    assert claim in prompts[3] and "not come yet" not in prompts[3]
    assert (runs[3].previous, runs[3].new_claims, runs[3].kept, runs[3].refused_new) == (1, 2, 2, {"restatement_only": 1})
    # an older event the picture rests on is shown with the words the row has today
    assert any(line.startswith("E2 (") and "the fan order is late again" in line for line in prompts[3].splitlines())
    # the miss that dropped a claim takes it out of the picture the next run sees
    assert [r.left for r in runs] == [1, 1, 1, 2, 2, 1, 1]
    assert [(d["reason"], d["detail"]) for d in runs[5].dropped] == [("resolved", "the part came")]
    assert (runs[5].previous, runs[6].previous) == (2, 1) and "on its way" in prompts[5] and "on its way" not in prompts[6]

    seats = bench.seats_by_call([
        {"corr": runs[0].correlation_id, "event": "granted", "role": "fast", "waited_ms": 5.0, "held_ms": None},
        {"corr": runs[0].correlation_id, "event": "released", "role": "fast", "waited_ms": None, "held_ms": 4000.0},
        {"corr": runs[1].correlation_id, "event": "granted", "role": "fast", "waited_ms": 9.0, "held_ms": None},
        # a seat that expired or was aborted was held too, and usually longest
        {"corr": runs[3].correlation_id, "event": "expired", "role": "fast", "waited_ms": None, "held_ms": 9000.0},
        {"corr": runs[4].correlation_id, "event": "aborted", "role": "fast", "waited_ms": None, "held_ms": 20000.0},
        {"corr": runs[4].correlation_id, "event": "denied", "role": "fast", "waited_ms": None, "held_ms": 1.0}])
    got = bench.summarize(runs, seats)
    assert got["seat_ms"] == {"n": 3, "unmeasured": 4, "median": 9000.0, "p95": 20000.0, "max": 20000.0}
    assert got["seat_ends"] == {"released": 1, "expired": 1, "aborted": 1}
    # 4 written: 2 stored in a version, 1 passed in the run that changed nothing, 1 refused
    assert got["stored_new_claims"] == {"count": 2, "of": 4, "rate": 0.5}
    assert got["passed_but_changed_nothing"] == {"count": 1, "of": 4, "rate": 0.25}
    assert got["restated"] == {"count": 1, "of": 4, "rate": 0.25}
    assert got["wording_only"] == {"count": 1, "of": 5, "rate": 0.2}  # runs that answered and had a picture before
    assert got["dropped_by_reason"] == {"resolved": 1}
    assert bench.unanswered(runs) is None


def test_a_kept_claim_that_lost_its_evidence_is_not_counted_against_the_model():
    events = [row("fan", minutes=600), row("dream", "dream_day", "a quiet workshop", minutes=590)]
    turns = [{"event_id": f"t{m}", "ingested_at": NOW - timedelta(minutes=m)} for m in (500, 400)]
    conn = Conn(events)

    def ask(prompt, corr):
        if "P1" not in prompt.split("The current picture:")[1].split("\n\n")[0]:
            return reply({"claims": [{"text": "Juniper is waiting on a part before the next run.", "evidence": ["E1"]},
                                     {"text": "Orion dreamt of a workshop while the part was late.", "evidence": ["E1", "E2"]}]})
        events[:] = [e for e in events if e["event_id"] != "fan"]  # the row is deleted while the model answers
        return reply({"keep": ["P1", "P2"], "claims": [{"text": "Something no event ever showed at all.", "evidence": ["E9"]}]})

    runs = bench.replay(conn, turns, {}, ask, lambda line: None)
    assert [r.outcome for r in runs] == ["version", "version"]
    # P1 lost its only event; P2 stands on what is left. Only the claim the model wrote counts as its refusal.
    assert (runs[1].new_claims, runs[1].refused_new, runs[1].kept) == (1, {"unresolved_ref": 1}, 1)
    assert [d["reason"] for d in runs[1].dropped] == ["evidence_expired"]


def test_drops_the_model_only_left_out_are_their_own_line():
    runs = [bench.Run("t", "2026-12-22T12:00", "version", previous=4, dropped=[
        {"claim_id": "a", "reason": NOT_RETURNED, "detail": None},
        {"claim_id": "b", "reason": "superseded", "detail": "a newer claim says more"},
        {"claim_id": "c", "reason": "evidence_expired", "detail": None}])]
    got = bench.summarize(runs, {})
    assert got["dropped_by_reason"] == {NOT_RETURNED: 1, "superseded": 1, "evidence_expired": 1}
    assert got["not_returned_share"] == {"n": 1, "median": 0.25, "max": 0.25}


def test_a_picture_lost_without_a_silent_drop_still_shows():
    def drop(cid, reason, merged=False):
        return {"claim_id": cid, "reason": reason, "detail": "merged into another claim", "merged": merged}

    got = bench.summarize([
        # As many claims after as before, and three of the four earlier ones are gone; the merged one is not lost.
        bench.Run("t", "2026-12-22T12:00", "version", previous=4, kept=4, dropped=[
            drop("a", "contradicted"), drop("b", "resolved"), drop("c", "contradicted"), drop("d", "superseded", merged=True)]),
        bench.Run("t", "2026-12-22T13:00", "no_valid_claims", previous=2, dropped=[drop("e", "resolved"), drop("f", "resolved")]),
        bench.Run("t", "2026-12-22T14:00", "nothing_changed", previous=4),
        bench.Run("t", "2026-12-22T15:00", "call_failed", previous=4),
        bench.Run("t", "2026-12-22T16:00", "version", kept=3)], {})
    assert got["picture_lost_share"] == {"n": 3, "median": 0.75, "max": 1.0}
    assert got["not_returned_share"] == {"n": 1, "median": 0.0, "max": 0.0}


def test_the_prompts_unenforced_rules_are_counted():
    def stored(*texts):
        return bench.Run("t", "2026-12-22T12:00", "version", kept=len(texts), picture=[{"claim_text": t} for t in texts])

    mine = [f"I am waiting on fan {n}." for n in range(9)]
    got = bench.summarize([stored("Orion is in the workshop.", *mine[:7]), stored("Orion is in the workshop.", *mine),
                           stored("I restarted orion-hub.")], {})
    assert (got["third_person_claims"]["count"], got["third_person_claims"]["of"]) == (1, 11)  # a claim kept twice counts once
    assert (got["over_the_aim"]["count"], got["over_the_aim"]["of"]) == (1, 3)  # exactly 8 is not over


def test_a_seat_is_counted_once_however_many_end_rows_it_has():
    """The pool writes 'expired' and then 'released' for one seat, each with held_ms (159 leases in 7 days, 2026-12-22)."""
    def seat_row(corr, lease, event, sec, **ms):
        return {"corr": corr, "lease_id": lease, "created_at": NOW + timedelta(seconds=sec), "event": event, "role": "fast",
                "waited_ms": None, "held_ms": None, **ms}

    seats = bench.seats_by_call([  # out of time order on purpose
        seat_row("x", "l1", "released", 30, held_ms=30010.0), seat_row("x", "l1", "expired", 30, held_ms=30000.0),
        seat_row("x", "l1", "granted", 0, waited_ms=5.0),
        # aborted, granted again, released: two seats of one lease
        seat_row("y", "l2", "released", 20, held_ms=8000.0), seat_row("y", "l2", "granted", 12, waited_ms=2000.0),
        seat_row("y", "l2", "aborted", 10, held_ms=10000.0), seat_row("y", "l2", "granted", 0, waited_ms=1.0),
        # a call that was retried on a second lease adds its seats up
        seat_row("z", "l3", "granted", 0, waited_ms=1.0), seat_row("z", "l3", "released", 4, held_ms=4000.0),
        seat_row("z", "l4", "granted", 5, waited_ms=1.0), seat_row("z", "l4", "expired", 9, held_ms=4000.0),
        seat_row("z", "l4", "released", 9, held_ms=4000.0)])
    assert seats["x"] == {"role": "fast", "waited_ms": 5.0, "ended": ["expired"], "held_ms": 30000.0}
    assert (seats["y"]["held_ms"], seats["y"]["waited_ms"], seats["y"]["ended"]) == (18000.0, 2001.0, ["aborted", "released"])
    assert (seats["z"]["held_ms"], seats["z"]["ended"]) == (8000.0, ["released", "expired"])
    assert "lease_id" in bench.SEAT_SQL and "created_at" in bench.SEAT_SQL


def test_a_run_whose_every_new_claim_was_refused_is_not_wording_only():
    events = [row("fan", minutes=600), row("dream", "dream_day", "a quiet workshop", minutes=590)]
    turns = [{"event_id": f"t{m}", "ingested_at": NOW - timedelta(minutes=m)} for m in (500, 400)]

    def ask(prompt, corr):
        if "P1" not in prompt.split("The current picture:")[1].split("\n\n")[0]:
            return reply({"claims": [{"text": "Juniper is waiting on a part before the next run.", "evidence": ["E1"]},
                                     {"text": "Orion dreamt of a workshop while the part was late.", "evidence": ["E1", "E2"]}]})
        return reply({"keep": ["P1", "P2"], "claims": [{"text": "Something no event ever showed at all.", "evidence": ["E9"]}]})

    runs = bench.replay(Conn(events), turns, {}, ask, lambda line: None)
    assert [r.outcome for r in runs] == ["version", "nothing_changed"]
    assert (runs[1].new_claims, runs[1].refused_new) == (1, {"unresolved_ref": 1})
    got = bench.summarize(runs, {})
    assert got["wording_only"]["count"] == 0 and got["passed_but_changed_nothing"]["count"] == 0
    assert got["refused_by_reason"] == {"unresolved_ref": 1}


def test_a_failed_call_is_counted_and_the_chain_goes_on():
    def ask(prompt, corr):
        raise TimeoutError("no seat")

    turns = [{"event_id": "t", "ingested_at": NOW}] * 2
    runs = bench.replay(Conn([row("a")]), turns, {}, ask, lambda line: None)
    assert [r.outcome for r in runs] == ["call_failed"] * 2 and runs[0].error == "TimeoutError: no seat"
    got = bench.summarize(runs, {})
    assert got["stored_new_claims"]["rate"] is None and got["seat_ms"]["median"] is None and got["seat_ms"]["unmeasured"] == 2
    assert bench.unanswered(runs) == "2 of 2 calls brought no reply back"


def test_one_failed_call_or_no_answer_at_all_fails_the_replay():
    run = lambda outcome: bench.Run("t", "2026-12-22T12:00", outcome)  # noqa: E731
    assert bench.unanswered([run("version")] * 39 + [run("call_failed")]) == "1 of 40 calls brought no reply back"
    assert bench.unanswered([run("model_error")] * 3) == "no run was answered" and bench.unanswered([]) == "no run was answered"
    assert bench.unanswered([run("model_error"), run("no_valid_claims")]) is None


class Session:
    """A connection as bench.connect and bench.main use it."""

    def __init__(self, read_only="on", fail_at_window=None, events=()):
        self.read_only, self.fail_at_window, self.inner = read_only, fail_at_window, Conn(list(events))
        self.closed, self.statements = False, []

    def execute(self, sql, params=None):
        self.statements.append(sql)
        if sql == "SHOW transaction_read_only":
            return Result([{"transaction_read_only": self.read_only}])
        if sql == bench.JUNIPER_TURNS_SQL:  # newest first, as the statement returns them
            return Result({"event_id": f"t{m}", "ingested_at": NOW - timedelta(minutes=m)} for m in (10, 20, 30))
        if sql == bench.WINDOW_EVENTS_SQL and len(self.inner.windows) + 1 == self.fail_at_window:
            raise RuntimeError("the database went away")
        return self.inner.execute(sql, params)

    def close(self):
        self.closed = True

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def first_row(result):
    return result[0] if result else None


Result.fetchone = first_row


def test_the_connection_must_prove_it_cannot_write():
    opened = {}

    def opener(read_only):
        def open_(dsn, **kwargs):
            opened.update(kwargs, dsn=dsn, session=Session(read_only))
            return opened["session"]
        return open_

    conn = bench.connect("dsn", opener("on"))
    assert conn is opened["session"] and not conn.closed
    assert (opened["options"], opened["autocommit"]) == ("-c default_transaction_read_only=on", True)
    with pytest.raises(SystemExit, match="not read-only"):
        bench.connect("dsn", opener("off"))
    assert opened["session"].closed and opened["session"].statements == ["SHOW transaction_read_only"]


SECRET = "the fan order is late again"


@pytest.fixture
def live(monkeypatch):
    """main() with its live parts replaced: the database, Prime's saved state and the gateway."""
    state = {"session": Session(events=[row("fan", minutes=600)]), "calls": 0, "fail_call": None}

    def call_gateway(url, route, prompt, **kwargs):
        state["calls"] += 1
        if state["calls"] == state["fail_call"]:
            raise TimeoutError("no seat")
        return reply({"claims": [{"text": "Juniper is waiting on a part before the next run.", "evidence": ["E1"]}]})

    monkeypatch.setattr(bench, "_live_tools", lambda: (call_gateway, lambda: "dsn"))
    monkeypatch.setattr(bench, "connect", lambda dsn: state["session"])
    monkeypatch.setattr(bench, "load_prime_state", lambda url: {})
    monkeypatch.setattr(bench, "kind_report", lambda rows, bodies: [{
        "kind": "prime_thought", "source": "label", "rows": 1, "readable": 1, "unreadable_reasons": {},
        "occurred_at": NOW.isoformat(), "text": SECRET, "ok": True}])
    return state


ARGS = ["--turns", "3", "--bus-url", "redis://x", "--seat-wait", "0"]


def test_main_keeps_private_text_off_stdout_unless_asked(live, tmp_path, capsys):
    out = tmp_path / "b.json"
    assert bench.main([*ARGS, "--out", str(out)]) == 0
    printed = capsys.readouterr().out
    assert SECRET not in printed and "waiting on a part" not in printed and "version" in printed
    saved = json.loads(out.read_text())
    assert [r["outcome"] for r in saved["runs"]] == ["version", "nothing_changed", "nothing_changed"]  # the same claim again
    assert SECRET in saved["runs"][0]["prompt"] and saved["summary"]["runs"] == 3 and "error" not in saved
    assert live["session"].closed

    live["session"], live["calls"] = Session(events=[row("fan", minutes=600)]), 0
    assert bench.main([*ARGS, "--show-text"]) == 0
    printed = capsys.readouterr().out
    assert SECRET in printed and "- Juniper is waiting on a part before the next run.  [prime_thought]" in printed


def test_main_fails_when_a_call_brings_no_reply(live, capsys):
    live["fail_call"] = 2
    assert bench.main(ARGS) == 1
    assert "FAIL 1 of 3 calls brought no reply back" in capsys.readouterr().out


def test_main_saves_what_it_has_when_the_chain_stops(live, tmp_path, capsys):
    live["session"] = Session(fail_at_window=2, events=[row("fan", minutes=600)])
    out = tmp_path / "b.json"
    with pytest.raises(RuntimeError):
        bench.main([*ARGS, "--out", str(out)])
    saved = json.loads(out.read_text())
    assert [r["outcome"] for r in saved["runs"]] == ["version"] and saved["error"] == "RuntimeError: the database went away"
    assert out.stat().st_mode & 0o777 == 0o600


def test_no_model_builds_the_prompts_and_is_not_a_failure(live):
    assert bench.main([*ARGS, "--no-model"]) == 0 and live["calls"] == 0


@pytest.mark.parametrize("q,want", [(0.5, 10), (0.95, 19), (1.0, 20)])
def test_percentile_is_a_measured_value(q, want):
    assert bench.percentile(range(1, 21), q) == want


def test_the_saved_file_is_private(tmp_path):
    out = tmp_path / "deep" / "b.json"
    bench.write_private(str(out), "{}")
    assert out.stat().st_mode & 0o777 == 0o600 and out.read_text() == "{}"
