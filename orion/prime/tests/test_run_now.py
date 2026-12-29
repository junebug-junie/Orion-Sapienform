"""The pure rules of a curiosity run Prime asks for now (orion/prime/run_now.py)."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import pytest

from orion.curiosity.focus import CarriedQuestion, format_focus_section
from orion.prime import run_now
from orion.prime.gate import ENDING_INSTRUCTION
from orion.schemas.prime_gate import PrimeGateCuriosityV1, PrimeGateRunNowAskV1
from orion.schemas.registry import resolve

T0 = datetime(2026, 12, 24, 5, 30, tzinfo=timezone.utc)
DUE = T0 + timedelta(hours=24)


def end(run, record=None, rest="", now=T0):
    return run_now.end_of_run(run, record, rest, now=now, deadline_at=DUE)


def done(text):
    return {"status": "completed", "detail": {"finding_text": text}}


def test_an_end_is_only_what_the_record_shows():
    assert end({"status": "running"}) is None and end(None) is None
    assert end({"status": "completed"}, done("It is the fan.")).state == "done"
    assert end(None, done("It is the fan.")).state == "done", "the durable row is gone, and its record is not"
    failed = end({"status": "failed"}, {"status": "failed", "detail": {"error": "no final frame"}})
    assert failed.state == "did_not_work" and "no final frame" in failed.reason
    assert end({"status": "cancelled"}).state == "stopped"
    assert end(None, now=DUE + timedelta(hours=2)).state == "lost"
    need = end({"status": "completed"}, done("I looked.\nNEEDS_JUNIPER: a cable"))
    assert (need.state, need.ask) == ("needs_juniper", "a cable")


def test_a_finished_run_with_no_text_yet_waits_and_is_never_a_failure():
    assert end({"status": "completed"}) is None
    assert end({"status": "completed"}, now=DUE + timedelta(hours=2)).state == "done"


def test_a_long_reply_is_judged_by_the_part_the_record_does_not_hold():
    long = "x" * (run_now.KEPT_REPLY_CHARS - 20) + "\nNEEDS_JUNIPER: half a"
    assert end({"status": "completed"}, done(long), rest=" line\nand more").ask == "half a line"
    assert end({"status": "completed"}, done(long), rest=" line\nNEEDS_JUNIPER: a cable").ask == "a cable"
    whole = "I looked.\n" + "x" * run_now.KEPT_REPLY_CHARS + "\nNEEDS_JUNIPER: a cable"
    for at in range(run_now.KEPT_REPLY_CHARS + 10, len(whole) + 1):   # wherever the cut falls: in the mark, in the need, or right before the line
        assert end({"status": "completed"}, done(whole[:at]), rest=whole[at:]).ask == "a cable", whole[at:]
    assert end({"status": "completed"}, done("NEEDS_JUNIPER: old\n" + "x" * run_now.KEPT_REPLY_CHARS), rest=" y").state == "done"
    assert end({"status": "completed"}, done(long), rest=None) is None
    assert end({"status": "completed"}, done(long), rest=None, now=DUE + timedelta(hours=2)).state == "done"


def test_what_the_run_record_keeps_is_the_length_this_module_thinks():
    from pathlib import Path

    graph = (Path(__file__).resolve().parents[3] / "services/orion-durable-runs/app/graph.py").read_text()
    assert f"FINDING_TEXT_CAP = {run_now.KEPT_REPLY_CHARS}\n" in graph


def test_an_unknown_hold_is_named_and_not_hidden():
    assert "new_hold" in run_now.hold_words("new_hold") and "_" not in run_now.hold_words("host_resting")


def view(started=0, **kw):
    return run_now.RunNowView(info=PrimeGateCuriosityV1(enabled=True, per_day=2, started_today=started, **kw))


def test_the_frame_says_what_is_left_and_what_would_hold_it():
    lines = " ".join(run_now.frame_lines(view(), questions={}, other_open=False))
    assert "2 of 2 left today" in lines and "would wait" not in lines
    lines = " ".join(run_now.frame_lines(view(5), questions={}, other_open=False))
    assert "0 of 2 left today" in lines and "tomorrow" in lines
    lines = " ".join(run_now.frame_lines(view(hold="Orion is tired"), questions={}, other_open=True))
    assert "still open" in lines and "tired" not in lines


def test_no_count_while_a_question_is_open_so_the_frame_never_shows_which_one_was_held_back():
    for started in (0, 1, 2):
        assert run_now.frame_lines(view(started), questions={}, other_open=True) == run_now.frame_lines(view(), questions={}, other_open=True)
    waits = run_now.RunNowView(info=view(1).info, waiting={"f1": "Orion is tired"})
    lines = " ".join(run_now.frame_lines(waits, questions={"f1": "Q?"}, other_open=False))
    assert "left today" not in lines and "Orion is tired" in lines and "still queue" in lines
    assert "still queue" not in " ".join(run_now.frame_lines(waits, questions={"f1": "Q?"}, other_open=True))


def test_not_read_is_closed():
    assert "Hub could not say" in run_now.RunNowView(error="timed out").closed and view().closed is None


def test_hubs_list_updates_the_open_asks_drops_the_settled_and_brings_back_the_forgotten():
    st = run_now.PrimeRunNowStateV1(asks=[run_now.PrimeRunNowAskV1(focus_id="f1", gate_id="act_000001"), run_now.PrimeRunNowAskV1(focus_id="f2", gate_id="act_000002")])
    info = PrimeGateCuriosityV1(enabled=True, per_day=2, started_today=1, asks=[
        PrimeGateRunNowAskV1(gate_id="act_000001", focus_id="f1", state="starting", run_id="r1"),
        PrimeGateRunNowAskV1(gate_id="act_000003", focus_id="f3", state="waiting", reason="x"),
        PrimeGateRunNowAskV1(gate_id="act_000009", focus_id="f9", state="done")])
    out = {a.focus_id: a for a in run_now.fold(st, info, frozenset({"f1", "f3"})).asks}
    assert set(out) == {"f1", "f3"} and out["f1"].run_id == "r1" and not out["f1"].waits and out["f3"].waits and out["f3"].stored


@pytest.mark.parametrize("carried, prime, told", [(True, True, True), (False, True, False)])
def test_only_a_run_prime_asked_for_is_told_how_to_ask_for_juniper(carried, prime, told):
    focus = SimpleNamespace(question="Q?", why="w", origin="self", chat_correlation_id="prime:t1", refs=[], focus_id="f", created_at=T0,
                            offered_at=T0, expires_at=T0 if carried else T0 + timedelta(hours=48), status="taken")
    assert CarriedQuestion(question="Q?", why="w", correlation_id="prime:t1")
    assert (ENDING_INSTRUCTION in "\n".join(format_focus_section(focus))) is told


def test_the_new_shapes_are_registered():
    for name in ("PrimeGateCuriosityV1", "PrimeGateQuestionV1", "PrimeGateRunNowAskV1"):
        assert resolve(name).__name__ == name
