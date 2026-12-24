"""Governor side of the turn-end review hook: the per-turn record and run_artifact.turn_end_review."""
from __future__ import annotations

import asyncio
import json
import time
from types import SimpleNamespace

from app import bus_listener as bl
from orion.fcc import turn_end_review_hook as h
from orion.schemas.harness_finalize import HarnessRunV1


def _run(corr="c-1", stop_reason=None):
    return HarnessRunV1(correlation_id=corr, final_text="hi", finalize_ran=True, step_count=1,
                        compliance_verdict="completed", grounding_status="grounded", stop_reason=stop_reason)


def _request(**kw):
    base = dict(correlation_id="c-1", workflow="chat", user_message="please fix the typo",
                inference_timeout_sec=600.0)
    return SimpleNamespace(**{**base, **kw})


def test_a_chat_turn_gets_a_full_record(monkeypatch):
    monkeypatch.setenv(h.MODE_ENV, "agent")
    asyncio.run(bl._write_turn_end_record(_request()))
    rec = h.TurnRecordV1.model_validate_json((h.state_dir() / "turn_end_review" / "c-1.json").read_text())
    assert rec.turn_kind == "chat" and rec.juniper_text == "please fix the typo"
    assert rec.budget_sec == 600.0 and rec.dirty_at_start == ["already-dirty.py"] and rec.shared_checkout


def test_a_retrys_record_holds_what_she_typed_not_orions_cut_text(monkeypatch):
    monkeypatch.setenv(h.MODE_ENV, "agent")
    asyncio.run(bl._write_turn_end_record(_request(user_message="I am sorry.\nplease fix the typo",
                                                   heard_message="please fix the typo")))
    rec = h.TurnRecordV1.model_validate_json((h.state_dir() / "turn_end_review" / "c-1.json").read_text())
    assert rec.juniper_text == "please fix the typo"


def test_other_kinds_get_a_record_without_juniper_text(monkeypatch):
    monkeypatch.setenv(h.MODE_ENV, "agent")
    asyncio.run(bl._write_turn_end_record(_request(workflow="world_pulse_read", user_message="page text")))
    rec = h.TurnRecordV1.model_validate_json((h.state_dir() / "turn_end_review" / "c-1.json").read_text())
    assert rec.turn_kind == "world_pulse_read" and rec.juniper_text == "" and rec.dirty_at_start is None


def test_her_whole_message_is_kept_with_the_review_off_too(monkeypatch):
    """The check on Orion's GitHub writes reads it, whatever the review does."""
    monkeypatch.setenv(h.MODE_ENV, "off")
    asyncio.run(bl._write_turn_end_record(_request(user_message="w " * 2000 + "end")))
    assert h.heard_this_turn({h.CORRELATION_ENV: "c-1"}).endswith("end")
    assert h.heard_this_turn({h.CORRELATION_ENV: "c-2"}) is None and h.heard_this_turn({}) == ""


def test_collect_puts_the_review_on_the_artifact_and_deletes_the_record(monkeypatch):
    monkeypatch.setenv(h.MODE_ENV, "agent")
    asyncio.run(bl._write_turn_end_record(_request()))
    h._append_line({"correlation_id": "c-1", "ts": time.time(), "action": "block", "arm": "B", "stop_index": 1,
                    "turn_kind": "chat", "reason_kind": "agent_review"}, h.state_dir())
    run = _run(stop_reason="fcc_timeout")
    asyncio.run(bl._collect_turn_end_review(run, key="c-1"))
    assert run.turn_end_review["outcome"] == "cut_after_block" and run.turn_end_review["arm"] == "B"
    assert not (h.state_dir() / "turn_end_review" / "c-1.json").exists()
    assert json.loads(json.dumps(run.model_dump(mode="json")))["turn_end_review"]["stops"] == 1


def test_a_turn_the_hook_never_saw_has_no_review():
    run = _run()
    asyncio.run(bl._collect_turn_end_review(run, key="c-1"))
    assert run.turn_end_review is None
