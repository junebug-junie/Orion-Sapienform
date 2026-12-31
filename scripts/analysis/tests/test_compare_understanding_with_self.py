"""The 9b comparison: what each arm is counted for, the words of the time, and pairs nobody can tell apart by their place."""
from __future__ import annotations

import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import compare_understanding_with_self as m  # noqa: E402

T0 = datetime(2026, 12, 1, tzinfo=timezone.utc)


def answer(*texts, before=(), refused=None):
    claims = [{"claim_text": t, "citations": [{"event_id": "e1", "occurred_at": "2026-12-01", "label": "the lamp\nfell"}], "expects": None} for t in (*before, *texts)]
    return {"picture": claims, "before": list(before), "outcome": "version", "dropped": [], "refused_new": refused or {}, "prompt_chars": 10, "latency_ms": 5}


def moment(i, without, again, self_, **extra):
    return {"as_of": (T0 + timedelta(days=i)).isoformat(), "without": answer(without, before=["kept one"]), "again": answer(again), "self": answer(self_), **extra}


def test_the_words_are_those_of_the_time():
    rows = [{"entry_id": f"w{i}", "content": "x", "created_at": T0 + timedelta(days=i), "is_now": i == 1} for i in range(4)]
    assert m.self_at(T0, rows, [], []) is None
    assert m.self_at(T0 + timedelta(hours=1), rows, [], []).definition["entry_id"] == "w0"
    assert m.self_at(T0 + timedelta(days=9), rows, rows[:2], [{"event_id": "e1", "words": "a want"}]).refs() == {"definition": "w1", "juniper": "w1", "wants": ["e1"], "unread": []}


def test_kept_claims_are_not_counted_and_likeness_is_measured_beside_a_second_try():
    got = m.summary([moment(0, "the lamp broke again", "the lamp broke again", "my door is dark tonight",
                            verdicts={"self|0": "supported", "without|0": "not_supported"})])
    assert got["without"]["new_claims_passed"] == 1 and got["self"]["supported_share"] == 1.0 and got["again"]["supported_share"] is None
    assert got["likeness"] == {"moments": 1, "without_and_again": 1.0, "without_and_self": 0.0, "self_is_further_off": 1}


def test_the_judge_sees_no_arm_and_only_new_claims():
    sheet = m.sheet_for(moment(0, "one", "two", "three"), {"e1": "what happened"})
    assert sorted(p.claim_id for p in sheet.pairs) == ["again|0", "self|0", "without|0"]
    prompt = m.build_grade_prompt(sheet)
    assert "kept one" not in prompt and "self|" not in prompt and "without" not in prompt


def test_a_retelling_is_counted_unless_the_events_say_it():
    mine = ["I keep the workshop open at night because someone might need the light on."]
    told = {"claim_text": "Someone could need the workshop light at night."}
    assert m.retells(told, mine, ["the lamp broke"]) and not m.retells(told, mine, ["someone may need the workshop light at night"])
    assert not m.retells({"claim_text": "The broken lamp cost Juniper an evening of work."}, mine, ["the lamp broke"])


def test_blind_pairs_hide_the_arm_and_skip_what_is_the_same():
    moments = [moment(i, f"plain {i}", "x", f"mine {i}") for i in range(40)] + [moment(50, "same", "x", "same")]
    page, key = m.blind_pairs(moments, 40, "seed")
    assert len(key) == 40 and "self" not in page and "without" not in page and "same" not in page.split("## 1.")[1]
    assert page.count("> the lamp fell") == 40  # what happened stands above both, once
    first = sum(v.startswith("A=self") for v in key.values())
    assert 8 < first < 32


def test_the_checks_are_run_over_what_is_stored_before_anything_is_switched_on():
    mine = "I keep the workshop open at night because someone might need the light on"
    me = m.SelfContext(definition={"entry_id": "a", "content": mine + ". I miss Wendeline."})

    def event(name, kind, label, **payload):
        return {"event_id": name, "source_kind": kind, "label": label, "verdict": None, "payload_json": payload}

    events = {e["event_id"]: e for e in (event("t", "prime_thought", mine), event("c", "chat_turn", None, speaker="juniper"), event("w", "prime_thought", "a cold night"))}

    def claim(text, *ids, at=T0):
        return {"claim_text": text, "expects": None, "ends_when": None, "concern_text": None, "citations_json": [{"event_id": i} for i in ids], "created_at": at}

    got = m.standing_pass(
        [claim("Tonight " + mine, "t"), claim("Tonight " + mine, "c"), claim("It was cold, and Wendeline knew", "w"), claim("early", "w", at=T0 - timedelta(days=9))],
        [{"reason": "resolved"}, {"reason": "contradicted", "event_ids": []}, {"reason": "resolved", "event_ids": ["e"]}, {"reason": "not_returned"}],
        lambda at: me if at >= T0 else None, events, {"c": {"prompt": "You said: " + mine, "response": "Yes."}})
    assert got == {"claims": 4, "no_words_then": 1, "from_self": 1, "copies_an_event_excuses": 1, "copies_only_an_echo_would_excuse": 1, "unsaid_name": 1,
                   "echo_kinds": {"prime_thought": 1}, "drops_by_the_model": 3, "drops_from_before_events_were_kept": 1, "drops_that_name_no_event": 1}
