"""orion/fcc/turn_end_review_kev.py: the Kev turn_end question, its typed input and answer, one call."""
from __future__ import annotations

import re
from pathlib import Path

import pytest
import requests
from pydantic import ValidationError

from orion.fcc import turn_end_review_kev as k
from orion.fcc.turn_end_review_kev import TurnEndReviewInputV1, ask_kev, build_kev_request


class _Resp:
    def __init__(self, payload, status=200):
        self._payload = payload
        self.status_code = status

    def json(self):
        if isinstance(self._payload, Exception):
            raise self._payload
        return self._payload


def _answer(choice="done", **extra):
    return {"answers": {"turn_end": {"type": "choice", "choice": choice, "confidence": 0.8,
                                     "probabilities": {"done": 0.8, "unfinished": 0.1, "needs_review": 0.1},
                                     **extra}},
            "usage": {"input_tokens": 77, "output_tokens": 60}}


def _clock(*ticks):
    it = iter(ticks)
    return lambda: next(it)


def _review():
    return TurnEndReviewInputV1.from_texts("fix the typo", "Fixed it. Now I'll open the PR.")


def test_question_set_is_its_own_and_not_the_substrate_one():
    # Read as text: importing the substrate module pulls attention schemas this job does not need.
    src = (Path(__file__).resolve().parents[3] / "orion/substrate/system_one_appraisal.py").read_text()
    substrate_id = re.search(r'^QUESTION_SET_ID = "([^"]+)"', src, re.M).group(1)
    assert k.QUESTION_SET_ID == "orion.turn_end.review.v1"
    assert k.QUESTION_SET_ID != substrate_id
    assert f'"{k.QUESTION_ID}"' not in src
    assert set(k.CRITERIA) == {"done", "unfinished", "needs_review"}


def test_juniper_keeps_her_start_and_orion_keeps_the_end():
    juniper = "A" * 1000 + "B" * 1000
    orion = "x" * 2000 + " Now I'll make the charter edits."
    r = TurnEndReviewInputV1.from_texts(juniper, orion)
    assert r.juniper_message == juniper[:1500]
    assert len(r.orion_last_message) == 1500
    assert r.orion_last_message.endswith("Now I'll make the charter edits.")  # the promise survives the cut


def test_input_is_closed_and_bounded():
    with pytest.raises(ValidationError):
        TurnEndReviewInputV1(juniper_message="a", orion_last_message="b", extra_field=1)
    with pytest.raises(ValidationError):
        TurnEndReviewInputV1(juniper_message="a" * 1501, orion_last_message="b")
    with pytest.raises(ValidationError):
        TurnEndReviewInputV1(juniper_message="a", orion_last_message="b", files_changed_this_turn=-1)


def test_layouts_put_the_chat_text_in_one_place_only():
    r = _review()
    inst = build_kev_request(r, layout="instructions")
    q = inst["questions"]["turn_end"]
    assert "fix the typo" in q["instructions"] and "Now I'll open the PR." in q["instructions"]
    assert "juniper_message" not in inst["state"] and "orion_last_message" not in inst["state"]
    state = build_kev_request(r, layout="state")
    assert state["state"]["juniper_message"] == "fix the typo"
    assert "fix the typo" not in state["questions"]["turn_end"]["instructions"]
    for body in (inst, state):
        assert body["questions"]["turn_end"]["type"] == "choice"
        assert body["questions"]["turn_end"]["criteria"] == k.CRITERIA


def test_request_is_built_only_from_the_typed_input():
    with pytest.raises(TypeError):
        build_kev_request({"juniper_message": "a", "orion_last_message": "b"}, layout="state")
    with pytest.raises(ValueError):
        build_kev_request(_review(), layout="sideways")


@pytest.mark.parametrize("base,url", [
    ("http://kev:8009", "http://kev:8009/v1/systemone"),
    ("http://kev:8009/", "http://kev:8009/v1/systemone"),
    ("http://kev:8009/v1", "http://kev:8009/v1/systemone"),
    ("http://kev:8009/v1/systemone", "http://kev:8009/v1/systemone"),
])
def test_endpoint(base, url):
    assert k.kev_endpoint(base) == url


def test_a_good_answer_is_judged():
    seen = {}

    def post(url, json, headers, timeout):
        seen.update(url=url, json=json, timeout=timeout)
        return _Resp(_answer("unfinished"))

    v = ask_kev(_review(), base_url="http://kev:8009", layout="state", timeout_sec=2.0,
                post=post, clock=_clock(1.0, 1.25))
    assert v.judged and v.choice == "unfinished" and v.kev_error is None
    assert v.kev_ms == 250.0 and v.input_tokens == 77 and v.probabilities["done"] == 0.8
    assert seen["url"] == "http://kev:8009/v1/systemone"
    connect, read = seen["timeout"]
    assert connect + read == pytest.approx(2.0) and connect <= 0.5   # one 2 s budget, not 2 s each


@pytest.mark.parametrize("payload", [
    _answer("maybe"),                                   # a label outside the three
    {"answers": {"turn_end": {"type": "choice"}}},      # no label
    {"answers": {"other": {}}},                         # no turn_end answer
    {"answers": {"turn_end": {"type": "score", "choice": "done"}}},
    _answer("done", surprise=1),                        # extra field
    ValueError("not json"),
])
def test_off_contract_answers_are_not_judged(payload):
    v = ask_kev(_review(), base_url="http://kev", layout="state",
                post=lambda *a, **kw: _Resp(payload), clock=_clock(0.0, 0.1))
    assert not v.judged and v.choice is None and v.kev_error == "off_contract"


@pytest.mark.parametrize("exc,error", [
    (requests.Timeout("slow"), "timeout"),
    (requests.ConnectionError("down"), "transport"),
])
def test_kev_down_or_slow_is_not_judged(exc, error):
    def post(*a, **kw):
        raise exc

    v = ask_kev(_review(), base_url="http://kev", layout="state", post=post, clock=_clock(0.0, 2.0))
    assert not v.judged and v.kev_error == error and v.kev_ms == 2000.0


def test_non_finite_token_count_does_not_raise():
    payload = _answer("done")
    payload["usage"]["input_tokens"] = float("nan")
    v = ask_kev(_review(), base_url="http://kev", layout="state",
                post=lambda *a, **kw: _Resp(payload), clock=_clock(0.0, 0.1))
    assert v.judged and v.input_tokens is None


def test_http_error_is_not_judged():
    v = ask_kev(_review(), base_url="http://kev", layout="state",
                post=lambda *a, **kw: _Resp({}, status=503), clock=_clock(0.0, 0.1))
    assert not v.judged and v.kev_error == "http_error"
