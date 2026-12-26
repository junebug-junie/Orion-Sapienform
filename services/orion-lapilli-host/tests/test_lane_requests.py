"""Every bus and HTTP request that can land on hecate's lent lane is one Lapilli takes, and each caller can read the answer.
No GPU, no bus, no engine source: evals/lane_requests.py runs the callers' own code, lapilli_rules.py holds the engine's rules."""
from __future__ import annotations

import copy
import functools
import importlib.util
import os
import json
import sys
from pathlib import Path

import pytest

SERVICE = Path(__file__).resolve().parents[1]
ROOT = SERVICE.parents[1]

NAMES = """
stance_react stance_react_with_self_prediction harness_finalize_reflect harness_finalize_reflect_deep_thinking orion_response_repair
repair_pressure_probe mind_semantic_synthesis mind_frontier_judge mind_frontier_judge_thinking mind_stance_handoff github_compactor_digest_v1
chat_history_compactor_digest_v1 curiosity_compaction_topics curiosity_compaction_overall explore_pick frozen_evidence_judge curiosity_hop_reading
reverie_question visual_context_interpret journal.compose concept_induction_journal memory_graph_suggest chat_quick log_orion_metacognition
topic_foundry_extract memory_turn_classify town_forecast aitown_npc_talk aitown_scene_writer recall_query_rewrite dream_recombine
memory_card_annotation auto_depth_router curiosity_register_judge retro_goal memory_concept_relation vision_council
""".split()

# JSON callers whose request does not ask for JSON, so nothing holds the reply to it: only the prompt's words do. This list may
# shrink, never grow.
WORDS_ONLY = {
    "aitown_scene_writer",        # TypeScript in the town's own server
    "curiosity_register_judge"}   # orion/curiosity/register.py allows one model by name and refuses this lane's anyway

# Requests that never say whether to think, so the model does. Only one, on purpose.
THINKING_UNSET = {"mind_frontier_judge_thinking"}

# Callers that take half a JSON answer as a whole one: draft_from_cortex_result reads the fields it can find
# (orion/journaler/worker.py _coerce_loose_journal_draft), so a journal body cut at max_tokens is stored cut. May shrink, never grow.
TAKES_HALF = {"journal.compose", "concept_induction_journal"}


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module   # dataclasses look their module up
    spec.loader.exec_module(module)
    return module


rules = _load("lapilli_rules_under_test", SERVICE / "tests/lapilli_rules.py")
lane = _load("lapilli_lane_requests", SERVICE / "evals/lane_requests.py")


@functools.cache
def _build_once():
    skipped: list[str] = []
    try:
        return {c.name: c for c in lane.build_cases(skipped)}, skipped, None
    except Exception as exc:  # noqa: BLE001 -- kept, so one broken caller is not rebuilt for every test
        return {}, skipped, exc


def _built():
    cases, skipped, error = _build_once()
    if error is not None:
        raise error
    return cases, skipped


def case(name: str):
    cases, skipped = _built()
    if name not in cases:
        if skipped:
            # In CI a caller that cannot be imported is a failure, not a skip.
            (pytest.fail if os.environ.get("CI") else pytest.skip)(f"a caller's service needs a package this Python lacks: {'; '.join(skipped)}")
        pytest.fail(f"{name} was not built")
    return cases[name]


def test_the_name_list_is_the_built_list():
    cases, skipped = _built()
    assert set(cases) <= set(NAMES)
    if not skipped or os.environ.get("CI"):
        assert set(cases) == set(NAMES)


@pytest.mark.parametrize("name", NAMES)
def test_lapilli_takes_the_payload(name):
    assert rules.problems(case(name).payload) == []


@pytest.mark.parametrize("name", NAMES)
def test_the_callers_own_parser_takes_a_good_reply_and_refuses_an_empty_one(name):
    c = case(name)
    assert c.check(c.good, c.good_raw) == []
    assert c.check(""), "an empty reply reads as fine"


@pytest.mark.parametrize("name", NAMES)
def test_a_json_reply_cut_in_half_is_not_taken_as_whole_or_is_a_known_gap(name):
    c = case(name)
    if not c.json_reply:
        pytest.skip("prose")
    cut = c.good[: len(c.good) // 2]
    assert (c.check(cut, lane.reply_of(cut, finish="length")) == []) == (name in TAKES_HALF)


@pytest.mark.parametrize("name", NAMES)
def test_the_payload_says_json_and_thinking_or_is_a_known_gap(name):
    c = case(name)
    if c.json_reply:
        assert ("response_format" not in c.payload) == (name in WORDS_ONLY)
    said = isinstance((c.payload.get("chat_template_kwargs") or {}).get("enable_thinking"), bool)
    assert said == (name not in THINKING_UNSET)


@pytest.mark.parametrize("name", NAMES)
def test_every_payload_has_its_own_cap(name):
    # vLLM's launch caps a reply with no max_tokens at 32768. Lapilli gives it the rest of the 262144 context, on one slot.
    assert 0 < case(name).payload["max_tokens"] <= 32768


def test_hop_readings_get_the_room_the_supervisor_asks_for():
    from orion.curiosity.supervisor import DEFAULT_MAX_TOKENS
    assert case("curiosity_hop_reading").payload["max_tokens"] == DEFAULT_MAX_TOKENS == 6000


@pytest.mark.parametrize("name", [n for n in NAMES if n in {"repair_pressure_probe", "memory_turn_classify", "mind_semantic_synthesis"}])
def test_token_scores_are_asked_for(name):
    assert case(name).payload["logprobs"] is True and case(name).payload["top_logprobs"] >= 5


def test_the_http_door_adds_the_fast_defaults_on_every_engine():
    """http_payload() adds them to the AI Town bodies because this line does."""
    source = (ROOT / "services/orion-llm-gateway/app/passthrough_proxy.py").read_text(encoding="utf-8")
    assert "if spec.work_class in GPU3_WORK_CLASSES and not anthropic:" in source


def test_the_schema_reaches_lapilli_whole():
    c = case("harness_finalize_reflect")
    from orion.harness.finalize import finalize_reflect_json_schema, promise_ledger_enabled
    sent = c.payload["response_format"]["json_schema"]
    assert sent["schema"] == finalize_reflect_json_schema(promise_ledger_enabled()) and sent["strict"] is True


GOOD = {"model": "m", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 8, "logprobs": True, "top_logprobs": 5, "stop": ["a"],
        "chat_template_kwargs": {"enable_thinking": False}, "response_format": {"type": "json_schema", "json_schema": {
            "name": "N", "strict": True, "schema": {"type": "object", "properties": {"a": {"$ref": "#/$defs/A"}}, "$defs": {"A": {"type": "string"}}}}}}


@pytest.mark.parametrize("change", [
    {"model": ""}, {"top_p": 0}, {"temperature": -1}, {"temperature": "0.7"}, {"max_tokens": 8.0}, {"max_tokens": True}, {"n": 2}, {"stop": list("abcde")},
    {"stop": [1]}, {"top_logprobs": 21}, {"logprobs": None}, {"logprobs": 5}, {"messages": []}, {"messages": [{"role": "user", "content": None}]},
    {"messages": [{"role": "user", "content": "a"}, {"role": "assistant", "content": "b"}]}, {"chat_template_kwargs": "no"},
    {"chat_template_kwargs": {"enable_thinking": None}}, {"reasoning_effort": "huge"}, {"cache_prompt": True}, {"response_format": {"type": "grammar"}},
    {"response_format": {"type": "json_object", "schema": {}}}, {"response_format": {"type": "json_schema", "json_schema": {"schema": {"type": "object"}}}},
    {"response_format": {"type": "json_schema", "json_schema": {"name": "N", "schema": {"type": "array"}}}},
    {"response_format": {"type": "json_schema", "json_schema": {"name": "N", "schema": {"type": "object", "x": {"$ref": "http://x/y"}}}}},
    {"response_format": {"type": "json_schema", "json_schema": {"name": "N", "schema": {"type": "object", "x": [{"$ref": "#/$defs/B"}]}}}},
], ids=lambda c: json.dumps(c)[:60])
def test_each_rule_catches_its_fault(change):
    assert rules.problems(GOOD) == []
    assert rules.problems({**copy.deepcopy(GOOD), **change})
