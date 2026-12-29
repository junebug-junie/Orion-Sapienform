"""The walkway grade's memory digest is bounded where every reader of it looks (PR #6052).

Recall budgets the digest in words, so its characters are unbounded. The template prints it and
``_append_memory_digest`` adds the whole digest again when the prompt does not hold it, so a cut made in
the template alone would make the prompt longer.
"""
from __future__ import annotations

from types import SimpleNamespace

import pytest

import app.executor as ex
from orion.cognition.plan_loader import load_prompt_template
from orion.schemas.cortex.schemas import ExecutionStep

# 24,768 tokens of the smallest seat are left for the prompt after an 8,000 token reply, at a cautious 2.0.
MAX_PROMPT_CHARS = 49_536


def _ctx(kind: str, seed_chars: int, digest: str) -> dict:
    trigger = {"trigger_kind": kind, "source_kind": "scheduler", "source_ref": f"{kind}:walkway:2026-12-27",
               "summary": "Walkway grade for 2026-12-27: what I expected today and what happened.",
               "prompt_seed": "s" * seed_chars}
    return {"metadata": {"journal_trigger": trigger, "journal_mode": "digest"},
            "raw_user_text": trigger["summary"], "memory_digest": digest}


def _sent(ctx: dict) -> str:
    ex.bound_grade_digest(ctx)
    prompt = ex._render_prompt(load_prompt_template("journal_compose_prompt.j2"), ctx)
    return ex._append_memory_digest(prompt, ex.memory_digest_for_prompt(ctx))


@pytest.mark.parametrize("digest_chars", [2_612, 4_001, 20_000, 200_000])
def test_a_full_grade_seed_and_any_digest_fit_the_smallest_seat(digest_chars):
    prompt = _sent(_ctx("walkway_grade", 40_000, "d" * digest_chars))
    assert len(prompt) <= MAX_PROMPT_CHARS
    assert "# RELEVANT MEMORY" not in prompt
    assert (ex.GRADE_DIGEST_CUT_MARK in prompt) == (digest_chars > 4_000)


def test_the_largest_real_night_keeps_twice_its_largest_digest():
    digest = "Recent context: " + "d" * 5_200
    assert f"Memory digest: {digest}" in _sent(_ctx("walkway_grade", 37_300, digest))


def test_other_journal_kinds_and_other_turns_keep_the_whole_digest():
    ctx = _ctx("notify_summary", 40_000, "d" * 60_000)
    assert "Memory digest: " + "d" * 60_000 in _sent(ctx)
    for other in ({"memory_digest": "d" * 60_000}, {"memory_digest": "d" * 60_000, "metadata": None}):
        ex.bound_grade_digest(other)
        assert len(other["memory_digest"]) == 60_000


@pytest.mark.asyncio
async def test_the_step_sends_the_gateway_a_bounded_prompt(monkeypatch):
    """The real step path: bound, render, append, send."""
    sent = {}

    class _Client:
        def __init__(self, *_a, **_k):
            pass

        async def chat(self, *, req, **_k):
            sent["chars"] = sum(len(str(m.content or "")) for m in req.messages)
            return SimpleNamespace(model_dump=lambda mode="json": {"content": '{"mode":"digest","body":"ok"}', "raw": {}},
                                   meta=None, content='{"mode":"digest","body":"ok"}')

    monkeypatch.setattr(ex, "LLMGatewayClient", _Client)
    step = ExecutionStep(verb_name="journal.compose", step_name="draft_journal_entry", order=0,
                         services=["LLMGatewayService"],
                         prompt_template=load_prompt_template("journal_compose_prompt.j2"))
    ctx = {**_ctx("walkway_grade", 40_000, "d" * 60_000), "mode": "brain", "verb": "journal.compose"}
    await ex.call_step_services(SimpleNamespace(), source=ex.ServiceRef(name="x", version="0", node="n"),
                                step=step, ctx=ctx, correlation_id="c-bound")
    assert 40_000 < sent["chars"] <= MAX_PROMPT_CHARS + 500  # plus the short user message
