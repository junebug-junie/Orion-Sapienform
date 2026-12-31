"""An explorer's pick may hold what Juniper said in a chat (EXPLORER_WORDS_ENABLED, issue #5717). cortex-exec writes the first characters of every
rendered prompt to its log (``grounding_snapshot ... text_head=``). So the fixed instructions of explore_next_step.j2 must come first.

The step runs as in production: the plan that cortex-orch builds from the verb's YAML and template, through ``call_step_services``."""
import asyncio
import logging
from unittest.mock import AsyncMock, MagicMock, patch
from uuid import uuid4

import pytest

from app.executor import call_step_services
from orion.cognition.plan_loader import build_plan_for_verb
from orion.core.bus.bus_schemas import ChatResponsePayload, ServiceRef

START, FIRST, SECOND = "zebra said at the start", "walrus said in the first", "ostrich said in the second"
# As services/orion-durable-runs/app/exploration_pick.py and runner.verb_payload send it.
CTX = {"mode": "brain", "verb": "explore_next_step", "raw_user_text": "explore_next_step", "llm_route": "quick_background",
       "messages": [{"role": "user", "content": "explore_next_step"}],
       "metadata": {"start": {"kind": "chat turn", "label": START},
                    "options": [{"kind": "memory", "label": FIRST}, {"kind": "chat turn", "label": SECOND}]}}


def run(caplog, template=None):
    """What the model was sent, and every line cortex-exec logged."""
    [step] = build_plan_for_verb("explore_next_step").steps
    if template:
        step.prompt_template = template(step.prompt_template)
    with caplog.at_level(logging.DEBUG), patch("app.executor.LLMGatewayClient.chat", new=AsyncMock(
            return_value=ChatResponsePayload(content='{"choice": 1}'))) as chat:
        asyncio.run(call_step_services(bus=MagicMock(), source=ServiceRef(name="test"), step=step, ctx={**CTX}, correlation_id=str(uuid4())))
    return str(chat.await_args.kwargs["req"].messages), [r.getMessage() for r in caplog.records]


def test_no_word_of_a_record_reaches_the_log(caplog):
    sent, lines = run(caplog)
    assert all(words in sent for words in (START, FIRST, SECOND))
    [head] = [x for x in lines if "grounding_snapshot" in x and "text_source=rendered_prompt" in x]
    assert "text_head='A search is following stored links" in head
    assert not [x for x in lines if any(words.split()[0] in x for words in (START, FIRST, SECOND))]


@pytest.mark.parametrize("early", ["{{ metadata.start.label }}\n", "x" * 190 + "{{ metadata.start.label }}\n"])
def test_this_test_would_see_a_template_with_the_words_first(caplog, early):
    _, lines = run(caplog, lambda template: early + template)
    assert any("zebra" in x for x in lines if "grounding_snapshot" in x)
