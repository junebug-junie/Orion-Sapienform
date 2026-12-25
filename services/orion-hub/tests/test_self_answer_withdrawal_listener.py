"""Hub's `withdraw_self_answer` responder: who it answers and what it says when it cannot. Its SQL and every reader's side
run against a real Postgres in test_self_now_sitting_pg.py."""
from __future__ import annotations

import asyncio
from uuid import uuid4

import pytest

import scripts.self_answer_withdrawal_listener as wl
from orion.core.bus.bus_schemas import BaseEnvelope, ServiceRef
from orion.introspect.transport import REQUEST_KIND, RESULT_KIND, RESULT_PREFIX
from orion.schemas.introspect import IntrospectResultV1, IntrospectToolBindingV1

CHAT = IntrospectToolBindingV1(
    invocation_context="unified_chat", parent_run_id="r", parent_trace_id="t", memory_allowed=False)
ARGS = {"entry_id": "self-definition:abc", "reason": "not mine"}


class _Bus:
    def __init__(self):
        self.published = []

    async def publish(self, channel, envelope):
        self.published.append((channel, envelope))


def _ask(args, *, reply_to=None, operation="withdraw_self_answer", kind=REQUEST_KIND, pool=None):
    listener = wl.SelfAnswerWithdrawalListener(pool_provider=lambda: pool, source_ref=ServiceRef(name="orion-hub"))
    listener.bus = _Bus()
    corr = uuid4()
    asyncio.run(listener.handle(BaseEnvelope(
        kind=kind, correlation_id=corr, source=ServiceRef(name="orion-harness-governor"), reply_to=reply_to or f"{RESULT_PREFIX}{corr}",
        payload={"operation": operation, "binding": CHAT.model_dump(mode="json"), "args": args})))
    return corr, listener.bus.published


def test_an_outage_says_unknown_never_taken_back() -> None:
    corr, [(channel, envelope)] = _ask(ARGS)
    result = IntrospectResultV1.model_validate(envelope.payload)
    assert channel == f"{RESULT_PREFIX}{corr}" and envelope.kind == RESULT_KIND
    assert (result.ok, result.error) == (False, wl.UNAVAILABLE)


@pytest.mark.parametrize("args, operation", [({"entry_id": "x"}, "withdraw_self_answer"), ({**ARGS, "content": "new"}, "withdraw_self_answer"),
                                             (ARGS, "record_correction")])
def test_a_bad_request_is_refused_before_any_write(args, operation) -> None:
    _, [(_, envelope)] = _ask(args, operation=operation)
    assert envelope.payload["error"].startswith("invalid withdraw_self_answer request")


def test_it_answers_only_its_own_reply_channel_and_kind() -> None:
    assert _ask(ARGS, reply_to="orion:somewhere:else")[1] == [] and _ask(ARGS, kind="other.v1")[1] == []


def test_the_write_touches_only_the_two_withdrawal_columns() -> None:
    changed = wl.WITHDRAW_SQL.split("SET", 1)[1].split("WHERE")[0]
    assert "".join(changed.split()) == "withdrawn_at=$2,withdrawn_reason=$3"
