"""The `withdraw_self_answer` introspect tool: arguments, transport, registry, brief line."""
from __future__ import annotations

import asyncio
from datetime import datetime, timezone
from pathlib import Path

import pytest
import yaml
from pydantic import ValidationError

from orion.introspect.brief import WITHDRAW_SELF_ANSWER, introspect_brief_lines
from orion.introspect.tests.test_introspect_tools import BINDING, DreamBus
from orion.introspect.tools import IntrospectTools, IntrospectUnknownError
from orion.introspect.transport import REQUEST_KIND, RESULT_PREFIX, WITHDRAW_SELF_ANSWER_REQUEST_CHANNEL
from orion.schemas.introspect import IntrospectRequestV1, IntrospectResultV1, WithdrawSelfAnswerArguments

NOW = datetime(2027, 2, 4, 12, 0, tzinfo=timezone.utc)
REPO = Path(__file__).resolve().parents[3]
VALID = {"entry_id": "self-definition:0123456789ab", "reason": "It no longer fits."}


def _reply(**kw):
    fields = {"ok": True, "total_available": 0} if not kw else kw
    return IntrospectResultV1(operation="withdraw_self_answer", as_of=NOW, **fields).model_dump(mode="json")


def _invoke(bus, args):
    return asyncio.run(IntrospectTools(bus, BINDING).invoke("withdraw_self_answer", args))


@pytest.mark.parametrize("fields", [
    {"entry_id": ""}, {"entry_id": "a b"}, {"entry_id": "x'; DROP TABLE"}, {"reason": "  "}, {"reason": "r" * 1001}, {"content": "new words"}])
def test_bad_arguments_never_reach_the_bus(fields) -> None:
    bus = DreamBus(_reply())
    with pytest.raises(ValidationError):
        _invoke(bus, {**VALID, **fields})
    assert bus.sent == []


def test_it_asks_hub_on_its_own_channel() -> None:
    bus = DreamBus(_reply())
    assert _invoke(bus, {**VALID, "reason": "  It no longer fits.  "})["ok"] is True
    [(channel, envelope, reply_channel, _timeout)] = bus.sent
    assert channel == WITHDRAW_SELF_ANSWER_REQUEST_CHANNEL and envelope.kind == REQUEST_KIND
    assert reply_channel == f"{RESULT_PREFIX}{envelope.correlation_id}"
    request = IntrospectRequestV1.model_validate(envelope.payload)
    assert (request.operation, request.args) == ("withdraw_self_answer", VALID)


def test_a_refusal_says_not_taken_back_and_silence_says_unknown() -> None:
    with pytest.raises(IntrospectUnknownError, match=r"not taken back \(unknown entry_id"):
        _invoke(DreamBus(_reply(ok=False, error="unknown entry_id x (not found)")), VALID)
    with pytest.raises(IntrospectUnknownError, match="answer unknown"):
        _invoke(DreamBus(_reply(ok=False, error="withdraw_self_answer_unavailable; answer unknown")), VALID)
    with pytest.raises(IntrospectUnknownError, match="answer unknown"):
        _invoke(DreamBus(_reply(), raise_exc=TimeoutError()), VALID)


def test_registry_channel_and_skew_writer_know_it() -> None:
    from orion.schema_skew_discovery import DECLARED_WRITERS
    from orion.schemas.registry import resolve

    assert resolve("WithdrawSelfAnswerArguments") is WithdrawSelfAnswerArguments
    assert "orion.schemas.introspect:WithdrawSelfAnswerArguments" in DECLARED_WRITERS
    channels = {c["name"]: c for c in yaml.safe_load((REPO / "orion/bus/channels.yaml").read_text())["channels"]}
    channel = channels[WITHDRAW_SELF_ANSWER_REQUEST_CHANNEL]
    assert channel["consumer_services"] == ["orion-hub"] and channel["single_consumer"] is True


def test_orion_is_told_the_tool_exists_and_what_it_does() -> None:
    assert WITHDRAW_SELF_ANSWER in " ".join(introspect_brief_lines(BINDING))
    text = next(s for s in IntrospectTools(DreamBus(_reply()), BINDING).tool_specs() if s.name == "withdraw_self_answer").description
    assert "Its words stay in your record" in text and "cannot be undone" in text
