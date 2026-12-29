"""daydream_pictures: what Orion may ask, and what the tool sends (issue #5432)."""
import asyncio
from datetime import datetime, timezone

import pytest
from pydantic import ValidationError

from orion.introspect.tests.test_introspect_tools import BINDING, ReplyBus
from orion.introspect.tools import IntrospectTools, IntrospectUnknownError
from orion.schemas.introspect import DaydreamPicturesArguments

SHA = "ab" * 32


@pytest.mark.parametrize("args", [
    {"picture": SHA, "query": "orrery"},
    {"picture": SHA, "since": "2026-12-01T00:00:00Z"},
    {"show_juniper": True},
    {"show_juniper": True, "query": "orrery"},
    {"picture": "abc"},
    {"picture": "g" * 12},
    {"picture": SHA + "0"},
    {"picture": "%" * 12},
    {"query": "  "},
    {"since": "2026-12-01T00:00:00"},
    {"limit": 6},
    {"path": "/mnt/orion-fcc/a.png"},
    {"path": "a.png", "show_juniper": True},
    {"path": "/mnt/orion-fcc/a.png", "show_juniper": True, "picture": SHA},
    {"path": "/mnt/orion-fcc/a.png", "show_juniper": True, "query": "orrery"},
    {"picture": SHA, "kind": "dream"},
    {"show_juniper": True, "kind": "dream"},
    {"kind": "upload"},
])
def test_bad_arguments_are_refused(args):
    with pytest.raises(ValidationError):
        DaydreamPicturesArguments.model_validate(args)


def test_an_id_is_read_as_the_now_line_prints_it():
    assert DaydreamPicturesArguments(picture=" ABABABABABAB ").picture == "ab" * 6
    assert DaydreamPicturesArguments(query="orrery", since=datetime(2026, 12, 1, tzinfo=timezone.utc)).limit == 5


def test_no_answer_is_unknown_not_missing():
    bus = ReplyBus(raise_exc=TimeoutError("no reply"))
    with pytest.raises(IntrospectUnknownError, match="answer unknown"):
        asyncio.run(IntrospectTools(bus, BINDING).invoke("daydream_pictures", {"picture": SHA}))
    [(channel, envelope, _, _)] = bus.sent
    assert channel == "orion:introspect:daydream_pictures:request"
    assert envelope.payload["binding"]["parent_trace_id"] == BINDING.parent_trace_id
    assert envelope.payload["args"] == {"picture": SHA, "show_juniper": False, "limit": 5}
