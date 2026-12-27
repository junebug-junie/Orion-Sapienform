"""A pursuit's turn is shown Orion's now and its cites are recorded as the organ pursuit's (app/pursuit_now.py). No network: a fake client."""

from __future__ import annotations

import asyncio
from types import SimpleNamespace

from app.pursuit_now import PursuitNow, citing_ref, render
from app.pursuit_turns import Begun, PursuitTurnRunner
from app.run_acts import FAMILIES
from orion.grammar.acts import stable_act_id
from orion.schemas.durable_run import CuriosityTurnRequestV1, CuriosityTurnResultV1
from orion.schemas.orion_pursuit import PURSUIT_TRAIL_PLACEHOLDER

RUN = "pursuit-0123456789ab-1"
NOW = {"schema_version": "temporal_self.now.v1", "reader_organ": "pursuit", "shown_id": "shown1", "as_of": "2026-12-26T12:00:00Z", "since": "2026-12-26T10:00:00Z",
       "items": [{"event_id": "e1", "organ": "reading", "source_kind": "reading_turn", "occurred_at": "2026-12-26T11:00:00Z", "label": "read about ponds"}]}


class Client:
    def __init__(self, now=NOW, status=200):
        self.now, self.status, self.asked, self.posted = now, status, [], []

    def __call__(self):
        return self

    async def __aenter__(self):
        return self

    async def __aexit__(self, *_):
        return None

    async def get(self, url, params):
        self.asked.append((url, params))
        return SimpleNamespace(status_code=self.status, json=lambda: self.now)

    async def post(self, url, json):
        self.posted.append(json)
        return SimpleNamespace(status_code=200, json=lambda: {"uses": json["cites"]})


def turn(client, *, ok=True, text="done"):
    """One turn through the runner. Returns the prompt it was sent."""
    sent = []

    async def begin(run_id, turn_id):
        return Begun("go", pursuit_id="pursuit_0123456789ab", text="THE TRAIL")

    async def run_turn(req):
        sent.append(req.prompt)
        return CuriosityTurnResultV1(run_id=req.run_id, correlation_id=req.correlation_id, ok=ok, text=text if ok else "", error=None if ok else "timeout")

    run = PursuitTurnRunner(lambda: SimpleNamespace(begin=begin), run_turn, PursuitNow(base_url="http://self", client_factory=client))
    asyncio.run(run(CuriosityTurnRequestV1(run_id=RUN, correlation_id="s1", prompt=PURSUIT_TRAIL_PLACEHOLDER, timeout_sec=600)))
    return sent[0]


def test_the_turn_is_shown_the_now_below_its_trail_and_its_cite_is_the_pursuits_own():
    client = Client()
    prompt = turn(client, text="I went on. [experience:e1]")
    assert prompt.startswith("THE TRAIL\n\n") and "- [experience:e1] reading, 2026-12-26 11:00Z: read about ponds" in prompt
    [(url, params)] = client.asked
    assert url == "http://self/temporal-self/now" and params == {"organ": "pursuit", "run_ref": citing_ref(RUN)}
    family = FAMILIES["pursuit"]
    assert client.posted == [{"shown_id": "shown1", "citing_ref": citing_ref(RUN), "cites": ["e1"],
                              "citing_act_id": stable_act_id(family.actor, family.verb, RUN)}]


def test_a_turn_that_used_nothing_closes_its_read_and_one_that_never_answered_does_not():
    client = Client()
    turn(client, text="I went on.")
    assert client.posted[0]["cites"] == []
    client = Client()
    turn(client, ok=False)
    assert client.posted == []


def test_a_now_that_cannot_be_read_never_stops_the_turn():
    client = Client(status=503)
    assert turn(client) == "THE TRAIL" and client.posted == []
    assert render(None) == ""
