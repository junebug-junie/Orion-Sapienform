"""Somebody Orion opened, on a day with many wants, reaches the prompt of the night's day dream through its now. Every name is invented.
No model dreams here."""
from __future__ import annotations

from datetime import date, datetime, timedelta, timezone

from app.dream_day_graph import build_prompt
from orion.integration.organs import load_organs
from orion.schemas.dream_day import DreamDayBriefV1, DreamDayMaterialV1, DreamDayNowItemV1
from orion.temporal_self.now import build_now
from orion.temporal_self.sources import orion_want, someone_moment

NOON = datetime(2027, 1, 5, 19, tzinfo=timezone.utc)
NIGHT = NOON + timedelta(hours=13)


def _row(e) -> dict:
    return {"event_id": e.event_id, "source_kind": e.source_kind, "occurred_at": e.occurred_at, "label": e.label, "verdict": e.verdict, "payload": e.payload,
            "related_refs": e.related_refs, "salience": None, "surprise_nats": None}


def test_the_day_dream_is_shown_somebody_orion_opened_among_thirty_wants():
    opened = _row(someone_moment({"event_id": "someoneev_0123456789ab", "person_id": "person-a", "action": "open", "because": "They asked what I would keep.",
                                  "at": NOON, "stored_at": NOON, "turn_corr": "turn-1", "name": "Quillon"}))
    wants = [_row(orion_want({"event_id": f"wantev_{n:012x}", "want_id": f"want_{n:012x}", "action": "spoke", "words": f"I want to read number {n}",
                              "status": "active", "at": NOON + timedelta(minutes=10 * n), "turn_corr": f"turn-{n}"})) for n in range(1, 31)]
    now = build_now([*wants, opened], "dream", since=NOON - timedelta(hours=6), as_of=NIGHT, shown_id="s", registry=load_organs())
    material = DreamDayMaterialV1(day=date(2027, 1, 5), window_start=NOON - timedelta(hours=12), window_end=NOON + timedelta(hours=12), gathered_at=NIGHT,
                                  now_shown_id="s", now_items=[DreamDayNowItemV1(event_id=i.event_id, organ=i.organ, label=i.label) for i in now.items])
    prompt = build_prompt(DreamDayBriefV1(dream_day="dream.day", day=date(2027, 1, 5), timeout_sec=900, llm_route="m"), material)
    assert f"- [experience:{opened['event_id']}] (wants) someone moment: I opened somebody (Quillon): They asked what I would keep." in prompt
