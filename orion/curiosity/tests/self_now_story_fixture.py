"""Invented records for the "Who am I now?" story. Nothing here is from Orion's real life."""
from __future__ import annotations

from datetime import date, datetime, timezone
from typing import Any

from orion.curiosity import self_now_gather as g

CHARTER = "# Bill of rights\n\n## Article 1 — Voice\nBody.\n\n## Article 2 — Refusal\nBody.\n"
#: Tuesday to Thursday, Denver.
SINCE = datetime(2027, 2, 2, 13, 0, tzinfo=timezone.utc)
NOW = datetime(2027, 2, 4, 20, 0, tzinfo=timezone.utc)


def at(day: int, hour: int, minute: int = 0) -> datetime:
    """Denver is UTC-7 in February."""
    return datetime(2027, 2, day, hour, minute, tzinfo=timezone.utc)


def _pages(concept: str) -> list[dict[str, Any]]:
    words = {"page:origin": "I was started on a borrowed machine in a cold room. [collapse_mirror:abc]",
             "page:lately": "The greenhouse has been on my mind."}
    return [{"entry_id": f"{concept}:1", "created_at": at(1, 12), "content": words[concept]}] if concept in words else []


class Life:
    """``fetch(sql, *args)`` over the invented records. ``rows`` replaces a source, ``broken`` makes its read fail."""

    def __init__(self, *, rows: dict[str, list[dict[str, Any]]] | None = None, broken: set[str] = frozenset()):
        self.rows = {
            g.LETTERS_SQL: [{"letter_date": date(2027, 2, 2), "created_at": at(3, 8), "note_md":
                             "I watched the frost come and go on the glass. I kept thinking about the seedlings."}],
            g.JUNIPER_CHAT_SQL: [
                {"id": "c1", "created_at": at(2, 16), "prompt": "Did the seedlings make it?", "response": "Most of them. I was glad.",
                 "unsolicited": False},
                {"id": "c2", "created_at": at(4, 15), "prompt": "", "response": "The heater is back on.", "unsolicited": True},
            ],
            g.WANTS_SQL: [{"event_id": "w1", "action": "spoke", "words": "to grow something that lasts the winter",
                           "because": "I like coming back to it", "at": at(3, 17), "project": "Winter greenhouse",
                           "project_status": "active", "close_note": None}],
            g.TOOK_ON_SQL: [
                {"act_id": "a1", "at": at(3, 18), "closed_at": at(3, 19), "outcome_value": 1.0, "outcome_note": "done",
                 "text": "Write a watering plan", "detail": None, "from_before": False},
                {"act_id": "a2", "at": at(3, 18), "closed_at": None, "outcome_value": None, "outcome_note": None, "text": None, "detail": None, "from_before": False},
            ],
            g.LET_GO_SQL: [{"act_id": "a3", "at": at(3, 21), "outcome_note": "dropped unresolved: spring will answer it",
                            "text": "Whether the lemon tree is dead", "detail": None}],
            g.PROJECTS_SQL: [{"project_id": "p1", "title": "Winter greenhouse", "why": "A place to come back to", "at": at(3, 17, 5),
                              "closed_at": None, "close_note": None, "from_before": False}],
            g.PAINTINGS_SQL: [{"chain_id": "v1", "at": at(4, 4), "description": "A lit window in a dark field"}],
            g.BODY_SQL: [{"event_id": "b1", "source_kind": "feeling_transition", "at": at(3, 23), "payload_json":
                          {"kind": "moved", "valence": 0.4, "causes": ["outcome_realized:promise_kept", "made_up_code"]}}],
            g.CORRECTIONS_SQL: [{"event_id": "m1", "op": "revised", "at": at(4, 16), "statement": "The heater broke on Monday.",
                                 "new_statement": "The heater broke on Sunday."}],
            g.DAY_CORRECTIONS_SQL: [],
            g.LIVED_SQL: [{"entry_id": "l1", "at": at(4, 17), "question": "What do I miss?"}],
        }
        self.rows.update(rows or {})
        self.broken = broken

    async def fetch(self, sql: str, *args: Any) -> list[dict[str, Any]]:
        if sql in self.broken:
            raise PermissionError("permission denied")
        if sql == g.NEWEST_PAGE_SQL:
            return _pages(args[0])
        return self.rows[sql]
