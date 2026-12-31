"""An invented life for the look-back tests: acts and records in lists, read by the SQL constant that asks for them."""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Any, Mapping

from orion.look_back import gather as g

NOW = datetime(2027, 3, 20, 17, 0, tzinfo=timezone.utc)   # 11:00 in Denver
ACTORS = {"concern": ("prime", "predict"), "curiosity": ("durable.curiosity_investigate", "infer"),
          "message": ("hub.outreach", "say"), "painting": ("thought.painting", "make")}


def act(n: int, family: str = "concern", *, age_days: float = 5, now: datetime = NOW, **kw: Any) -> dict[str, Any]:
    actor, verb = ACTORS[family]
    at = now - timedelta(days=age_days)
    ref = {"concern": f"concern:c{n}", "curiosity": f"run:r{n}", "message": None, "painting": None}[family]
    return {"act_id": f"act_{n:08x}", "actor": actor, "verb": verb, "object_ref": ref, "goal_ref": None, "correlation_id": f"corr-{n}",
            "opened_at": at, "closed_at": at + timedelta(hours=1), "outcome_source": "producer", "outcome_note": "settled: it held", **kw}


class Life:
    """Answers each query by its constant. ``rows[SQL]`` replaces an answer; an Exception there is raised."""

    def __init__(self, acts=(), *, rows: Mapping[str, Any] | None = None):
        self.acts, self.rows, self.asked = list(acts), dict(rows or {}), []

    async def fetch(self, sql: str, p: Mapping[str, Any]) -> list[dict[str, Any]]:
        self.asked.append((sql, dict(p)))
        if sql in self.rows:
            got = self.rows[sql]
            if isinstance(got, Exception):
                raise got
            return got(p) if callable(got) else got
        if sql == g.ELIGIBLE_SQL:   # what the statement itself says, done by hand (its text is checked in test_gather.py)
            return [a for a in self.acts if p["lo"] <= a["opened_at"] < p["hi"] and (a["actor"], a["verb"]) in g.FAMILIES
                    and not str(a["goal_ref"] or "").startswith("want:")
                    and not str(a["object_ref"] or "").startswith(g.PLAN_PREFIX)]
        if sql == g.ACT_SQL:
            return [a for a in self.acts if a["act_id"] == p["act_id"]]
        if sql == g.CONCERN_WORDS_SQL:
            return [{"text": f"Find out whether the lemon tree {p['key']} is alive", "detail": None}]
        if sql == g.JOURNAL_BY_REF_SQL:
            return [{"entry_id": f"j-{p['ref']}", "created_at": NOW - timedelta(days=5), "body": f"I read about moss. ({p['ref']})"}]
        if sql == g.MESSAGE_SQL:
            return [{"created_at": (NOW - timedelta(days=5)).replace(tzinfo=None), "response": "The seedlings are up."}]
        if sql == g.PICTURE_SQL:
            return [{"chain_id": f"v-{p['corr']}", "created_at": NOW - timedelta(days=5), "prompt": "a lit window", "memory_text": None, "sha256": None,
                     "description": "A small house at night with one lit window.", "event_id": f"e-{p['corr']}"}]
        return []
