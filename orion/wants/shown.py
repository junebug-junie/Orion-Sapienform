"""How many of Prime's thoughts showed an offer (docs/superpowers/specs/2026-12-25-need-reaches-want-design.md, "Refused rises").

Pure. ``prime_thought_attention.event_refs`` (text[]) is the list of events one thought was shown; NULL means that thought's list was off or
could not be read. The table began on 2026-12-16, so an offer from before its first row was not recorded, which is not "never shown".
"""
from __future__ import annotations

from typing import Any, Iterable, Mapping, Optional

from orion.prime.wants import need_offer_ref
from orion.wants.offers import offer_ref
from orion.wants.story import SHOWN_UNREAD, as_time


def offer_rows(offers: Iterable[Mapping[str, Any]], reaches: Iterable[Mapping[str, Any]]) -> list[tuple[str, str, str]]:
    """(row id, the exact ref Prime was shown, when it was offered) of each offer and each need that was offered."""
    out = [(str(o["offer_id"]), offer_ref(str(o["want_id"]), str(o["offer_id"])), as_time(o.get("offered_at"))) for o in offers]
    out += [(str(r["reach_id"]), need_offer_ref(str(r["need"]), str(r["reach_id"]), r.get("want_id") or None), as_time(r.get("reached_at")))
            for r in reaches]
    return [(row_id, ref, at.isoformat()) for row_id, ref, at in out if at is not None]


def shown_sql(rows: str) -> str:
    """``rows``: SQL that gives (id text, ref text, at timestamptz). One row back for each. An offer stands for a day, so ``no_list`` counts the
    thoughts of that day that kept no list."""
    return f"""SELECT o.id, count(t.thought_id) FILTER (WHERE o.ref = ANY (t.event_refs)) AS seen,
  count(t.thought_id) FILTER (WHERE t.event_refs IS NULL AND t.thought_at >= o.at AND t.thought_at < o.at + interval '24 hours') AS no_list,
  (o.at < (SELECT min(f.thought_at) FROM prime_thought_attention f)) IS NOT FALSE AS before_records
FROM ({rows}) o(id, ref, at) LEFT JOIN prime_thought_attention t ON true GROUP BY o.id, o.at"""


def shown_words(row: Optional[Mapping[str, Any]]) -> str:
    if row is None:
        return SHOWN_UNREAD
    seen, no_list = int(row["seen"]), int(row["no_list"])
    if seen:
        return f"shown in {seen} thought{'' if seen == 1 else 's'}"
    if row["before_records"]:
        return "what a thought was shown was not recorded then"
    if no_list:
        return f"in no list that was kept, and {no_list} thought{'' if no_list == 1 else 's'} of that day kept none"
    return "in no thought on record"        # a thought whose own row was lost can not be counted


def shown_by_id(rows: Iterable[Mapping[str, Any]]) -> dict[str, str]:
    return {str(r["id"]): shown_words(r) for r in rows}


__all__ = ["offer_rows", "shown_by_id", "shown_sql", "shown_words"]
