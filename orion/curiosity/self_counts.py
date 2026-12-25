"""Weekly counts next to the same count in earlier weeks, for the "how have I been showing up" readouts.

Used by ``self:showing:<surface>`` (orion/curiosity/self_showing.py). The "Who am I now?" sitting shows no counts.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Any, Mapping, Optional, Sequence

COUNT_WINDOW = timedelta(days=7)
EARLIER_WINDOWS = 4


@dataclass(frozen=True)
class NowCount:
    """One count in this window next to the same count in earlier windows of equal length."""

    label: str
    now: int
    earlier: tuple[int, ...] = ()
    first_day: str = ""


# Each count query returns (w, one column per label): w = 0 is the window ending now, 1 the one before.
# ``first_at`` is the store's first row: a window that starts before it was never fully recorded.
PRIME_COUNTS_SQL = """
SELECT floor(extract(epoch FROM ($2 - occurred_at)) / $3)::int AS w,
       count(*) FILTER (WHERE NOT declined_all) AS picked, count(*) FILTER (WHERE declined_all) AS passed,
       (SELECT min(occurred_at) FROM personality_choice WHERE lane = 'prime') AS first_at
FROM personality_choice WHERE lane = 'prime' AND occurred_at >= $1 AND occurred_at < $2 GROUP BY 1
"""
TOOK_ON_COUNTS_SQL = """
SELECT floor(extract(epoch FROM ($2 - opened_at)) / $3)::int AS w, count(*) AS took_on,
       (SELECT min(opened_at) FROM grammar_acts WHERE object_ref LIKE 'intention:%') AS first_at
FROM grammar_acts WHERE object_ref LIKE 'intention:%' AND opened_at >= $1 AND opened_at < $2 GROUP BY 1
"""
# chat_history_log.created_at is naive UTC, so this one is bound naive (voice_readout.py READOUT_SQL).
CHAT_COUNTS_SQL = """
SELECT floor(extract(epoch FROM ($2 - h.created_at)) / $3)::int AS w, count(*) AS replies,
       count(*) FILTER (WHERE t.run_artifact ->> 'response_repair_ran' = 'true') AS repaired,
       (SELECT min(created_at) FROM harness_turn_trace) AS first_at
FROM chat_history_log h LEFT JOIN harness_turn_trace t ON t.correlation_id = coalesce(h.reply_turn_id, h.correlation_id)
WHERE h.source = 'hub_orion' AND h.created_at >= $1 AND h.created_at < $2 GROUP BY 1
"""


def _when(value: Any) -> Optional[datetime]:
    """asyncpg gives datetimes; the replay's psql gives ISO text. Naive means UTC here."""
    if isinstance(value, str):
        value = datetime.fromisoformat(value)
    if not isinstance(value, datetime):
        return None
    return value if value.tzinfo else value.replace(tzinfo=timezone.utc)


def _day(value: Any) -> str:
    at = _when(value)
    return at.astimezone(timezone.utc).date().isoformat() if at else "undated"


def _count_line(c: NowCount, *, expected_windows: int = 4) -> str:
    if len(c.earlier) == 1:
        usual = f"1 earlier window of the same length: {c.earlier[0]} (n=1)"
    elif c.earlier:
        usual = (
            f"earlier windows of the same length: {min(c.earlier)} to {max(c.earlier)} "
            f"(n={len(c.earlier)})"
        )
    else:
        usual = "no earlier window to compare with"
    since = f"; recorded since {c.first_day}" if (c.first_day and len(c.earlier) < expected_windows) else ""
    return f"  - {c.label}: {c.now}; {usual}{since}"


def build_counts(rows: Sequence[Mapping[str, Any]], labels: Sequence[tuple[str, str]], *,
                 now: datetime) -> list[NowCount]:
    by_window = {int(r["w"]): r for r in rows}
    first_at = next((_when(r["first_at"]) for r in rows if r.get("first_at") is not None), None)
    first_day = _day(first_at) if first_at is not None else ""
    complete = [
        w for w in range(1, EARLIER_WINDOWS + 1)
        if first_at is not None and now - COUNT_WINDOW * (w + 1) >= first_at
    ]
    return [
        NowCount(
            label,
            int(by_window[0][col]) if 0 in by_window else 0,
            tuple(int(by_window[w][col]) if w in by_window else 0 for w in complete),
            first_day=first_day,
        )
        for col, label in labels
    ]
