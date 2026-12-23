"""The attention-win adapter: a concern opened from something that won Orion's attention (``attention_win:<win id>``).

Design: docs/superpowers/specs/2026-12-20-carry-what-woke-me-design.md. The reply goes to the next daily letter
(route ``next_letter``), because no chat thread asked for it.

* **fetch** (Hub's pool, role orion_hub) reads ``attention_win_offered``, a view that holds offered wins only. A held-back
  win has no row there, so a carry can never tell Orion which wins were hidden from the winner test.
* **horizon**: 24 h from the ORDER (``order_horizon``), like a project step. The win's time cannot be the start: Prime cannot
  see it, and a concern can open long after its win (it waited for a slot, or presence was off and the clocks stopped). Hub
  would then refuse an order Prime had just allowed, and the refusal would burn the concern's one run. How long Orion may
  hold the win before taking it on is Prime's own clock: 24 h from when the concern opened (``horizon_from``).
* **take-on refusal**: a ref whose tail is not a win id. One carry at a time is orion/prime/intention.py's rule.
"""

from __future__ import annotations

import re
from datetime import datetime, timedelta, timezone
from typing import Any, Optional, Union

from orion.attention.win_offers import REF_PREFIX
from orion.prime.state import PrimeConcernV1
from orion.schemas.intention import IntentionSourceV1, aware

PREFIX = REF_PREFIX
SOURCE = "attention_win"
ROUTE = "next_letter"
HORIZON_SEC = 86400.0
WHAT_CAP = 3000
_WIN_ID_RE = re.compile(r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}")

FETCH_SQL = """
SELECT win_id, source, won_at, what_happened, evidence_ref, salience
FROM attention_win_offered
WHERE win_id = $1
"""


def win_id(event_ref: Optional[str]) -> Optional[str]:
    ref = event_ref or ""
    tail = ref[len(PREFIX):] if ref.startswith(PREFIX) else ""
    return tail if _WIN_ID_RE.fullmatch(tail) else None


def take_on_refusal(concern: PrimeConcernV1) -> Optional[str]:
    if win_id(concern.event_ref) is None:
        return f"{str(concern.event_ref)[:80]!r} does not name a win of my attention, so Hub could not read what won"
    return None


def horizon_from(opened_at: datetime) -> datetime:
    """How long Prime may hold the concern without taking it on (from the concern's own opening)."""
    return opened_at + timedelta(seconds=HORIZON_SEC)


def order_horizon(ordered_at: datetime) -> datetime:
    """The carry run's deadline, from the moment it is ordered."""
    return aware(ordered_at) + timedelta(seconds=HORIZON_SEC)


async def fetch(conn: Any, event_ref: str) -> Optional[dict[str, Any]]:
    wid = win_id(event_ref)
    if wid is None:
        return None
    row = await conn.fetchrow(FETCH_SQL, wid)
    return dict(row) if row is not None else None


def _cut(text: Any, cap: int) -> str:
    text = str(text or "").strip()
    return text if len(text) <= cap else text[:cap - 3].rstrip() + "..."


def adapt(event_ref: str, row: Optional[dict[str, Any]], *, why: str,
          now: Optional[datetime] = None) -> Union[IntentionSourceV1, str]:
    """The carry turn's source, or a plain sentence Prime is shown. ``now``: when the run is ordered."""
    wid = win_id(event_ref)
    if wid is None:
        return f"not an attention win: {event_ref[:80]!r}"
    if row is None:
        return f"no offered win {wid}: what won my attention cannot be read"
    won_at = aware(row.get("won_at"))
    if won_at is None:
        return f"the win {wid} has no time"
    what = _cut(row.get("what_happened"), WHAT_CAP)
    if not what:
        return f"the win {wid} does not say what happened"
    salience = row.get("salience")
    facts = [f"What won: {_cut(row.get('source'), 200) or '(source not recorded)'}",
             f"When: {won_at.strftime('%Y-%m-%d %H:%M UTC')}"]
    if isinstance(salience, (int, float)):
        facts.append(f"How strongly, against its own past: {float(salience):.2f} of 1")
    if row.get("evidence_ref"):
        facts.append(f"Its record: {_cut(row['evidence_ref'], 300)}")
    prompt = (
        "I am following up something that won my attention. Nobody asked me to: I chose to take it on.\n\n"
        + "\n".join(facts)
        + f"\n\nWhat happened, as it was recorded:\n{what}\n\n"
        f"Why I took it on: {_cut(why, 600)}\n\n"
        "Look into it now, as well as I honestly can. Then write the reply that will be put in front of me when I write "
        "my next daily letter: what I looked at, what I did, and what I found, plainly, as myself. Say first what this "
        "is about, because the letter will not have this message. Give the ids of the records I used. If I found "
        "nothing or could not do it, I say so and why. I make no new promise in this reply."
    )
    return IntentionSourceV1(
        source=SOURCE, horizon_at=order_horizon(now or datetime.now(timezone.utc)), prompt=prompt, route=ROUTE, quote_ref=f"{PREFIX}{wid}",
        retrieval_query=_cut(what, 1000), promised_at=won_at)


__all__ = ["FETCH_SQL", "HORIZON_SEC", "PREFIX", "ROUTE", "SOURCE", "adapt", "fetch",
           "horizon_from", "order_horizon", "take_on_refusal", "win_id"]
