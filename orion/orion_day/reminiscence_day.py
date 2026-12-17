"""The day's reminiscence, read for the daily letter (Juniper 2026-12-17: who Orion was, is and is becoming).

The FOURTH named exception to the self-ledger partition test, for the reminiscence ledger only and for one reader: the
letter's gather (orion/orion_day/gather.py). Read-only. The hops Orion wrote on day D are finished about 5 am Denver that
day, so they belong to the letter for D. Recall and memory still do not read this ledger."""

from __future__ import annotations

from datetime import date
from pathlib import Path

from orion.body_atlas import reminiscence as rm
from orion.schemas.orion_day import ReminiscenceDayV1, ReminiscenceHopDayV1

HOP_ORDER = rm.HOPS


def reminiscence_for_letter(self_dir: str | Path, day: date) -> ReminiscenceDayV1 | None:
    """The newest live line of each hop written on ``day``, in hop order; None when there is none. Raises when the ledger
    is missing or unreadable, so the letter names the gap instead of reading it as a day with no reminiscence."""
    path = Path(self_dir) / rm.LEDGER_FILE
    if not path.exists():
        raise FileNotFoundError(rm.LEDGER_FILE)
    records, _ = rm.load(path)
    hops = rm.episode_hops(records, day.isoformat())
    ordered = [hops[h] for h in HOP_ORDER if h in hops]
    if not ordered:
        return None
    return ReminiscenceDayV1(period_start=ordered[0].period_start, period_end=ordered[0].period_end,
                             hops=[ReminiscenceHopDayV1(hop_id=h.hop_id, hop=h.hop, note=h.note) for h in ordered])
