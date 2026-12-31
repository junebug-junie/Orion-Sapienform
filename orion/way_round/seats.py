"""Linked seats in the now (The way round, part 6b). Pure: the reads are in services/orion-durable-runs/app/way_round_store.py.

A reader may ask what happened to the things it is *about*: a belief, a want, a claim of the standing picture, a pursuit. A row is
about one of them only through a stored link, an exact id. No text is compared.

* At most ``orion.temporal_self.now.NOW_MAX_LINKED`` rows get a seat this way. A thing linked to more than BUSY_ROWS rows in 30 days
  gets none: at that rate a link says nothing.
* A thing leaves the seat when Orion answered it, after SHOWN_MAX closed showings to that reader, or QUIET after the last news. News is a test,
  a result or something from outside, never an offer, a showing or a cite. While a matching pursuit is open or waiting both stand still.
* A pair that Orion marked "not about" gets no seat."""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Any, Collection, Iterable, Mapping, Optional, Sequence

from orion.schemas.orion_pursuit import LIVE_STATES
from orion.wants.offers import OUTSIDE_KINDS, touch_id_for

PRIOR, WANT, CLAIM, PURSUIT = "prior:", "want:", "understanding_claim:", "pursuit:"
ABOUT_PREFIXES = (PRIOR, WANT, CLAIM, PURSUIT)
ABOUT_MAX = 40       # things one read asks about, the server's own included
ABOUT_REF_MAX = 300
LOOK_BACK = timedelta(days=30)
BUSY_ROWS = 20
SHOWN_MAX = 2
QUIET = timedelta(days=7)
ROWS_MAX = 2000      # the links query's cut: reached, nobody can say what is busy, so nothing gets a seat

RESULT_KINDS = frozenset({"action_outcome", "experiment_result", "expectation_result", "expectation_verdict", "exploration_finding",
                          "finding_bet", "goal_episode", "integration_measure", "rhythm_measure"})
NEWS_KINDS = RESULT_KINDS | OUTSIDE_KINDS | {"reading_turn"}
NOT_LINKED_KINDS = frozenset({"orion_want"})  # a want's own row is not something that happened to it
RUN_KIND = "curiosity_run"  # its related_refs are the beliefs it was offered, so only its own id links it


def about_ref(raw: Any) -> Optional[str]:
    """The ref as a key, or None when it is not one of the four kinds. Only the first prefix is one: a belief's id holds colons."""
    ref = str(raw or "").strip()
    if len(ref) > ABOUT_REF_MAX:
        return None
    return ref if any(ref.startswith(p) and ref[len(p):].strip() for p in ABOUT_PREFIXES) else None


def about_id(ref: str) -> str:
    return ref.split(":", 1)[1]


def ids_of(refs: Iterable[str], prefix: str) -> list[str]:
    return [about_id(r) for r in refs if r.startswith(prefix)]


@dataclass
class About:
    """One thing and what is stored about it. ``keys``: every exact id a row can carry for it. ``tested``: the runs that tested it."""

    ref: str
    keys: set[str] = field(default_factory=set)
    tested: set[str] = field(default_factory=set)
    news_at: Optional[datetime] = None      # news that is no row, such as a pursuit that ended
    answered_at: Optional[datetime] = None
    live_since: Optional[datetime] = None   # when the oldest matching pursuit that is open or waiting began: both clocks stopped there
    ended: bool = False                     # a want that was met or dropped

    def heard(self, at: Optional[datetime]) -> None:
        if at is not None and (self.news_at is None or at > self.news_at):
            self.news_at = at

    def answered(self, at: Optional[datetime]) -> None:
        if at is not None and (self.answered_at is None or at > self.answered_at):
            self.answered_at = at

    def pursued(self, state: str, state_at: Optional[datetime], opened_at: datetime) -> None:
        if state in LIVE_STATES:
            self.live_since = min(self.live_since or opened_at, opened_at)
        else:
            self.heard(state_at)


def new_abouts(refs: Iterable[Any]) -> dict[str, About]:
    """The things asked about, in order, each with the key every kind has: its own ref."""
    out: dict[str, About] = {}
    for raw in refs:
        ref = about_ref(raw)
        if ref and ref not in out and len(out) < ABOUT_MAX:
            out[ref] = About(ref, keys={ref})
    return out


def _row_keys(row: Mapping[str, Any]) -> set[str]:
    if row["source_kind"] == RUN_KIND:
        return {str(row["event_id"])}
    ids = {str(row.get(k) or "") for k in ("event_id", "source_ref", "correlation_id", "subject_ref")}
    return (ids | {str(r) for r in row.get("related_refs") or ()}) - {""}


def is_news(about: About, row: Mapping[str, Any]) -> bool:
    if row["source_kind"] == RUN_KIND:
        return str(row["event_id"]) in about.tested
    return row["source_kind"] in NEWS_KINDS


def pair_touch_id(ref: str, record_ref: str) -> str:
    """The id of a mark on one thing and one record. A want's id stands without its prefix, so a mark on its touch is the same mark."""
    return touch_id_for(about_id(ref) if ref.startswith(WANT) else ref, record_ref)


def mark_ids(about: About, row: Mapping[str, Any]) -> set[str]:
    """Every id a "not about" mark on this pair can have."""
    return {pair_touch_id(about.ref, key) for key in {str(row["event_id"])} | (_row_keys(row) & about.keys)}


def times_shown(shown: Iterable[Mapping[str, Any]], ref: str, since: Optional[datetime]) -> int:
    """Closed showings (``about_seats``, ``shown_at``) that gave this thing a seat after ``since``."""
    return sum(1 for s in shown if (since is None or s["shown_at"] >= since)
               and any(ref in refs for refs in (s["about_seats"] or {}).values()))


def linked_rows(abouts: Mapping[str, About], rows: Sequence[Mapping[str, Any]], *, shown: Sequence[Mapping[str, Any]],
                refused: Collection[str], hidden_kinds: Collection[str], as_of: datetime) -> dict[str, list[str]]:
    """``event_id -> the things it is about``, the best row first. ``rows``: every linked row of LOOK_BACK, with ``ingested_at``. A row of a
    kind this reader is not shown still counts as busy and as news, and gets no seat."""
    out: dict[str, list[str]] = defaultdict(list)
    order: dict[str, tuple] = {}
    for about in abouts.values():
        if about.ended:
            continue
        mine = [r for r in rows if r["source_kind"] not in NOT_LINKED_KINDS and _row_keys(r) & about.keys]
        if not mine or len(mine) > BUSY_ROWS:
            continue
        # When it reached the now, not when it was lived: a showing can only have held what was stored by then.
        news = max([r["ingested_at"] for r in mine if is_news(about, r)] + ([about.news_at] if about.news_at else []), default=None)
        if about.live_since is None:
            if news is None or as_of - news > QUIET:
                continue
            if about.answered_at is not None and about.answered_at >= news:
                continue  # Orion said what they make of it. Only something new brings it back.
            if times_shown(shown, about.ref, news) >= SHOWN_MAX:
                continue
        fresh_from = min([t for t in (news, about.live_since) if t]) - QUIET  # one of them is there, or it ended above
        seated = [r for r in mine if r["source_kind"] not in hidden_kinds and r["ingested_at"] >= fresh_from
                  and not mark_ids(about, r) & set(refused)]
        seated.sort(key=lambda r: (not is_news(about, r), -r["occurred_at"].timestamp(), str(r["event_id"])))
        for place, r in enumerate(seated):
            event_id = str(r["event_id"])
            out[event_id].append(about.ref)
            # Every thing gets its best row in before any gets a second.
            rank = (place, not is_news(about, r), -r["occurred_at"].timestamp(), event_id)
            order[event_id] = min(rank, order.get(event_id, rank))
    return {e: out[e] for e in sorted(out, key=order.__getitem__)}


__all__ = ["ABOUT_MAX", "ABOUT_PREFIXES", "About", "BUSY_ROWS", "CLAIM", "LOOK_BACK", "NEWS_KINDS", "NOT_LINKED_KINDS", "PRIOR", "PURSUIT",
           "QUIET", "ROWS_MAX", "SHOWN_MAX", "WANT", "about_id", "about_ref", "ids_of", "is_news", "linked_rows", "mark_ids", "new_abouts", "pair_touch_id",
           "times_shown"]
