"""Pure seed-selection helpers shared by orion-thought reveries and Hub wonder sittings.

Moved out of services/orion-thought/app/reverie_seeds.py so Hub can reuse the exact same
selection math (mean-centered cosine ranking and calibration bins) without importing another
service (docs/superpowers/specs/2026-12-25-orion-wonders-design.md, section 13).

Selection only — callers write their own wording (wonder sittings never print ids, margins,
or scores).
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Collection, Iterable, Mapping, Sequence

from orion.regulation.juniper_turns import JUNIPER_TURN_PREDICATE
from orion.schemas.said import words_are_junipers_sql

LOST_BET_MIN_N = 20
LOST_BET_MIN_GAP = 0.15
LOST_BET_WINDOW_DAYS = 7

LOST_BET_SQL = f"""
SELECT faculty, least(9, floor(stated_p * 10))::int AS bin, count(*) AS n, avg(stated_p) AS mean_p,
  avg((status = 'happened')::int) AS rate
FROM prediction_turn_self_bet
WHERE status IN ('happened', 'not_happened') AND stated_p IS NOT NULL
  AND settled_at > now() - interval '{LOST_BET_WINDOW_DAYS} days'
  -- A curiosity finding bet (swing A) is a bet on the world, not "a turn will show X": its own seed words later.
  AND faculty <> 'curiosity.finding'
GROUP BY 1, 2
"""

REHEARSE_LAST_TURN_SQL = f"""
SELECT correlation_id, created_at, left(btrim(prompt), 500) AS prompt
FROM chat_history_log
WHERE {JUNIPER_TURN_PREDICATE} AND {words_are_junipers_sql()}
ORDER BY created_at DESC
LIMIT 1
"""


@dataclass(frozen=True)
class CalibrationBin:
    faculty: str
    bin: int
    n: int
    mean_p: float
    rate: float

    @property
    def gap(self) -> float:
        return self.rate - self.mean_p

    @property
    def se(self) -> float:
        p = self.mean_p
        return math.sqrt(max(p * (1.0 - p), 1e-6) / max(self.n, 1))

    @property
    def is_gap(self) -> bool:
        """n >= 20, |gap| >= 0.15 AND beyond 2 binomial standard errors (not one bad roll, not noise)."""
        return self.n >= LOST_BET_MIN_N and abs(self.gap) >= LOST_BET_MIN_GAP and abs(self.gap) >= 2 * self.se

    @property
    def span(self) -> str:
        return f"{self.bin / 10:.1f}-{(self.bin + 1) / 10:.1f}"

    def line(self) -> str:
        return (
            f"stated {self.span} (on average {self.mean_p:.2f}): it happened {self.rate:.0%} of the time, "
            f"n={self.n}"
        )


def calibration_bins(rows: Iterable[Mapping[str, Any]]) -> list[CalibrationBin]:
    out: list[CalibrationBin] = []
    for r in rows:
        try:
            out.append(
                CalibrationBin(
                    str(r["faculty"]),
                    int(r["bin"]),
                    int(r["n"]),
                    float(r["mean_p"]),
                    float(r["rate"]),
                )
            )
        except (KeyError, TypeError, ValueError):
            continue
    return out


def _unit(v: Sequence[float]) -> list[float]:
    n = math.sqrt(sum(x * x for x in v)) or 1.0
    return [x / n for x in v]


def centered_cosine_ranks(anchor_id: str, vectors: Mapping[str, Sequence[float]]) -> list[tuple[str, float]]:
    """Every other doc by centered cosine to the anchor, nearest first (rank 1 = index 0).

    Raw cosine in this index is squeezed together (Patch 0: nearest 0.78, a typical doc 0.54); subtracting
    the collection mean spreads it (nearest 0.52, typical -0.01), so a band of ranks means something.
    """
    ids = sorted(vectors)
    if anchor_id not in vectors or len(ids) < 2:
        return []
    units = {i: _unit(vectors[i]) for i in ids}
    dim = len(units[ids[0]])
    mean = [sum(units[i][d] for i in ids) / len(ids) for d in range(dim)]
    centered = {i: _unit([units[i][d] - mean[d] for d in range(dim)]) for i in ids}
    a = centered[anchor_id]
    scored = [(i, sum(x * y for x, y in zip(a, centered[i]))) for i in ids if i != anchor_id]
    scored.sort(key=lambda s: (-s[1], s[0]))
    return scored


@dataclass(frozen=True)
class LivedDoc:
    doc_id: str
    text: str
    occurred_at: datetime | None
    created_at: datetime | None


def pick_anchor(docs: Mapping[str, LivedDoc], with_vectors: set[str], skip: Collection[str] = ()) -> LivedDoc | None:
    """The newest live memory that has a vector: what Orion most recently kept is "now" for this seed."""
    pool = [d for d in docs.values() if d.doc_id in with_vectors and d.doc_id not in skip]
    own = [d for d in pool if d.doc_id.startswith("episode_memory:")]
    pool = own or pool
    if not pool:
        return None
    floor = datetime.min.replace(tzinfo=timezone.utc)
    return max(pool, key=lambda d: (d.created_at or d.occurred_at or floor, d.doc_id))


def pick_far_partner(
    docs: Mapping[str, LivedDoc],
    vectors: Mapping[str, Sequence[float]],
    *,
    band: tuple[int, int] = (5, 25),
    spent_refs: Collection[str] = (),
    rested_anchors: Collection[str] = (),
    anchor_id: str | None = None,
) -> tuple[LivedDoc, LivedDoc, int, float] | None:
    """Return (anchor, partner, rank, centered_sim) for the oldest live unused doc in centered-cosine ``band``."""
    live_vectors = {k: v for k, v in vectors.items() if k in docs}
    if anchor_id is not None and anchor_id in live_vectors:
        anchor = docs[anchor_id]
    else:
        anchor = pick_anchor(docs, set(live_vectors), rested_anchors)
    if anchor is None:
        return None
    ranked = centered_cosine_ranks(anchor.doc_id, live_vectors)
    lo, hi = band
    spent = set(spent_refs)
    floor = datetime.max.replace(tzinfo=timezone.utc)
    window = [(rank, doc_id, sim) for rank, (doc_id, sim) in enumerate(ranked, start=1) if lo <= rank <= hi]
    window = [w for w in window if w[1] not in spent]
    if not window:
        return None
    rank, partner_id, sim = min(window, key=lambda w: (docs[w[1]].occurred_at or floor, w[0]))
    return anchor, docs[partner_id], rank, sim
