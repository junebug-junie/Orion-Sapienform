"""Which channel pairs move together only because they are the same message traffic (issue #4869).

Causal geometry correlates channel counts. Two kinds of pair correlate without being coupling:

* ``same_trail``: both channels carry the same correlation ids. One turn lights both, so a
  request and its reply (or any two steps of one job) rise and fall together. Read from
  ``bus_tract`` (thought paths, kept 180 days), and for ``mind:turns`` from the turn ids in
  ``cockpit_turn_sighting``.
* ``same_publisher``: one service publishes a real share of both channels, so its own clock or
  outage moves both. Read from ``bus_traffic_rollup_5m.publishes``.

Why not the organ hops in ``bus_traffic_rollup_5m.hops``: they are organ to organ. Joined to
``publishes`` they link 14,105 directed channel pairs of 256 channels (live, 7 days to
2026-12-22), because one organ publishes up to 32 channels. The trail test asks the direct
question. On the newest Layer 1 table it linked 45 of 50 pairs at every cut from 0 to 0.5, so the
cut below does not decide the result.

``bus_tract`` only holds paths that cross two or more organs, so a channel that never crosses has
no trail and can only be linked by publisher.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Iterable, Mapping, Sequence

LINK_SAME_TRAIL = "same_trail"
LINK_SAME_PUBLISHER = "same_publisher"
LINK_NONE = "none"
LINK_UNKNOWN = "unknown"

# Share of the rarer channel's correlation ids that also carry the other channel.
TRAIL_SHARE_MIN = 0.5
# Fewer ids than this in the window says nothing about a channel's trail.
TRAIL_MIN_IDS = 10
# One service publishes at least this share of BOTH channels. orion:spark:signal is half
# orion-biometrics and half orion-equilibrium-service (5739 and 5736 messages a day), so a
# "more than half" rule would miss the pair it forms with orion:equilibrium:snapshot.
PUBLISHER_SHARE_MIN = 0.25

TURNS_CHANNEL = "mind:turns"
# ``body:*`` pressures are read from orion_biometrics_summary, the stored form of this channel.
BODY_BUS_CHANNEL = "bus:orion:biometrics:summary"

LINK_STATEMENT_TIMEOUT_MS = 120_000

# segment_started_at, not ended_at: it is the indexed column.
SQL_TRAILS = """
WITH steps AS (
    SELECT DISTINCT t.correlation_id AS cid, 'bus:' || (e.step->>'channel') AS ch
    FROM bus_tract t, jsonb_array_elements(t.steps) AS e(step)
    WHERE t.segment_started_at >= %(start)s AND t.segment_started_at < %(end)s
    UNION
    SELECT DISTINCT correlation_id, 'mind:turns' FROM cockpit_turn_sighting
    WHERE ts >= %(start)s AND ts < %(end)s
)
SELECT a.ch, b.ch, count(*) FROM steps a JOIN steps b ON a.cid = b.cid AND a.ch <= b.ch
GROUP BY 1, 2
"""
SQL_PUBLISHERS = """
SELECT 'bus:' || (e.p->>'channel'), e.p->>'organ', sum((e.p->>'count')::bigint)
FROM bus_traffic_rollup_5m r, jsonb_array_elements(r.publishes) AS e(p)
WHERE r.bucket_start >= %(start)s AND r.bucket_start < %(end)s AND NOT r.partial
GROUP BY 1, 2
"""


@dataclass(frozen=True)
class ChannelLinks:
    """Trail and publisher facts for one window. Names carry their ``bus:`` / ``mind:`` prefix."""

    # (a, b) with a <= b -> ids carrying both; (a, a) -> ids carrying a.
    shared_ids: Mapping[tuple[str, str], int] = field(default_factory=dict)
    # channel -> organ -> share of that channel's messages.
    publisher_share: Mapping[str, Mapping[str, float]] = field(default_factory=dict)

    def trail_share(self, a: str, b: str) -> float:
        if a == b:
            return 0.0
        rarer = min(self.shared_ids.get((a, a), 0), self.shared_ids.get((b, b), 0))
        if rarer < TRAIL_MIN_IDS:
            return 0.0
        return self.shared_ids.get((min(a, b), max(a, b)), 0) / rarer

    def shared_publisher(self, a: str, b: str) -> str | None:
        """The organ that publishes at least PUBLISHER_SHARE_MIN of both channels, if any."""
        pa, pb = self.publisher_share.get(a, {}), self.publisher_share.get(b, {})
        both = {o: min(pa[o], pb[o]) for o in pa.keys() & pb.keys()}
        best = max(both, key=lambda o: (both[o], o), default=None)
        return best if best is not None and both[best] >= PUBLISHER_SHARE_MIN else None

    def link(self, a_members: Sequence[str], b_members: Sequence[str]) -> str | None:
        """How two (possibly copy-merged) channels are tied by traffic, or None.

        Members, not the merged name: ``x(+2 copies)`` is linked when any copy is. Two body
        pressures are never linked: they share a message, but each is its own sensor.
        """
        if all(m.startswith("body:") for m in (*a_members, *b_members)):
            return None
        left = {BODY_BUS_CHANNEL if m.startswith("body:") else m for m in a_members}
        right = {BODY_BUS_CHANNEL if m.startswith("body:") else m for m in b_members}
        if left & right:
            return LINK_SAME_TRAIL  # the same message read twice
        pairs = [(a, b) for a in left for b in right]
        if any(self.trail_share(a, b) >= TRAIL_SHARE_MIN for a, b in pairs):
            return LINK_SAME_TRAIL
        if any(self.shared_publisher(a, b) for a, b in pairs):
            return LINK_SAME_PUBLISHER
        return None


    def _testable(self, members: Sequence[str]) -> bool:
        names = {BODY_BUS_CHANNEL if m.startswith("body:") else m for m in members}
        return any(
            self.publisher_share.get(n) or self.shared_ids.get((n, n), 0) >= TRAIL_MIN_IDS for n in names
        )

    def classify(self, a_members: Sequence[str], b_members: Sequence[str]) -> str:
        """``link``, but never a silent None: ``none`` only when both sides could be tested.

        A channel read from a table (``mind:act:*``, ``mind:salience_traces``) has no publisher and
        no ids here, so its pairs are ``unknown``, not ``none``.
        """
        found = self.link(a_members, b_members)
        if found:
            return found
        return LINK_NONE if self._testable(a_members) and self._testable(b_members) else LINK_UNKNOWN


def links_from_rows(
    trail_rows: Iterable[tuple[str, str, int]], publisher_rows: Iterable[tuple[str, str, int]]
) -> ChannelLinks:
    shared: dict[tuple[str, str], int] = {}
    for a, b, n in trail_rows:
        # Postgres orders text by its collation, not by code point, so the pair is re-sorted.
        shared[(min(a, b), max(a, b))] = int(n)
    counts: dict[str, dict[str, int]] = {}
    for channel, organ, n in publisher_rows:
        counts.setdefault(channel, {})[organ] = int(n)
    share = {
        ch: {o: n / total for o, n in by.items()}
        for ch, by in counts.items()
        if (total := sum(by.values())) > 0
    }
    return ChannelLinks(shared_ids=shared, publisher_share=share)


def load_links(uri: str, window_start: datetime, window_end: datetime) -> ChannelLinks:
    """Read one window's links. Raises on a database error, or when either source has no rows for
    the window (an outage, or before 2026-12-11). The caller then says links are unknown, because
    an empty read would look like "no pair is linked"."""
    import psycopg2

    conn = psycopg2.connect(uri)
    try:
        cur = conn.cursor()
        cur.execute(f"SET statement_timeout = {int(LINK_STATEMENT_TIMEOUT_MS)}")
        args = {"start": window_start, "end": window_end}
        cur.execute(SQL_TRAILS, args)
        trails = cur.fetchall()
        cur.execute(SQL_PUBLISHERS, args)
        publishers = cur.fetchall()
    finally:
        conn.close()
    if not trails or not publishers:
        raise RuntimeError(f"no rows to link by: {len(trails)} trail pairs, {len(publishers)} publisher rows")
    return links_from_rows(trails, publishers)


def members_by_name(names: Sequence[str], groups: Sequence[Sequence[str]]) -> dict[str, list[str]]:
    """Merged channel name -> its members, from ``merge_named_copies`` (``info["groups"]``)."""
    by_first = {g[0]: list(g) for g in groups}
    out: dict[str, list[str]] = {}
    for name in names:
        first = name.rsplit("(+", 1)[0] if name.endswith(" copies)") else name
        out[name] = by_first.get(first, [first]) if name != first else [name]
    return out
