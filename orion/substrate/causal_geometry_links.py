"""Which channel pairs move together only because they are the same message traffic (issue #4869).

Causal geometry correlates channel counts. Two kinds of pair correlate without being coupling:

* ``same_trail``: both channels carry the same correlation ids, enough of them to explain the tie.
  One turn lights both, so a request and its reply rise and fall together. Read from
  ``bus_tract`` (thought paths, kept 180 days), and for ``mind:turns`` from the turn ids in
  ``cockpit_turn_sighting``.
* ``same_publisher``: one service publishes a real share of both channels, so its own clock or
  outage moves both. Read from ``bus_traffic_rollup_5m.publishes``.

Why not the organ hops in ``bus_traffic_rollup_5m.hops``: they are organ to organ. Joined to
``publishes`` they link 14,105 directed channel pairs of 256 channels (live, 7 days to
2026-12-22), because one organ publishes up to 32 channels. The trail test asks the direct question.

How much sharing is enough: if a share p of A's messages and q of B's belong to the same jobs, those
messages alone give the two counts a correlation of about sqrt(p * q). That is ``trail_share``. Asking
only about the rarer channel is wrong: a rare channel whose every id passes through a busy one scores
1.0 there, though it is 2% of the busy one and cannot move it (review of PR #5651). Live, 7 days to
2026-12-22, 27,966 pairs: the rarer-side rule dropped 674 and this one 361; this one takes 46 of the top
50. Any cut from 0.1 to 0.25 takes the same ones from the top 50.

A ``body:*`` channel is a sensor level, not a message count, so no traffic explains it and it is never
linked. But orion-biometrics, which reads the levels, also sends channels (56% of ``orion:grammar:event``), and
what it sends can depend on what it read. ``classify`` calls that pair ``sensor_service``: a warning, not a cut.

``bus_tract`` only holds paths that cross two or more organs, so a channel that never crosses has
no trail and can only be linked by publisher.
"""
from __future__ import annotations

import json
import logging
import time
from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime
from math import sqrt
from typing import Iterable, Mapping, Sequence
from orion.metrics.coupling_rules import BODY_CHANNEL_PREFIX

logger = logging.getLogger(__name__)

LINK_SAME_TRAIL = "same_trail"
LINK_SAME_PUBLISHER = "same_publisher"
LINK_SENSOR_SERVICE = "sensor_service"
LINK_NONE = "none"
LINK_UNKNOWN = "unknown"

# Correlation that the shared messages alone would give (see above).
TRAIL_SHARE_MIN = 0.25
# Fewer ids than this in the window says nothing about a channel's trail.
TRAIL_MIN_IDS = 10
# One service publishes at least this share of BOTH channels. orion:spark:signal is half
# orion-biometrics and half orion-equilibrium-service (5739 and 5736 messages a day), so a
# "more than half" rule would miss the pair it forms with orion:equilibrium:snapshot.
PUBLISHER_SHARE_MIN = 0.25
# orion-biometrics, as the rollup names it: it reads every body:* level and also sends some mind channels.
SENSOR_ORGAN = "biometrics"

TURNS_CHANNEL = "mind:turns"

# Layer 1 reads 7 days of trails once a day, Layer 2 one day every hour.
# One attempt's whole time limit, not one statement's: the paths are fetched in many statements.
LINK_READ_BUDGET_SEC = 300.0
PATHS_PER_FETCH = 20_000

# One row per path: its id and the channel of every step. No GROUP BY and no join here: grouping by id
# made the planner walk the (correlation_id, segment_started_at) primary key, and 7 days took over 300 s
# (live, 2026-12-22). This read is 68 s cold and 7 s warm; ``trail_rows`` counts the pairs.
# segment_started_at, not ended_at: it is the indexed column.
SQL_PATHS = """
SELECT correlation_id, jsonb_path_query_array(steps, '$[*].channel')::text
FROM bus_tract
WHERE segment_started_at >= %(start)s AND segment_started_at < %(end)s
"""
SQL_TURN_IDS = """
SELECT DISTINCT correlation_id FROM cockpit_turn_sighting WHERE ts >= %(start)s AND ts < %(end)s
"""
SQL_PUBLISHERS = """
SELECT 'bus:' || (e.p->>'channel'), e.p->>'organ', sum((e.p->>'count')::bigint)
FROM bus_traffic_rollup_5m r, jsonb_array_elements(r.publishes) AS e(p)
WHERE r.bucket_start >= %(start)s AND r.bucket_start < %(end)s
GROUP BY 1, 2
"""


@dataclass(frozen=True)
class ChannelLinks:
    """Trail and publisher facts for one window. Names carry their ``bus:`` / ``mind:`` prefix."""

    # (a, b) with a <= b -> ids carrying both; (a, a) -> ids carrying a.
    shared_ids: Mapping[tuple[str, str], int] = field(default_factory=dict)
    # (a, b), either order -> share of a's messages that belong to jobs which also carry b.
    message_share: Mapping[tuple[str, str], float] = field(default_factory=dict)
    # channel -> organ -> share of that channel's messages.
    publisher_share: Mapping[str, Mapping[str, float]] = field(default_factory=dict)

    def trail_share(self, a: str, b: str) -> float:
        """The correlation the shared messages alone would give: sqrt(share of a * share of b)."""
        if a == b or min(self.shared_ids.get((a, a), 0), self.shared_ids.get((b, b), 0)) < TRAIL_MIN_IDS:
            return 0.0
        return sqrt(self.message_share.get((a, b), 0.0) * self.message_share.get((b, a), 0.0))

    def shared_publisher(self, a: str, b: str) -> str | None:
        """The organ that publishes at least PUBLISHER_SHARE_MIN of both channels, if any."""
        pa, pb = self.publisher_share.get(a, {}), self.publisher_share.get(b, {})
        both = {o: min(pa[o], pb[o]) for o in pa.keys() & pb.keys()}
        best = max(both, key=lambda o: (both[o], o), default=None)
        return best if best is not None and both[best] >= PUBLISHER_SHARE_MIN else None

    def link(self, a_members: Sequence[str], b_members: Sequence[str]) -> str | None:
        """How two (possibly copy-merged) channels are tied by traffic, or None.

        Members, not the merged name: ``x(+2 copies)`` is linked when any copy is. ``body:*`` members
        are sensor levels and are skipped.
        """
        left = {m for m in a_members if not m.startswith(BODY_CHANNEL_PREFIX)}
        right = {m for m in b_members if not m.startswith(BODY_CHANNEL_PREFIX)}
        if left & right:
            return LINK_SAME_TRAIL  # the same channel read twice
        pairs = [(a, b) for a in left for b in right]
        if any(self.trail_share(a, b) >= TRAIL_SHARE_MIN for a, b in pairs):
            return LINK_SAME_TRAIL
        if any(self.shared_publisher(a, b) for a, b in pairs):
            return LINK_SAME_PUBLISHER
        return None

    def _testable(self, members: Sequence[str]) -> bool:
        # A bus channel with a publisher but no ids in bus_tract was tested: its jobs never cross organs,
        # so it shares none with any other.
        return any(self.publisher_share.get(m) or self.shared_ids.get((m, m), 0) >= TRAIL_MIN_IDS for m in members)

    def classify(self, a_members: Sequence[str], b_members: Sequence[str]) -> str:
        """``link``, but never a silent None: ``none`` only when both sides could be tested. A sensor
        level needs no test of its own, because no message explains it, but the channel beside it does.

        A channel read from a table (``mind:act:*``, ``mind:salience_traces``) has no publisher and
        no ids here, so all its pairs are ``unknown``, not ``none``.
        """
        found = self.link(a_members, b_members)
        if found:
            return found
        if self == ChannelLinks():
            return LINK_UNKNOWN  # nothing was read
        for side, other in ((a_members, b_members), (b_members, a_members)):
            if all(m.startswith(BODY_CHANNEL_PREFIX) for m in side):
                sent = any(self.publisher_share.get(m, {}).get(SENSOR_ORGAN, 0) >= PUBLISHER_SHARE_MIN for m in other)
                if sent:
                    return LINK_SENSOR_SERVICE
                tested = all(m.startswith(BODY_CHANNEL_PREFIX) for m in other) or self._testable(other)
                return LINK_NONE if tested else LINK_UNKNOWN
        return LINK_NONE if self._testable(a_members) and self._testable(b_members) else LINK_UNKNOWN


def trail_rows(
    paths: Iterable[tuple[str, str]], turn_ids: Iterable[str] = ()
) -> list[tuple[str, str, int, int, int]]:
    """(id, JSON list of step channels) -> per channel pair (and per channel, a == b): ids carrying both,
    and each side's messages under those ids.

    Nearly a million ids in 7 days have few distinct step lists, so each id keeps only a reference to its
    list, and the pair loop runs once per distinct set of lists."""
    lists: dict[str, str] = {}  # one shared copy of each distinct step list
    by_id: dict[str, tuple[str, ...]] = {}
    alone: dict[str, tuple[str, ...]] = {}
    for cid, steps in paths:
        if not cid:
            continue
        steps = lists.setdefault(steps, steps)
        if cid in by_id:  # a job that went idle and resumed has several paths
            by_id[cid] = tuple(sorted((*by_id[cid], steps)))
        else:
            by_id[cid] = alone.setdefault(steps, (steps,))
    turns = {t for t in turn_ids if t}
    ids_with: Counter[tuple[tuple[str, ...], bool]] = Counter((key, cid in turns) for cid, key in by_id.items())
    ids_with[((), True)] += len(turns - by_id.keys())

    pairs: dict[tuple[str, str], list[int]] = {}
    for (key, is_turn), ids in ids_with.items():
        messages = Counter(f"bus:{ch}" for steps in key for ch in json.loads(steps) if ch)
        if is_turn:
            messages[TURNS_CHANNEL] = 1
        channels = sorted(messages)
        for i, a in enumerate(channels):
            for b in channels[i:]:
                got = pairs.setdefault((a, b), [0, 0, 0])
                got[0] += ids
                got[1] += ids * messages[a]
                got[2] += ids * messages[b]
    return [(a, b, *got) for (a, b), got in pairs.items() if got[0]]


def links_from_rows(
    trails: Iterable[tuple[str, str, int, int, int]], publisher_rows: Iterable[tuple[str, str, int]]
) -> ChannelLinks:
    counts: dict[str, dict[str, int]] = {}
    for channel, organ, n in publisher_rows:
        counts.setdefault(channel, {})[organ] = int(n)
    sent = {ch: sum(by.values()) for ch, by in counts.items()}
    totals = dict(sent)
    shared: dict[tuple[str, str], int] = {}
    messages: dict[tuple[str, str], int] = {}
    for a, b, ids, n_a, n_b in trails:
        shared[(min(a, b), max(a, b))] = int(ids)
        messages[(a, b)], messages[(b, a)] = int(n_a), int(n_b)
        if a == b:  # a partial bucket can miss messages, and mind:turns is not in the rollup
            totals[a] = max(totals.get(a, 0), int(n_a))
    share = {
        ch: {o: n / sent[ch] for o, n in by.items()} for ch, by in counts.items() if sent[ch] > 0
    }
    return ChannelLinks(
        shared_ids=shared,
        message_share={(a, b): n / totals[a] for (a, b), n in messages.items() if totals.get(a)},
        publisher_share=share,
    )


def load_links(
    uri: str, window_start: datetime, window_end: datetime, *, budget_sec: float = LINK_READ_BUDGET_SEC
) -> ChannelLinks:
    """Read one window's links. Raises on a database error, or when either source has no rows for
    the window (an outage, or before 2026-12-11). The caller then says links are unknown, because
    an empty read would look like "no pair is linked"."""
    import psycopg2

    deadline = time.monotonic() + budget_sec
    conn = psycopg2.connect(uri)
    try:
        cur = conn.cursor()

        def limit() -> None:
            left_ms = int((deadline - time.monotonic()) * 1000)
            if left_ms <= 0:
                raise TimeoutError(f"link read passed its {budget_sec:g} s limit")
            cur.execute(f"SET statement_timeout = {left_ms}")

        def fetched(paths):
            while True:
                limit()
                rows = paths.fetchmany(PATHS_PER_FETCH)
                if not rows:
                    return
                yield from rows

        limit()
        args = {"start": window_start, "end": window_end}
        cur.execute(SQL_TURN_IDS, args)
        turn_ids = [r[0] for r in cur.fetchall()]
        with conn.cursor(name="causal_geometry_paths") as paths:  # streamed, not held twice
            limit()
            paths.execute(SQL_PATHS, args)
            trails = trail_rows(fetched(paths), turn_ids)
        limit()
        cur.execute(SQL_PUBLISHERS, args)
        publishers = cur.fetchall()
    finally:
        conn.close()
    if not trails or not publishers:
        raise RuntimeError(f"no rows to link by: {len(trails)} trail pairs, {len(publishers)} publisher rows")
    return links_from_rows(trails, publishers)


def load_links_twice(
    uri: str, window_start: datetime, window_end: datetime, *, budget_sec: float = LINK_READ_BUDGET_SEC
) -> ChannelLinks:
    """``load_links``, tried once more if it fails: at most twice ``budget_sec`` in all. The second read finds the
    pages the first one brought into memory."""
    try:
        return load_links(uri, window_start, window_end, budget_sec=budget_sec)
    except Exception as exc:
        logger.warning("causal_geometry_link_read_retry: %s", exc)
        return load_links(uri, window_start, window_end, budget_sec=budget_sec)


def is_pooled(members: Sequence[str]) -> bool:
    """A channel that counts several as one and can gain a member. ``reply:*`` and ``result:*`` do not: their
    star is a request id."""
    return any("*" in m and "reply" not in m and "result" not in m for m in members)


def members_by_name(names: Sequence[str], groups: Sequence[Sequence[str]]) -> dict[str, list[str]]:
    """Merged channel name -> its members, from ``merge_named_copies`` (``info["groups"]``)."""
    by_first = {g[0]: list(g) for g in groups}
    out: dict[str, list[str]] = {}
    for name in names:
        first = name.rsplit("(+", 1)[0] if name.endswith(" copies)") else name
        out[name] = by_first.get(first, [first]) if name != first else [name]
    return out
