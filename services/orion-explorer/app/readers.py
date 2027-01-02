"""The explorers' eyes: open one record or one neighborhood, and say what it points at (issue #5157, tasks C8 and C9).

Every Postgres read runs as ``orion_readonly`` (the views Orion already reads), in a read-only transaction, with a time limit.
Where the dig kit has a query for one record, that query is used (``orion/dig/wants.py``, ``orion/dig/project.py``); the dig command
line is never started. A read that fails gives ``unavailable`` with the reason, never an empty record.

Three ways a record points at another: a row of ``experience_edge``, a ref stored in the record itself, and the same
``correlation_id``. All three are stored links. Something that only happened at the same time is offered too, and never counts as a
link.
"""

from __future__ import annotations

import asyncio
import json
import re
import time
from datetime import datetime, timedelta, timezone
from typing import Any, Iterable, Optional, Sequence, get_args
from uuid import UUID

from orion.exploration.labels import LABELS_SQL
from orion.exploration.words import FindingWords, Words, read_finding_words, read_words
from orion.dig import project as dig_project
from orion.dig import wants as dig_wants
from orion.exploration.domains import DOMAIN_OF, domain_of
from orion.exploration.rules import Start
from orion.exploration.trail import Opened, StoredLink
from orion.refs import canonical_ref, ref_kind
from orion.schemas.exploration import ExplorationFindingV1
from orion.schemas.temporal_self import TemporalSourceKind

NEIGHBOURS = 100
SIBLINGS = 20
NAMED_SEC = 2.0     # the most one read of newer records may take: it goes through every event since an answer
HISTORY = timedelta(days=28)
# Never opened and never offered. dream_hypothesis: its id is the dream experiment's join key and stays blind
# (orion/dig/organs.py BLIND_KINDS). exploration_finding: what the explorers themselves found (issue #5158). They never start from it and
# never count it as evidence, or they would follow their own output. The others are readings taken every few seconds, not something
# that happened.
# look_back_day: that Orion looked back at an act of theirs. It names the act and is no news about it.
# feeling_noticed: what Orion said of a feeling is not a thing to look into.
# mind_change: that Orion changed their mind is no thing to look into, and following it would lead the explorers in a circle.
# someone_moment: who matters to Orion is not a thing to look into.
# with_you_ask: her words on a with-you ask are not a thing to look into.
# understanding_version: what Orion made of events, not a thing that happened. Its claims cite the events themselves.
# feeling_rollup_lane_failed: a diagnostic that the daily rollup write failed, not a thing that happened to Orion.
SKIP_KINDS = frozenset({"dream_hypothesis", "attention_row", "metacog_observation", "field_dominance_run", "hub_browse",
                        "exploration_finding", "understanding_version", "wonder_sitting", "look_back_day",
                        "feeling_noticed", "mind_change", "someone_moment", "with_you_ask",
                        "feeling_rollup_lane_failed"})
# A thing Prime's answer rules out comes back when a newer record names it. Prime's own next thought about it is not news, and nor is a finding.
NO_NEWS = SKIP_KINDS | {"prime_thought"}
CHRONICLE_KINDS = frozenset(get_args(TemporalSourceKind)) - SKIP_KINDS
THING_KINDS = frozenset({"referent", "want", "project", "prior", "reading_concept", "act", "organ", "energy_hour", "scout_look",
                         "graph_node", "pursuit"})
OPENABLE = CHRONICLE_KINDS | THING_KINDS
SAME_REF = {"promise": "act", "temporal_self_event": None}   # None: the id is itself a ref

GRAPH_HOPS = 3
HOSTS = ("athena", "circe")


def openable(raw: Any) -> Optional[str]:
    """The one form of a stored ref this service can open, or None."""
    ref = canonical_ref(raw)
    if ref is None:
        return None
    kind, ident = ref.split(":", 1)
    if kind in SAME_REF:
        ref = f"{SAME_REF[kind]}:{ident}" if SAME_REF[kind] else canonical_ref(ident)
    return ref if ref and ref_kind(ref) in OPENABLE else None


class NotThere(Exception):
    """The read worked and there is no such record."""


EDGES_SQL = """
SELECT from_ref, to_ref, evidence_ref FROM experience_edge
WHERE (from_ref = %(ref)s OR to_ref = %(ref)s) AND NOT (written_by = ANY(%(skip)s)) ORDER BY observed_at DESC LIMIT %(n)s
"""
DEGREE_SQL = """
SELECT r AS ref, (SELECT count(DISTINCT CASE WHEN e.from_ref = r THEN e.to_ref ELSE e.from_ref END) FROM experience_edge e
                   WHERE (e.from_ref = r OR e.to_ref = r) AND NOT (e.written_by = ANY(%(skip)s))) AS n
FROM unnest(%(refs)s::text[]) r
"""
EVENT_SQL = """
SELECT event_id, source_kind, occurred_at, correlation_id, subject_ref, related_refs FROM temporal_self_event WHERE event_id = %(ref)s
"""
SAME_RUN_SQL = """
SELECT event_id FROM temporal_self_event WHERE correlation_id = %(corr)s AND event_id <> %(ref)s
  AND NOT (source_kind = ANY(%(no)s)) ORDER BY occurred_at LIMIT %(n)s
"""
MEMORY_SQL = """
SELECT m.memory_id::text AS id, m.occurred_at, m.supersedes_memory_id::text AS older, m.invalidated_by::text AS newer,
       m.invalid_reason, (SELECT array_agg(n.memory_id::text) FROM episode_memory n WHERE n.supersedes_memory_id = m.memory_id) AS newer_ids
FROM episode_memory m WHERE m.memory_id = %(id)s
"""
ACT_SQL = """
SELECT act_id, actor, verb, object_ref, goal_ref, parent_act_id, correlation_id, opened_at, closed_at FROM grammar_acts
WHERE act_id = %(id)s
"""
PROMISE_PACE_SQL = """
SELECT extract(epoch FROM closed_at - opened_at)::float8 AS sec FROM grammar_acts
WHERE actor = 'hub.promise' AND closed_at IS NOT NULL AND opened_at > now() - interval '90 days'
"""
WANT_PACE_SQL = """
SELECT extract(epoch FROM at - lag(at) OVER (PARTITION BY want_id ORDER BY at))::float8 AS sec FROM orion_want_event
"""
PROJECT_PACE_SQL = """
SELECT extract(epoch FROM closed_at - lag(closed_at) OVER (PARTITION BY project_id ORDER BY closed_at))::float8 AS sec
FROM orion_project_step
"""
QUESTION_PACE_SQL = """
SELECT extract(epoch FROM outcome_at - created_at)::float8 AS sec FROM reverie_question WHERE outcome_at IS NOT NULL
"""
PROJECT_STEPS_SQL = "SELECT step_id, closed_at FROM orion_project_step WHERE project_id = %(id)s ORDER BY closed_at DESC LIMIT 50"
ENERGY_SQL = """
SELECT hour_start, rest_wh, above_rest_wh FROM orion_energy_attribution_hourly WHERE host = %(host)s AND hour_start = %(at)s
"""
WAITS_IN_HOUR_SQL = """
SELECT t.event_id FROM gpu_pool_events g JOIN temporal_self_event t ON t.event_id = 'gpu_wait:' || g.event_id
WHERE g.created_at >= %(at)s AND g.created_at < %(end)s AND g.event = 'granted' ORDER BY g.waited_ms DESC NULLS LAST LIMIT 5
"""
AROUND_SQL = """
SELECT event_id FROM temporal_self_event WHERE source_kind = ANY(%(kinds)s) AND occurred_at >= %(lo)s AND occurred_at < %(hi)s
  AND event_id <> %(ref)s ORDER BY salience DESC NULLS LAST, occurred_at LIMIT 5
"""
ORGAN_SQL = """
(SELECT event_id, occurred_at FROM temporal_self_event WHERE source_kind = %(kind)s ORDER BY occurred_at DESC LIMIT 8)
UNION
(SELECT event_id, occurred_at FROM temporal_self_event WHERE source_kind = %(kind)s AND occurred_at > now() - interval '7 days'
 ORDER BY salience DESC NULLS LAST, occurred_at DESC LIMIT 4)
"""
QUESTION_OPEN_SQL = """
SELECT created_at FROM reverie_question WHERE question_id = %(id)s AND outcome_at IS NULL AND refused_reason IS NULL
"""
BOTH_NAMED_SQL = """
WITH e AS (SELECT from_ref, to_ref FROM experience_edge
            WHERE (from_ref IN (%(a)s, %(c)s) OR to_ref IN (%(a)s, %(c)s)) AND NOT (written_by = ANY(%(skip)s)))
SELECT EXISTS (SELECT 1 FROM e WHERE from_ref IN (%(a)s, %(c)s) AND to_ref IN (%(a)s, %(c)s))
    OR EXISTS (SELECT 1 FROM e x JOIN e y ON y.from_ref = x.from_ref WHERE x.to_ref = %(a)s AND y.to_ref = %(c)s) AS joined
"""
TOUCHES_SQL = """
SELECT t.event_id AS record, t.source_kind, t.occurred_at AS at, t.correlation_id
FROM (SELECT DISTINCT CASE WHEN from_ref = %(thing)s THEN to_ref ELSE from_ref END AS ref FROM experience_edge
       WHERE (from_ref = %(thing)s OR to_ref = %(thing)s) AND NOT (written_by = ANY(%(skip)s))) e
JOIN temporal_self_event t ON t.event_id = e.ref
WHERE t.occurred_at > %(lo)s AND NOT (t.source_kind = ANY(%(no)s)) ORDER BY t.occurred_at DESC LIMIT 100
"""
FED_BY_SQL = """
SELECT from_ref, to_ref FROM experience_edge
WHERE from_ref = ANY(%(refs)s) AND kind IN ('cites', 'caused') AND NOT (written_by = ANY(%(skip)s))
"""

# The newest record after %(lo)s that names each thing.
NAMED_SQL = """
SELECT ref, max(at) AS at FROM (
  SELECT e.to_ref AS ref, e.observed_at AS at FROM experience_edge e WHERE e.to_ref = ANY(%(refs)s) AND e.observed_at > %(lo)s
     AND NOT (e.written_by = ANY(%(skip)s)) AND NOT (split_part(e.from_ref, ':', 1) = ANY(%(no)s))
  UNION ALL
  SELECT r, t.occurred_at FROM temporal_self_event t CROSS JOIN LATERAL unnest(array_prepend(t.subject_ref, t.related_refs)) r
   WHERE t.occurred_at > %(lo)s AND (t.subject_ref = ANY(%(refs)s) OR t.related_refs && %(refs)s::text[]) AND NOT (t.source_kind = ANY(%(no)s))
     AND r = ANY(%(refs)s) AND r <> t.event_id) x
GROUP BY ref
"""

GRAPH_DEGREE = "MATCH (n:SubstrateNode)-[e]-() WHERE n.node_id IN $ids RETURN n.node_id AS id, count(e) AS n"

# --- where a look can start ------------------------------------------------------------------------------------------------
MEMORY_STARTS = """
SELECT 'memory_episode:' || memory_id AS ref, created_at AS first_at, greatest(created_at, last_reinforced_at) AS changed_at
FROM episode_memory WHERE status = 'active'
"""
GRAPH_STARTS = """
SELECT 'referent:' || r.node_id AS ref, min(m.created_at) AS first_at, max(m.created_at) AS changed_at
FROM episode_memory_referent r JOIN episode_memory m USING (memory_id) WHERE r.node_id IS NOT NULL GROUP BY 1
"""
BODY_STARTS = """
SELECT event_id AS ref, occurred_at AS first_at, occurred_at AS changed_at FROM temporal_self_event
WHERE occurred_at > %(lo)s AND (source_kind IN ('embodied_action', 'embodied_body_event', 'rest_transition', 'visual_deferral')
                                OR (source_kind = 'prediction_surprise' AND verdict = 'crossed'))
UNION ALL
SELECT 'energy_hour:' || host || ':' || to_char(hour_start AT TIME ZONE 'UTC', 'YYYYMMDD"T"HH24'), hour_start, hour_start
FROM orion_energy_attribution_hourly WHERE hour_start > %(lo)s AND above_rest_wh IS NOT NULL
UNION ALL
(SELECT t.event_id, t.occurred_at, t.occurred_at FROM gpu_pool_events g JOIN temporal_self_event t ON t.event_id = 'gpu_wait:' || g.event_id
 WHERE g.created_at > %(lo)s AND g.event = 'granted' AND g.waited_ms IS NOT NULL ORDER BY g.waited_ms DESC LIMIT 100)
"""
ORGAN_STARTS = """
SELECT 'organ:' || source_kind AS ref, min(occurred_at) AS first_at, max(occurred_at) AS changed_at, source_kind
FROM temporal_self_event WHERE occurred_at > %(lo)s AND NOT (source_kind = ANY(%(no)s)) GROUP BY source_kind
"""
INTENTION_STARTS = """
SELECT 'want:' || want_id AS ref, min(at) AS first_at, max(at) AS changed_at FROM orion_want_event WHERE want_id = ANY(%(wants)s)
GROUP BY want_id
UNION ALL
SELECT 'project:' || p.project_id, p.opened_at, greatest(p.opened_at, (SELECT max(s.closed_at) FROM orion_project_step s
                                                                        WHERE s.project_id = p.project_id))
FROM orion_project p WHERE p.status = 'active'
UNION ALL
SELECT 'act:' || act_id, opened_at, opened_at FROM grammar_acts WHERE actor = 'hub.promise' AND closed_at IS NULL
UNION ALL
SELECT 'reverie_question:' || question_id, created_at, created_at FROM reverie_question
WHERE outcome_at IS NULL AND refused_reason IS NULL AND created_at > %(lo)s
"""
CLOCKS_SQL = """
SELECT DISTINCT ON (clock_id) clock_id, rate_period_sec AS sec FROM rhythm_clock_measure ORDER BY clock_id, window_end DESC
"""

# --- possible links -----------------------------------------------------------------------------------------------------
NEW_RECORDS_SQL = """
SELECT event_id, label, subject_ref, related_refs, ingested_at FROM temporal_self_event
WHERE ingested_at > %(since)s AND label IS NOT NULL AND NOT (source_kind = ANY(%(no)s)) ORDER BY ingested_at LIMIT %(n)s
"""
NAMES_SQL = """
SELECT 'referent:' || node_id AS ref, min(referent_key) AS key, count(DISTINCT memory_id) AS n FROM episode_memory_referent
WHERE node_id IS NOT NULL GROUP BY node_id
"""
JOINED_PAIRS_SQL = """
SELECT from_ref, to_ref FROM experience_edge WHERE (from_ref = ANY(%(refs)s) OR to_ref = ANY(%(refs)s)) AND NOT (written_by = ANY(%(skip)s))
"""
UNLINKED_MEMORIES_SQL = """
SELECT m.memory_id::text AS id FROM episode_memory m WHERE m.status = 'active'
  AND NOT EXISTS (SELECT 1 FROM experience_edge e WHERE e.from_ref = 'memory_episode:' || m.memory_id AND e.kind = 'about')
ORDER BY m.created_at DESC LIMIT 100
"""
LOOK_SQL = """
SELECT look_id, scout, region_id, upstream, window_start, forecast_json - 'coverage' AS forecast_json, forecast_at, read_at, status, surprise_nats, raw_nats,
       opened_json, grading_json, independent, reason
FROM scout_look WHERE look_id = %(id)s
"""


class Readers:
    """``skip_writers``: links by these writers are not followed (the live eval leaves out the held-back cites)."""

    def __init__(self, pool: Any, *, graph: Any = None, role: Optional[str] = "orion_readonly", skip_writers: Sequence[str] = (),
                 now=lambda: datetime.now(timezone.utc)) -> None:
        self.pool, self.graph, self.role, self.skip, self.now = pool, graph, role, list(skip_writers), now
        self.seconds = 0.0          # every second spent reading
        self._limit_sec = 10.0
        self.starts_unread: dict[str, str] = {}     # domain -> why its starts could not be listed
        self.graph_error: Optional[str] = None      # why there is no graph client, for health
        self.graph_read: dict[str, Any] = {}        # how the newest graph read ended: one dict for every worker's eyes

    def fresh(self) -> "Readers":
        """The same eyes with their own clock: one for each piece of work, so two workers never share a bill."""
        eyes = Readers(self.pool, graph=self.graph, role=self.role, skip_writers=self.skip, now=self.now)
        eyes.graph_read = self.graph_read
        return eyes

    def graph_state(self) -> str:
        """For health. A client that was built proves no login: FalkorDB forgets the user when it restarts (issue #5267)."""
        if self.graph is None:
            return self.graph_error or "no graph client"
        if not self.graph_read:
            return "not read yet"
        return "ok" if self.graph_read["error"] is None else f"failing since {self.graph_read['since']}: {self.graph_read['error']}"

    def limit(self, sec: float) -> None:
        """No statement from here on may run longer than this."""
        self._limit_sec = min(10.0, max(0.05, sec))

    async def rows(self, sql: str, **params: Any) -> list[dict]:
        began = time.perf_counter()
        try:
            async with self.pool.connection() as conn, conn.transaction():
                await conn.execute("SET TRANSACTION READ ONLY")
                await conn.execute(f"SET LOCAL statement_timeout = {max(1, int(self._limit_sec * 1000))}")
                if self.role:
                    await conn.execute(f"SET LOCAL ROLE {self.role}")
                    await conn.execute("SET LOCAL search_path = orion_scope, public")
                return list(await (await conn.execute(sql, params or None)).fetchall())
        finally:
            self.seconds += time.perf_counter() - began

    async def open(self, ref: str, *, domain: str, limit_sec: float = 10.0) -> Opened:
        """Never raises: ``unavailable`` carries the reason."""
        began = self.seconds
        self.limit(limit_sec)
        got = Opened(ref)
        try:
            async with asyncio.timeout(self._limit_sec + 1.0):
                await self._open(got, domain)
        except NotThere:
            got = Opened(ref, status="not_found", reason="the read worked and there is no such record")
        except Exception as exc:  # noqa: BLE001 -- a failed read is stored as one
            got = Opened(ref, status="unavailable", reason=f"{type(exc).__name__}: {str(exc).splitlines()[0] if str(exc) else ''}"[:300])
        finally:
            self._limit_sec = 10.0
        got.db_seconds = round(self.seconds - began, 4)
        return got

    async def _open(self, got: Opened, domain: str) -> None:
        kind, ident = got.ref.split(":", 1)
        if kind not in OPENABLE:
            raise NotThere
        found = await self._graph(got, ident) if domain == "graph" and kind in ("referent", "graph_node") else False
        special = getattr(self, f"_{kind}", None)
        if special is not None:
            found = await special(got, ident) or found
        if kind in CHRONICLE_KINDS:
            found = await self._event(got) or found
        rows = await self.rows(EDGES_SQL, ref=got.ref, skip=self.skip, n=NEIGHBOURS + 1)
        got.more = got.more or len(rows) > NEIGHBOURS
        for r in rows[:NEIGHBOURS]:
            self._link(got, r["to_ref"] if r["from_ref"] == got.ref else r["from_ref"], r["evidence_ref"])
        # A thing with a name and no record of its own (a prior, a reading's subject) is opened as its neighborhood.
        if not found and not rows:
            raise NotThere
        ends = sorted({x.b for x in got.links})
        if ends:
            for r in await self.rows(DEGREE_SQL, refs=ends, skip=self.skip):
                got.degree[r["ref"]] = max(r["n"], got.degree.get(r["ref"], 0))

    def _link(self, got: Opened, raw: Any, evidence: Optional[str] = None) -> None:
        ref = openable(raw)
        if ref and ref != got.ref:
            link = StoredLink(got.ref, ref, evidence or got.ref)
            # A record that stores the same join twice (its row, and the edge made from that row) is one link.
            if all(x.b != ref for x in got.links):
                got.links.append(link)

    async def _event(self, got: Opened) -> bool:
        rows = await self.rows(EVENT_SQL, ref=got.ref)
        if not rows:
            return False
        row = rows[0]
        got.facts.setdefault("at", row["occurred_at"])
        got.facts["upstream"] = row["correlation_id"] or got.ref
        for raw in [row["subject_ref"], *(row["related_refs"] or [])]:
            self._link(got, raw)
        await self._same_run(got, row["correlation_id"])
        if domain_of(got.ref) == "body":
            at = row["occurred_at"]
            hour = at.astimezone(timezone.utc).strftime("%Y%m%dT%H")
            got.same_time += [f"energy_hour:{h}:{hour}" for h in HOSTS if f"energy_hour:{h}:{hour}" not in got.same_time]
        return True

    async def _same_run(self, got: Opened, correlation_id: Optional[str]) -> None:
        if correlation_id:
            for r in await self.rows(SAME_RUN_SQL, corr=correlation_id, ref=got.ref, no=sorted(SKIP_KINDS), n=SIBLINGS):
                self._link(got, r["event_id"], f"correlation:{correlation_id}")

    # --- one record at a time ---------------------------------------------------------------------------------------------

    async def _memory_episode(self, got: Opened, ident: str) -> bool:
        rows = await self.rows(MEMORY_SQL, id=UUID(ident))
        if not rows:
            return False
        row = rows[0]
        got.facts["at"] = row["occurred_at"]
        if row["older"]:
            self._link(got, f"memory_episode:{row['older']}")
            got.facts.update(corrects=[f"memory_episode:{row['older']}"], corrects_why="a later memory replaces it")
        for newer in {row["newer"], *(row["newer_ids"] or [])} - {None}:
            self._link(got, f"memory_episode:{newer}")
        if row["occurred_at"]:
            day = dig_day(row["occurred_at"])
            got.same_time += [r["event_id"] for r in await self.rows(
                "SELECT event_id FROM temporal_self_event WHERE event_id = ANY(%(ids)s)", ids=[f"day_letter:{day}", f"dream_day:{day}"])]
        return True

    async def _act(self, got: Opened, ident: str) -> bool:
        rows = await self.rows(ACT_SQL, id=ident)
        if not rows:
            return False
        row = rows[0]
        got.facts.update(at=row["opened_at"], upstream=row["correlation_id"] or got.ref)
        for raw in (row["goal_ref"], row["object_ref"], f"act:{row['parent_act_id']}" if row["parent_act_id"] else None):
            self._link(got, raw)
        await self._same_run(got, row["correlation_id"])
        if row["actor"] == "hub.promise" and row["closed_at"] is None:
            got.facts["open_item"] = dict(last_touch=row["opened_at"], own_gaps=[], kind_gaps=await self._pace(PROMISE_PACE_SQL))
        return True

    async def _want(self, got: Opened, ident: str) -> bool:
        events = [_json(r) for r in await self.rows(dig_wants.show_sql(ident))]
        if not events:
            return False
        times = [_time(e["at"]) for e in events]
        got.facts["at"] = times[0]
        for e in events:
            self._link(got, f"orion_want:{e['event_id']}")
            if e.get("session_id") and e.get("turn_corr"):
                self._link(got, f"chat_turn:{e['turn_corr']}", f"orion_want:{e['event_id']}")
        if events[-1]["status"] == "active":
            got.facts["open_item"] = dict(last_touch=times[-1], own_gaps=_gaps(times), kind_gaps=await self._pace(WANT_PACE_SQL))
        return True

    async def _project(self, got: Opened, ident: str) -> bool:
        rows = [_json(r) for r in await self.rows(dig_project.fetch_sql(ident))]
        if not rows:
            return False
        got.facts["at"] = _time(rows[0]["opened_at"])
        steps = await self.rows(PROJECT_STEPS_SQL, id=ident)
        for s in steps:
            self._link(got, f"project_step:{s['step_id']}")
        if rows[0]["status"] == "active":
            times = sorted([_time(rows[0]["opened_at"]), *(s["closed_at"] for s in steps if s["closed_at"])])
            got.facts["open_item"] = dict(last_touch=times[-1], own_gaps=_gaps(times), kind_gaps=await self._pace(PROJECT_PACE_SQL))
        return True

    async def _reverie_question(self, got: Opened, ident: str) -> bool:
        rows = await self.rows(QUESTION_OPEN_SQL, id=ident)
        if rows:
            got.facts["open_item"] = dict(last_touch=rows[0]["created_at"], own_gaps=[], kind_gaps=await self._pace(QUESTION_PACE_SQL))
        return bool(rows)

    async def _energy_hour(self, got: Opened, ident: str) -> bool:
        """One machine's energy in one hour. What ran in that hour is offered as "at the same time", not as a link."""
        host, _, hour = ident.partition(":")
        at = datetime.strptime(hour, "%Y%m%dT%H").replace(tzinfo=timezone.utc)
        if not await self.rows(ENERGY_SQL, host=host, at=at):
            return False
        got.facts["at"] = at
        end = at + timedelta(hours=1)
        got.same_time += [r["event_id"] for r in await self.rows(WAITS_IN_HOUR_SQL, at=at, end=end)]
        kinds = ["visual_run", "curiosity_run", "embodied_action", "embodied_body_event", "rest_transition", "chat_turn"]
        got.same_time += [r["event_id"] for r in await self.rows(AROUND_SQL, kinds=kinds, lo=at, hi=end, ref=got.ref)]
        return True

    async def _organ(self, got: Opened, ident: str) -> bool:
        rows = await self.rows(ORGAN_SQL, kind=ident) if ident in CHRONICLE_KINDS else []
        for r in sorted(rows, key=lambda r: r["occurred_at"], reverse=True):
            self._link(got, r["event_id"], r["event_id"])
        got.facts["at"] = max((r["occurred_at"] for r in rows), default=None)
        return bool(rows)

    async def _scout_look(self, got: Opened, ident: str) -> bool:
        """A sentinel's look: what it saw, and the region it looked at."""
        rows = await self.rows(LOOK_SQL, id=ident)
        if not rows:
            return False
        row = rows[0]
        got.facts.update(at=row["forecast_at"], look=row, upstream=row["upstream"])
        # A silence has no rows to follow: the way on is the organ that fell silent, and what it did last.
        self._link(got, row["region_id"].replace("chronicle:", "organ:", 1))
        for raw in (row["opened_json"] or {}).get("refs") or []:
            self._link(got, raw)
        return True

    async def _graph(self, got: Opened, node_id: str) -> bool:
        """The thing's neighborhood in the concept graph. No graph user: unavailable, never "no neighbours"."""
        if self.graph is None:
            raise RuntimeError("the read-only graph user is not set")
        try:
            found = await self._neighbours(got, node_id)
        except BaseException as exc:     # also the timeout that cancels it
            since = self.graph_read.get("since") if self.graph_read.get("error") else None
            self.graph_read.update(error=f"{type(exc).__name__}: {exc}"[:200], since=since or self.now().isoformat(timespec="seconds"))
            raise
        self.graph_read.update(error=None, since=None)
        return found

    async def _neighbours(self, got: Opened, node_id: str) -> bool:
        from types import SimpleNamespace

        from orion.substrate.neighborhood import NeighborhoodRequestV1
        from orion.substrate.neighborhood_backends import read_falkor_neighborhood

        began = time.perf_counter()
        try:
            res = await asyncio.to_thread(read_falkor_neighborhood, SimpleNamespace(_client=self.graph),
                                          NeighborhoodRequestV1(focal_node_ids=(node_id,)))
        finally:
            self.seconds += time.perf_counter() - began
        if res.degraded and not res.missing_focal_node_ids:
            raise RuntimeError(res.reason or "the graph read did not finish")
        got.more = got.more or res.truncated
        for e in [*res.internal_edges, *res.boundary_edges]:
            other = e.target.node_id if e.source.node_id == node_id else e.source.node_id
            self._link(got, graph_ref(other), f"graph_edge:{e.edge_id}")
        # A concept joined to hundreds of others in the graph has no row in experience_edge: the graph says it is a hub.
        near = {x.b.split(":", 1)[1]: x.b for x in got.links}
        began = time.perf_counter()
        try:
            counted = await asyncio.to_thread(self.graph.graph_query, GRAPH_DEGREE, {"ids": sorted(near)}) if near else []
        finally:
            self.seconds += time.perf_counter() - began
        got.degree.update({near[r["id"]]: int(r["n"]) for r in counted})
        return node_id not in res.missing_focal_node_ids

    async def _pace(self, sql: str) -> list[float]:
        return [float(r["sec"]) for r in await self.rows(sql) if r["sec"] and r["sec"] > 0]

    # --- starts, and what the joining checks ask --------------------------------------------------------------------------

    async def starts(self, clock_kinds: dict[str, str]) -> list[Start]:
        """Everything a look can start from, by domain. ``clock_kinds``: clock -> the source kind it times. A domain that cannot
        be read is named in ``starts_unread`` and stops no other one."""
        lo, out, period = self.now() - HISTORY, [], {}
        self.starts_unread = {}

        async def organ() -> list[dict]:
            clocks = {r["clock_id"]: r["sec"] for r in await self.rows(CLOCKS_SQL)}
            period.update({kind: clocks[c] for c, kind in clock_kinds.items() if clocks.get(c)})
            return await self.rows(ORGAN_STARTS, lo=lo, no=sorted(SKIP_KINDS))

        async def intention() -> list[dict]:
            wants = [_json(r)["want_id"] for r in await self.rows(dig_wants.active_sql())]
            return await self.rows(INTENTION_STARTS, lo=lo, wants=wants)
        for domain, read in (("memory", lambda: self.rows(MEMORY_STARTS)), ("graph", lambda: self.rows(GRAPH_STARTS)),
                             ("body", lambda: self.rows(BODY_STARTS, lo=lo)), ("organ", organ), ("intention", intention)):
            try:
                out += [Start(r["ref"], domain, r["first_at"], r["changed_at"], period.get(r.get("source_kind"))) for r in await read()]
            except Exception as exc:  # noqa: BLE001 -- said in health
                self.starts_unread[domain] = f"{type(exc).__name__}: {str(exc)[:200]}"
        return out

    async def labels(self, refs: Iterable[str]) -> dict[str, tuple[str, str]]:
        """ref -> its kind and its own words. A ref with no words is left out: a model could not judge it."""
        rows = await self.rows(LABELS_SQL, refs=sorted(set(refs)))
        return {r["ref"]: (str(r["kind"]), words) for r in rows if (words := " ".join(str(r["label"] or "").split())[:300])}

    async def words(self, refs: Iterable[str], *, limit_sec: float) -> dict[str, Words]:
        """Every ref with its words, or why it has none (orion/exploration/words.py). Its statements share ``limit_sec``; raises when that is over."""
        was = self._limit_sec
        self.limit(limit_sec)
        try:
            async with asyncio.timeout(self._limit_sec):
                return await read_words(lambda sql, params: self.rows(sql, **params), refs)
        finally:
            self._limit_sec = was

    async def finding_words(self, found: Iterable[ExplorationFindingV1]) -> dict[str, FindingWords]:
        """finding_id -> what it found. For an HTTP answer: what was said in a chat, and what a memory says, stay in the database."""
        self.limit(3.0)         # each statement: a page does not wait on a slow database
        return await read_finding_words(lambda sql, params: self.rows(sql, **params), [f.model_dump() for f in found], private=False)

    async def degrees(self, refs: Iterable[str]) -> dict[str, int]:
        refs = sorted(set(refs))
        return {r["ref"]: r["n"] for r in await self.rows(DEGREE_SQL, refs=refs, skip=self.skip)} if refs else {}

    async def named_at(self, refs: Iterable[str], since: datetime) -> dict[str, datetime]:
        """The newest record after ``since`` that names each of these. One that no such record names is left out."""
        refs = sorted(set(refs))
        if not refs:
            return {}
        was, self._limit_sec = self._limit_sec, min(self._limit_sec, NAMED_SEC)
        try:
            return {r["ref"]: r["at"] for r in await self.rows(NAMED_SQL, refs=refs, lo=since, skip=self.skip, no=sorted(NO_NEWS))}
        finally:
            self._limit_sec = was

    async def joined(self, a: str, c: str) -> bool:
        return (await self.rows(BOTH_NAMED_SQL, a=a, c=c, skip=self.skip))[0]["joined"]

    async def touches(self, thing: str, lo: datetime) -> tuple[list[dict], list[tuple[str, str]]]:
        """Every organ's record about a thing, and which record each was made from."""
        rows = await self.rows(TOUCHES_SQL, thing=thing, lo=lo, skip=self.skip, no=sorted(SKIP_KINDS))
        fed = [(r["from_ref"], r["to_ref"]) for r in await self.rows(FED_BY_SQL, refs=[r["record"] for r in rows], skip=self.skip)]
        return rows, fed + [(r["record"], f"correlation:{r['correlation_id']}") for r in rows if r["correlation_id"]]


_REFERENT_NODE = re.compile(r"referent-")


def graph_ref(node_id: str) -> str:
    return f"referent:{node_id}" if _REFERENT_NODE.match(node_id) else f"graph_node:{node_id}"


def dig_day(at: datetime) -> str:
    """The Denver day, as the letters and the day dreams are named."""
    from orion.dig.days import ZONE

    return at.astimezone(ZONE).date().isoformat()


def _json(row: dict) -> dict:
    value = row["row_to_json"]
    return json.loads(value) if isinstance(value, str) else value


def _time(value: Any) -> datetime:
    at = value if isinstance(value, datetime) else datetime.fromisoformat(str(value))
    return at if at.tzinfo else at.replace(tzinfo=timezone.utc)


def _gaps(times: Sequence[datetime]) -> list[float]:
    ts = sorted(times)
    return [(b - a).total_seconds() for a, b in zip(ts, ts[1:]) if b > a]


__all__ = ["CHRONICLE_KINDS", "DOMAIN_OF", "GRAPH_HOPS", "NO_NEWS", "Readers", "SKIP_KINDS", "domain_of", "graph_ref", "openable"]
