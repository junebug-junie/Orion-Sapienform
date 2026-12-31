"""The explorers' ledger in Postgres. This service is the only writer of these four tables, and writes nothing else.

A statement here runs as the service's own login (role orion_explorer), except the two that read the sentinels' looks: those run as
orion_readonly, through the views Orion reads. Reading the rest of the mesh is app/readers.py.
"""

from __future__ import annotations

import time
from datetime import datetime, timedelta
from typing import Any, Iterable, Optional, Sequence

from psycopg.types.json import Jsonb
from pydantic import BaseModel

from orion.exploration.rules import ASKED_FOR, DIRECTION_REF, OPENED_ITS_START
from orion.schemas.agenda import REQUEST_REF
from orion.schemas.exploration import ExplorationFindingV1, ExplorationWorkV1, LinkCandidateV1, WorkChainV1
from orion.schemas.scout import MODE_TEST_WINDOW

TABLES: dict[str, type[BaseModel]] = {"work_chain": WorkChainV1, "exploration_work": ExplorationWorkV1,
                                      "exploration_finding": ExplorationFindingV1, "link_candidate": LinkCandidateV1}
KEYS = {"work_chain": "chain_id", "exploration_work": "work_id", "exploration_finding": "finding_id",
        "link_candidate": "candidate_id"}
IN_LINE = ("requested", "admitted", "running")


def cols(table: str) -> tuple[str, ...]:
    return tuple(TABLES[table].model_fields)


def insert_sql(table: str) -> str:
    names = cols(table)
    return f"INSERT INTO {table} ({', '.join(names)}) VALUES ({', '.join(f'%({c})s' for c in names)}) ON CONFLICT DO NOTHING"


def update_sql(table: str) -> str:
    key = KEYS[table]
    return f"UPDATE {table} SET {', '.join(f'{c} = %({c})s' for c in cols(table) if c != key)} WHERE {key} = %({key})s"


INSERT_CHAIN = insert_sql("work_chain")
INSERT_WORK = insert_sql("exploration_work")
SAVE_WORK = update_sql("exploration_work")
INSERT_FINDING = insert_sql("exploration_finding")
INSERT_CANDIDATE = insert_sql("link_candidate")
SAVE_CANDIDATE = update_sql("link_candidate")
CLOSE_CHAIN = """
UPDATE work_chain c SET state = 'closed', closed_at = %(at)s WHERE c.chain_id = %(chain_id)s AND c.state = 'open'
  AND NOT EXISTS (SELECT 1 FROM exploration_work w WHERE w.chain_id = c.chain_id AND w.state = ANY(%(line)s))
"""
# A process that stopped left its work half done. What it stored stays, and the work goes back in line.
# An investigation is run by orion-durable-runs, which goes on with it by itself: it never stands in this line.
RECOVER = ("UPDATE exploration_work SET state = 'admitted', waiting_on = 'restarted' "
           "WHERE state = 'running' AND kind = 'explorer' AND NOT (work_id = ANY(%(here)s))")
REOPEN_CHAIN = "UPDATE work_chain SET state = 'open', closed_at = NULL WHERE chain_id = %(chain_id)s AND state = 'closed'"
WAITED = """
UPDATE exploration_work SET waited_seconds = waited_seconds + %(sec)s, waiting_on = %(on)s WHERE state = 'admitted'
"""
HELD_BACK = "UPDATE exploration_work SET waiting_on = %(on)s WHERE state = 'admitted' AND waiting_on IS DISTINCT FROM %(on)s"
EXPIRE = """
UPDATE exploration_work SET state = 'stopped', finished_at = %(at)s, reason = 'expired: waited on ' || coalesce(waiting_on, 'a worker')
WHERE state = 'admitted' AND waited_seconds > %(sec)s RETURNING chain_id
"""
# The blinded columns picked_by and reach are not read: the service has no use for them.
CHANGED_LOOKS = """
SELECT DISTINCT ON (l.region_id, l.changed_since) l.look_id, l.region_id FROM scout_look l
CROSS JOIN LATERAL (
  SELECT count(*) FILTER (WHERE w.state IN ('done', 'stopped')) AS followed, count(*) FILTER (WHERE w.state = 'failed') AS failed,
         count(*) FILTER (WHERE w.state = ANY(%(line)s) OR w.requested_at > %(recent)s) AS lately
    FROM scout_look p JOIN work_chain c ON c.root_ref = 'scout_look:' || p.look_id
    JOIN exploration_work w ON w.chain_id = c.chain_id AND w.start_ref = c.root_ref
   WHERE p.region_id = l.region_id AND p.changed_since IS NOT DISTINCT FROM l.changed_since) f
WHERE l.status = 'changed' AND l.forecast_at > %(lo)s AND f.lately = 0 AND f.failed < 3
  AND CASE WHEN %(shadow)s THEN f.followed = 0
           -- Once followed (in shadow, then), an episode that has closed stays as it is: the end of shadow brings back no old one.
           ELSE (f.followed = 0 OR NOT EXISTS (SELECT 1 FROM scout_look n WHERE n.region_id = l.region_id AND n.status = 'stable'
                                                AND n.forecast_at > l.forecast_at))
            AND NOT EXISTS (SELECT 1 FROM exploration_finding x JOIN scout_look p ON p.look_id = x.look_id WHERE x.kind = 'deviation'
                             AND p.region_id = l.region_id AND p.changed_since IS NOT DISTINCT FROM l.changed_since) END
ORDER BY l.region_id, l.changed_since, l.forecast_at
"""
# An episode is one region and one changed_since. Closed: the region has had a stable look since.
SENTINEL_CHANGES = """
SELECT count(*) AS episodes, count(*) FILTER (WHERE found) AS with_a_finding, count(*) FILTER (WHERE NOT found AND NOT closed) AS open_without_one,
       count(*) FILTER (WHERE NOT found AND closed) AS closed_without_one
  FROM (SELECT EXISTS (SELECT 1 FROM exploration_finding x WHERE x.kind = 'deviation' AND x.look_id = ANY(e.looks)) AS found,
               EXISTS (SELECT 1 FROM scout_look n WHERE n.region_id = e.region_id AND n.status = 'stable' AND n.forecast_at > e.newest) AS closed
          FROM (SELECT region_id, changed_since, array_agg(look_id) AS looks, max(forecast_at) AS newest
                  FROM scout_look WHERE status = 'changed' GROUP BY 1, 2) e) t
"""
# The things a finding opened are the records it rests on. One that a finding still standing rests on too goes on counting.
VISITS = """
SELECT r AS ref, count(DISTINCT w.chain_id) AS n FROM exploration_work w, unnest(w.opened_refs) r
 WHERE w.opened_refs && %(refs)s::text[] AND r = ANY(%(refs)s::text[])
   AND NOT (w.result_json ? 'set_aside'
            AND EXISTS (SELECT 1 FROM exploration_finding f WHERE f.work_id = w.work_id AND r = ANY(f.evidence_refs)
                           AND w.result_json->'set_aside' ? f.finding_id)
            AND NOT EXISTS (SELECT 1 FROM exploration_finding f WHERE f.work_id = w.work_id AND r = ANY(f.evidence_refs)
                               AND NOT w.result_json->'set_aside' ? f.finding_id))
 GROUP BY r
"""
SET_ASIDE = """
UPDATE exploration_work w
   SET result_json = jsonb_set(coalesce(w.result_json, '{}'), '{set_aside}',
         (SELECT jsonb_agg(DISTINCT x) FROM jsonb_array_elements(coalesce(w.result_json->'set_aside', '[]') || to_jsonb(f.ids)) x))
  FROM (SELECT work_id, array_agg(finding_id) AS ids FROM exploration_finding WHERE finding_id = ANY(%(ids)s) GROUP BY work_id) f
 WHERE w.work_id = f.work_id AND NOT (w.state = ANY(%(line)s)) AND NOT coalesce(w.result_json->'set_aside', '[]') @> to_jsonb(f.ids)
"""
OPENED_AT = """
SELECT ref, max(at) AS at FROM (
  SELECT s->>'ref' AS ref, (s->>'at')::timestamptz AS at FROM exploration_work w, jsonb_array_elements(w.steps_json) s
   WHERE w.mode <> 'check' AND coalesce(w.finished_at, 'infinity') > %(lo)s
  -- A look that broke before it stored a step tried its start.
  UNION ALL SELECT start_ref, started_at FROM exploration_work WHERE mode <> 'check' AND started_at > %(lo)s AND finished_at IS NOT NULL) x
 WHERE ref = ANY(%(refs)s) AND at > %(lo)s GROUP BY ref
"""
# The starts that still owe the graph look which failed while the graph login was gone (issue #6025). ``last_fail`` is a start's newest login
# failure, and only what came after it counts: a graph look that opened the start pays the debt, a row that wrote it off ends it, and a
# look of this repair that failed is a try. So a second outage makes a new debt, and no try can be a login failure. A memory look is
# not a graph look, a refused row says nothing about the graph, and a look stopped before it opened its start (an answer, a limit, too
# long in line) looked at nothing: it neither pays nor counts as a try.
GRAPH_DEBT = f"""
WITH fails AS (SELECT start_ref, max(requested_at) AS last_fail FROM exploration_work
                WHERE kind = 'explorer' AND mode <> 'check' AND domain = 'graph' AND state = 'failed' AND reason LIKE ANY(%(why)s) GROUP BY start_ref)
SELECT f.start_ref, f.last_fail, a.tries, a.last_ask, a.last_reason
  FROM fails f CROSS JOIN LATERAL (
       SELECT count(*) FILTER (WHERE x.state = 'failed' AND x.requested_at > f.last_fail) AS tries, max(x.requested_at) AS last_ask,
              (array_agg(x.reason ORDER BY x.requested_at DESC) FILTER (WHERE x.state = 'failed' AND x.requested_at > f.last_fail))[1] AS last_reason
         FROM exploration_work x WHERE x.kind = 'explorer' AND x.asked_by = %(by)s || f.start_ref) a
 WHERE NOT EXISTS (SELECT 1 FROM exploration_work o WHERE o.start_ref = f.start_ref AND o.requested_at > f.last_fail
                     AND ((o.mode <> 'check' AND {OPENED_ITS_START}) OR starts_with(o.reason, %(off)s)))
 ORDER BY f.last_fail, f.start_ref
"""
# The share of the looks this repair took, with the looks its own looks asked for, when it last started one, and how many receipts it wrote and when.
# ``other_graph_failures_24h``: graph looks that failed for a reason the debt does not know. A login failure in new words would show up there.
GRAPH_DEBT_SHARE = """
SELECT count(*) FILTER (WHERE requested_at > %(lo)s AND state <> 'refused' AND chain_id IN (
         SELECT r.chain_id FROM exploration_work r WHERE starts_with(r.asked_by, %(by)s))) AS debt_looks_24h,
       count(*) FILTER (WHERE requested_at > %(lo)s AND state <> 'refused') AS all_looks_24h,
       count(*) FILTER (WHERE starts_with(reason, %(off)s)) AS written_off,
       max(requested_at) FILTER (WHERE state <> 'refused' AND starts_with(asked_by, %(by)s)) AS last_look,
       max(requested_at) FILTER (WHERE starts_with(reason, %(off)s)) AS last_write_off,
       count(*) FILTER (WHERE requested_at > %(lo)s AND domain = 'graph' AND state = 'failed' AND mode <> 'check'
                          AND coalesce(reason, '') NOT LIKE ALL(%(why)s)) AS other_graph_failures_24h
  FROM exploration_work WHERE kind = 'explorer'
"""
NOT_MADE_YET = {"UndefinedTable", "InsufficientPrivilege"}   # scout_look before its migration or its grant


class Store:
    def __init__(self, pool: Any, role: Optional[str] = "orion_readonly") -> None:
        self.pool, self.role = pool, role
        self.seconds = 0.0      # the ledger's own database time, charged to choosing
        self.looks_error: Optional[str] = None

    async def _do(self, sql: str, params: Any = None) -> Any:
        began = time.perf_counter()
        try:
            async with self.pool.connection() as conn:
                cur = await conn.execute(sql, params)
                return list(await cur.fetchall()) if cur.description else cur.rowcount
        finally:
            self.seconds += time.perf_counter() - began

    async def _as_orion(self, sql: str, params: Any = None) -> list[dict]:
        """As Orion's read role, views first. The login has no right on ``scout_look``, so no query here can read the arm while it is hidden."""
        began = time.perf_counter()
        try:
            async with self.pool.connection() as conn, conn.transaction():
                await conn.execute("SET TRANSACTION READ ONLY")
                if self.role:
                    await conn.execute(f"SET LOCAL ROLE {self.role}")
                    await conn.execute("SET LOCAL search_path = orion_scope, public")
                return list(await (await conn.execute(sql, params)).fetchall())
        finally:
            self.seconds += time.perf_counter() - began

    @staticmethod
    def _params(row: BaseModel) -> dict[str, Any]:
        out = {c: getattr(row, c) for c in type(row).model_fields}
        for c, v in out.items():
            if c.endswith("_json") and v is not None:
                out[c] = Jsonb(row.model_dump(mode="json", include={c})[c])
        return out

    async def add_work(self, work: ExplorationWorkV1, chain: Optional[WorkChainV1] = None) -> None:
        """With its new chain, in one transaction: a chain with no work in it would hide the look it started from."""
        began = time.perf_counter()
        try:
            async with self.pool.connection() as conn, conn.transaction():
                if chain is not None:
                    await conn.execute(INSERT_CHAIN, self._params(chain))
                await conn.execute(INSERT_WORK, self._params(work))
        finally:
            self.seconds += time.perf_counter() - began

    async def save_work(self, work: ExplorationWorkV1) -> None:
        await self._do(SAVE_WORK, self._params(work))

    async def give_up(self, work_id: str, chain_id: str, at: datetime, reason: str, db_seconds: float) -> None:
        """The end of a look whose row can not be stored whole: without its steps and its result."""
        await self._do("UPDATE exploration_work SET state = 'failed', reason = %(why)s, finished_at = %(at)s, db_seconds = %(sec)s "
                       "WHERE work_id = %(w)s", {"w": work_id, "at": at, "why": reason.replace("\x00", ""), "sec": db_seconds})
        await self.close_chain(chain_id, at)

    async def add_finding(self, finding: ExplorationFindingV1) -> None:
        await self._do(INSERT_FINDING, self._params(finding))

    async def add_candidate(self, row: LinkCandidateV1) -> bool:
        return bool(await self._do(INSERT_CANDIDATE, self._params(row)))

    async def save_candidate(self, row: LinkCandidateV1) -> None:
        await self._do(SAVE_CANDIDATE, self._params(row))

    async def close_chain(self, chain_id: str, at: datetime) -> None:
        await self._do(CLOSE_CHAIN, {"chain_id": chain_id, "at": at, "line": list(IN_LINE)})

    async def reopen_chain(self, chain_id: str) -> None:
        """Another investigation goes on from one that had ended."""
        await self._do(REOPEN_CHAIN, {"chain_id": chain_id})

    async def recover(self, here: Iterable[str] = ()) -> int:
        """Put back in line what is stored as running and is not (``here``: what is)."""
        return await self._do(RECOVER, {"here": list(here)})

    async def waited(self, seconds: float, on: str) -> None:
        await self._do(WAITED, {"sec": seconds, "on": on})

    async def held_back(self, on: str) -> None:
        await self._do(HELD_BACK, {"on": on})

    async def expire(self, after_sec: float, at: datetime) -> int:
        rows = await self._do(EXPIRE, {"sec": after_sec, "at": at})
        for chain_id in {r["chain_id"] for r in rows}:
            await self.close_chain(chain_id, at)
        return len(rows)

    # --- what the coordinator asks before it decides --------------------------------------------------------------------------

    async def work(self, where: str, params: dict[str, Any], *, order: str = "requested_at", limit: int = 500) -> list[ExplorationWorkV1]:
        rows = await self._do(f"SELECT {', '.join(cols('exploration_work'))} FROM exploration_work WHERE {where} "
                              f"ORDER BY {order} LIMIT {int(limit)}", params)
        return [ExplorationWorkV1.model_validate(r) for r in rows]

    async def next_in_line(self, *, started: bool = False, prime: bool = False) -> Optional[ExplorationWorkV1]:
        """The oldest admitted request; ``started``: only one that was already begun; ``prime``: only a look Prime asked for."""
        got = await self.work("state = 'admitted' AND kind = 'explorer' AND (started_at IS NOT NULL OR NOT %(s)s) AND (starts_with(asked_by, %(p)s) OR NOT %(o)s)",
                              {"s": started, "p": REQUEST_REF, "o": prime}, limit=1)
        return got[0] if got else None

    async def asked_already(self, request_ids: Iterable[str]) -> set[str]:
        """Which of the looks Prime asked for are in the ledger, refused ones too."""
        rows = await self._do("SELECT asked_by FROM exploration_work WHERE asked_by = ANY(%(a)s)", {"a": [REQUEST_REF + r for r in request_ids]})
        return {r["asked_by"].removeprefix(REQUEST_REF) for r in rows}

    async def request_of(self, chain_id: str) -> Optional[str]:
        """The look Prime asked for that this chain grew from."""
        rows = await self._do("SELECT asked_by FROM exploration_work WHERE chain_id = %(c)s AND parent_id IS NULL AND starts_with(asked_by, %(p)s)",
                              {"c": chain_id, "p": REQUEST_REF})
        return rows[0]["asked_by"].removeprefix(REQUEST_REF) if rows else None

    async def set_aside(self, finding_ids: Iterable[str]) -> int:
        """Prime or Juniper set these aside. Written on the work that found each, once that work has ended: the agenda forgets its answers,
        and a finding's own row is never edited. How many pieces of work it was news for."""
        return await self._do(SET_ASIDE, {"ids": sorted(set(finding_ids)), "line": list(IN_LINE)}) if finding_ids else 0

    async def opened_at(self, refs: Iterable[str], since: datetime) -> dict[str, datetime]:
        """When a look last opened each of these after ``since``, or tried to. Checking a possible link is not a look."""
        refs = sorted(set(refs))
        rows = await self._do(OPENED_AT, {"refs": refs, "lo": since}) if refs else []
        return {r["ref"]: r["at"] for r in rows}

    async def chain_work(self, chain_id: str) -> list[ExplorationWorkV1]:
        return await self.work("chain_id = %(c)s", {"c": chain_id})

    async def chain(self, chain_id: str) -> Optional[tuple[WorkChainV1, list[ExplorationWorkV1], list[ExplorationFindingV1]]]:
        rows = await self._do(f"SELECT {', '.join(cols('work_chain'))} FROM work_chain WHERE chain_id = %(c)s", {"c": chain_id})
        if not rows:
            return None
        found = await self._do(f"SELECT {', '.join(cols('exploration_finding'))} FROM exploration_finding WHERE chain_id = %(c)s "
                               "ORDER BY found_at", {"c": chain_id})
        return (WorkChainV1.model_validate(rows[0]), await self.chain_work(chain_id),
                [ExplorationFindingV1.model_validate(r) for r in found])

    async def spent(self, since: datetime) -> list[tuple[datetime, float, float]]:
        """When each look started, what it read, and what choosing it cost."""
        rows = await self._do("SELECT coalesce(started_at, requested_at) AS at, db_seconds, pick_seconds FROM exploration_work "
                              "WHERE requested_at > %(lo)s AND state <> 'refused'", {"lo": since})
        return [(r["at"], r["db_seconds"], r["pick_seconds"]) for r in rows]

    async def recent_starts(self, since: datetime, *, asked_for: bool = False) -> list[tuple[str, str, datetime]]:
        """``asked_for``: only the looks Prime or Juniper asked for."""
        rows = await self._do("SELECT start_ref, kind, requested_at FROM exploration_work WHERE requested_at > %(lo)s "
                              "AND state <> 'refused' AND mode <> 'check' "
                              "AND (NOT %(a)s OR EXISTS (SELECT 1 FROM unnest(%(p)s::text[]) p WHERE starts_with(asked_by, p)))",
                              {"lo": since, "a": asked_for, "p": list(ASKED_FOR)})
        return [(r["start_ref"], r["kind"], r["requested_at"]) for r in rows]

    async def starts_in_line(self) -> set[str]:
        """Where the looks start that wait or run now, however long ago they were asked for."""
        rows = await self._do("SELECT DISTINCT start_ref FROM exploration_work WHERE state = ANY(%(line)s) AND kind = 'explorer' AND mode <> 'check'", {"line": list(IN_LINE)})
        return {r["start_ref"] for r in rows}

    async def graph_debt(self, reasons: Iterable[str], asked_by: str, written_off: str) -> list[dict[str, Any]]:
        """Starts that still owe the graph look which failed while the graph login was gone (issue #6025), oldest failure first.
        ``reasons``: what those failures say; ``asked_by``: the prefix of the looks this repair asks for; ``written_off``: how a start
        recorded untested on purpose says so. No window: a start owes until a row says otherwise."""
        return await self._do(GRAPH_DEBT, {"why": [f"%{r}%" for r in reasons], "by": asked_by, "off": written_off})

    async def graph_debt_share(self, since: datetime, reasons: Iterable[str], asked_by: str, written_off: str) -> dict[str, Any]:
        return (await self._do(GRAPH_DEBT_SHARE, {"lo": since, "why": [f"%{r}%" for r in reasons], "by": asked_by, "off": written_off}))[0]

    async def last_looks(self, since: datetime) -> dict[str, datetime]:
        """When each domain was last looked at from a start the coordinator chose. A request or a check is not that. None since: due."""
        rows = await self._do("SELECT domain, max(requested_at) AS at FROM exploration_work "
                              "WHERE requested_at > %(lo)s AND mode IN ('due', 'coverage', 'wandering', 'context_led') AND state <> 'refused' "
                              "GROUP BY domain", {"lo": since})
        return {r["domain"]: r["at"] for r in rows}

    async def visited(self, since: datetime) -> dict[str, datetime]:
        """When each thing was last looked at. A start that could not be read was not."""
        rows = await self._do("SELECT r AS ref, max(coalesce(w.finished_at, w.started_at)) AS at FROM exploration_work w, "
                              "unnest(CASE WHEN w.state = 'failed' THEN w.opened_refs ELSE array_append(w.opened_refs, w.start_ref) END) r "
                              "WHERE w.started_at > %(lo)s GROUP BY r", {"lo": since})
        return {r["ref"]: r["at"] for r in rows}

    async def visits(self, refs: Iterable[str]) -> dict[str, int]:
        """How many pieces of work opened each ref. One chain counts once, however many looks it made. What only a set-aside finding
        rests on does not count."""
        refs = sorted(set(refs))
        rows = await self._do(VISITS, {"refs": refs}) if refs else []
        return {r["ref"]: r["n"] for r in rows}

    async def cost(self, since: datetime) -> list[dict]:
        """The measured price of one look, by domain, choosing included. A look cut by its own limit, or failed, was paid for too."""
        return await self._do("""
SELECT domain, count(*) AS looks, count(*) FILTER (WHERE state = 'stopped') AS stopped, count(*) FILTER (WHERE state = 'failed') AS failed,
       avg(db_seconds) AS read_mean, avg(pick_seconds) AS pick_mean,
       percentile_cont(0.5) WITHIN GROUP (ORDER BY db_seconds + pick_seconds) AS total_p50,
       percentile_cont(0.95) WITHIN GROUP (ORDER BY db_seconds + pick_seconds) AS total_p95,
       avg(db_seconds + pick_seconds) AS total_mean, avg(wall_seconds) AS wall_mean, min(finished_at) AS since
FROM exploration_work WHERE finished_at > %(lo)s AND started_at IS NOT NULL AND state IN ('done', 'stopped', 'failed') AND kind = 'explorer' AND mode <> 'check' GROUP BY domain ORDER BY domain
""", {"lo": since})

    async def changed_looks(self, since: datetime, *, recent: datetime, shadow: bool) -> list[dict]:
        """The first changed look of each episode that still needs a follow-up. In shadow: none ended yet. After it: no finding yet, so
        an episode still open makes its one then. Tried again after ``recent``, and no more once three failed. No table or no grant
        yet: none, and health says so."""
        try:
            rows = await self._as_orion(CHANGED_LOOKS, {"lo": since, "recent": recent, "shadow": shadow, "line": list(IN_LINE)})
        except Exception as exc:  # noqa: BLE001
            if type(exc).__name__ not in NOT_MADE_YET:
                raise
            self.looks_error = f"scout_look: {type(exc).__name__}"
            return []
        self.looks_error = None
        return rows

    async def sentinel_changes(self) -> Optional[dict[str, int]]:
        """How many of the sentinels' changes became a finding, and how many closed without one: in shadow, all of them. None: unread."""
        try:
            return dict((await self._as_orion(SENTINEL_CHANGES))[0])
        except Exception as exc:  # noqa: BLE001
            if type(exc).__name__ not in NOT_MADE_YET:
                raise
            return None

    # --- findings and possible links -------------------------------------------------------------------------------------------

    async def findings(self, since: datetime, *, limit: int = 200, things: Optional[Sequence[str]] = None,
                       work_id: Optional[str] = None) -> list[ExplorationFindingV1]:
        """The newest ``limit``; with ``things``, every one about any of them; with ``work_id``, only that look's."""
        which = f"LIMIT {int(limit)}" if things is None else ""
        rows = await self._do(f"SELECT {', '.join(cols('exploration_finding'))} FROM exploration_finding WHERE found_at > %(lo)s "
                              f"AND (%(t)s::text[] IS NULL OR things && %(t)s::text[]) AND (%(w)s::text IS NULL OR work_id = %(w)s) ORDER BY found_at DESC {which}",
                              {"lo": since, "w": work_id, "t": None if things is None else list(things)})
        return [ExplorationFindingV1.model_validate(r) for r in rows]

    async def findings_by_id(self, finding_ids: Sequence[str]) -> list[ExplorationFindingV1]:
        rows = await self._do(f"SELECT {', '.join(cols('exploration_finding'))} FROM exploration_finding WHERE finding_id = ANY(%(ids)s)",
                              {"ids": list(finding_ids)})
        return [ExplorationFindingV1.model_validate(r) for r in rows]

    async def candidates(self, where: str, params: dict[str, Any], *, limit: int = 100) -> list[LinkCandidateV1]:
        rows = await self._do(f"SELECT {', '.join(cols('link_candidate'))} FROM link_candidate WHERE {where} "
                              f"ORDER BY proposed_at LIMIT {int(limit)}", params)
        return [LinkCandidateV1.model_validate(r) for r in rows]

    async def last_proposed(self, by: str) -> Optional[datetime]:
        return (await self._do("SELECT max(proposed_at) AS at FROM link_candidate WHERE proposed_by = %(by)s", {"by": by}))[0]["at"]

    # --- the comparison of modes ------------------------------------------------------------------------------------------------

    async def open_mode_test(self, closes_at: datetime) -> bool:
        """Store when the comparison closes; the hidden fields are hidden from then on. The first time stays: a later look moves nothing."""
        return bool(await self._do("INSERT INTO experience_blind_window (window_id, closes_at) VALUES (%(w)s, %(at)s) ON CONFLICT DO NOTHING",
                                   {"w": MODE_TEST_WINDOW, "at": closes_at}))

    async def mode_test_too_short(self, until: datetime) -> bool:
        """The stored closing time is before ``until`` and no context-led look was ever stored: a row left over from something else."""
        return (await self._do("SELECT EXISTS (SELECT 1 FROM experience_blind_window WHERE window_id = %(w)s AND closes_at < %(at)s) "
                               "AND NOT EXISTS (SELECT 1 FROM exploration_work WHERE mode = 'context_led' AND state <> 'refused') AS short",
                               {"w": MODE_TEST_WINDOW, "at": until}))[0]["short"]

    async def hiding(self) -> bool:
        """Whether the fields of the comparison of modes are hidden now. Cannot be read: hidden."""
        try:
            async with self.pool.connection() as conn, conn.transaction():
                if self.role:
                    await conn.execute(f"SET LOCAL ROLE {self.role}")
                row = await (await conn.execute("SELECT EXISTS (SELECT 1 FROM public.experience_blind_window WHERE window_id = %s "
                                                "AND closes_at > now()) AS hidden", (MODE_TEST_WINDOW,))).fetchone()
            return bool(row["hidden"])
        except Exception:  # noqa: BLE001
            return True

    async def direction_looks(self) -> dict[str, Any]:
        """Every look an answer's direction opened, with no window: how each ended, and what its chain found. A refused one is counted too."""
        rows = await self._do("SELECT state, count(*) AS n FROM exploration_work WHERE starts_with(asked_by, %(p)s) GROUP BY 1", {"p": DIRECTION_REF})
        found = await self._do("SELECT count(*) AS n FROM exploration_finding WHERE chain_id IN "
                               "(SELECT chain_id FROM exploration_work WHERE starts_with(asked_by, %(p)s))", {"p": DIRECTION_REF})
        return {"looks": sum(r["n"] for r in rows), "by_state": {r["state"]: r["n"] for r in rows}, "findings": found[0]["n"] if found else 0}

    async def counts(self, since: datetime) -> dict[str, Any]:
        rows = await self._do("SELECT state, split_part(coalesce(reason, ''), ':', 1) AS reason, count(*) AS n FROM exploration_work "
                              "WHERE requested_at > %(lo)s GROUP BY 1, 2", {"lo": since})
        found = await self._do("SELECT kind, count(*) AS n FROM exploration_finding WHERE found_at > %(lo)s GROUP BY 1", {"lo": since})
        links = await self._do("SELECT state, count(*) AS n FROM link_candidate GROUP BY 1")
        out: dict[str, Any] = {"work": {}, "why_not": {}, "findings": {r["kind"]: r["n"] for r in found},
                               "possible_links": {r["state"]: r["n"] for r in links}}
        for r in rows:
            out["work"][r["state"]] = out["work"].get(r["state"], 0) + r["n"]
            if r["state"] in ("refused", "failed", "stopped"):
                out["why_not"][r["reason"]] = out["why_not"].get(r["reason"], 0) + r["n"]
        return out


DAY = timedelta(days=1)
__all__: Sequence[str] = ["DAY", "KEYS", "Store", "TABLES", "cols"]
