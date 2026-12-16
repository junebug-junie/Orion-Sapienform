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
RECOVER = "UPDATE exploration_work SET state = 'admitted', waiting_on = 'restarted' WHERE state = 'running' AND NOT (work_id = ANY(%(here)s))"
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

    async def next_in_line(self, *, started: bool = False) -> Optional[ExplorationWorkV1]:
        """The oldest admitted request; ``started``: only one that was already begun."""
        got = await self.work("state = 'admitted' AND (started_at IS NOT NULL OR NOT %(s)s)", {"s": started}, limit=1)
        return got[0] if got else None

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

    async def spent(self, since: datetime) -> list[tuple[datetime, float]]:
        rows = await self._do("SELECT coalesce(started_at, requested_at) AS at, db_seconds + pick_seconds AS sec FROM exploration_work "
                              "WHERE requested_at > %(lo)s AND state <> 'refused'", {"lo": since})
        return [(r["at"], r["sec"]) for r in rows]

    async def recent_starts(self, since: datetime) -> list[tuple[str, str, datetime]]:
        rows = await self._do("SELECT start_ref, kind, requested_at FROM exploration_work WHERE requested_at > %(lo)s "
                              "AND state <> 'refused' AND mode <> 'check'", {"lo": since})
        return [(r["start_ref"], r["kind"], r["requested_at"]) for r in rows]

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
        """How many pieces of work opened each ref. One chain counts once, however many looks it made."""
        refs = sorted(set(refs))
        rows = await self._do("SELECT r AS ref, count(DISTINCT w.chain_id) AS n FROM exploration_work w, unnest(w.opened_refs) r "
                              "WHERE w.opened_refs && %(refs)s::text[] AND r = ANY(%(refs)s::text[]) GROUP BY r", {"refs": refs}) if refs else []
        return {r["ref"]: r["n"] for r in rows}

    async def cost(self, since: datetime) -> list[dict]:
        """The measured price of one look, by domain, choosing included. A look cut by its own limit, or failed, was paid for too."""
        return await self._do("""
SELECT domain, count(*) AS looks, count(*) FILTER (WHERE state = 'stopped') AS stopped, count(*) FILTER (WHERE state = 'failed') AS failed,
       avg(db_seconds) AS read_mean, avg(pick_seconds) AS pick_mean,
       percentile_cont(0.5) WITHIN GROUP (ORDER BY db_seconds + pick_seconds) AS total_p50,
       percentile_cont(0.95) WITHIN GROUP (ORDER BY db_seconds + pick_seconds) AS total_p95,
       avg(db_seconds + pick_seconds) AS total_mean, avg(wall_seconds) AS wall_mean, min(finished_at) AS since
FROM exploration_work WHERE finished_at > %(lo)s AND started_at IS NOT NULL AND state IN ('done', 'stopped', 'failed') AND mode <> 'check' GROUP BY domain ORDER BY domain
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
