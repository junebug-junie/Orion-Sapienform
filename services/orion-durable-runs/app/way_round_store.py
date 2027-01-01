"""The reads of The way round, part 6a and 6b: words for the now's rows, and the rows a stored link ties to what a reader is about.

The rules are pure (orion/way_round/words.py, seats.py). Nothing here writes, and nothing here can fail a now: a read that breaks or
is late is logged, and the now is the one it was without it. Columns are named, so an experiment's arm never comes along."""
from __future__ import annotations

import asyncio
import logging
from datetime import datetime
from typing import Any, Callable, Collection, Iterable, Mapping, Optional, Sequence

from orion.schemas.orion_pursuit import LIVE_STATES
from orion.wants.story import as_time, fold_wants, held_wants
from orion.way_round import seats as S
from orion.way_round import words as W
from orion.way_round.holds import ABOUT_HELD_FROM, WORDS_HELD_FROM

logger = logging.getLogger("orion-durable-runs.way_round")

STATEMENT_TIMEOUT_MS = 2500
GRAPH_SEC = 2.0
WORDS_SEC = 4.0
SEATS_SEC = 5.0

# Every event of the wants that were ever held, and of the ones asked about. held_wants decides which still are.
WANT_EVENTS_SQL = """
SELECT e.event_id, e.want_id, e.action, e.words, e.because, e.status, e.at, e.turn_corr, e.supersedes_event_id, e.also_supersedes,
  e.stored_at, e.about, e.wait_for, e.expect, e.serves, e.from_need
FROM orion_want_event e
WHERE e.at <= %(at)s AND (e.want_id = ANY(%(ids)s::text[])
  OR e.want_id IN (SELECT x.want_id FROM orion_want_event x WHERE x.action = 'held' AND x.at <= %(at)s))
"""
TOUCHES_SQL = "SELECT want_id, record_ref FROM orion_want_touch WHERE want_id = ANY(%(ids)s::text[])"
PURSUITS_SQL = """
SELECT pursuit_id, about_ref, want_id, state, state_at, opened_at FROM orion_pursuit
WHERE state = ANY(%(live)s::text[]) OR state_at > %(lo)s
ORDER BY opened_at
"""
# A claim that is kept gets a new id in each version. Its exact words are what it is, and the first id with them is its root.
CLAIM_FAMILY_SQL = """
SELECT asked.claim_id AS asked, c.claim_id, c.created_at
FROM understanding_claim asked JOIN understanding_claim c ON c.claim_text = asked.claim_text
WHERE asked.claim_id = ANY(%(ids)s::text[])
ORDER BY c.created_at, c.claim_id
"""
CLAIM_ANSWERS_SQL = """
SELECT root_claim_id, max(answered_at) AS at FROM understanding_miss_answer
WHERE root_claim_id = ANY(%(ids)s::text[]) AND answer <> 'not_answered' GROUP BY root_claim_id
"""
# What Orion said when something came back to them (part 6c). Silence is no answer. The refs are the ones used here: prior:, understanding_claim:.
MIND_ANSWERS_SQL = """
SELECT about_ref, max(answered_at) AS at FROM mind_answer
WHERE about_ref = ANY(%(refs)s::text[]) AND answer <> 'not_answered' GROUP BY about_ref
"""
# What a curiosity run was about: the beliefs it tested or formed, never the ones it was offered.
RUNS_OF_PRIORS_SQL = """
SELECT o.run_id, p.value->>'prior_id' AS prior_id, bool_or(p.value->>'kind' = 'tested') AS tested
FROM curiosity_run_outcomes o
CROSS JOIN LATERAL jsonb_array_elements(CASE WHEN jsonb_typeof(o.per_prior::jsonb) = 'array' THEN o.per_prior::jsonb ELSE '[]'::jsonb END) p
WHERE o.completed_at > %(lo)s AND p.value->>'prior_id' = ANY(%(ids)s::text[])
GROUP BY 1, 2
"""
BETS_OF_PRIORS_SQL = """
SELECT b.run_id, p.prior_id FROM curiosity_finding_bet b CROSS JOIN LATERAL unnest(b.prior_ids) AS p(prior_id)
WHERE p.prior_id = ANY(%(ids)s::text[]) AND b.placed_at > %(lo)s
"""
SHOWN_SQL = """
SELECT about_seats, shown_at FROM experience_shown
WHERE reader_organ = %(reader)s AND closed_at IS NOT NULL AND about_seats IS NOT NULL AND shown_at > %(lo)s
"""
MARKS_SQL = """
SELECT DISTINCT ON (touch_id) touch_id, about_this FROM orion_want_touch_mark
WHERE touch_id = ANY(%(ids)s::text[]) ORDER BY touch_id, stored_at DESC, mark_id DESC
"""


def linked_rows_sql() -> str:
    from app.temporal_self_store import _ONE_LINE_A_FEELING

    return f"""
SELECT e.event_id, e.source_kind, e.occurred_at, e.label, e.verdict, e.related_refs, e.payload_json,
  e.salience, e.surprise_nats, e.source_ref, e.correlation_id, e.subject_ref, e.ingested_at
FROM temporal_self_event e
WHERE e.ingested_at > %(lo)s AND e.ingested_at <= %(as_of)s
  AND (e.event_id = ANY(%(keys)s::text[]) OR e.source_ref = ANY(%(keys)s::text[]) OR e.correlation_id = ANY(%(keys)s::text[])
       OR e.subject_ref = ANY(%(keys)s::text[]) OR e.related_refs && %(keys)s::text[])
  {_ONE_LINE_A_FEELING}
LIMIT {S.ROWS_MAX}
"""


async def _all(conn: Any, sql: str, params: Mapping[str, Any]) -> list[dict[str, Any]]:
    return [dict(r) for r in await (await conn.execute(sql, params)).fetchall()]


class WayRoundStore:
    """``query``: one read of Orion's own graph (WorldviewReader.query), sync. None: there is no graph, and runs keep today's line."""

    def __init__(self, pool: Any, query: Optional[Callable[[str], list[dict[str, Any]]]] = None) -> None:
        self._pool, self._query = pool, query

    # --- 6a: words --------------------------------------------------------------------------------

    async def _run_words(self, by_ref: Mapping[str, str]) -> dict[str, str]:
        async with self._pool.connection() as conn, conn.transaction():
            await conn.execute(f"SET LOCAL statement_timeout = {STATEMENT_TIMEOUT_MS}")
            has_text = {r["run_id"] for r in await _all(conn, W.RUNS_SQL, {"ids": sorted(by_ref)}) if r["has_text"]}
        ask = W.findings_cypher(has_text)
        if ask is None or self._query is None:
            return {}
        # On threads: the client is a blocking one. The wait ends here even when the graph does not answer.
        found, ended = await asyncio.wait_for(asyncio.gather(
            asyncio.to_thread(self._query, ask), asyncio.to_thread(self._query, W.outcomes_cypher(has_text))), GRAPH_SEC)
        return {by_ref[r]: W.run_words(r, found, ended) for r in has_text if W.findings_cypher([r])}

    async def _memory_words(self, by_ref: Mapping[str, str]) -> dict[str, str]:
        async with self._pool.connection() as conn, conn.transaction():
            await conn.execute(f"SET LOCAL statement_timeout = {STATEMENT_TIMEOUT_MS}")
            rows = await _all(conn, W.MEMORIES_SQL, {"ids": sorted(by_ref)})
        return {by_ref[r["memory_id"]]: words for r in rows if (words := W.memory_words(r))}

    async def words(self, reader: str, rows: Iterable[Mapping[str, Any]]) -> dict[str, str]:
        """``event_id -> words`` for the shown rows (``event_id``, ``source_kind``, ``source_ref``). Never raises."""
        if reader in WORDS_HELD_FROM:
            return {}
        rows = list(rows)
        out: dict[str, str] = {}

        async def one(kind: str, read: Callable[[Mapping[str, str]], Any]) -> None:
            by_ref = W.source_ids(rows, kind)
            if by_ref:
                try:
                    out.update(await asyncio.wait_for(read(by_ref), WORDS_SEC))
                except Exception as exc:  # noqa: BLE001 -- the line stays what it was
                    logger.warning("way_round_words_unread reader=%s kind=%s rows=%d err=%s: %s", reader, kind, len(by_ref),
                                   type(exc).__name__, str(exc)[:200])

        await asyncio.gather(one(W.RUN_KIND, self._run_words), one(W.MEMORY_KIND, self._memory_words))
        return out

    # --- 6b: seats --------------------------------------------------------------------------------

    async def linked(self, asked: Sequence[str], *, reader: str, as_of: datetime,
                     hidden_kinds: Collection[str]) -> tuple[list[dict[str, Any]], dict[str, list[str]]]:
        """(the rows that may take a seat, in the now's candidate shape and with ``ingested_at``; ``event_id -> what it is about``, best first).
        ``asked``: the reader's own refs. The wants Orion holds and the live pursuits are added here. Never raises."""
        if reader in ABOUT_HELD_FROM:
            return [], {}
        try:
            return await asyncio.wait_for(self._linked(asked, reader=reader, as_of=as_of, hidden_kinds=hidden_kinds), SEATS_SEC)
        except Exception as exc:  # noqa: BLE001 -- the now goes on without them
            logger.warning("way_round_seats_unread reader=%s err=%s: %s", reader, type(exc).__name__, str(exc)[:200])
            return [], {}

    async def _linked(self, asked: Sequence[str], *, reader: str, as_of: datetime,
                      hidden_kinds: Collection[str]) -> tuple[list[dict[str, Any]], dict[str, list[str]]]:
        from app.temporal_self_store import _now_row

        lo = as_of - S.LOOK_BACK
        refs = [r for r in (S.about_ref(a) for a in asked) if r]
        if reader == "prime":  # a seat by a claim would show Prime a part of the picture that is held back from it on some thoughts
            refs = [r for r in refs if not r.startswith(S.CLAIM)]
        async with self._pool.connection() as conn, conn.transaction():
            await conn.execute("SET TRANSACTION READ ONLY")
            await conn.execute(f"SET LOCAL statement_timeout = {STATEMENT_TIMEOUT_MS}")
            claims = await self._claims(conn, S.ids_of(refs, S.CLAIM))
            refs = [f"{S.CLAIM}{claims[S.about_id(r)][0]}" if r.startswith(S.CLAIM) and S.about_id(r) in claims else r for r in refs]
            events = await _all(conn, WANT_EVENTS_SQL, {"at": as_of, "ids": S.ids_of(refs, S.WANT)})
            pursuits = await _all(conn, PURSUITS_SQL, {"live": list(LIVE_STATES), "lo": lo})
            abouts = S.new_abouts([*refs, *(f"{S.WANT}{w.want_id}" for w in held_wants(events)),
                                   *(f"{S.PURSUIT}{p['pursuit_id']}" for p in pursuits if p["state"] in LIVE_STATES)])
            if not abouts:
                return [], {}
            for family in claims.values():
                if (about := abouts.get(f"{S.CLAIM}{family[0]}")) is not None:
                    about.keys.update(f"{S.CLAIM}{c}" for c in family)
            self._add_wants(abouts, events)
            for t in await _all(conn, TOUCHES_SQL, {"ids": S.ids_of(abouts, S.WANT)}):
                record = str(t["record_ref"])
                abouts[f"{S.WANT}{t['want_id']}"].keys.update({record, record.removeprefix("episode:")})
            self._add_pursuits(abouts, pursuits)
            if roots := S.ids_of(abouts, S.CLAIM):
                for r in await _all(conn, CLAIM_ANSWERS_SQL, {"ids": roots}):
                    abouts[f"{S.CLAIM}{r['root_claim_id']}"].answered(r["at"])
            if asked_back := [r for r in abouts if r.startswith((S.CLAIM, S.PRIOR))]:
                try:  # a savepoint: without this table or its grant the seats go on, and nobody knows of an answer
                    async with conn.transaction():
                        said = await _all(conn, MIND_ANSWERS_SQL, {"refs": asked_back})
                except Exception as exc:  # noqa: BLE001
                    logger.warning("way_round_answers_unread reader=%s err=%s: %s", reader, type(exc).__name__, str(exc)[:200])
                    said = []
                for r in said:
                    abouts[r["about_ref"]].answered(r["at"])
            if priors := S.ids_of(abouts, S.PRIOR):
                for r in await _all(conn, RUNS_OF_PRIORS_SQL, {"ids": priors, "lo": lo}):
                    about, event_id = abouts[f"{S.PRIOR}{r['prior_id']}"], f"{S.RUN_KIND}:{r['run_id']}"
                    about.keys.add(event_id)
                    if r["tested"]:
                        about.tested.add(event_id)
                for r in await _all(conn, BETS_OF_PRIORS_SQL, {"ids": priors, "lo": lo}):
                    abouts[f"{S.PRIOR}{r['prior_id']}"].keys.add(f"finding_bet:curiosity.finding:{r['run_id']}")
            stored = await _all(conn, linked_rows_sql(), {
                "keys": sorted({k for a in abouts.values() for k in a.keys}), "lo": lo, "as_of": as_of, "own": sorted(hidden_kinds)})
            if len(stored) >= S.ROWS_MAX:
                logger.warning("way_round_seats_cut reader=%s rows=%d: too many linked rows to say what is busy, so no seat", reader, len(stored))
                return [], {}
            rows = [{**_now_row(r), "ingested_at": r["ingested_at"]} for r in stored]
            if not rows:
                return [], {}
            shown = await _all(conn, SHOWN_SQL, {"reader": reader, "lo": lo})
            marks = await _all(conn, MARKS_SQL, {"ids": sorted({i for a in abouts.values() for r in rows for i in S.mark_ids(a, r)})})
        links = S.linked_rows(abouts, rows, shown=shown, refused={m["touch_id"] for m in marks if not m["about_this"]},
                              hidden_kinds=hidden_kinds, as_of=as_of)
        logger.info("way_round_seats reader=%s things=%d rows=%d may_sit=%d", reader, len(abouts), len(rows), len(links))
        return [r for r in rows if r["event_id"] in links], links

    @staticmethod
    async def _claims(conn: Any, ids: Sequence[str]) -> dict[str, list[str]]:
        """asked claim id -> every id with its exact words, the root first."""
        out: dict[str, list[str]] = {}
        for r in await _all(conn, CLAIM_FAMILY_SQL, {"ids": list(ids)}) if ids else ():
            out.setdefault(r["asked"], []).append(r["claim_id"])
        return out

    @staticmethod
    def _add_wants(abouts: Mapping[str, S.About], events: Sequence[Mapping[str, Any]]) -> None:
        for want in fold_wants([dict(e) for e in events]):
            about = abouts.get(f"{S.WANT}{want['want_id']}")
            if about is not None:
                about.ended = want["current"].get("status") in ("met", "dropped")
                for e in want["history"]:
                    if e.get("action") in ("changed", "still_open", "met", "dropped"):
                        about.answered(as_time(e.get("stored_at")) or as_time(e.get("at")))

    @staticmethod
    def _add_pursuits(abouts: Mapping[str, S.About], pursuits: Sequence[Mapping[str, Any]]) -> None:
        for p in pursuits:
            own = f"{S.PURSUIT}{p['pursuit_id']}"
            for about in abouts.values():
                if about.ref == own or p["about_ref"] in about.keys or (p["want_id"] and about.ref == f"{S.WANT}{p['want_id']}"):
                    about.keys.add(own)
                    about.pursued(str(p["state"]), p["state_at"], p["opened_at"])


__all__ = ["WayRoundStore", "linked_rows_sql"]
