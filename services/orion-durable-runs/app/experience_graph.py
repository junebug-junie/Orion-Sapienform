"""Link writers, the working context and the shuffle count (issue #5155, A4 to A8). One loop, every 15 minutes.

Every record a link rests on is already stored by the organ that made it, so one reader turns records into links instead of
a writer inside each organ: the organ's own write is never at risk, a link is never lost to a crashed turn, and a link's
``observed_at`` is when the record was complete enough to know the link, so a replay of a past moment never sees a link
early (a sighting's visit is known when the visit closes). When the thing was lived is its diary row's own time. Each pass re-reads the last LOOKBACK days, so a record whose other half lands later
(a Prime thought is stored when its act closes) is joined then. Inserts are ON CONFLICT DO NOTHING.

**Exact ids only.** Nothing here matches text across organs: two records that merely share a name are a candidate
(issue #5113), and a candidate is never a link. A reading's concepts are named by the reading organ's own label
(``reading_concept:<label>``), so readings meet each other there and never another organ's thing of the same name.

The context is computed and stored. WORKING_CONTEXT_STEERS ships false and nothing reads it as a command."""

from __future__ import annotations

import asyncio
import hashlib
import logging
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Any, Callable, Iterable, Optional, Sequence

from psycopg.types.json import Jsonb

from orion.experience_graph.projection import DEFAULT_EXPERIENCE_GRAPH
from orion.refs import canonical_ref
from orion.schemas.orion_want import MAX_HELD
from orion.schemas.working_context import ORIGIN_BACKFILL, ORIGIN_EARNED, ExperienceEdgeV1, HolderV1, WorkingContextV1
from orion.temporal_self.now import CODE_CITED_ORGANS
from orion.wants.story import held_wants
from orion.working_context.strength import (
    MAX_CONCERNS,
    PER_KIND_HELD,
    TOP_THINGS,
    Graph,
    Link,
    Periods,
    make_periods,
    rank_things,
)

from app.experience_graph_falkor import sync_experience_graph_to_falkor
from app.want_life import HELD_EVENTS_SQL

logger = logging.getLogger("orion-durable-runs.experience_graph")

INTERVAL_SEC = 900.0
LOOKBACK = timedelta(days=4)        # a Prime act may close 2.3 days late (temporal_self_sources.py prime_thought)
HISTORY = timedelta(days=180)       # the records' own retention; also how far back a context reads
GAP_WINDOW = timedelta(days=28)
TURN_WINDOW = timedelta(minutes=15)  # a running turn has no stored row: the newest turn this recent stands for it
CONCERNS_FRESH = timedelta(minutes=30)
SNAPSHOT_KEEP = timedelta(days=30)
STATEMENT_TIMEOUT_MS = 20_000

SHUFFLE_WINDOW_ID = "now_shuffle"
SHUFFLE_READS_WANTED = 100

# The design weighs a link by surprise (PMI) once a pair has met 5 times, else by a prior for its kind. Every link here
# runs FROM one record that happened once, so no pair can meet twice: they all stand at the prior. PMI comes with the
# first writer that joins two lasting things.
KIND_PRIOR = {"cites": 1.0, "caused": 1.0, "about": 1.0}


@dataclass(frozen=True)
class LinkWriter:
    """One stored record kind read as links. ``sql`` returns from_ref, to_ref, kind, evidence_ref, observed_at for
    records stored in (%(lo)s, %(hi)s]. ``sources`` counts the records it reads in the same span, where each must give a link:
    sources and no rows means the diary rows it joins to are missing, not that nothing happened."""

    name: str
    sql: str
    sources: Optional[str] = None
    needs: Optional[str] = None  # a statement giving ``y``: false while a migration it needs is not applied, and then it is skipped


# A reading's act and its seed row, joined the way the chronicle joins them (temporal_self_sources.py reading_turn).
_READING = """
SELECT 'reading_turn:' || a.act_id AS ref, s.seed_id, s.request_json, s.handoff_json,
  greatest(a.closed_at, s.handoff_at) AS at
FROM grammar_acts a JOIN LATERAL (
  SELECT seed_id, request_json, handoff_json, handoff_at FROM world_pulse_read_seed s
  WHERE s.seed_id = 'reading:' || a.correlation_id OR s.request_id::text = a.correlation_id
  ORDER BY s.created_at DESC LIMIT 1) s ON true
WHERE a.verb = 'look' AND a.actor = 'hub.world_pulse_read' AND a.opened_at > %(lo)s::timestamptz - interval '1 day'
  AND a.closed_at IS NOT NULL
"""

# The office visits a link may rest on. Left out: a visit that began inside an earlier one, which is a cut-down copy of it stored
# a day late (until 2026-12-16 orion-sql-writer made these); and every visit of 2026-11-15 and 11-16, when the camera read a pile
# of boxes as a person. All 36 visits of those two days were the boxes (services/orion-vision-host/evals/fixtures/
# office_person_boxes.csv). The cut-off that ended it shipped 2026-11-17.
_VISITS = """
SELECT s.session_id, s.stream_id, s.started_at, s.ended_at, s.closed_at, s.evidence_refs FROM vision_office_session s
WHERE s.status = 'closed' AND s.closed_at > %(lo)s AND s.closed_at <= %(hi)s
  AND NOT (s.started_at >= '2026-11-15T00:00:00Z' AND s.started_at < '2026-11-17T00:00:00Z')
  AND NOT EXISTS (SELECT 1 FROM vision_office_session n WHERE n.stream_id = s.stream_id AND n.status = 'closed'
    AND n.started_at < s.started_at AND n.ended_at > s.started_at)
"""

WRITERS: tuple[LinkWriter, ...] = (
    LinkWriter("memory", """
SELECT 'memory_episode:' || r.memory_id AS from_ref, 'referent:' || r.node_id AS to_ref, 'about' AS kind,
  'episode_memory_referent:' || r.memory_id || ':' || r.referent_key AS evidence_ref,
  -- Moved to another named thing since it was linked: known only from now on, not from when the memory was made.
  CASE WHEN EXISTS (SELECT 1 FROM experience_edge x WHERE x.from_ref = 'memory_episode:' || r.memory_id AND x.kind = 'about'
      AND x.evidence_ref = 'episode_memory_referent:' || r.memory_id || ':' || r.referent_key
      AND x.to_ref <> 'referent:' || r.node_id) THEN %(hi)s::timestamptz ELSE m.created_at END AS observed_at
FROM episode_memory_referent r JOIN episode_memory m USING (memory_id)
WHERE r.node_id IS NOT NULL AND m.created_at > %(lo)s AND m.created_at <= %(hi)s
"""),
    # A memory quotes the turn (or the dream's record) it rests on. Only a quote the writer verified.
    LinkWriter("chat", """
SELECT 'memory_episode:' || v.memory_id AS from_ref,
  CASE WHEN v.source_kind = 'dream_ref' THEN v.source_id WHEN v.source_kind = 'chat_carried' THEN 'chat_turn:' || split_part(v.source_id, '#', 1)
    ELSE 'chat_turn:' || v.source_id END AS to_ref, 'cites' AS kind,
  'episode_memory_evidence:' || v.memory_id || ':' || v.source_kind || ':' || v.source_id AS evidence_ref,
  m.created_at AS observed_at
FROM episode_memory_evidence v JOIN episode_memory m USING (memory_id)
WHERE v.verified AND v.source_kind IN ('chat_prompt', 'chat_response', 'chat_carried', 'dream_ref')
  AND m.created_at > %(lo)s AND m.created_at <= %(hi)s
"""),
    LinkWriter("reading", f"""
WITH r AS ({_READING})
SELECT r.ref AS from_ref,
  'reading_concept:' || left(btrim(regexp_replace(lower(c->>'label'), '[^[:alnum:]]+', '-', 'g'), '-'), 160) AS to_ref,
  'about' AS kind, 'world_pulse_read_seed:' || r.seed_id AS evidence_ref, r.at AS observed_at
FROM r CROSS JOIN LATERAL jsonb_array_elements(CASE WHEN jsonb_typeof(r.handoff_json->'concept_candidates') = 'array'
  THEN r.handoff_json->'concept_candidates' ELSE '[]'::jsonb END) c
WHERE coalesce(c->>'label', '') ~ '[[:alnum:]]' AND r.at > %(lo)s AND r.at <= %(hi)s
UNION ALL
SELECT 'curiosity_run:' || o.run_id, r.ref, 'caused', 'world_pulse_read_seed:' || r.seed_id, r.at
FROM r JOIN curiosity_run_outcomes o ON o.run_id = r.request_json->>'parent_run_id'
WHERE r.at > %(lo)s AND r.at <= %(hi)s
"""),
    # The beliefs a run tested or formed, the records its question carried, and the reverie question it answered.
    LinkWriter("curiosity", """
SELECT 'curiosity_run:' || o.run_id AS from_ref, 'prior:' || (p->>'prior_id') AS to_ref, 'about' AS kind,
  'curiosity_run_outcomes:' || o.run_id AS evidence_ref, o.completed_at AS observed_at
FROM curiosity_run_outcomes o CROSS JOIN LATERAL jsonb_array_elements(
  CASE WHEN jsonb_typeof(o.per_prior) = 'array' THEN o.per_prior ELSE '[]'::jsonb END) p
WHERE coalesce(p->>'prior_id', '') <> '' AND o.completed_at > %(lo)s AND o.completed_at <= %(hi)s
UNION ALL
SELECT 'curiosity_run:' || o.run_id, (x->>'kind') || ':' || (x->>'id'), 'about',
  'curiosity_focus_request:' || f.focus_id, o.completed_at
FROM curiosity_run_outcomes o JOIN curiosity_focus_request f ON f.offered_run_id = o.run_id
CROSS JOIN LATERAL jsonb_array_elements(CASE WHEN jsonb_typeof(f.refs) = 'array' THEN f.refs ELSE '[]'::jsonb END) x
WHERE o.completed_at > %(lo)s AND o.completed_at <= %(hi)s
UNION ALL
SELECT 'reverie_question:' || q.question_id, 'curiosity_run:' || o.run_id, 'caused',
  'reverie_question:' || q.question_id, q.outcome_at
FROM reverie_question q JOIN curiosity_run_outcomes o ON o.run_id = q.outcome->>'run_id'
WHERE q.outcome_at > %(lo)s AND q.outcome_at <= %(hi)s
"""),
    # A checked cite. Prime's cites name the thought; its experience is named by its act, and the event holds both. An
    # arc cite names no experience the reader chose, and CODE_CITED_ORGANS' cites are picked by code: neither is a link.
    LinkWriter("cites", f"""
SELECT coalesce(t.event_id, u.citing_ref) AS from_ref, u.event_id AS to_ref, 'cites' AS kind,
  'experience_use:' || u.use_id AS evidence_ref, u.cited_at AS observed_at
FROM experience_use u LEFT JOIN LATERAL (
  SELECT e.event_id FROM temporal_self_event e
  WHERE u.citing_ref LIKE 'prime_thought:%%' AND e.source_kind = 'prime_thought' AND u.citing_ref = ANY(e.related_refs)
    AND e.occurred_at > u.cited_at - interval '3 days' AND e.occurred_at < u.cited_at + interval '3 days' LIMIT 1) t ON true
WHERE position('|' in u.citing_ref) = 0 AND u.citing_organ NOT IN ({", ".join(f"'{o}'" for o in sorted(CODE_CITED_ORGANS))})
  AND (u.citing_ref NOT LIKE 'prime_thought:%%' OR t.event_id IS NOT NULL)
  AND u.cited_at > %(lo)s AND u.cited_at <= %(hi)s
"""),
    # What Orion holds needs its own links: an open question and a want are two of the four holders.
    LinkWriter("held", """
SELECT 'reverie_question:' || q.question_id AS from_ref, x AS to_ref, 'about' AS kind,
  'reverie_question:' || q.question_id AS evidence_ref, q.created_at AS observed_at
FROM reverie_question q CROSS JOIN LATERAL unnest(q.seed_refs) x
WHERE q.created_at > %(lo)s AND q.created_at <= %(hi)s
UNION ALL
SELECT 'orion_want:' || w.event_id, 'chat_turn:' || w.turn_corr, 'cites', 'orion_want_event:' || w.event_id, w.at
FROM orion_want_event w WHERE coalesce(w.turn_corr, '') <> '' AND w.at > %(lo)s AND w.at <= %(hi)s
UNION ALL
SELECT 'dream_day:' || d.day, 'memory_episode:' || m, 'cites', 'dream_day:' || d.day, d.created_at
FROM dream_day d CROSS JOIN LATERAL unnest(d.memory_ids) m
WHERE d.created_at > %(lo)s AND d.created_at <= %(hi)s
"""),
    # What the room camera saw belongs to the visit it was seen in: the same camera, between the visit's first and last
    # sighting. What a sighting names is left out on purpose: door, chair, desk and table are in nearly all of them, so a
    # link to one would say nothing.
    LinkWriter("sight", f"""
WITH visit AS ({_VISITS})
SELECT p.event_id AS from_ref, 'office_session:' || s.session_id AS to_ref, 'about' AS kind,
  'vision_office_session:' || s.session_id AS evidence_ref, s.closed_at AS observed_at
FROM visit s
JOIN temporal_self_event p ON p.source_kind = 'vision_percept'
  AND p.occurred_at >= s.started_at AND p.occurred_at <= s.ended_at
JOIN vision_events v ON v.event_id = p.source_ref AND v.stream_id = s.stream_id
UNION ALL
SELECT 'office_session:' || s.session_id, t.event_id, 'cites', 'vision_office_session:' || s.session_id, s.closed_at
FROM visit s
CROSS JOIN LATERAL jsonb_array_elements_text(
  CASE WHEN jsonb_typeof(s.evidence_refs) = 'array' THEN s.evidence_refs ELSE '[]'::jsonb END) x
JOIN temporal_self_event t ON x LIKE 'vision_presence_transition:%%'
  AND t.event_id = 'presence_transition:' || split_part(x, ':', 2)
""", sources=f"SELECT count(*) AS n FROM ({_VISITS}) visit"),
    # A want has one node, its first event, which every cite of a want points at. Each later event joins it, and a held want is
    # about its anchors. An anchor named by its key ("project:x") is written as the thing itself, so it meets the memories of it.
    LinkWriter("want", """
WITH node AS (SELECT DISTINCT ON (want_id) want_id, event_id FROM orion_want_event ORDER BY want_id, (action = 'spoke') DESC, at, event_id)
SELECT 'orion_want:' || w.event_id AS from_ref, 'orion_want:' || n.event_id AS to_ref, 'about' AS kind,
  'orion_want_event:' || w.event_id AS evidence_ref, w.at AS observed_at
FROM orion_want_event w JOIN node n USING (want_id)
WHERE w.event_id <> n.event_id AND w.at > %(lo)s AND w.at <= %(hi)s
UNION ALL
SELECT 'orion_want:' || n.event_id, coalesce(thing.ref, x), 'about', 'orion_want_event:' || w.event_id, w.at
FROM orion_want_event w JOIN node n USING (want_id) CROSS JOIN LATERAL unnest(w.about) x
LEFT JOIN LATERAL (SELECT 'referent:' || r.node_id AS ref FROM episode_memory_referent r
  WHERE r.referent_key = x AND r.node_id IS NOT NULL ORDER BY r.node_id LIMIT 1) thing ON true
WHERE w.action = 'held' AND w.at > %(lo)s AND w.at <= %(hi)s
""", needs="""
SELECT EXISTS (SELECT 1 FROM pg_attribute WHERE attrelid = to_regclass('orion_want_event') AND attname = 'about' AND NOT attisdropped) AS y
"""),
    # A pursuit has one lasting node. Its moments in the diary point at it, and it points at the want it serves, the chat turns that
    # worked on it and the records it left behind. What brought it about (a take-on's act) points at it. A file, a commit or a page it left has no row
    # here, so it stays on the trail and is no link. A turn counts once, at its first moment (with "who came first" decided over all rows, not only
    # the ones in this pass). A chat turn's row can be stored after the moment, so the link is known from the later of the two.
    LinkWriter("pursuit", """
WITH turn AS (SELECT DISTINCT ON (pursuit_id, turn_id) pursuit_id, turn_id, moment_id, at FROM orion_pursuit_moment
  WHERE turn_id IS NOT NULL ORDER BY pursuit_id, turn_id, at, moment_id)
SELECT 'pursuit_moment:' || m.moment_id AS from_ref, 'pursuit:' || m.pursuit_id AS to_ref, 'about' AS kind,
  'orion_pursuit_moment:' || m.moment_id AS evidence_ref, m.at AS observed_at
FROM orion_pursuit_moment m WHERE (m.verdict <> 'turn_ended' OR m.self_started) AND m.at > %(lo)s AND m.at <= %(hi)s
UNION ALL
SELECT 'pursuit:' || p.pursuit_id, 'orion_want:' || n.event_id, 'about', 'orion_pursuit:' || p.pursuit_id, p.opened_at
FROM orion_pursuit p CROSS JOIN LATERAL (SELECT event_id FROM orion_want_event w WHERE w.want_id = p.want_id
  ORDER BY (w.action = 'spoke') DESC, w.at, w.event_id LIMIT 1) n
WHERE p.opened_at > %(lo)s AND p.opened_at <= %(hi)s
UNION ALL
SELECT 'act:' || p.parent_act_id, 'pursuit:' || p.pursuit_id, 'caused', 'orion_pursuit:' || p.pursuit_id, p.opened_at
FROM orion_pursuit p WHERE p.parent_act_id IS NOT NULL AND p.opened_at > %(lo)s AND p.opened_at <= %(hi)s
UNION ALL
SELECT 'pursuit:' || t.pursuit_id, 'chat_turn:' || c.id, 'cites', 'orion_pursuit_moment:' || t.moment_id,
  greatest(t.at, c.created_at AT TIME ZONE 'UTC')
FROM turn t CROSS JOIN LATERAL (SELECT id, created_at FROM chat_history_log c
  WHERE c.correlation_id = t.turn_id OR c.reply_turn_id = t.turn_id ORDER BY c.created_at, c.id LIMIT 1) c
WHERE t.at > %(lo)s AND t.at <= %(hi)s
UNION ALL
SELECT 'pursuit:' || m.pursuit_id, l->>'ref', 'caused', 'orion_pursuit_moment:' || m.moment_id, m.at
FROM orion_pursuit_moment m CROSS JOIN LATERAL jsonb_array_elements(m.left_refs) l
WHERE m.verdict IN ('finished', 'let_go') AND l->>'status' = 'there' AND l->>'checked_by' = 'orion-durable-runs'
  AND split_part(l->>'ref', ':', 1) <> 'step' AND l->>'ref' <> 'pursuit:' || m.pursuit_id AND m.at > %(lo)s AND m.at <= %(hi)s
""", needs="""
SELECT to_regclass('orion_pursuit') IS NOT NULL AND to_regclass('orion_pursuit_moment') IS NOT NULL
  AND to_regclass('orion_want_event') IS NOT NULL AS y
"""),
)
_skips_told: set[str] = set()

INSERT_EDGE_SQL = """
INSERT INTO experience_edge (from_ref, to_ref, kind, weight, evidence_ref, written_by, origin, observed_at)
VALUES (%(from_ref)s, %(to_ref)s, %(kind)s, %(weight)s, %(evidence_ref)s, %(written_by)s, %(origin)s, %(observed_at)s)
ON CONFLICT DO NOTHING
"""
INSERT_SNAPSHOT_SQL = """
INSERT INTO working_context_snapshot (snapshot_id, at, reason, held, things, things_total, links, concerns_read)
VALUES (%(snapshot_id)s, %(at)s, %(reason)s, %(held)s, %(things)s, %(things_total)s, %(links)s, %(concerns_read)s)
ON CONFLICT DO NOTHING
"""


def edges_from_rows(rows: Iterable[dict], writer: str, *, switched_on: datetime) -> tuple[list[ExperienceEdgeV1], int]:
    """(links, rows refused because an end is not a stored ref). Pure."""
    out, refused = [], 0
    for r in rows:
        a, b = canonical_ref(r["from_ref"]), canonical_ref(r["to_ref"])
        if a is None or b is None or a == b:
            refused += 1
            continue
        out.append(ExperienceEdgeV1(
            from_ref=a, to_ref=b, kind=r["kind"], weight=KIND_PRIOR[r["kind"]], evidence_ref=r["evidence_ref"][:600],
            written_by=writer, observed_at=r["observed_at"],
            origin=ORIGIN_EARNED if r["observed_at"] >= switched_on else ORIGIN_BACKFILL + writer))
    return out, refused


async def _rows(conn: Any, sql: str, **params: Any) -> list[dict]:
    return [dict(r) for r in await (await conn.execute(sql, params)).fetchall()]


async def write_links(pool: Any, now: datetime) -> dict[str, dict[str, int]]:
    """One pass over every writer. The first ever reads the whole HISTORY (marked backfill); one writer's failure never
    stops the others. Writer -> counts."""
    report: dict[str, dict[str, int]] = {}
    for w in WRITERS:
        try:
            async with pool.connection() as conn, conn.transaction():
                await conn.execute(f"SET LOCAL statement_timeout = {STATEMENT_TIMEOUT_MS}")
                if w.needs and not (await _rows(conn, w.needs))[0]["y"]:
                    if w.name not in _skips_told:
                        logger.warning("experience_links_skipped writer=%s reason=its migration is not applied", w.name)
                        _skips_told.add(w.name)
                    report[w.name] = {"read": 0, "stored": 0, "refused": 0, "skipped": 1}
                    continue
                # A writer is switched on at its own first link; what was stored before that is backfill.
                first = (await _rows(conn, "SELECT min(written_at) AS at FROM experience_edge WHERE written_by = %(w)s",
                                     w=w.name))[0]["at"]
                rows = await _rows(conn, w.sql, lo=now - (LOOKBACK if first else HISTORY), hi=now)
                read_from = (await _rows(conn, w.sources, lo=now - (LOOKBACK if first else HISTORY), hi=now))[0]["n"] if w.sources else None
                edges, refused = edges_from_rows(rows, w.name, switched_on=first or now)
                stored = 0
                async with conn.cursor() as cur:
                    for e in edges:
                        await cur.execute(INSERT_EDGE_SQL, e.model_dump())
                        stored += cur.rowcount
            report[w.name] = {"read": len(rows), "stored": stored, "refused": refused}
            if read_from is not None:
                report[w.name]["sources"] = read_from
                if read_from and not rows:
                    logger.warning("experience_links_starved writer=%s sources=%d", w.name, read_from)
        except Exception:  # noqa: BLE001 -- said in health and the log; the next pass reads the same records again
            logger.exception("experience_links_failed writer=%s", w.name)
            report[w.name] = {"failed": 1}
    return report


# --- the context at one moment -----------------------------------------------------------------------------------------


async def load_links(conn: Any, at: datetime, *, earned_only: bool = False, skip_writers: Sequence[str] = ()) -> list[Link]:
    """``earned_only``: leave out the links the first pass made from old records (rule R26 counts the two apart)."""
    return [Link(r["from_ref"], r["to_ref"], r["weight"], r["observed_at"]) for r in await _rows(conn, """
SELECT from_ref, to_ref, weight, observed_at FROM experience_edge WHERE observed_at > %(lo)s AND observed_at <= %(at)s
  AND (NOT %(earned_only)s OR origin = %(earned)s) AND NOT (written_by = ANY(%(skip)s::text[]))
""", lo=at - HISTORY, at=at, earned_only=earned_only, earned=ORIGIN_EARNED, skip=list(skip_writers))]


async def load_stored(conn: Any, refs: Sequence[str], at: datetime) -> dict[str, datetime]:
    """When each experience was first stored. A row rewritten later (a revised drive) has only its newer time left, so the
    time it was lived stands in. That adds no later knowledge: every ref asked for is an end of a link stored by ``at``,
    or was shown at ``at``."""
    return {r["event_id"]: r["at"] for r in await _rows(conn, """
SELECT event_id, CASE WHEN ingested_at <= %(at)s THEN ingested_at ELSE occurred_at END AS at
FROM temporal_self_event WHERE event_id = ANY(%(refs)s::text[]) AND occurred_at <= %(at)s
""", refs=list(refs), at=at)}


async def load_periods(conn: Any, at: datetime, clock_kinds: dict[str, str]) -> Periods:
    """``clock_kinds``: clock id -> the source kind it times (config/rhythm/clocks.yaml)."""
    clocks = {r["clock_id"]: r["sec"] for r in await _rows(conn, """
SELECT DISTINCT ON (clock_id) clock_id, rate_period_sec AS sec FROM rhythm_clock_measure
WHERE window_end <= %(at)s ORDER BY clock_id, window_end DESC
""", at=at)}
    spans = {r["source_kind"]: (r["n"], float(r["sec"] or 0)) for r in await _rows(conn, """
SELECT source_kind, count(*) AS n, extract(epoch FROM max(occurred_at) - min(occurred_at)) AS sec
FROM temporal_self_event WHERE occurred_at > %(lo)s AND occurred_at <= %(at)s GROUP BY source_kind
""", lo=at - GAP_WINDOW, at=at)}
    return make_periods({kind: clocks[c] for c, kind in clock_kinds.items() if clocks.get(c)}, clocks.values(), spans)


async def load_held(conn: Any, at: datetime, concerns: Sequence[str]) -> list[HolderV1]:
    """What held attention at ``at``: the turn, Prime's concerns (given), the 5 newest open questions, and the wants Orion holds
    (orion/wants/story.py; none until Orion holds one). The turn
    comes from the chat log itself (created_at is when its row was stored): the diary gets it about 6 minutes later."""
    held = [HolderV1(ref=f"chat_turn:{r['ref']}", why="turn") for r in await _rows(conn, """
SELECT id AS ref FROM chat_history_log WHERE source = 'hub_orion' AND btrim(coalesce(prompt, '')) <> ''
  AND created_at > (%(lo)s::timestamptz AT TIME ZONE 'UTC') AND created_at <= (%(at)s::timestamptz AT TIME ZONE 'UTC')
ORDER BY created_at DESC LIMIT 1
""", lo=at - TURN_WINDOW, at=at)]
    if len(concerns) > MAX_CONCERNS:  # Prime has 7 slots; this stays 3 while issue #5155 is being graded. Oldest seated first.
        logger.info("working_context_concerns_truncated total=%d kept=%d dropped=%d", len(concerns), MAX_CONCERNS,
                    len(concerns) - MAX_CONCERNS)
    held += [HolderV1(ref=c, why="concern") for c in concerns[:MAX_CONCERNS]]
    held += [HolderV1(ref=f"reverie_question:{r['ref']}", why="question") for r in await _rows(conn, """
SELECT question_id AS ref FROM reverie_question WHERE created_at <= %(at)s AND none_reason IS NULL
  AND refused_reason IS NULL AND (outcome_at IS NULL OR outcome_at > %(at)s) ORDER BY created_at DESC LIMIT %(n)s
""", at=at, n=PER_KIND_HELD)]
    held += [HolderV1(ref=w.node_ref, why="want") for w in held_wants(await _rows(conn, HELD_EVENTS_SQL, at=at))[:MAX_HELD]]
    return list({h.ref: h for h in reversed(held)}.values())[::-1]


async def concerns_then(conn: Any, at: datetime) -> Optional[list[str]]:
    """Prime's concerns as the newest snapshot by ``at`` stored them. None: no snapshot close enough."""
    rows = await _rows(conn, """
SELECT held FROM working_context_snapshot WHERE at <= %(at)s AND at > %(lo)s AND concerns_read ORDER BY at DESC LIMIT 1
""", at=at, lo=at - CONCERNS_FRESH)
    return [h["ref"] for h in rows[0]["held"] if h["why"] == "concern"] if rows else None


async def context_at(conn: Any, at: datetime, *, concerns: Optional[Sequence[str]], clock_kinds: dict[str, str],
                     reason: str, limit: int = TOP_THINGS) -> WorkingContextV1:
    links = await load_links(conn, at)
    held = await load_held(conn, at, concerns or [])
    periods = await load_periods(conn, at, clock_kinds)
    stored = await load_stored(conn, sorted({r for ln in links for r in (ln.from_ref, ln.to_ref)}), at)

    def rank():
        graph = Graph(links)
        return graph, rank_things(graph.near, graph, held, stored, at, periods)

    graph, things = await asyncio.to_thread(rank)
    return WorkingContextV1(at=at, reason=reason, held=held, things=things[:limit], things_total=len(things),
                            links=graph.links, concerns_read=concerns is not None)


def concern_refs(raw: Any) -> Optional[list[str]]:
    """Each of Prime's held concerns as the stored thing it is about: its event, else its arc, else itself. None: the
    saved state could not be read (never "holds nothing")."""
    from orion.prime.state import PrimeStateV1

    if not raw:
        return None
    try:
        state = PrimeStateV1.model_validate_json(raw)
    except ValueError:
        return None
    return [canonical_ref(c.event_ref) or (f"arc:{c.arc_id}" if c.arc_id else f"prime_concern:{c.concern_id}")
            for c in state.concerns]


# --- the shuffled reads ---------------------------------------------------------------------------------------------------

# A read counts when a model was shown it, it cited one experience and left one. Reverie and Prime are not counted: their
# reads are seeded or held. This count alone opens the marks, once, at the 100th. It is the replay's ``usable_shape``
# without the link path: comparing shuffled with unshuffled reads asks about position, which needs no link.
SHUFFLE_COUNT_SQL = """
SELECT count(*) AS n FROM experience_shown_shuffle x JOIN experience_shown s USING (shown_id)
WHERE x.shuffled AND s.closed_at IS NOT NULL AND s.reader_organ NOT IN ('reverie', 'prime')
  AND (SELECT count(*) FROM experience_use u WHERE u.shown_id = s.shown_id AND position('|' in u.citing_ref) = 0) BETWEEN 1 AND cardinality(s.event_ids) - 1
"""
CLOSE_WINDOW_SQL = """
INSERT INTO experience_blind_window (window_id, closes_at) VALUES (%(id)s, %(at)s) ON CONFLICT DO NOTHING
"""


async def count_shuffled(conn: Any, now: datetime) -> int:
    """Never logged or shown: a count that steps by one right after a read closed would point at that read."""
    n = int((await _rows(conn, SHUFFLE_COUNT_SQL))[0]["n"])
    if n >= SHUFFLE_READS_WANTED:
        await conn.execute(CLOSE_WINDOW_SQL, {"id": SHUFFLE_WINDOW_ID, "at": now})
    return n


# --- the loop -----------------------------------------------------------------------------------------------------------


class ExperienceGraphLoop:
    def __init__(self, pool: Any, redis_getter: Callable[[], Any], *, interval_sec: float = INTERVAL_SEC,
                 event_retention_days: int = 180, steers: bool = False,
                 falkor_enabled: bool = False, falkor_uri: Optional[str] = None,
                 falkor_graph_name: str = DEFAULT_EXPERIENCE_GRAPH,
                 falkor_client_factory: Optional[Callable[[], Any]] = None,
                 now: Callable[[], datetime] = lambda: datetime.now(timezone.utc)) -> None:
        self.pool, self.redis_getter, self.interval_sec, self.now = pool, redis_getter, interval_sec, now
        self.event_retention_days, self.steers = event_retention_days, steers
        self.falkor_enabled = bool(falkor_enabled)
        self.falkor_uri = falkor_uri
        self.falkor_graph_name = falkor_graph_name
        self.falkor_client_factory = falkor_client_factory
        self.passes = 0
        self.last: dict[str, Any] = {}
        self.last_error: Optional[str] = None
        self.last_falkor: Optional[dict[str, Any]] = None
        self.last_falkor_error: Optional[str] = None
        # A read is shuffled only while the mark can be stored: an unmarked shuffle would spoil the replay in silence, and
        # a refused insert would fail every read of the now.
        self.can_mark_shuffles = False
        self._tasks: set[asyncio.Task] = set()
        if steers:
            logger.warning("working_context_steers_set_but_nothing_reads_it")

    def clock_kinds(self) -> dict[str, str]:
        from orion.rhythm.registry import load_clock_registry

        return {c.id: c.source.temporal_source_kind for c in load_clock_registry().clocks.values()
                if c.source.temporal_source_kind}

    async def _concerns(self) -> Optional[list[str]]:
        from orion.prime.block import PRIME_STATE_KEY

        redis = self.redis_getter()
        try:
            return concern_refs(await asyncio.wait_for(redis.get(PRIME_STATE_KEY), timeout=2.0)) if redis else None
        except Exception:  # noqa: BLE001 -- the snapshot says the concerns were not read
            logger.warning("working_context_concerns_unread", exc_info=True)
            return None

    async def snapshot(self, reason: str) -> WorkingContextV1:
        at, concerns = self.now(), await self._concerns()
        async with self.pool.connection() as conn:
            ctx = await context_at(conn, at, concerns=concerns, clock_kinds=self.clock_kinds(), reason=reason)
            body = ctx.model_dump(mode="json")
            await conn.execute(INSERT_SNAPSHOT_SQL, {
                "snapshot_id": hashlib.sha256(f"{at.isoformat()}|{reason}".encode()).hexdigest()[:32], "at": at,
                "reason": reason[:300], "held": Jsonb(body["held"]), "things": Jsonb(body["things"]),
                "things_total": ctx.things_total, "links": ctx.links, "concerns_read": ctx.concerns_read})
        return ctx

    def snapshot_soon(self, reason: str) -> None:
        """A thought is starting: store what is within reach, without making the thought wait or fail."""
        async def go() -> None:
            try:
                await self.snapshot(reason)
            except Exception as exc:  # noqa: BLE001
                self.last_error = f"{type(exc).__name__}: {exc}"
                logger.exception("working_context_snapshot_failed reason=%s", reason)

        task = asyncio.create_task(go(), name="working-context-snapshot")
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)

    async def at(self, when: Optional[datetime], limit: int) -> WorkingContextV1:
        """The context now, or rebuilt for a past moment. Stores nothing."""
        async with self.pool.connection() as conn:
            concerns = await concerns_then(conn, when) if when else await self._concerns()
            return await context_at(conn, when or self.now(), concerns=concerns, clock_kinds=self.clock_kinds(),
                                    reason="asked", limit=limit)

    async def _prune(self, conn: Any, now: datetime) -> None:
        # What was within reach goes after 30 days. What was held stays as long as the reads do: it is the only record of
        # Prime's concerns at that moment, and the replay needs it.
        await conn.execute("UPDATE working_context_snapshot SET things = '[]'::jsonb WHERE at < %(cut)s"
                           " AND things <> '[]'::jsonb", {"cut": now - SNAPSHOT_KEEP})
        if self.event_retention_days > 0:
            cut = {"cut": now - timedelta(days=self.event_retention_days)}
            await conn.execute("DELETE FROM working_context_snapshot WHERE at < %(cut)s", cut)
            await conn.execute("DELETE FROM experience_shown_shuffle WHERE drawn_at < %(cut)s", cut)

    async def tick(self) -> None:
        now = self.now()
        try:
            async with self.pool.connection() as conn:
                self.can_mark_shuffles = bool((await _rows(conn, """
SELECT coalesce(has_table_privilege(to_regclass('experience_shown_shuffle')::oid, 'INSERT'), false) AS y"""))[0]["y"])
            links = await write_links(self.pool, now)
            ctx = await self.snapshot("every_15_min")
            async with self.pool.connection() as conn:
                shuffled = await count_shuffled(conn, now)
                await self._prune(conn, now)
        except Exception as exc:  # noqa: BLE001 -- a failed pass is logged, the service stays up
            self.last_error = f"{type(exc).__name__}: {exc}"
            logger.exception("experience_graph_pass_failed")
            return
        self.passes += 1
        self.last_error = None
        self.last = {"at": now.isoformat(), "links": links, "held": len(ctx.held), "things": ctx.things_total,
                     "warm": sum(1 for t in ctx.things if t.context > 0), "shuffle_marks": "open" if shuffled >= SHUFFLE_READS_WANTED else "hidden"}
        logger.info("experience_graph_pass %s", self.last)
        if self.falkor_enabled:
            try:
                falkor_res = await sync_experience_graph_to_falkor(
                    self.pool,
                    now=now,
                    enabled=True,
                    falkor_uri=self.falkor_uri,
                    graph_name=self.falkor_graph_name,
                    client_factory=self.falkor_client_factory,
                )
                self.last_falkor = falkor_res.as_log_dict()
                self.last_falkor_error = None
            except Exception as exc:  # noqa: BLE001 -- Postgres stays source of record; FalkorDB errors never kill the loop
                self.last_falkor_error = f"{type(exc).__name__}: {exc}"
                logger.exception("experience_graph_falkor_sync_failed")

    async def run_forever(self, stop: asyncio.Event) -> None:
        while not stop.is_set():
            await self.tick()
            try:
                await asyncio.wait_for(stop.wait(), timeout=self.interval_sec)
            except TimeoutError:
                continue
            return

    def health(self) -> dict[str, Any]:
        return {"interval_sec": self.interval_sec, "passes": self.passes, "steers": self.steers,
                "can_mark_shuffles": self.can_mark_shuffles, "last": self.last,
                "last_error": self.last_error, "falkor_enabled": self.falkor_enabled,
                "last_falkor": self.last_falkor, "last_falkor_error": self.last_falkor_error}
