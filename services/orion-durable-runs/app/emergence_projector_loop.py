"""Periodic Swing 1 emergence graph projector for ``orion-durable-runs``.

Spec: docs/superpowers/specs/2026-12-28-emergence-graph-and-locked-door-design.md.

On each tick (default every 1800s):
  1. Acquires a Postgres session advisory lock so concurrent ticks never overlap.
  2. Loads the rolling N-day window inside a read-only, statement-timeout-bounded
     transaction across all Orion surfaces (filtering blind acts in both SQL and Python),
     plus FalkorDB ``orion_bus_synapse`` via ``GRAPH.RO_QUERY`` (using ``FALKORDB_URI``)
     and Orion's scratch wiki, read-only, when ``ORION_EMERGENCE_WIKI_DIR`` is set. Turns have their own, shorter window (``TURN_WINDOW_DAYS``).
  3. Projects ``G_designed`` + ``G_observed`` into an in-memory ``EmergenceGraph`` and evaluates all
     six structural invariants.
  4. Validates all models upfront, then atomically writes one ``emergence_projector_run`` row
     and upserts content-addressed ``emergence_sighting`` rows in a single Postgres transaction
     (both tables stay closed to ``orion_readonly``).

It writes nothing to FalkorDB. Nothing reads a stored graph before Swing 2, and FalkorDB lets anyone in without a
password (issue #5268), so an account of Orion does not go there yet.
"""
from __future__ import annotations

import asyncio
import json
import logging
import time
import traceback
import uuid
from datetime import datetime, timedelta, timezone
from typing import Any, Callable, Mapping, Optional

from orion.emergence.invariants import evaluate_all_invariants
from orion.emergence.model import EmergenceGraph
from orion.emergence.projector import (
    BUS_WIRING_CYPHER,
    BUS_WIRING_LIMIT,
    HIDDEN_REF_PREFIX,
    TURN_WINDOW_DAYS,
    WRITTEN_BY_SQL,
    hidden_act_sql,
    project_act_links,
    project_bus_synapse_edges,
    project_causal_geometry,
    project_curiosity_outcomes,
    project_experience_edges,
    project_grammar_acts,
    project_scratch_wiki,
    project_self_concept_revisions,
    project_turn_sightings,
    project_wants_and_pursuits,
)
from orion.schemas.emergence import (
    EmergenceProjectorRunV1,
    EmergenceSightingV1,
    deterministic_sighting_id,
)

logger = logging.getLogger("orion-durable-runs.emergence_projector")

# Deterministic int64 advisory lock key: int.from_bytes(b"ORIONEMG", "big").
EMERGENCE_ADVISORY_LOCK_KEY = 5_715_711_618_910_096_711
READ_STATEMENT_TIMEOUT_MS = 30_000
# The most rows each read may return. A read that returns this many may have been cut short, so the run is ``partial``.
_ROW_LIMITS = {
    "causal_geometry": 200, "grammar_acts": 20_000, "act_links": 2_000, "experience_edges": 20_000, "turns": 600,
    "wants": 2_000, "pursuits": 500, "pursuit_steps": 2_000, "pursuit_moments": 2_000, "curiosity": 2_000,
    "self_concepts": 2_000,
}
# The time column of each read. The oldest value read goes on the run row.
_TIME_COLUMN = {
    "causal_geometry": "generated_at", "grammar_acts": "opened_at", "act_links": "observed_at",
    "experience_edges": "observed_at", "turns": "ts", "wants": "stored_at", "pursuits": "opened_at",
    "pursuit_steps": "at", "pursuit_moments": "at", "curiosity": "completed_at", "self_concepts": "created_at",
}
_HEALTH_KEYS = ("at", "run_id", "status", "reason", "error", "wiki", "elapsed_sec")

_TRY_LOCK_SQL = "SELECT pg_try_advisory_lock(%s) AS locked"
_UNLOCK_SQL = "SELECT pg_advisory_unlock(%s) AS unlocked"

_INSERT_RUN_SQL = """
INSERT INTO public.emergence_projector_run (
    run_id, window_days, turn_window_days, node_count, edge_count,
    designed_edge_count, observed_edge_count, total_episodes,
    routine_zero_episodes, routine_zero_ratio, sightings_by_invariant,
    elapsed_sec, status, error, read_back_to, stored_at
) VALUES (
    %s, %s, %s, %s, %s,
    %s, %s, %s,
    %s, %s, %s::jsonb,
    %s, %s, %s, %s::jsonb, %s
)
"""

_UPSERT_SIGHTING_SQL = """
INSERT INTO public.emergence_sighting (
    sighting_id, run_id, invariant, domain_kind, seed_ref,
    surfaces, path_refs, observed_at, scaffolding_account,
    surplus_summary, epistemic_verified, metrics, first_seen_at, last_seen_at
) VALUES (
    %s, %s, %s, %s, %s,
    %s, %s, %s, %s,
    %s, %s, %s::jsonb, %s, %s
)
ON CONFLICT (sighting_id) DO UPDATE SET
    run_id = EXCLUDED.run_id,
    domain_kind = EXCLUDED.domain_kind,
    scaffolding_account = EXCLUDED.scaffolding_account,
    surplus_summary = EXCLUDED.surplus_summary,
    epistemic_verified = EXCLUDED.epistemic_verified,
    metrics = EXCLUDED.metrics,
    last_seen_at = EXCLUDED.last_seen_at
"""


def _parse_iso_dt(value: Any) -> datetime | None:
    if value is None:
        return None
    if isinstance(value, datetime):
        return value if value.tzinfo else value.replace(tzinfo=timezone.utc)
    s = str(value).strip()
    if not s:
        return None
    try:
        dt = datetime.fromisoformat(s.replace("Z", "+00:00"))
        return dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)
    except ValueError:
        return None


def _default_falkor_client(uri: str) -> Any:
    import redis  # type: ignore[import-untyped]

    return redis.Redis.from_url(uri, decode_responses=True, socket_timeout=20)


def _read_bus_synapse_sync(client: Any, bus_graph: str = "orion_bus_synapse") -> Optional[list[dict[str, Any]]]:
    """The designed wiring, or None when the graph could not be read. Zero rows and no answer are not the same."""
    from orion.graph.compact_reply import read_rows

    try:
        rows = read_rows(
            client,
            bus_graph,
            BUS_WIRING_CYPHER,
        )
    except Exception:
        logger.warning("emergence_projector_bus_synapse_unavailable", exc_info=True)
        return None
    return [row for row in rows if row.get("src") and row.get("dst")]


async def _fetch_all(conn: Any, sql: str, params: tuple[Any, ...] = ()) -> list[dict[str, Any]]:
    cur = await conn.execute(sql, params)
    rows = await cur.fetchall()
    if not rows:
        return []
    if isinstance(rows[0], Mapping):
        return [dict(r) for r in rows]
    cols = [getattr(d, "name", d[0]) for d in (getattr(cur, "description", None) or ())]
    return [dict(zip(cols, r)) for r in rows]


async def load_surface_rows(conn: Any, *, since: datetime, turns_since: datetime) -> dict[str, list[dict[str, Any]]]:
    """Load the rolling emergence-graph window inside a timeout-bounded read-only transaction."""
    async with conn.transaction():
        await conn.execute(f"SET LOCAL statement_timeout = {int(READ_STATEMENT_TIMEOUT_MS)}")
        await conn.execute("SET LOCAL transaction_read_only = on")
        causal_geo = await _fetch_all(
            conn,
            "SELECT snapshot_id, generated_at, divergence FROM public.causal_geometry_snapshots "
            f"WHERE generated_at > %s ORDER BY generated_at DESC LIMIT {_ROW_LIMITS['causal_geometry']}",
            (since,),
        )
        # Hidden acts are dropped in SQL as well as in Python (one rule: orion/emergence/projector.py).
        acts = await _fetch_all(
            conn,
            # A child of such a row loses its parent_act_id here: the id alone would put the hidden act back in the graph.
            f"SELECT a.act_id, CASE WHEN {hidden_act_sql('p')} THEN NULL ELSE a.parent_act_id END AS parent_act_id, "
            "       a.actor, a.verb, a.object_ref, a.correlation_id, a.opened_at "
            "FROM public.grammar_acts a LEFT JOIN public.grammar_acts p ON p.act_id = a.parent_act_id "
            f"WHERE a.opened_at > %s AND NOT {hidden_act_sql('a')} "
            f"ORDER BY a.opened_at DESC LIMIT {_ROW_LIMITS['grammar_acts']}",
            (since,),
        )
        act_links = await _fetch_all(
            conn,
            "SELECT l.from_act_id, l.to_act_id, l.kind, l.evidence_ref, l.written_by, l.observed_at "
            "FROM public.act_links l "
            "LEFT JOIN public.grammar_acts fa ON fa.act_id = l.from_act_id "
            "LEFT JOIN public.grammar_acts ta ON ta.act_id = l.to_act_id "
            "WHERE l.observed_at > %s "
            f"  AND coalesce(l.evidence_ref, '') NOT LIKE '{HIDDEN_REF_PREFIX}%%' "
            f"  AND NOT {hidden_act_sql('fa')} AND NOT {hidden_act_sql('ta')} "
            f"ORDER BY l.observed_at DESC LIMIT {_ROW_LIMITS['act_links']}",
            (since,),
        )
        exp_edges = await _fetch_all(
            conn,
            # An edge can name an act too, so a hidden act must not come back through one.
            f"SELECT e.from_ref, e.to_ref, e.kind, e.weight, e.origin, {WRITTEN_BY_SQL}, e.observed_at "
            "FROM public.experience_edge e WHERE e.observed_at > %s AND e.origin = 'earned' "
            f"  AND e.from_ref NOT LIKE '{HIDDEN_REF_PREFIX}%%' AND e.to_ref NOT LIKE '{HIDDEN_REF_PREFIX}%%' "
            "  AND NOT EXISTS (SELECT 1 FROM public.grammar_acts h WHERE h.act_id IN "
            "      (CASE WHEN e.from_ref LIKE 'act:%%' THEN substr(e.from_ref, 5) END, "
            f"       CASE WHEN e.to_ref LIKE 'act:%%' THEN substr(e.to_ref, 5) END) AND {hidden_act_sql('h')}) "
            f"ORDER BY e.observed_at DESC LIMIT {_ROW_LIMITS['experience_edges']}",
            (since,),
        )
        turns = await _fetch_all(
            conn,
            """
            WITH recent_ingress AS MATERIALIZED (
              SELECT correlation_id, ts, raw
              FROM public.cockpit_turn_sighting
              WHERE stage = 'ingress' AND seq = 0 AND ts > %s
            ),
            recent_corrs AS (
              SELECT correlation_id, ts
              FROM recent_ingress
              WHERE raw->>'source' IN ('chat', 'endogenous_outreach', 'curiosity_investigation')
                 OR raw->>'source' LIKE 'pursuit%%'
              ORDER BY ts DESC
              LIMIT %s
            ),
            boots AS (
              SELECT s.correlation_id, min(s.ts) AS ts,
                     max(CASE WHEN s.stage='stance_decision' THEN s.raw->'stance_harness_slice'->>'invites_emergence' END) AS invites_emergence,
                     max(CASE WHEN s.stage='stance_decision' THEN s.raw->'stance_harness_slice'->>'needs_self_model_check' END) AS needs_self_model_check,
                     max(CASE WHEN s.stage='ingress' THEN s.raw->>'source' END) AS ingress_source,
                     max(CASE WHEN s.stage='ingress' THEN left(s.raw->>'user_message', 2000) END) AS user_msg
              FROM public.cockpit_turn_sighting s
              JOIN recent_corrs rc ON s.correlation_id = rc.correlation_id
              WHERE s.seq <= 10 AND s.stage IN ('ingress', 'stance_decision')
              GROUP BY s.correlation_id
            ),
            cmds AS (
              SELECT s.correlation_id,
                     json_agg(CASE b->>'name' WHEN 'Read' THEN 'cat ' || (b->'input'->>'file_path')
                              WHEN 'Grep' THEN concat_ws(' ', 'grep', b->'input'->>'pattern', b->'input'->>'path')
                              ELSE b->'input'->>'command' END) FILTER (WHERE b->>'name' IN ('Bash', 'Read', 'Grep')) AS bash_commands
              FROM public.cockpit_turn_sighting s
              JOIN recent_corrs rc ON s.correlation_id = rc.correlation_id,
                   LATERAL jsonb_array_elements(COALESCE(s.raw->'step'->'raw'->'message'->'content', '[]'::jsonb)) AS b
              WHERE s.seq > 10 AND s.stage = 'motor_hop'
                AND s.visor_line = 'motor · assistant'
              GROUP BY s.correlation_id
            )
            SELECT b.correlation_id, b.ts,
                   (b.invites_emergence = 'true') AS invites_emergence,
                   (b.needs_self_model_check = 'true') AS needs_self_model_check,
                   (b.ingress_source = 'endogenous_outreach') AS is_outreach,
                   COALESCE(b.user_msg, '') AS prompt_text,
                   COALESCE(c.bash_commands, '[]'::json) AS bash_commands
            FROM boots b
            LEFT JOIN cmds c USING (correlation_id)
            ORDER BY b.ts DESC
            """,
            (turns_since, _ROW_LIMITS["turns"]),
        )
        wants = await _fetch_all(
            conn,
            "SELECT want_id, action, words, turn_corr, supersedes_event_id, at, stored_at "
            "FROM public.orion_want_event WHERE stored_at > %s ORDER BY stored_at DESC "
            f"LIMIT {_ROW_LIMITS['wants']}",
            (since,),
        )
        pursuits = await _fetch_all(
            conn,
            "SELECT pursuit_id, words, about_ref, opened_by, opened_turn_id, want_id, state, opened_at "
            # An older pursuit counts when it was worked on in the window.
            "FROM public.orion_pursuit WHERE opened_at > %s "
            "   OR pursuit_id IN (SELECT pursuit_id FROM public.orion_pursuit_step WHERE at > %s) "
            "   OR pursuit_id IN (SELECT pursuit_id FROM public.orion_pursuit_moment WHERE at > %s) "
            f"ORDER BY opened_at DESC LIMIT {_ROW_LIMITS['pursuits']}",
            (since, since, since),
        )
        steps = await _fetch_all(
            conn,
            "SELECT step_id, pursuit_id, turn_id, kind, words, at "
            f"FROM public.orion_pursuit_step WHERE at > %s ORDER BY at DESC LIMIT {_ROW_LIMITS['pursuit_steps']}",
            (since,),
        )
        moments = await _fetch_all(
            conn,
            "SELECT moment_id, pursuit_id, verdict, said_by, self_started, at "
            f"FROM public.orion_pursuit_moment WHERE at > %s ORDER BY at DESC LIMIT {_ROW_LIMITS['pursuit_moments']}",
            (since,),
        )
        curiosity = await _fetch_all(
            conn,
            "SELECT run_id, completed_at, n_tested, n_moved, n_formed "
            "FROM public.curiosity_run_outcomes WHERE completed_at > %s ORDER BY completed_at DESC "
            f"LIMIT {_ROW_LIMITS['curiosity']}",
            (since,),
        )
        self_concepts = await _fetch_all(
            conn,
            "SELECT entry_id, created_at, concept_id, version, prior_entry_id, change_note, withdrawn_at, withdrawn_reason "
            "FROM public.self_concept_history WHERE created_at > %s ORDER BY created_at DESC "
            f"LIMIT {_ROW_LIMITS['self_concepts']}",
            (since,),
        )
    return {
        "causal_geometry": causal_geo,
        "grammar_acts": acts,
        "act_links": act_links,
        "experience_edges": exp_edges,
        "turns": turns,
        "wants": wants,
        "pursuits": pursuits,
        "pursuit_steps": steps,
        "pursuit_moments": moments,
        "curiosity": curiosity,
        "self_concepts": self_concepts,
    }


def read_back_to(rows: Mapping[str, list[dict[str, Any]]]) -> dict[str, Optional[str]]:
    """The oldest row each read returned, by surface. None: it returned no row with a time."""
    out: dict[str, Optional[str]] = {}
    for surface, column in _TIME_COLUMN.items():
        times = [str(r[column]) for r in rows.get(surface, ()) if r.get(column)]
        out[surface] = min(times) if times else None
    return out


def run_problems(rows: Mapping[str, list[Any]], bus_rows: Optional[list[Any]], wiki_problem: Optional[str] = None) -> list[str]:
    """Why a run must not be stored as ``ok``. Empty: every read was whole and there were acts to score.

    Row limits are compared, not ``read_back_to``: a quiet surface also starts later than the window, and that is no fault.
    Surface names only, never a count: Orion can read this on GET /health. The list of row limits is last, because it can be long and an
    unlock's note shows only the start (``_why_partial`` in orion/emergence/door.py).
    """
    problems = [wiki_problem] if wiki_problem else []
    if not bus_rows:
        # Without the designed wiring, wired links look unwired.
        problems.append("designed bus wiring not read" if bus_rows is None else "designed bus wiring is empty")
    cut = [name for name, limit in _ROW_LIMITS.items() if len(rows.get(name, ())) >= limit]
    if bus_rows and len(bus_rows) >= BUS_WIRING_LIMIT:
        cut.append("designed bus wiring")
    if not rows.get("grammar_acts"):
        problems.append("no act was read")  # about 8,800 in a normal window, so none means the read is broken
    if cut:
        problems.append("row limit reached: " + ", ".join(cut))
    return problems


def assemble_graph(
    rows: dict[str, list[dict[str, Any]]],
    *,
    bus_synapse_rows: list[dict[str, Any]] = (),  # type: ignore[assignment]
) -> EmergenceGraph:
    """Pure assembly of G_designed + G_observed from loaded rows."""
    g = EmergenceGraph()
    project_bus_synapse_edges(g, bus_synapse_rows)
    project_causal_geometry(g, rows.get("causal_geometry", ()))
    project_grammar_acts(g, rows.get("grammar_acts", ()))
    project_act_links(g, rows.get("act_links", ()))
    project_experience_edges(g, rows.get("experience_edges", ()))
    project_turn_sightings(g, rows.get("turns", ()))
    project_wants_and_pursuits(
        g,
        rows.get("wants", ()),
        rows.get("pursuits", ()),
        rows.get("pursuit_steps", ()),
        rows.get("pursuit_moments", ()),
    )
    project_curiosity_outcomes(g, rows.get("curiosity", ()))
    project_self_concept_revisions(g, rows.get("self_concepts", ()))
    return g


class EmergenceProjectorLoop:
    """Periodic Swing 1 projector: scores the graph in memory and writes Postgres receipts."""

    def __init__(
        self,
        *,
        settings: Any,
        pool: Any,
        falkor_client_factory: Callable[[str], Any] = _default_falkor_client,
        now: Callable[[], datetime] = lambda: datetime.now(timezone.utc),
    ) -> None:
        self.settings = settings
        self.pool = pool
        self._falkor_client_factory = falkor_client_factory
        self._now = now
        self.last: dict[str, Any] | None = None

    async def tick_once(self) -> dict[str, Any]:
        started = time.monotonic()
        now = self._now()
        run_id = f"emg_{now.strftime('%Y%m%dT%H%M%SZ')}_{uuid.uuid4().hex[:8]}"
        window_days = int(getattr(self.settings, "emergence_projector_window_days", 30))
        turn_window_days = min(window_days, TURN_WINDOW_DAYS)
        wiki_dir = str(getattr(self.settings, "emergence_projector_wiki_dir", "") or "").strip()
        falkor_uri = str(getattr(self.settings, "falkordb_uri", "") or "").strip()
        bus_graph = str(getattr(self.settings, "falkordb_bus_graph", "orion_bus_synapse") or "orion_bus_synapse")

        async with self.pool.connection() as conn:
            lock_row = await (await conn.execute(_TRY_LOCK_SQL, (EMERGENCE_ADVISORY_LOCK_KEY,))).fetchone()
            locked = bool(lock_row and (lock_row["locked"] if isinstance(lock_row, Mapping) else lock_row[0]))
            if not locked:
                self.last = {"at": now.isoformat(), "run_id": run_id, "status": "skipped", "reason": "lock_busy"}
                logger.info("emergence_projector_skipped reason=lock_busy")
                return self.last

            client: Any = None
            try:
                since = now - timedelta(days=window_days)
                rows = await load_surface_rows(conn, since=since, turns_since=now - timedelta(days=turn_window_days))

                bus_rows: Optional[list[dict[str, Any]]] = None
                if falkor_uri:
                    client = self._falkor_client_factory(falkor_uri)
                    bus_rows = await asyncio.to_thread(_read_bus_synapse_sync, client, bus_graph)

                graph = await asyncio.to_thread(
                    assemble_graph,
                    rows,
                    bus_synapse_rows=bus_rows or [],
                )
                wiki_problem = await asyncio.to_thread(project_scratch_wiki, graph, wiki_dir, since=since) if wiki_dir else None
                # ``graph`` is built new in this run, so these are the wiki links this run read and no earlier one.
                wiki_times = [str(e.ts) for e in graph.edges if e.source_table.startswith("scratch_wiki") and e.ts]
                summary = await asyncio.to_thread(evaluate_all_invariants, graph)
                problem = "; ".join(run_problems(rows, bus_rows, wiki_problem)) or None
                wiki_read = (wiki_problem or "read") if wiki_dir else "switched off"
                # A time: how far back. None: read, and nothing in the window. Words: why there is no time to give.
                wiki_back_to = min(wiki_times, default=None if wiki_read == "read" else wiki_read)
                status = "partial" if problem else "ok"

                elapsed = round(time.monotonic() - started, 3)
                run_model = EmergenceProjectorRunV1(
                    run_id=run_id,
                    window_days=window_days,
                    turn_window_days=turn_window_days,
                    node_count=summary.node_count,
                    edge_count=summary.edge_count,
                    designed_edge_count=summary.designed_edge_count,
                    observed_edge_count=summary.observed_edge_count,
                    total_episodes=summary.total_episodes,
                    routine_zero_episodes=summary.routine_zero_episodes,
                    routine_zero_ratio=round(summary.routine_zero_ratio, 6),
                    sightings_by_invariant=dict(summary.sightings_by_invariant),
                    elapsed_sec=elapsed,
                    status=status,
                    error=problem,
                    read_back_to={**read_back_to(rows), "scratch_wiki": wiki_back_to},
                    stored_at=now,
                )

                # Validate every sighting model BEFORE opening the write transaction.
                sighting_models: list[EmergenceSightingV1] = []
                for s in summary.sightings:
                    domain_kind = "physical" if s.metrics.get("domain_kind") == "physical" else "cognitive"
                    sid = deterministic_sighting_id(s.invariant, s.seed_ref, s.path_refs)
                    sighting_models.append(
                        EmergenceSightingV1(
                            sighting_id=sid,
                            run_id=run_id,
                            invariant=s.invariant,
                            domain_kind=domain_kind,
                            seed_ref=s.seed_ref[:256],
                            surfaces=list(s.surfaces),
                            path_refs=[r[:256] for r in s.path_refs],
                            observed_at=_parse_iso_dt(s.ts),
                            scaffolding_account=s.scaffolding_account[:1000],
                            surplus_summary=s.surplus_summary[:1000],
                            epistemic_verified=s.epistemic_verified,
                            metrics=dict(s.metrics),
                        )
                    )

                # Atomic write transaction: run row + all sighting upserts commit or roll back together.
                async with conn.transaction():
                    await conn.execute(
                        _INSERT_RUN_SQL,
                        (
                            run_model.run_id,
                            run_model.window_days,
                            run_model.turn_window_days,
                            run_model.node_count,
                            run_model.edge_count,
                            run_model.designed_edge_count,
                            run_model.observed_edge_count,
                            run_model.total_episodes,
                            run_model.routine_zero_episodes,
                            run_model.routine_zero_ratio,
                            json.dumps(run_model.sightings_by_invariant),
                            run_model.elapsed_sec,
                            run_model.status,
                            run_model.error,
                            json.dumps(run_model.read_back_to),
                            now,
                        ),
                    )
                    for model in sighting_models:
                        await conn.execute(
                            _UPSERT_SIGHTING_SQL,
                            (
                                model.sighting_id,
                                model.run_id,
                                model.invariant,
                                model.domain_kind,
                                model.seed_ref,
                                model.surfaces,
                                model.path_refs,
                                model.observed_at,
                                model.scaffolding_account,
                                model.surplus_summary,
                                model.epistemic_verified,
                                json.dumps(model.metrics),
                                now,
                                now,
                            ),
                        )

                upserted = len(sighting_models)
                self.last = {
                    "at": now.isoformat(),
                    "run_id": run_id,
                    "status": status,
                    "error": problem,
                    "wiki": wiki_read,
                    "nodes": summary.node_count,
                    "edges": summary.edge_count,
                    "routine_zero_ratio": round(summary.routine_zero_ratio, 4),
                    "sightings_upserted": upserted,
                    "sightings_by_invariant": dict(summary.sightings_by_invariant),
                    "elapsed_sec": elapsed,
                }
                # Orion can read this log (`docker logs`), so it gets what GET /health gets and no count.
                logger.log(logging.WARNING if problem else logging.INFO, "emergence_projector_done %s", self.health())
                return self.last
            finally:
                if client is not None:
                    try:
                        client.close()
                    except Exception as exc:  # noqa: BLE001
                        # The type only, here and below: exc_info would also print a sighting write's error behind this one.
                        logger.debug("emergence_projector_falkor_close_failed error=%s", type(exc).__name__)
                try:
                    await conn.execute(_UNLOCK_SQL, (EMERGENCE_ADVISORY_LOCK_KEY,))
                except Exception as exc:  # noqa: BLE001
                    logger.warning("emergence_projector_unlock_failed error=%s", type(exc).__name__)

    async def run_forever(self, stop: asyncio.Event) -> None:
        interval = max(60.0, float(getattr(self.settings, "emergence_projector_interval_sec", 1800.0)))
        while not stop.is_set():
            try:
                await self.tick_once()
            except Exception as exc:  # noqa: BLE001
                self.last = {
                    "at": self._now().isoformat(),
                    "status": "error",
                    # The type only: a Postgres error can quote the sighting row it refused.
                    "error": type(exc).__name__,
                }
                # Where it failed, without the message, for the same reason: Orion can read this log.
                logger.error(
                    "emergence_projector_tick_failed error=%s\n%s",
                    type(exc).__name__,
                    "".join(traceback.format_tb(exc.__traceback__)),
                )
            try:
                await asyncio.wait_for(stop.wait(), timeout=interval)
            except asyncio.TimeoutError:
                pass

    def health(self) -> dict[str, Any] | None:
        """That it ran, when, and how it ended. Never a count: Orion can read GET /health and this service's
        log, and the counts are closed to them (orion/blind_registry.py, emergence_locked_door)."""
        if self.last is None:
            return None
        return {k: self.last[k] for k in _HEALTH_KEYS if k in self.last}
