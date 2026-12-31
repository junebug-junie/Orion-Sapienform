"""Swing 0 read-only historical replay CLI for the emergence graph.

Reads strictly through ``orion_readonly`` (BEGIN READ ONLY ... ROLLBACK),
``GRAPH.RO_QUERY`` on ``orion_bus_synapse``, and read-only filesystem scans of
Orion's scratch wiki. Never writes to production tables or production Falkor graphs.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from orion.emergence.invariants import evaluate_all_invariants
from orion.emergence.model import EmergenceGraph
from orion.emergence.projector import (
    BUS_WIRING_CYPHER,
    TURN_WINDOW_DAYS,
    WRITTEN_BY_SQL,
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

ALLOWED_SHADOW_PREFIXES = ("orion_emergence_shadow", "orion_emergence_replay")


def _run_readonly_json(query: str) -> list[dict[str, Any]]:
    """One read as ``orion_readonly``, by the road the digs use: TCP where Orion runs (their Docker door refuses an exec), else docker exec."""
    from orion.evals.model_replay.sandbox import ReadOnlyPsql

    out, err, code = ReadOnlyPsql(timeout_sec=75.0).run_csv(
        f"SET LOCAL statement_timeout = '45s';\nSELECT COALESCE(json_agg(t), '[]'::json) FROM ({query}) t", ["-Atq"])
    if code != 0:
        raise RuntimeError(f"orion_readonly query failed: {err.strip()}")
    return json.loads(out) if out.strip() else []


def _fetch_bus_synapse(host: str, port: int) -> list[dict[str, Any]]:
    try:
        import redis  # type: ignore[import-untyped]
    except ImportError:
        return []
    from orion.graph.compact_reply import read_rows

    r = redis.Redis(host=host, port=port, decode_responses=True, socket_timeout=10)
    try:
        rows = read_rows(
            r,
            "orion_bus_synapse",
            BUS_WIRING_CYPHER,
        )
    except Exception:
        return []
    finally:
        r.close()
    return [row for row in rows if row.get("src") and row.get("dst")]


def _export_shadow_falkor(graph: EmergenceGraph, graph_name: str, host: str, port: int) -> tuple[int, int]:
    if not graph_name.startswith(ALLOWED_SHADOW_PREFIXES):
        raise ValueError(f"refused non-shadow graph name {graph_name!r}; must start with {ALLOWED_SHADOW_PREFIXES}")
    import redis  # type: ignore[import-untyped]

    from orion.emergence.falkor_sync import sync_emergence_graph_to_falkor

    r = redis.Redis(host=host, port=port, decode_responses=True, socket_timeout=30)
    try:
        res = sync_emergence_graph_to_falkor(graph, r, graph_name=graph_name, prune_stale=True)
        return res.nodes_written, res.edges_written
    finally:
        r.close()


def build_replay_graph(*, days: int, falkor_host: str, falkor_port: int, wiki_dir: str) -> EmergenceGraph:
    g = EmergenceGraph()
    interval = f"{int(days)} days"

    wiring = _fetch_bus_synapse(falkor_host, falkor_port)
    if not wiring:
        print("NOTE: designed bus wiring not read, so wired links look unwired here")
    project_bus_synapse_edges(g, wiring)

    project_causal_geometry(
        g,
        _run_readonly_json(
            f"SELECT snapshot_id, generated_at, divergence FROM causal_geometry_snapshots "
            f"WHERE generated_at > now() - interval '{interval}' ORDER BY generated_at DESC LIMIT 200"
        ),
    )

    project_grammar_acts(
        g,
        _run_readonly_json(
            f"SELECT act_id, parent_act_id, actor, verb, object_ref, correlation_id, opened_at, outcome_note "
            f"FROM orion_scope.grammar_acts "
            f"WHERE opened_at > now() - interval '{interval}' ORDER BY opened_at DESC LIMIT 20000"
        ),
    )

    project_act_links(
        g,
        _run_readonly_json(
            f"SELECT from_act_id, to_act_id, kind, written_by, observed_at "
            f"FROM orion_scope.act_links "
            f"WHERE observed_at > now() - interval '{interval}' ORDER BY observed_at DESC LIMIT 2000"
        ),
    )

    project_experience_edges(
        g,
        _run_readonly_json(
            f"SELECT e.from_ref, e.to_ref, e.kind, e.weight, e.origin, {WRITTEN_BY_SQL}, e.observed_at "
            f"FROM experience_edge e "
            f"WHERE e.observed_at > now() - interval '{interval}' AND e.origin = 'earned' "
            f"ORDER BY e.observed_at DESC LIMIT 20000"
        ),
    )

    # Chat & outreach turns: anchor on the partial index (stage='ingress' AND seq=0) first so
    # Postgres uses cockpit_turn_sighting_ingress_ts_idx + pkey instead of scanning motor_hop.
    turn_rows = _run_readonly_json(
        f"""
        WITH recent_ingress AS MATERIALIZED (
          SELECT correlation_id, ts, raw
          FROM cockpit_turn_sighting
          WHERE stage = 'ingress' AND seq = 0
            AND ts > now() - interval '{min(int(days), TURN_WINDOW_DAYS)} days'
        ),
        recent_corrs AS (
          SELECT correlation_id, ts
          FROM recent_ingress
          WHERE raw->>'source' IN ('chat', 'endogenous_outreach', 'curiosity_investigation')
             OR raw->>'source' LIKE 'pursuit%'
          ORDER BY ts DESC
          LIMIT 600
        ),
        boots AS (
          SELECT s.correlation_id, min(s.ts) AS ts,
                 max(CASE WHEN s.stage='stance_decision' THEN s.raw->'stance_harness_slice'->>'invites_emergence' END) AS invites_emergence,
                 max(CASE WHEN s.stage='stance_decision' THEN s.raw->'stance_harness_slice'->>'needs_self_model_check' END) AS needs_self_model_check,
                 max(CASE WHEN s.stage='ingress' THEN s.raw->>'source' END) AS ingress_source,
                 max(CASE WHEN s.stage='ingress' THEN left(s.raw->>'user_message', 2000) END) AS user_msg
          FROM cockpit_turn_sighting s
          JOIN recent_corrs rc ON s.correlation_id = rc.correlation_id
          WHERE s.seq <= 10 AND s.stage IN ('ingress', 'stance_decision')
          GROUP BY s.correlation_id
        ),
        cmds AS (
          SELECT s.correlation_id,
                 json_agg(CASE b->>'name' WHEN 'Read' THEN 'cat ' || (b->'input'->>'file_path')
                          WHEN 'Grep' THEN concat_ws(' ', 'grep', b->'input'->>'pattern', b->'input'->>'path')
                          ELSE b->'input'->>'command' END) FILTER (WHERE b->>'name' IN ('Bash', 'Read', 'Grep')) AS bash_commands
          FROM cockpit_turn_sighting s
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
        """
    )
    project_turn_sightings(g, turn_rows)

    wants = _run_readonly_json(
        f"SELECT want_id, action, words, turn_corr, supersedes_event_id, at, stored_at "
        f"FROM orion_want_event WHERE stored_at > now() - interval '{interval}' ORDER BY stored_at DESC LIMIT 2000"
    )
    pursuits = _run_readonly_json(
        "SELECT pursuit_id, words, about_ref, opened_by, opened_turn_id, want_id, state, opened_at "
        f"FROM orion_pursuit WHERE opened_at > now() - interval '{interval}' "
        f"   OR pursuit_id IN (SELECT pursuit_id FROM orion_pursuit_step WHERE at > now() - interval '{interval}') "
        f"   OR pursuit_id IN (SELECT pursuit_id FROM orion_pursuit_moment WHERE at > now() - interval '{interval}') "
        "ORDER BY opened_at DESC LIMIT 500"
    )
    steps = _run_readonly_json(
        "SELECT step_id, pursuit_id, turn_id, kind, words, at FROM orion_pursuit_step "
        f"WHERE at > now() - interval '{interval}' ORDER BY at DESC LIMIT 2000"
    )
    moments = _run_readonly_json(
        "SELECT moment_id, pursuit_id, verdict, said_by, self_started, at FROM orion_pursuit_moment "
        f"WHERE at > now() - interval '{interval}' ORDER BY at DESC LIMIT 2000"
    )
    project_wants_and_pursuits(g, wants, pursuits, steps, moments)

    project_curiosity_outcomes(
        g,
        _run_readonly_json(
            f"SELECT run_id, completed_at, n_tested, n_moved, n_formed "
            f"FROM curiosity_run_outcomes WHERE completed_at > now() - interval '{interval}' "
            f"ORDER BY completed_at DESC LIMIT 2000"
        ),
    )

    project_self_concept_revisions(
        g,
        _run_readonly_json(
            f"SELECT entry_id, created_at, concept_id, version, prior_entry_id, change_note, withdrawn_at, withdrawn_reason "
            f"FROM self_concept_history WHERE created_at > now() - interval '{interval}' "
            f"ORDER BY created_at DESC LIMIT 2000"
        ),
    )

    wiki_problem = project_scratch_wiki(g, wiki_dir, since=datetime.now(timezone.utc) - timedelta(days=int(days)))
    if wiki_problem:
        print(f"NOTE: {wiki_problem}")
    else:
        print("wiki: read")
    return g


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Swing 0 read-only historical replay for orion_emergence.")
    parser.add_argument("--days", type=int, default=30, help="Lookback window in days (default: 30)")
    falkor = urlparse(os.environ.get("FALKORDB_URI", "").strip() or "redis://localhost:6380")
    parser.add_argument("--falkor-host", default=falkor.hostname or "localhost")
    parser.add_argument("--falkor-port", type=int, default=falkor.port or 6379)
    parser.add_argument("--wiki-dir", default="/mnt/orion-fcc/wiki")
    parser.add_argument("--json-out", default="", help="Optional path to write full JSON summary")
    parser.add_argument("--write-falkor-shadow", default="", help="Optional shadow Falkor graph name (must start with orion_emergence_shadow/replay)")
    args = parser.parse_args(argv)

    g = build_replay_graph(
        days=args.days,
        falkor_host=args.falkor_host,
        falkor_port=args.falkor_port,
        wiki_dir=args.wiki_dir,
    )
    summary = evaluate_all_invariants(g)

    print(f"=== Emergence Graph Swing 0 Replay ({args.days}d, read-only) ===")
    print(f"Turns (unprompted_drilldown): last {min(args.days, TURN_WINDOW_DAYS)}d only")
    print(f"Nodes: {summary.node_count} | Edges: {summary.edge_count} (designed={summary.designed_edge_count}, observed={summary.observed_edge_count})")
    print(f"Episodes: {summary.total_episodes} | Routine zero-rest: {summary.routine_zero_episodes} ({summary.routine_zero_ratio:.1%})")
    print("Surfaces:", json.dumps(dict(sorted(summary.nodes_by_surface.items(), key=lambda kv: -kv[1]))))
    print("Sightings by invariant:", json.dumps(dict(summary.sightings_by_invariant)))

    for inv in (
        "unprompted_drilldown",
        "diachronic_reach",
        "self_modeling_cycle",
        "counter_envelope_motif",
        "cross_surface_bridge",
        "topology_divergence",
    ):
        matches = [s for s in summary.sightings if s.invariant == inv]
        if not matches:
            continue
        print(f"\n--- {inv} (showing up to 5 of {len(matches)}) ---")
        for s in matches[:5]:
            ver = f" [epistemic_verified={s.epistemic_verified}]" if s.epistemic_verified is not None else ""
            print(f"  * {s.ts or '?'} | surfaces={s.surfaces}{ver}")
            print(f"    surplus:     {s.surplus_summary}")
            print(f"    scaffolding: {s.scaffolding_account}")

    if args.write_falkor_shadow:
        n_n, n_e = _export_shadow_falkor(g, args.write_falkor_shadow, args.falkor_host, args.falkor_port)
        print(f"\nExported shadow Falkor graph {args.write_falkor_shadow!r}: {n_n} nodes, {n_e} edges.")

    if args.json_out:
        out_path = Path(args.json_out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(summary.to_dict(), indent=2), encoding="utf-8")
        print(f"Wrote JSON summary to {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
