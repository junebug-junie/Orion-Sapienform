"""Rollout gate for switching an act actor to the ``output_used`` bet (act consequence bets, Patch 1b). Read-only.

    POSTGRES_URI=postgresql://... python -P -m orion.grammar.evals.output_used_rollout_gate [--days 14] [--json]

Spec: docs/superpowers/specs/2026-11-25-act-consequence-bets-design.md, Patch 1b, "Rollout gate per actor (Q9)".
An actor may be listed in ``config/grammar/output_used_families.yaml`` only if its observed cite lag (the time
from the act's open to the first use the resolver would credit) has a max under half the 24 h horizon. Uses
landing later than that would be graded 0 under the horizon, so a long tail waits for a fitted horizon.

For each candidate actor (the listed ones plus the day-one candidates), over acts opened in the last
``--days``, it prints: acts, producer closes made (1) and nothing-made (0), observable acts, used acts,
and the cite lag p50 / p95 / max in seconds. Produced and used are separate factors (spec "Production vs
use"): a production drop must not read as a use drop. The use test is the resolver's own
(``orion/grammar/output_used.py`` DUE_OUTPUT_USED_SQL): a different organ's ``experience_use`` of an
experience of the act's own organ on the act's correlation_id (arc-spread cites excluded), or the act's
``act_downstream_use`` row with ``used``. The use search looks out to ``LAG_LOOKOUT_SEC`` (3x the
horizon) so a tail past the horizon shows up instead of being cut off by it.

Exit 1 when a LISTED actor fails the gate (or has no observed use at all), so the list cannot outrun the data.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from dataclasses import asdict, dataclass
from datetime import datetime, timedelta, timezone
from typing import Any, Iterable, Mapping, Optional, Sequence

from orion.grammar.output_used_families import (
    OUTPUT_USED_HORIZON_SEC,
    ROLLOUT_MAX_LAG_SEC,
    load_output_used_actors,
)

# Day-one candidates from the spec (Patch 1b); printed even when not (or no longer) listed.
CANDIDATES = ("thought.painting", "hub.world_pulse_read", "hub.retro_watch", "dream.cycle", "hub.retro_leisure")
LAG_LOOKOUT_SEC = 3 * OUTPUT_USED_HORIZON_SEC

GATE_SQL = """
    WITH org AS (
        SELECT * FROM unnest(CAST(:actors AS text[]), CAST(:organs AS text[])) AS t(actor, organ)
    ), kinds AS (
        SELECT * FROM unnest(CAST(:kind_actors AS text[]), CAST(:kinds AS text[])) AS t(actor, kind)
    ), acts AS (
        SELECT a.act_id, a.actor, a.correlation_id, a.outcome_value, a.outcome_source, a.signal_id,
               a.cost_json->>'seconds' AS producer_seconds, COALESCE(a.opened_at, a.created_at) AS start_at
          FROM grammar_acts a
         WHERE a.actor = ANY(CAST(:candidates AS text[])) AND COALESCE(a.opened_at, a.created_at) >= :since
    )
    SELECT a.actor, a.outcome_value, a.outcome_source, a.signal_id, a.producer_seconds,
           EXTRACT(EPOCH FROM (u.first_use_at - a.start_at)) AS lag_sec,
           (EXISTS (SELECT 1 FROM temporal_self_event e JOIN kinds k ON k.kind = e.source_kind
                     WHERE a.correlation_id IS NOT NULL AND e.correlation_id = a.correlation_id
                       AND k.actor = a.actor)
            OR EXISTS (SELECT 1 FROM act_downstream_use d
                        WHERE d.act_id = a.act_id AND d.link_status = 'linked')) AS observable
      FROM acts a
      LEFT JOIN LATERAL (
            SELECT min(x.t) AS first_use_at FROM (
                SELECT eu.cited_at AS t
                  FROM temporal_self_event e
                  JOIN kinds k ON k.kind = e.source_kind AND k.actor = a.actor
                  JOIN experience_use eu ON eu.event_id = e.event_id
                 WHERE a.correlation_id IS NOT NULL AND e.correlation_id = a.correlation_id
                   AND eu.cited_at >= a.start_at AND eu.cited_at < a.start_at + make_interval(secs => :lookout)
                   AND position('|arc:' IN COALESCE(eu.citing_ref, '')) = 0
                   AND eu.citing_organ IS DISTINCT FROM (SELECT o.organ FROM org o WHERE o.actor = a.actor LIMIT 1)
                UNION ALL
                SELECT d.first_use_at AS t
                  FROM act_downstream_use d
                 WHERE d.act_id = a.act_id AND d.used AND d.first_use_at IS NOT NULL
                   AND d.first_use_at >= a.start_at AND d.first_use_at < a.start_at + make_interval(secs => :lookout)
            ) x
      ) u ON TRUE
"""


@dataclass(frozen=True)
class ActorGate:
    actor: str
    listed: bool
    acts: int
    produced: int  # producer closes with value 1
    producer_zero: int  # producer closes with value 0: a real 0 (nothing made), not a use miss
    observable: int
    used: int
    lag_p50: Optional[float]
    lag_p95: Optional[float]
    lag_max: Optional[float]
    passes: bool
    reason: str


def _pct(sorted_vals: Sequence[float], q: float) -> float:
    """Nearest-rank percentile."""
    k = max(1, math.ceil(q * len(sorted_vals)))
    return sorted_vals[k - 1]


def _producer_zero(r: Mapping[str, Any]) -> bool:
    return r.get("outcome_source") == "producer" and r.get("outcome_value") is not None and r["outcome_value"] < 1.0


def _produced(r: Mapping[str, Any]) -> bool:
    """A producer "made it" close. On an output_used act that close defers (the row stays open or is closed later
    by the resolver), so it shows only as the producer's wall time in cost_json.seconds (the same reading as
    orion/physiology/appetite.py ActRecord.production_grade)."""
    if r.get("signal_id") == "output_used":
        return not _producer_zero(r) and r.get("producer_seconds") is not None
    return r.get("outcome_source") == "producer" and (r.get("outcome_value") or 0) >= 1.0


def gate_actor(actor: str, rows: Iterable[Mapping[str, Any]], *, listed: bool,
               max_lag_sec: float = ROLLOUT_MAX_LAG_SEC) -> ActorGate:
    rows = [r for r in rows if r["actor"] == actor]
    lags = sorted(float(r["lag_sec"]) for r in rows if r.get("lag_sec") is not None)
    zero = sum(1 for r in rows if _producer_zero(r))
    produced = sum(1 for r in rows if _produced(r))
    observable = sum(1 for r in rows if r.get("observable"))
    if not lags:
        passes, reason = False, "no observed use in the window"
    elif lags[-1] >= max_lag_sec:
        passes, reason = False, f"max lag {lags[-1]:.0f}s >= {max_lag_sec:.0f}s (half the horizon)"
    else:
        passes, reason = True, f"max lag {lags[-1]:.0f}s < {max_lag_sec:.0f}s"
    return ActorGate(actor=actor, listed=listed, acts=len(rows), produced=produced, producer_zero=zero,
                     observable=observable, used=len(lags),
                     lag_p50=_pct(lags, 0.5) if lags else None, lag_p95=_pct(lags, 0.95) if lags else None,
                     lag_max=lags[-1] if lags else None, passes=passes, reason=reason)


def gate_all(rows: Sequence[Mapping[str, Any]], listed: Iterable[str]) -> list[ActorGate]:
    listed = set(listed)
    return [gate_actor(a, rows, listed=a in listed) for a in sorted(set(CANDIDATES) | listed)]


def _live_rows(postgres_url: str, actors: Sequence[str], since: datetime) -> list[dict[str, Any]]:
    from sqlalchemy import create_engine, text

    from orion.grammar.output_used import act_output_kinds
    from orion.integration.organs import load_organs

    registry = load_organs()
    kinds = act_output_kinds(registry.raw, registry.organ_of)
    engine = create_engine(postgres_url)
    with engine.connect() as conn:
        conn.execute(text("SET TRANSACTION READ ONLY"))
        rows = conn.execute(text(GATE_SQL), {"candidates": list(actors), "since": since,
                                             "lookout": LAG_LOOKOUT_SEC, **kinds.params()}).mappings().all()
    return [dict(r) for r in rows]


def _fmt(v: Optional[float]) -> str:
    return "-" if v is None else f"{v:,.0f}"


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--days", type=float, default=14.0)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)
    url = os.environ.get("POSTGRES_URI") or os.environ.get("DATABASE_URL")
    if not url:
        print("set POSTGRES_URI", file=sys.stderr)
        return 2
    listed = load_output_used_actors()
    since = datetime.now(timezone.utc) - timedelta(days=args.days)
    actors = sorted(set(CANDIDATES) | set(listed))
    gates = gate_all(_live_rows(url, actors, since), listed)
    if args.json:
        print(json.dumps([asdict(g) for g in gates], indent=2))
    else:
        print(f"output_used rollout gate, acts opened since {since.isoformat()} ({args.days:g} d); "
              f"bar: max cite lag < {ROLLOUT_MAX_LAG_SEC:.0f}s")
        print("actor | listed | acts | produced 1 | producer 0 | observable | used | lag p50 / p95 / max (s) | gate")
        for g in gates:
            print(f"{g.actor} | {'yes' if g.listed else 'no'} | {g.acts} | {g.produced} | {g.producer_zero} | "
                  f"{g.observable} | {g.used} | {_fmt(g.lag_p50)} / {_fmt(g.lag_p95)} / {_fmt(g.lag_max)} | "
                  f"{'PASS' if g.passes else 'FAIL'}: {g.reason}")
    return 1 if any(g.listed and not g.passes for g in gates) else 0


if __name__ == "__main__":
    raise SystemExit(main())
