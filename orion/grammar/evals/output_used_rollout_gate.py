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
experience of the act's own organ on the act's correlation_id (seed cites excluded; arc cites count, #4120),
or the act's ``act_downstream_use`` row with ``used``. The use search looks out to ``LAG_LOOKOUT_SEC`` (3x
the horizon) so a tail past the horizon shows up instead of being cut off by it.

It also catches a switch that did not land. A listed actor that opens an ``artifact_produced`` act AFTER its
first ``output_used`` act is still running the old path somewhere: an image without
``config/grammar/output_used_families.yaml`` (``act_signal_for`` then logs one info line and opens the old bet),
or a container that was not redeployed (``dream.cycle`` opens from two services). Those are ``stale_opens``.
Only the last ``STALE_WINDOW_SEC`` (24 h) counts, so a fixed image stops failing the gate a day later instead of
holding it red for the whole ``--days`` window.

It also catches a switch that never landed and an actor that went dark (Orion's review of #4263, round 2, questions
4 and 5). Stale opens only count after the first output_used open, so an actor whose container was never redeployed
has no output_used open at all and would pass on its old chat-path uses. So a LISTED actor FAILS when, in the last
``STALE_WINDOW_SEC`` (24 h), it opened acts but none bet output_used (``not switched``), or opened no act at all
(``dark``: nothing can verify the switch, and its new faculty collects no graded answers). ``--before-switch``
skips the not-switched check, for the listing decision made before deploy; the dark check stays (an actor with no
recent acts should not be listed on old data alone).

Who runs it: nothing schedules it. The session that deploys the merge runs it at deploy + 1 h, + 24 h and + 48 h, and
quotes each run on verify-live #4259 (its checklist names the commands). No CI job: it reads live rows.

Exit 1 when a LISTED actor fails the gate (or has no observed use at all, or has stale opens, or is not switched),
so the list cannot outrun the data. Exit 3 when none failed but a listed actor is dark after the switch: the
switch is UNVERIFIED for that actor, not failed (an idle lane). Before the switch (``--before-switch``) a dark
actor is exit 1.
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
from orion.schemas.temporal_self import sql_not_seed_cite

# Day-one candidates from the spec (Patch 1b); printed even when not (or no longer) listed.
CANDIDATES = ("thought.painting", "hub.world_pulse_read", "hub.retro_watch", "dream.cycle", "hub.retro_leisure")
LAG_LOOKOUT_SEC = 3 * OUTPUT_USED_HORIZON_SEC
STALE_WINDOW_SEC = 86400.0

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
    SELECT a.actor, a.outcome_value, a.outcome_source, a.signal_id, a.producer_seconds, a.start_at,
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
                   AND __NOT_SEED_CITE__
                   AND eu.citing_organ IS DISTINCT FROM (SELECT o.organ FROM org o WHERE o.actor = a.actor LIMIT 1)
                UNION ALL
                SELECT d.first_use_at AS t
                  FROM act_downstream_use d
                 WHERE d.act_id = a.act_id AND d.used AND d.first_use_at IS NOT NULL
                   AND d.first_use_at >= a.start_at AND d.first_use_at < a.start_at + make_interval(secs => :lookout)
            ) x
      ) u ON TRUE
""".replace("__NOT_SEED_CITE__", sql_not_seed_cite("COALESCE(eu.citing_ref, '')"))


@dataclass(frozen=True)
class ActorGate:
    actor: str
    listed: bool
    acts: int
    produced: int  # producer closes with value 1
    producer_zero: int  # producer closes with value 0: a real 0 (nothing made), not a use miss
    observable: int
    used: int
    output_used_opens: int  # acts opened with signal output_used (0 until the switch is deployed)
    stale_opens: int  # artifact_produced opens after this actor's first output_used open (switch did not land)
    recent_acts: Optional[int]  # acts opened since live_since (None: not checked)
    recent_output_used_opens: Optional[int]  # of those, output_used opens
    lag_p50: Optional[float]
    lag_p95: Optional[float]
    lag_max: Optional[float]
    passes: bool
    reason: str
    dark: bool = False  # listed, no act opened in the last 24 h: nothing to verify (exit 3 after the switch, not 1)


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
               max_lag_sec: float = ROLLOUT_MAX_LAG_SEC, stale_since: Optional[datetime] = None,
               live_since: Optional[datetime] = None, expect_switched: bool = True) -> ActorGate:
    """``stale_since``: only artifact_produced opens at or after it count as stale (main passes now - 24 h).
    ``live_since``: a listed actor with no act opened since it is dark, and (when ``expect_switched``) one whose
    acts since it include no output_used open is not switched (main passes now - 24 h; None: neither check)."""
    rows = [r for r in rows if r["actor"] == actor]
    lags = sorted(float(r["lag_sec"]) for r in rows if r.get("lag_sec") is not None)
    zero = sum(1 for r in rows if _producer_zero(r))
    produced = sum(1 for r in rows if _produced(r))
    observable = sum(1 for r in rows if r.get("observable"))
    switched_at = [r["start_at"] for r in rows if r.get("signal_id") == "output_used" and r.get("start_at") is not None]
    first_switched = min(switched_at) if switched_at else None
    stale = 0 if first_switched is None else sum(
        1 for r in rows if r.get("signal_id") == "artifact_produced" and r.get("start_at") is not None
        and r["start_at"] > first_switched and (stale_since is None or r["start_at"] >= stale_since))
    recent = None if live_since is None else [
        r for r in rows if r.get("start_at") is not None and r["start_at"] >= live_since]
    recent_ou = None if recent is None else sum(1 for r in recent if r.get("signal_id") == "output_used")
    if listed and stale:
        passes, reason = False, (f"{stale} artifact_produced opens after the first output_used open (last 24 h): an image "
                                 "without config/grammar/output_used_families.yaml, or a container not redeployed")
    elif listed and recent is not None and expect_switched and recent and not recent_ou:
        passes, reason = False, (f"not switched: {len(recent)} acts opened in the last 24 h, none output_used "
                                 "(the producer image was not redeployed, or it lacks the families file)")
    elif listed and recent is not None and not recent:
        passes, reason = False, ("dark: no act opened in the last 24 h, so nothing can verify the switch and the "
                                 "faculty collects no graded answers" + (" (UNVERIFIED, not a failed switch)"
                                                                         if expect_switched else ""))
    elif not lags:
        passes, reason = False, "no observed use in the window"
    elif lags[-1] >= max_lag_sec:
        passes, reason = False, f"max lag {lags[-1]:.0f}s >= {max_lag_sec:.0f}s (half the horizon)"
    else:
        passes, reason = True, f"max lag {lags[-1]:.0f}s < {max_lag_sec:.0f}s"
    return ActorGate(actor=actor, listed=listed, acts=len(rows), produced=produced, producer_zero=zero,
                     observable=observable, used=len(lags), output_used_opens=len(switched_at), stale_opens=stale,
                     recent_acts=None if recent is None else len(recent), recent_output_used_opens=recent_ou,
                     lag_p50=_pct(lags, 0.5) if lags else None, lag_p95=_pct(lags, 0.95) if lags else None,
                     lag_max=lags[-1] if lags else None, passes=passes, reason=reason,
                     dark=bool(listed and recent is not None and not recent))


def gate_all(rows: Sequence[Mapping[str, Any]], listed: Iterable[str], stale_since: Optional[datetime] = None,
             live_since: Optional[datetime] = None, expect_switched: bool = True) -> list[ActorGate]:
    listed = set(listed)
    return [gate_actor(a, rows, listed=a in listed, stale_since=stale_since, live_since=live_since,
                       expect_switched=expect_switched) for a in sorted(set(CANDIDATES) | listed)]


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
    parser.add_argument("--before-switch", action="store_true",
                        help="skip the not-switched check (the listing decision, before the producer images deploy)")
    args = parser.parse_args(argv)
    url = os.environ.get("POSTGRES_URI") or os.environ.get("DATABASE_URL")
    if not url:
        print("set POSTGRES_URI", file=sys.stderr)
        return 2
    listed = load_output_used_actors()
    now = datetime.now(timezone.utc)
    since = now - timedelta(days=args.days)
    actors = sorted(set(CANDIDATES) | set(listed))
    recent_since = now - timedelta(seconds=STALE_WINDOW_SEC)
    gates = gate_all(_live_rows(url, actors, since), listed, stale_since=recent_since, live_since=recent_since,
                     expect_switched=not args.before_switch)
    if args.json:
        print(json.dumps([asdict(g) for g in gates], indent=2))
    else:
        print(f"output_used rollout gate, acts opened since {since.isoformat()} ({args.days:g} d); "
              f"bar: max cite lag < {ROLLOUT_MAX_LAG_SEC:.0f}s")
        print("actor | listed | acts | output_used opens | stale opens | acts 24 h / output_used 24 h | produced 1 | "
              "producer 0 | observable | used | lag p50 / p95 / max (s) | gate")
        for g in gates:
            print(f"{g.actor} | {'yes' if g.listed else 'no'} | {g.acts} | {g.output_used_opens} | {g.stale_opens} | "
                  f"{g.recent_acts} / {g.recent_output_used_opens} | "
                  f"{g.produced} | {g.producer_zero} | "
                  f"{g.observable} | {g.used} | {_fmt(g.lag_p50)} / {_fmt(g.lag_p95)} / {_fmt(g.lag_max)} | "
                  f"{'PASS' if g.passes else ('UNVERIFIED' if g.dark and not args.before_switch else 'FAIL')}: "
                  f"{g.reason}")
    return exit_code(gates, before_switch=args.before_switch)


def exit_code(gates: Sequence[ActorGate], *, before_switch: bool = False) -> int:
    """0: every listed actor passes. 1: a listed actor failed. 3: none failed, but a listed actor is dark, so its
    switch is UNVERIFIED (an idle lane, e.g. Retro with nobody playing, is not a failed switch; Orion's review of
    #4263, round 3, question 1). Before the switch a dark actor fails (exit 1): it must not be listed on old data."""
    failed = [g for g in gates if g.listed and not g.passes and (before_switch or not g.dark)]
    if failed:
        return 1
    return 3 if any(g.listed and g.dark for g in gates) else 0


if __name__ == "__main__":
    raise SystemExit(main())
