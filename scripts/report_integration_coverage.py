#!/usr/bin/env python3
"""Live integration coverage: per registered organ, what it lived, read and used, and who used it. Read-only.

Spec: docs/superpowers/specs/2026-11-15-orion-integration-and-a-life-design.md, Part A.6 "The live coverage
report". For every organ in ``config/integration/organs.yaml``, over the last ``--hours`` (default 24):

* experiences recorded (``temporal_self_event`` rows of its kinds, by when they happened);
* now reads (``experience_shown`` rows it was shown), split (#3498): closed with no cite (its model ran and cited
  nothing) and never closed (its model never saw the read);
* valid cites it made (``experience_use`` by ``citing_organ``);
* valid cites it received from OTHER organs (distinct experiences, within 24 h of each);
* closed: yes when another organ used at least one of its experiences.
* via arc / via seed (integration patch 7d / #4090): code-expanded cites, shown apart from the headline rate (#4186),
  with uses, decisions/runs, arcs, and distinct experiences (#4242).

Then the experience use rate. The summary names every organ that wrote at least 1 in 10 of this
window's registered rows, and the rate for the other rows. "Cited at least once" is the print
name for closed organs, the same set the JSON field and eval E4 count. Same SQL as orion-durable-runs
``GET /temporal-self/integration`` (``orion/integration/coverage.py``) and the same arithmetic
(``orion.temporal_self.now.use_rate``). A missing ``experience_*`` table (the migration not applied yet) reads
as no reads and no cites, and is named. The gate (scripts/check_integration_seam.py) cannot see a producer
that writes a new table with no family, workflow, adapter or channel; kinds that land in
``temporal_self_event`` without an organ are listed here as unregistered.

The last table says who uses whose work (design 2026-12-24-integration-pairs-and-triples): what Prime, inquiry, imagining
and seeing made, how often it was offered to each of the others, and how often it was used. ``--by-kind`` splits each row
by source kind, so the camera kinds can be told apart. Which organ is in which part is listed once, in
``orion/integration/coverage.py`` (``PARTS``). Under 200 offers it prints "too few" and no rate.

    ORION_LIVE_DSN=postgresql://... python3 scripts/report_integration_coverage.py [--hours 24] [--by-kind] [--json]
    ... --since 2026-11-27T00:00:00+00:00 --until 2026-12-24T23:25:00+00:00   # a fixed window instead of the last hours
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Mapping, Optional

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from orion.integration.coverage import (  # noqa: E402
    ARC_READS_SQL,
    ASKED_FOR_SQL,
    NOW_READS_SQL,
    RATE_CITES_MADE_SQL,
    RATE_KINDS_SQL,
    RATE_USES_SQL,
    STANCE_DECISIONS_BY_TURN_SQL,
    VIA_ARC_SQL,
    VIA_SEED_SQL,
    WHO_USES_SQL,
    asked_for_lines,
    integration_rate_footnote,
    use_rate_summary,
    who_uses_lines,
    who_uses_table,
)
from orion.integration.organs import load_organs  # noqa: E402
from orion.temporal_self.now import OrganRegistry, stance_reader_organ, use_rate  # noqa: E402


def build_report(*, kind_counts: Mapping[str, int], uses: list[tuple[str, str, str]], cites_made: Mapping[str, int],
                 reads: Mapping[str, tuple[int, ...]], lo: datetime, hi: datetime, registry: OrganRegistry,
                 missing_tables: list[str],
                 via_arc: Optional[Mapping[str, tuple[int, ...]]] = None,
                 arc_reads: Optional[Mapping[str, tuple[int, ...]]] = None,
                 stance: Optional[list[tuple[Optional[str], bool, bool, int]]] = None,
                 via_seed: Optional[Mapping[str, tuple[int, ...]]] = None,
                 who_uses: Optional[list[tuple[str, str, str, int, int]]] = None,
                 asked_for: Optional[Mapping[str, tuple[int, int]]] = None) -> dict[str, Any]:
    """Pure: the report from the reads. ``reads``: organ -> (now reads, closed reads with no cite, reads never
    closed, reads that showed nothing (#4191)); a missing count reads as 0. ``via_arc``: citing organ ->
    (uses, decisions, arcs, experiences) through arc cites. ``arc_reads``: organ -> (arc reads, arc reads with no
    use, arc reads that hit the 12-use cap): stance arc reads, never counted as now reads. ``via_seed``: citing
    organ -> (uses, runs, experiences) code wrote via a seed ref (#4090), never in the rate or the cites column.
    ``stance``: rows (turn workflow label or None, cited an arc, arc read stored, count) for stance decisions whose
    day cue showed arcs, or None when thought_decision could not be read. ``who_uses``: the rows of WHO_USES_SQL, or
    None when the experience tables are missing. ``asked_for``: kind -> (stored, never offered to the part that asked), from ASKED_FOR_SQL."""
    rate = use_rate(kind_counts, uses, window_start=lo, window_end=hi, registry=registry, cites_made=cites_made)
    organs = []
    for o in rate.organs:
        r, r0, ru, re_ = (tuple(reads.get(o.organ, ())) + (0, 0, 0, 0))[:4]
        organs.append({"organ": o.organ, "experiences": o.experiences, "now_reads": r, "reads_no_cite": r0,
                       "reads_unclosed": ru, "reads_empty": re_,
                       "cites_made": o.cites_made, "cites_received": o.used_by_other,
                       "closed": o.used_by_other > 0, "rate": o.rate})
    return {"window_start": lo.isoformat(), "window_end": hi.isoformat(), "experiences": rate.experiences,
            "used_by_other": rate.used_by_other, "experience_use_rate": rate.rate,
            "closed_organs": rate.closed_organs, "closed_count": len(rate.closed_organs),
            "registered_organs": rate.registered_organs, "organs": organs,
            "unregistered_kinds": rate.unregistered_kinds, "missing_tables": missing_tables,
            "via_arc": [_via_arc_row(o, via_arc, arc_reads) for o in sorted(set(via_arc or {}) | set(arc_reads or {}))],
            "stance_cue": None if stance is None else _stance_cue(stance, registry),
            # organ -> (uses, runs) code wrote via a seed ref (#4090); never in the rate or the cites column.
            "via_seed": {k: list(v) for k, v in (via_seed or {}).items()},
            "who_uses": None if who_uses is None else who_uses_table(who_uses),
            "asked_for": None if asked_for is None else {k: list(v) for k, v in asked_for.items()}}


def _stance_cue(rows: list[tuple[Optional[str], bool, bool, int]], registry: OrganRegistry) -> dict[str, Any]:
    """Per organ: decisions shown arcs, of those citing, of those with an arc read stored; and the decisions the route
    would refuse, by reason (no label; a label no organ's stance_workflows claims). An organ whose citing decisions
    stored nothing is listed as missing."""
    per: dict[str, dict[str, int]] = {}
    no_label = {"decisions": 0, "citing": 0}
    unmapped: dict[str, int] = {}
    for label, citing, stored, n in rows:
        n = int(n)
        organ = stance_reader_organ(label, registry.stance_workflow_organ)
        if not str(label or "").strip():
            no_label["decisions"] += n
            no_label["citing"] += n if citing else 0
            continue
        if organ is None:
            key = str(label).split(":", 1)[0]  # session_roundup:<id>-style labels count as one family
            unmapped[key] = unmapped.get(key, 0) + n
            continue
        o = per.setdefault(organ, {"decisions": 0, "citing": 0, "stored": 0, "citing_stored": 0})
        o["decisions"] += n
        o["citing"] += n if citing else 0
        o["stored"] += n if stored else 0
        o["citing_stored"] += n if (citing and stored) else 0
    return {"decisions_shown_arcs": sum(int(r[3]) for r in rows),
            "decisions_citing": sum(int(r[3]) for r in rows if r[1]),
            "arc_reads_stored": sum(int(r[3]) for r in rows if r[2]),
            "organs": {k: per[k] for k in sorted(per)},
            "refused_no_label": no_label, "refused_unmapped": dict(sorted(unmapped.items())),
            "missing_organs": sorted(k for k, v in per.items() if v["citing"] > 0 and v["citing_stored"] == 0)}


def _via_arc_row(organ: str, via_arc: Optional[Mapping[str, tuple[int, ...]]],
                 arc_reads: Optional[Mapping[str, tuple[int, ...]]]) -> dict[str, Any]:
    u, d, a, e = (tuple((via_arc or {}).get(organ, ())) + (0, 0, 0, 0))[:4]
    r, r0, rc = (tuple((arc_reads or {}).get(organ, ())) + (0, 0, 0))[:3]
    return {"organ": organ, "uses": int(u), "decisions": int(d), "arcs": int(a), "experiences": int(e),
            "arc_reads": int(r), "arc_reads_no_use": int(r0), "arc_reads_capped": int(rc)}


def render(rep: Mapping[str, Any], *, by_kind: bool = False) -> str:
    lines = [f"Integration coverage {rep['window_start'][:16]}Z .. {rep['window_end'][:16]}Z"]
    lines.append(f"{'organ':<14}{'lived':>8}{'reads':>7}{'no-cite':>9}{'unclosed':>10}{'empty':>7}{'cites':>7}{'used-by':>9}  closed")
    for o in rep["organs"]:
        lines.append(f"{o['organ']:<14}{o['experiences']:>8}{o['now_reads']:>7}{o['reads_no_cite']:>9}"
                     f"{o['reads_unclosed']:>10}{o['reads_empty']:>7}"
                     f"{o['cites_made']:>7}{o['cites_received']:>9}  {'yes' if o['closed'] else 'no'}")
    lines.extend(use_rate_summary(
        used=rep["used_by_other"], experiences=rep["experiences"], closed=list(rep["closed_organs"]),
        registered=rep["registered_organs"], organs=rep["organs"],
        read_at=datetime.fromisoformat(rep["window_end"].replace("Z", "+00:00"))))
    as_of = datetime.fromisoformat(rep["window_end"].replace("Z", "+00:00")).date()
    foot = integration_rate_footnote(as_of=as_of)
    if foot:
        lines.append(foot)
    for organ, vals in sorted((rep.get("via_seed") or {}).items()):
        uses, runs, exps = (tuple(vals) + (0, 0, 0))[:3]
        lines.append(f"via seed (code-written, not in the rate or the cites column): {organ} {uses} cites of "
                     f"{exps} experiences in {runs} runs")
    for v in rep.get("via_arc") or []:
        lines.append(f"via arc (code-written, not in the rate or the cites column): {v['organ']} {v['uses']} uses of "
                     f"{v.get('experiences', 0)} experiences from {v['decisions']} decisions citing {v['arcs']} arcs; "
                     f"{v['arc_reads']} arc reads, {v['arc_reads_no_use']} with no use, "
                     f"{v['arc_reads_capped']} reached the 12-use cap (not now reads). An arc use means the stance named the "
                     f"arc, not that the reply used each experience in it")
    sc = rep.get("stance_cue")
    if sc is not None:
        # Only a decision that CITED an arc must leave a row behind; one shown only binding/attention arcs stores
        # nothing by design. (A citing decision whose cited arcs all hold no experience is the rare false alarm.)
        gap = sc["decisions_citing"] > 0 and sc["arc_reads_stored"] == 0
        lines.append(f"stance: {sc['decisions_shown_arcs']} decisions shown arcs ({sc['decisions_citing']} cited one); "
                     f"{sc['arc_reads_stored']} arc reads stored"
                     + (" -- BROKEN? decisions saw arcs but nothing was stored (check orion-thought arc_use_failed)"
                        if gap else ""))
        for organ, v in (sc.get("organs") or {}).items():
            lines.append(f"  stance {organ}: {v['decisions']} decisions shown arcs, {v['citing']} cited, "
                         f"{v['stored']} arc reads stored ({v['citing_stored']} of the citing ones)")
        # Like BROKEN?, a false alarm when an organ's citing decisions cited only arcs with no experience behind them.
        if sc.get("missing_organs") and not gap:
            lines.append(f"  MISSING? citing decisions stored nothing for: {', '.join(sc['missing_organs'])}")
        nl, um = sc.get("refused_no_label") or {}, sc.get("refused_unmapped") or {}
        if nl.get("decisions") or um:
            lines.append(f"  refused by the route: {nl.get('decisions', 0)} with no turn label "
                         f"({nl.get('citing', 0)} cited); unmapped labels (add to an organ's stance_workflows): "
                         f"{um or 'none'}")
    if rep.get("who_uses") is not None:
        lines.extend(who_uses_lines(rep["who_uses"], by_kind=by_kind))
    if rep.get("asked_for") is not None:
        lines.extend(asked_for_lines(rep["asked_for"]))
    if rep["unregistered_kinds"]:
        lines.append(f"unregistered kinds (no organ claims them): {rep['unregistered_kinds']}")
    if rep["missing_tables"]:
        lines.append(f"missing tables (migration manual_migration_experience_now_v1.sql not applied): "
                     f"{', '.join(rep['missing_tables'])} -- read as no reads and no cites")
    return "\n".join(lines)


def read_live(dsn: str, hours: float, now: Optional[datetime] = None) -> dict[str, Any]:
    """The report for the ``hours`` up to ``now`` (default: this moment)."""
    import psycopg
    from psycopg.rows import dict_row

    hi = now or datetime.now(timezone.utc)
    lo = hi - timedelta(hours=hours)
    params = {"lo": lo, "hi": hi}
    with psycopg.connect(dsn, row_factory=dict_row, autocommit=True) as conn:
        with conn.transaction():
            conn.execute("SET TRANSACTION READ ONLY")
            conn.execute("SET LOCAL statement_timeout = '60s'")
            missing = [t for t in ("experience_shown", "experience_use")
                       if not conn.execute("SELECT to_regclass(%s) IS NOT NULL AS p", (t,)).fetchone()["p"]]
            kinds = {r["source_kind"]: int(r["n"]) for r in conn.execute(RATE_KINDS_SQL, params).fetchall()}
            uses, made, reads, via, arc_reads, stance, seeded, who, asked = [], {}, {}, {}, {}, None, {}, None, None
            if "experience_use" not in missing:
                uses = [(r["event_id"], r["source_kind"], r["citing_organ"])
                        for r in conn.execute(RATE_USES_SQL, params).fetchall()]
                made = {r["citing_organ"]: int(r["n"]) for r in conn.execute(RATE_CITES_MADE_SQL, params).fetchall()}
                via = {r["citing_organ"]: (int(r["uses"]), int(r["decisions"]), int(r["arcs"]),
                                           int(r["experiences"]))
                       for r in conn.execute(VIA_ARC_SQL, params).fetchall()}
                seeded = {r["citing_organ"]: (int(r["uses"]), int(r["runs"]), int(r["experiences"]))
                          for r in conn.execute(VIA_SEED_SQL, params).fetchall()}
            if not missing:
                arc_reads = {r["reader_organ"]: (int(r["reads"]), int(r["reads_no_use"]), int(r["reads_capped"]))
                             for r in conn.execute(ARC_READS_SQL, params).fetchall()}
                reads = {r["reader_organ"]: (int(r["reads"]), int(r["reads_no_cite"]), int(r["reads_unclosed"]),
                                             int(r["reads_empty"]))
                         for r in conn.execute(NOW_READS_SQL, params).fetchall()}
                who = [(r["made_by"], r["offered_to"], r["source_kind"], int(r["offered"]), int(r["used"]))
                       for r in conn.execute(WHO_USES_SQL, params).fetchall()]
                asked = {r["source_kind"]: (int(r["stored"]), int(r["never_offered"]))
                         for r in conn.execute(ASKED_FOR_SQL, params).fetchall()}
            try:  # a savepoint: a role without thought_decision access still gets the rest of the report
                with conn.transaction():
                    stance = [(r["workflow"], bool(r["citing"]), bool(r["stored"]), int(r["n"]))
                              for r in conn.execute(STANCE_DECISIONS_BY_TURN_SQL, params).fetchall()]
            except psycopg.Error:
                stance = None
    return build_report(kind_counts=kinds, uses=uses, cites_made=made, reads=reads, lo=lo, hi=hi,
                        registry=load_organs(), missing_tables=missing, via_arc=via,
                        arc_reads=arc_reads, stance=stance, via_seed=seeded, who_uses=who, asked_for=asked)


def _aware(text: str) -> datetime:
    at = datetime.fromisoformat(text.replace("Z", "+00:00"))
    if at.tzinfo is None:
        raise argparse.ArgumentTypeError("needs a time zone, such as 2026-11-27T00:00:00+00:00")
    return at


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--dsn", default=os.getenv("ORION_LIVE_DSN") or os.getenv("POSTGRES_URI"))
    ap.add_argument("--hours", type=float, default=24.0)
    ap.add_argument("--since", type=_aware, help="window start with a time zone (replaces --hours)")
    ap.add_argument("--until", type=_aware, help="window end with a time zone (default: now)")
    ap.add_argument("--by-kind", action="store_true", help="split the who-uses-whose-work table by source kind")
    ap.add_argument("--json", action="store_true", help="always holds the split by source kind")
    args = ap.parse_args(argv)
    if not args.dsn:
        print("set ORION_LIVE_DSN (or POSTGRES_URI, or --dsn); the report only reads", file=sys.stderr)
        return 2
    until = args.until or datetime.now(timezone.utc)
    hours = (until - args.since).total_seconds() / 3600.0 if args.since else args.hours
    if hours <= 0:
        ap.error("--since must be before --until")
    rep = read_live(args.dsn, hours, now=until)
    print(json.dumps(rep, indent=2) if args.json else render(rep, by_kind=args.by_kind))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
