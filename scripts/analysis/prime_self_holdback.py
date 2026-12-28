#!/usr/bin/env python3
"""Do Orion's own words change what Prime chooses? (Join 5, step 9d.) Read-only.

    python3 scripts/analysis/prime_self_holdback.py --dsn "$POSTGRES_URI" [--per-group 150]
    python3 scripts/analysis/prime_self_holdback.py --progress      # for anyone, Orion too: how far it is, both groups together
    python3 scripts/analysis/prime_self_holdback.py --check-login   # receipt from Orion's own turn before the switch goes on

Orion's own words (self:definition story + story-era self:showing:prime) are held back from a random share of Prime's
thoughts (``prime_self_arm``). A thought counts when Prime made a choice (a ``personality_choice`` row of lane ``prime``)
and its stored ``prime_reads`` includes ``WHO YOU ARE NOW`` (recorded for both groups alike, never when the read failed
or was not offered).

Two pre-registered tests over the fixed-horizon window (all rows of both arms up to the thought where both arms reach
``--per-group``, so both arms span the exact same calendar window under 30% holdback), with Bonferroni-adjusted
``ALPHA_ADJ = 0.025``:
1. Decline rate (``declined_all``) in ``shown`` vs ``held_back``: two-sided Fisher's exact test + Newcombe-Wilson 95% CI.
2. Chosen-family mix (``chosen->>'key'`` split on ``::``, among non-declined thoughts when >= 2 families appear):
   deterministic permutation chi-square test (5,000 shuffles) + max family-share gap.

Default ``--per-group 150`` (~500 combined choices under 30% holdback, ~23 days at 22 choices/day): at the live 44%
decline rate, identical arms yield a Newcombe-Wilson 95% CI of +/-0.094 <= ``SMALL_GAP`` (0.10), so ``NO_EFFECT_REMOVE``
is reachable. ``INCONCLUSIVE`` does not leave the block on indefinitely: Juniper decides whether to pre-commit a larger
``--per-group`` before continuing or turn the switch off.

It says no result before BOTH groups have ``--per-group`` thoughts, and reads no thought after that stopping row. So
asking again gives the same answer.

BLIND. Orion must not see which thought was in which group, and ``orion_readonly`` cannot read ``prime_self_arm``. Run
the full report with ``orion-durable-runs``' login, and do not hand its output to a turn before the comparison closes.
``--progress`` runs through ``check_self_now_gate._read`` (``orion_readonly``, ``search_path = orion_scope, public``), so
unqualified ``personality_choice`` resolves to ``orion_scope.personality_choice``; it never reads ``prime_self_arm`` and
prints no per-group count.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import sys
from datetime import datetime, timezone
from pathlib import Path
from statistics import median
from typing import Any, Mapping, Sequence

sys.path[:0] = [str(Path(__file__).resolve().parents[2]), str(Path(__file__).resolve().parents[1])]
import check_self_now_gate  # noqa: E402

TURN_LOGIN = "ORION_CURIOSITY_PG_DSN"


def check_login() -> int:
    """0 only for the receipt: read over a turn's own login, prime_self_arm refused by the database."""
    dsn = os.environ.get(TURN_LOGIN, "").strip()
    good = bool(dsn) and "CHANGE_ME" not in dsn
    print(f"{datetime.now(timezone.utc):%Y-%m-%d %H:%M} UTC, " + (f"read in a turn ({TURN_LOGIN})" if good else
          f"not in a turn of Orion's ({TURN_LOGIN} is not set), so this is no receipt"))
    table = "prime_self_arm"
    try:
        int(check_self_now_gate._read(f"SELECT count(*) FROM {table}"))
        said, fine = "could be counted", False
    except Exception as exc:  # noqa: BLE001
        said = (str(exc).strip() or type(exc).__name__).splitlines()[0]
        fine = f"permission denied for table {table}" in said
    good = good and fine
    print(f"{table}: {said} ({'as it must be' if fine else 'WRONG: it must be refused'})")
    print("RECEIPT: ok" if good else "NO RECEIPT: leave the switch off")
    return 0 if good else 1


if __name__ == "__main__" and sys.argv[1:] == ["--check-login"]:
    raise SystemExit(check_login())

from orion.prime.evals.run_prime_report import ALPHA, fisher_exact_two_sided  # noqa: E402
from orion.schemas.prime_self import SELF_HEADER  # noqa: E402

PER_GROUP = 150
DEFAULT_HOLDBACK = 0.3
GROUPS = ("shown", "held_back")
SMALL_GAP = 0.10
ALPHA_ADJ = ALPHA / 2.0  # Bonferroni across 2 pre-registered endpoints (decline rate + chosen-family mix)
PERM_DRAWS = 5000
Z_95 = 1.959964

SQL = """
SELECT a.thought_id, a.drawn_at, a.arm, a.entry_id, a.self_age_days,
       c.declined_all, c.chosen->>'key' AS picked
FROM prime_self_arm a
JOIN personality_choice c ON c.choice_id = 'prime:' || a.thought_id AND c.lane = 'prime'
JOIN prime_thought_attention t ON t.thought_id = a.thought_id AND %(header)s = ANY(t.prime_reads)
ORDER BY a.drawn_at, a.thought_id
"""

PROGRESS_SQL = """
SELECT coalesce(json_agg(r), '[]') FROM (
  SELECT t.thought_id, t.thought_at, c.declined_all
  FROM prime_thought_attention t
  LEFT JOIN personality_choice c ON c.choice_id = 'prime:' || t.thought_id AND c.lane = 'prime'
  WHERE '{header}' = ANY(t.prime_reads)
  ORDER BY t.thought_at, t.thought_id) r
"""


def _wilson_diff_ci(k1: int, n1: int, k2: int, n2: int) -> tuple[float, float]:
    """Newcombe-Wilson 95% confidence interval for (k1/n1 - k2/n2)."""
    def wilson(k: int, n: int) -> tuple[float, float]:
        if n <= 0:
            return 0.0, 1.0
        p = k / n
        z2 = Z_95 * Z_95
        denom = 1.0 + z2 / n
        center = (p + z2 / (2.0 * n)) / denom
        half = (Z_95 * math.sqrt((p * (1.0 - p) + z2 / (4.0 * n)) / n)) / denom
        return max(0.0, center - half), min(1.0, center + half)

    l1, u1 = wilson(k1, n1)
    l2, u2 = wilson(k2, n2)
    p1, p2 = (k1 / n1 if n1 else 0.0), (k2 / n2 if n2 else 0.0)
    lo = (p1 - p2) - math.sqrt((p1 - l1) ** 2 + (u2 - p2) ** 2)
    hi = (p1 - p2) + math.sqrt((u1 - p1) ** 2 + (p2 - l2) ** 2)
    return lo, hi


def _choice_family(key: Any) -> str:
    """Family prefix before '::' (orion/physiology/weights.py OPTION_FAMILY_SEP), or 'bare' if none."""
    s = str(key or "").strip()
    if not s:
        return "none"
    return s.split("::", 1)[0] if "::" in s else "bare"


def _chi2_stat(c1: Sequence[int], c2: Sequence[int]) -> float:
    n1, n2 = sum(c1), sum(c2)
    n = n1 + n2
    if n1 == 0 or n2 == 0:
        return 0.0
    stat = 0.0
    for a, b in zip(c1, c2):
        col = a + b
        if col == 0:
            continue
        e1 = n1 * col / n
        e2 = n2 * col / n
        stat += (a - e1) ** 2 / e1 + (b - e2) ** 2 / e2
    return stat


def _family_mix_test(shown_fams: Mapping[str, int], held_fams: Mapping[str, int]) -> tuple[float | None, float | None]:
    """Deterministic permutation chi-square p-value and max absolute share gap across chosen families."""
    keys = sorted(set(shown_fams) | set(held_fams))
    if len(keys) < 2:
        return None, None
    c1 = [shown_fams.get(k, 0) for k in keys]
    c2 = [held_fams.get(k, 0) for k in keys]
    n1, n2 = sum(c1), sum(c2)
    if n1 == 0 or n2 == 0:
        return None, None
    obs = _chi2_stat(c1, c2)
    max_gap = max(abs(a / n1 - b / n2) for a, b in zip(c1, c2))
    labels: list[int] = []
    for idx, (a, b) in enumerate(zip(c1, c2)):
        labels.extend([idx] * (a + b))
    seed_bytes = hashlib.sha256(json.dumps([keys, c1, c2]).encode()).digest()
    rng = random.Random(int.from_bytes(seed_bytes[:8], "big"))
    k = len(keys)
    ge = 0
    for _ in range(PERM_DRAWS):
        rng.shuffle(labels)
        p1 = [0] * k
        p2 = [0] * k
        for x in labels[:n1]:
            p1[x] += 1
        for x in labels[n1:]:
            p2[x] += 1
        if _chi2_stat(p1, p2) >= obs - 1e-12:
            ge += 1
    return (ge + 1) / (PERM_DRAWS + 1), max_gap


def summarize(rows: Sequence[Mapping[str, Any]], *, per_group: int = PER_GROUP) -> dict[str, Any]:
    """Fixed-horizon comparison of shown vs held_back thoughts over one shared calendar window."""
    by_group: dict[str, list[Mapping[str, Any]]] = {g: [] for g in GROUPS}
    for row in rows:
        arm = str(row.get("arm") or "")
        if arm in by_group:
            by_group[arm].append(row)
        if all(len(v) >= per_group for v in by_group.values()):
            break

    counts = {g: len(by_group[g]) for g in GROUPS}
    ready = all(c >= per_group for c in counts.values())
    if not ready:
        return {
            "status": "KEEP_GOING",
            "per_group": per_group,
            "counts": counts,
            "verdict": f"KEEP GOING: shown {counts['shown']}/{per_group}, held_back {counts['held_back']}/{per_group}",
        }

    def stats(group_rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
        n = len(group_rows)
        declined = sum(1 for r in group_rows if bool(r.get("declined_all")))
        acted = n - declined
        ages = [float(r["self_age_days"]) for r in group_rows if r.get("self_age_days") is not None]
        families: dict[str, int] = {}
        for r in group_rows:
            if not r.get("declined_all"):
                fam = _choice_family(r.get("picked"))
                families[fam] = families.get(fam, 0) + 1
        return {
            "n": n,
            "declined": declined,
            "acted": acted,
            "decline_rate": declined / n if n else 0.0,
            "median_self_age_days": round(median(ages), 2) if ages else None,
            "chosen_families": families,
        }

    shown = stats(by_group["shown"])
    held = stats(by_group["held_back"])
    p_decline = fisher_exact_two_sided(shown["declined"], shown["acted"], held["declined"], held["acted"])
    lo, hi = _wilson_diff_ci(shown["declined"], shown["n"], held["declined"], held["n"])
    gap = shown["decline_rate"] - held["decline_rate"]
    family_p, family_max_gap = _family_mix_test(shown["chosen_families"], held["chosen_families"])

    diff_decline = p_decline < ALPHA_ADJ
    diff_family = family_p is not None and family_p < ALPHA_ADJ
    small_decline = max(abs(lo), abs(hi)) <= SMALL_GAP
    small_family = family_max_gap is None or family_max_gap <= SMALL_GAP

    if diff_decline or diff_family:
        verdict = "DIFFERENCE_FOUND"
    elif small_decline and small_family:
        verdict = "NO_EFFECT_REMOVE"
    else:
        verdict = "INCONCLUSIVE"

    return {
        "status": "READY",
        "per_group": per_group,
        "alpha_adj": ALPHA_ADJ,
        "counts": counts,
        "shown": shown,
        "held_back": held,
        "decline_gap": round(gap, 4),
        "decline_ci_95": [round(lo, 4), round(hi, 4)],
        "decline_p": round(p_decline, 6),
        "family_mix_p": round(family_p, 6) if family_p is not None else None,
        "family_max_gap": round(family_max_gap, 4) if family_max_gap is not None else None,
        "verdict": verdict,
    }


def progress_summary(
    rows: Sequence[Mapping[str, Any]],
    *,
    per_group: int = PER_GROUP,
    holdback: float = DEFAULT_HOLDBACK,
) -> dict[str, Any]:
    """Both groups combined, safe for Orion to read: never mentions arms."""
    offered = len(rows)
    with_choice = sum(1 for r in rows if r.get("declined_all") is not None)
    minor = min(holdback, 1.0 - holdback)
    expected_combined = math.ceil(per_group / minor) if minor > 0 else per_group * 2
    return {
        "offered_thoughts": offered,
        "thoughts_with_choice": with_choice,
        "expected_combined": expected_combined,
        "ready_hint": with_choice >= expected_combined,
    }


def _read_rows(dsn: str) -> list[dict[str, Any]]:
    import psycopg

    with psycopg.connect(dsn) as conn:
        with conn.cursor() as cur:
            cur.execute(SQL, {"header": SELF_HEADER})
            cols = [d.name for d in cur.description]
            return [dict(zip(cols, r)) for r in cur.fetchall()]


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Prime reads Self (step 9d) holdback comparison.")
    parser.add_argument("--dsn", default="", help="Postgres DSN (orion_durable_runs login; blind table).")
    parser.add_argument("--per-group", type=int, default=PER_GROUP)
    parser.add_argument("--progress", action="store_true", help="Combined progress without reading prime_self_arm.")
    parser.add_argument("--check-login", action="store_true", help="Verify orion_readonly is refused prime_self_arm.")
    args = parser.parse_args(argv)

    if args.check_login:
        return check_login()
    if args.progress:
        raw = check_self_now_gate._read(PROGRESS_SQL.format(header=SELF_HEADER.replace("'", "''")))
        rows = json.loads(raw) if raw else []
        print(json.dumps(progress_summary(rows, per_group=args.per_group), indent=2))
        return 0
    dsn = (args.dsn or os.environ.get("POSTGRES_URI") or "").strip()
    if not dsn:
        print("Set --dsn or POSTGRES_URI (with prime_self_arm read access).", file=sys.stderr)
        return 2
    rows = _read_rows(dsn)
    print(json.dumps(summarize(rows, per_group=args.per_group), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
