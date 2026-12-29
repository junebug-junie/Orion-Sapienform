"""Inner Sky dossier eval (spec 2026-11-29-inner-sky-ask-orion, acceptance check 4): live rows, no empty shells.

Samples experiences from live Postgres, stratified by kind: up to SAMPLE_RECENT from the last 24 h and up to
SAMPLE_OLD aged 25-30 days (the end about to be pruned). Resolves each with the same resolver as the Hub route and
``dig sky``, once as the Hub's login (orion_hub) and once as orion_readonly (ReadOnlyPsql). FAILS when:

* a dossier fails to build (the model's gaps invariant breaks at any severity, or an empty ``plain``);
* a red/amber dossier has neither ``status.detail`` nor a ``gaps`` entry, or the Hub's login cannot read its source row;
* a dossier holds an experiment arm the blind filter must hide;
* the two roles disagree on severity (same relations must give the same verdict);
* a live ``source_kind`` is not a ``TemporalSourceKind`` (its dots would open a 404 card, not a dossier);
* a live ``source_table`` is one the Hub's login cannot read, and is neither a snapshot nor left out on purpose;
* a red/amber card of the last 12 h opens with no reason as orion_hub, or on the running Hub (--hub-url). A kind with
  no stored table may say that instead. With --hub-url the Hub is always asked something, also on a calm day.

Also reports, per kind, how many dossiers the Hub built with a source row or a reason that orion_readonly could
not read (Hub-only: the Hub dossier says so in a "hub-only:" gap).

Reports, per kind, ``hopped/sampled`` (trail has at least one hop) for each role, and the per-hop-table grant
of orion_readonly. Exit 1 on any FAIL. Usage (from the repo root, on the DB host):

    PYTHONPATH=. python services/orion-hub/evals/run_sky_dossier_eval.py [--recent 200] [--old 50] [--trouble 300]
        [--hub-url http://127.0.0.1:8080]

The logins are real ones (psql -U inside the database container, no SET ROLE), but not the Hub's own connection. Only
--hub-url proves that one.
"""
from __future__ import annotations

import argparse
import collections
import http.client
import json
import os
import sys
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))

from orion.evals.model_replay.sandbox import ReadOnlyPsql  # noqa: E402
from orion.sky_trail import resolve  # noqa: E402
from orion.sky_trail.db import PsqlDb, SkyDbError  # noqa: E402
from orion.sky_trail.hops import HUB_LEFT_OUT, SNAPSHOT_SOURCES  # noqa: E402
from orion.sky_trail.relations import rel  # noqa: E402
from orion.sky_trail.resolve import known_experience_kinds  # noqa: E402
from orion.sky_trail.verdicts import severity_of  # noqa: E402

HOP_TABLES = ("gpu_pool_events", "reading_durable_turn", "durable_run_workflow", "cockpit_turn_sighting",
              "experience_use", "temporal_self_arc", "orion_metacog")
ARM_VALUES = ("randomized_holdback", "holdback")
# Keys no dossier may hold (blind.py; orion.dream.introspect_sql.BLIND_FORBIDDEN_COLUMNS for the dream experiment).
BLIND_KEYS = ("frame_dispatch_count", "ref_a", "ref_b", "cycle_json")


class HubRunner(ReadOnlyPsql):
    """The Hub's own login (orion_hub) through the same psql path, so both roles differ only in who is asking.
    It ran as postgres until 2026-12-24, which hid that orion_hub could not read orion_metacog."""

    def __init__(self) -> None:
        super().__init__(role="orion_hub", timeout_sec=120.0)


def no_reason(detail: str | None, gaps: list[str]) -> bool:
    """A card with no reason. A kind with no stored table has no row to read, and a card that says so is honest."""
    return not detail and not any("is not a stored table" in g for g in gaps)


def ask_hub(hub_url: str, trouble: list[str], calm: list[str]) -> tuple[str, list[str]]:
    """Open cards on the running Hub: its own connection, its own code. Returns the line to print and the failures.
    With no trouble to ask about it opens calm cards, so a dead Hub never passes."""
    asked, need_reason = (trouble[:30], True) if trouble else (calm[:5], False)
    if not asked:
        return f"running Hub at {hub_url}: not asked", ["running Hub: no experience to ask about, so nothing was checked"]
    good, unasked, fails = 0, 0, []
    for event_id in asked:
        url = f"{hub_url.rstrip('/')}/api/inner-sky/explain?" + urllib.parse.urlencode({"ref": f"experience:{event_id}"})
        try:
            with urllib.request.urlopen(url, timeout=30) as resp:
                d = json.load(resp)
        except (OSError, ValueError, http.client.HTTPException) as exc:  # refused, cut off, an HTTP error, or a page that is not JSON (a login wall)
            unasked += 1
            fails.append(f"running Hub could not be asked, {event_id}: {str(exc)[:120]}")
            continue
        status = d.get("status") if isinstance(d, dict) else None
        if not isinstance(status, dict):
            unasked += 1
            fails.append(f"running Hub could not be asked, {event_id}: its answer is no card ({str(d)[:80]})")
            continue
        gaps = d.get("gaps") or []
        if need_reason and no_reason(status.get("detail"), gaps):
            fails.append(f"running Hub, {event_id}: no reason ({'; '.join(gaps)[:160]})")
        else:
            good += 1
    what = "newest red and amber cards opened with a reason" if need_reason else "calm cards opened (nothing red or amber in 12 h)"
    return (f"running Hub at {hub_url}: {good} of {len(asked)} {what}; {len(asked) - good - unasked} opened with none; "
            f"{unasked} could not be asked"), fails


def sample(db: PsqlDb, recent: int, old: int) -> list[str]:
    def strat(where: str, n: int) -> list[str]:
        rows = db.query(
            "SELECT event_id FROM (SELECT event_id, row_number() OVER (PARTITION BY source_kind ORDER BY random()) AS k, "
            f"count(*) OVER (PARTITION BY source_kind) AS c FROM orion_scope.temporal_self_event WHERE {where}) s "
            "ORDER BY k, random() LIMIT :n", {"n": n})
        return [str(r["event_id"]) for r in rows]

    return strat("occurred_at > now() - interval '24 hours'", recent) + \
        strat("occurred_at BETWEEN now() - interval '30 days' AND now() - interval '25 days'", old)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--recent", type=int, default=200)
    ap.add_argument("--old", type=int, default=50)
    ap.add_argument("--trouble", type=int, default=300, help="most red and amber experiences to open per login")
    ap.add_argument("--hub-url", default="", help="also ask the running Hub, for example http://127.0.0.1:8080")
    ns = ap.parse_args(argv)
    ro, hub = PsqlDb(ReadOnlyPsql(timeout_sec=120.0)), PsqlDb(HubRunner())
    ids = sample(hub, ns.recent, ns.old)
    fails: list[str] = []
    live_kinds = {str(r["k"]) for r in hub.query(
        "SELECT DISTINCT source_kind AS k FROM orion_scope.temporal_self_event", {})}
    for k in sorted(live_kinds - known_experience_kinds()):
        fails.append(f"live source_kind {k!r} is not a TemporalSourceKind: its dots open a 404, not a dossier")
    hub_only: dict[str, list[int]] = collections.defaultdict(lambda: [0, 0])
    # A kind with no live row has never had a dossier built from real data: GENERIC_OK only says a reason is written.
    never_live = sorted(known_experience_kinds() - live_kinds)
    hopped: dict[str, dict[str, list[int]]] = {"hub": collections.defaultdict(lambda: [0, 0]),
                                               "orion_readonly": collections.defaultdict(lambda: [0, 0])}
    for event_id in ids:
        kind = event_id.split(":", 1)[0]
        got = {}
        for name, db in (("hub", hub), ("orion_readonly", ro)):
            try:
                d = resolve(f"experience:{event_id}", db)
            except (ValueError, SkyDbError) as exc:  # pydantic ValidationError is a ValueError
                fails.append(f"{name} {event_id}: no dossier ({str(exc)[:160]})")
                continue
            got[name] = d
            hopped[name][kind][1] += 1
            hopped[name][kind][0] += bool(d.trail)
            if d.status.severity in ("red", "amber") and not d.status.detail and not d.gaps:
                fails.append(f"{name} {event_id}: {d.status.severity} with no detail and no gap")
            if name == "hub" and d.status.severity in ("red", "amber") and any(g.startswith("no read grant") for g in d.gaps):
                fails.append(f"hub {event_id}: {d.status.severity}, but the Hub's login cannot read its reason")
            text = json.dumps(d.model_dump(mode="json"))
            if any(v in text for v in ARM_VALUES) or any(f'"{c}"' in text for c in BLIND_KEYS):
                fails.append(f"{name} {event_id}: holds a blind experiment arm")
        if len(got) == 2:
            h, o = got["hub"], got["orion_readonly"]
            hub_only[kind][1] += 1
            hub_only[kind][0] += bool((h.row and not o.row) or (h.status.detail and not o.status.detail)
                                      or (h.row and o.row and h.row.table != o.row.table))
            if any(g.startswith("hub-only:") for g in o.gaps):
                fails.append(f"orion_readonly {event_id}: says hub-only about itself")
        if len(got) == 2 and got["hub"].status.severity != got["orion_readonly"].status.severity:
            fails.append(f"{event_id}: hub reads {got['hub'].status.severity}, "
                         f"orion_readonly reads {got['orion_readonly'].status.severity}")
    # The number a person feels: of the lights that are red or amber now, how many open with a reason, per login.
    trouble = [str(r["event_id"]) for r in hub.query(
        "SELECT event_id, verdict, payload_json FROM orion_scope.temporal_self_event WHERE verdict IS NOT NULL "
        "AND occurred_at > now() - interval '12 hours' ORDER BY occurred_at DESC", {})
        if severity_of(r["verdict"], r["payload_json"])]
    reasons = {}
    for name, db in (("orion_hub", hub), ("orion_readonly", ro)):
        blank = []
        for event_id in trouble[:ns.trouble]:
            d = resolve(f"experience:{event_id}", db)
            if no_reason(d.status.detail, d.gaps):
                blank.append(f"{event_id} ({'; '.join(d.gaps)[:160]})")
        if name == "orion_hub" and blank:
            fails.append(f"{len(blank)} red and amber cards open with no reason as orion_hub (listed above)")
        reasons[name] = (min(len(trouble), ns.trouble) - len(blank), blank)
    # The offline test reads adapter code. This asks the live rows, so a source no adapter names cannot slip by.
    live_tables = [str(r["t"]) for r in hub.query(
        "SELECT DISTINCT source_table AS t FROM orion_scope.temporal_self_event "
        "WHERE occurred_at > now() - interval '30 days' AND source_table IS NOT NULL", {})]
    if not live_tables:
        fails.append("no live source_table in 30 days: the grant check had nothing to check")
    for t in sorted(set(live_tables) & HUB_LEFT_OUT):
        print(f"left out on purpose, the Hub's login may not read it: {t}")
    for t in sorted(set(live_tables) - SNAPSHOT_SOURCES - HUB_LEFT_OUT):
        can = hub.query("SELECT has_table_privilege('orion_hub', to_regclass(:t), 'SELECT') AS ok", {"t": rel(t)})
        if not (can and can[0].get("ok")):
            fails.append(f"live source_table {t!r}: the Hub's login cannot read it, and it is no declared snapshot")
    if ns.hub_url:
        line, hub_fails = ask_hub(ns.hub_url, trouble, ids)
        print(line)
        fails += hub_fails
    grants = hub.query("SELECT t, has_table_privilege('orion_readonly', to_regclass('public.' || t), 'SELECT') AS ro "
                       "FROM unnest(:ts) t", {"ts": list(HOP_TABLES)})
    print(f"one run at {datetime.now(timezone.utc):%Y-%m-%d %H:%M} UTC; every login and the Hub got the same list of cards")
    print(f"sampled {len(ids)} experiences ({ns.recent} recent + {ns.old} aged 25-30 days requested)")
    for name, (n, blank) in reasons.items():
        print(f"red and amber, last 12 h, opened with a reason as {name}: {n} of {n + len(blank)} ({len(trouble)} stored)")
        for b in blank[:10]:
            print(f"  no reason: {b}")
    for name, per in hopped.items():
        print(f"\n[{name}] kind: hopped/sampled")
        for kind, (h, n) in sorted(per.items()):
            print(f"  {kind}: {h}/{n}")
    print("\n[hub-only] kind: dossiers whose row or reason orion_readonly could not read / both built")
    for kind, (h, n) in sorted(hub_only.items()):
        if h:
            print(f"  {kind}: {h}/{n}")
    print("\nkinds never built from a live row (no rows in the view; only fake-DB tests cover them):")
    print("  " + (", ".join(never_live) or "none"))
    print("\norion_readonly grant per hop table:")
    for g in grants:
        print(f"  {g['t']}: {'yes' if g['ro'] else 'NO (a gap for dig sky)'}")
    print(f"\n{len(fails)} FAIL")
    for f in fails[:50]:
        print(f"  FAIL {f}")
    return 1 if fails else 0


if __name__ == "__main__":
    raise SystemExit(main())
