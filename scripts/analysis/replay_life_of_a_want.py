#!/usr/bin/env python3
"""What would a held want have noticed? (design 2026-12-24-life-of-a-want, Patch 0). Read-only, as orion_readonly.

Input: a JSON list of {"name", "want_id", "referents": [referent_key], "subjects": [subject_ref], "unknown_visits": bool}.
The anchors are what the want is about. Here a person picked them from the want's words BEFORE seeing what they caught;
in the design Orion picks them. Keep the file out of the repo when it names people.

A TOUCH is one stored record that points at an anchor by an exact id:
* a conversation or dream lived after the want was said, one of whose memories is linked to an anchored referent (many
  memories of one conversation are one touch; the conversation the want was said in is none),
* a diary row (temporal_self_event) whose subject_ref is an anchored subject (a status repeated unchanged is one touch),
* a camera visit whose stored count of people Orion does not know is above 0 ("unknown_visits"; sessions that
  start within an hour of each other are one visit; the count can be a camera mistake),
* another organ citing the want itself (experience_edge cites).
Never word likeness. "after" is from the want being said until now; "before" is the 14 days before it.

WAKES: the first touch wakes, then none for 24 h; the later ones are read together at the next wake. An upper bound: Prime's own
daily budget and a full concern list would hold some back.
CONTROL: the same number of referents drawn at random, each about as common before the want was said (within 50%), counted
over the same days; 1,000 draws. Conversations only. "at_least_as_many" near 1 means the anchors caught no more than chance.

Usage: python3 scripts/analysis/replay_life_of_a_want.py --wants wants.json [--json out.json]
"""
from __future__ import annotations

import argparse
import json
import random
import subprocess
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Iterable, Sequence

ROOT = Path(__file__).resolve().parents[2]
HUBS = {"person:juniper", "person:orion"}  # in most memories: a link to one says nothing
DAMP = timedelta(hours=24)
BEFORE = timedelta(days=14)
DRAWS = 1000


def ts(v: Any) -> datetime:
    return datetime.fromisoformat(str(v).replace("Z", "+00:00"))


def rows(sql: str) -> list[dict]:
    one = " ".join(sql.split())
    out = subprocess.run([sys.executable, str(ROOT / "scripts/orion_sql_read.py"),
                          f"SELECT coalesce(json_agg(t), '[]'::json) FROM ({one}) t"],
                         capture_output=True, text=True, timeout=120)
    if out.returncode:
        raise RuntimeError((out.stderr or out.stdout)[:500])
    return json.loads(out.stdout.strip())


def wakes(times: Iterable[datetime], damp: timedelta = DAMP) -> list[datetime]:
    got: list[datetime] = []
    for t in sorted(times):
        if not got or t - got[-1] >= damp:
            got.append(t)
    return got


def sittings(visits: Iterable[tuple[datetime, str]], gap: timedelta = timedelta(hours=1)) -> list[tuple[datetime, str]]:
    """Camera sessions that start within an hour of the one before are one visit, kept as its first."""
    got, last = [], None
    for t, i in sorted(visits):
        if last is None or t - last >= gap:
            got.append((t, i))
        last = t
    return got


def same_fact(event_id: str) -> str:
    """A keepalive row carries the id of the change it repeats, then ":at:<time>": both are one fact."""
    return event_id.split(":at:", 1)[0]


def control(links: dict[str, list[tuple[datetime, str]]], anchors: Sequence[str], at: datetime, now: datetime, *,
            draws: int = DRAWS, seed: int = 7) -> dict | None:
    """Distinct conversations caught after the want by its anchors, against random referents as common before it."""
    have = [a for a in anchors if a in links]
    if not have:
        return None
    before = {k: sum(1 for t, _ in v if t <= at) for k, v in links.items() if k not in HUBS}
    old = {m for v in links.values() for t, m in v if t <= at}  # began before the want, its own conversation included

    def caught(keys: Iterable[str]) -> int:
        return len({m for k in keys for t, m in links[k] if at < t <= now} - old)

    pools = []
    for a in have:
        n = before[a]
        pool = [k for k, b in before.items() if k not in have and 0.5 * n <= b <= 1.5 * n]
        if not pool:
            return None
        pools.append(pool)
    rng, real = random.Random(seed), caught(have)
    got = [caught({rng.choice(p) for p in pools}) for _ in range(draws)]
    return {"caught": real, "random_mean": round(sum(got) / draws, 2),
            "at_least_as_many": round(sum(g >= real for g in got) / draws, 3)}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--wants", required=True)
    ap.add_argument("--json")
    a = ap.parse_args()
    wants, now = json.loads(Path(a.wants).read_text()), datetime.now(timezone.utc)
    ids = ",".join("'" + w["want_id"].replace("'", "") + "'" for w in wants)
    said = {r["want_id"]: r for r in rows(f"SELECT DISTINCT ON (want_id) want_id, event_id, at FROM orion_want_event "
                                          f"WHERE want_id IN ({ids}) ORDER BY want_id, at")}
    links: dict[str, list[tuple[datetime, str]]] = {}
    # When it was lived, not when it was written down: a memory of the want's own conversation is stored hours later.
    for r in rows("SELECT r.referent_key AS k, m.episode_id AS m, min(coalesce(m.occurred_at, m.created_at)) AS at "
                  "FROM episode_memory_referent r JOIN episode_memory m USING (memory_id) WHERE r.node_id IS NOT NULL GROUP BY 1, 2"):
        links.setdefault(r["k"], []).append((ts(r["at"]), str(r["m"])))
    report = []
    for w in wants:
        if HUBS & set(w.get("referents", [])):
            raise SystemExit(f"{w['name']}: a hub cannot be an anchor")
        at = ts(said[w["want_id"]]["at"])
        lo = at - BEFORE
        touch: dict[str, tuple[datetime, str]] = {}
        began: dict[str, datetime] = {}
        for v in links.values():
            for t, m in v:
                began[m] = min(began.get(m, t), t)
        for k in w.get("referents", []):
            for t, m in links.get(k, []):
                if t > lo:
                    touch["episode:" + m] = (began[m], "conversation")
        subj = ",".join("'" + s.replace("'", "") + "'" for s in w.get("subjects", []))
        if subj:
            for r in rows(f"SELECT event_id, occurred_at AS at, source_kind AS k FROM temporal_self_event WHERE subject_ref IN ({subj}) "
                          f"AND occurred_at > '{lo.isoformat()}' ORDER BY occurred_at"):
                touch.setdefault(same_fact(r["event_id"]), (ts(r["at"]), r["k"]))
        if w.get("unknown_visits"):
            seen = rows("SELECT event_id, occurred_at AS at FROM temporal_self_event WHERE source_kind = 'office_session' "
                        f"AND coalesce((payload_json->>'unknown_people')::int, 0) > 0 AND occurred_at > '{lo.isoformat()}'")
            for t, i in sittings((ts(r["at"]), r["event_id"]) for r in seen):
                touch[i] = (t, "unknown visit")
        for r in rows(f"SELECT from_ref, observed_at AS at FROM experience_edge WHERE kind = 'cites' "
                      f"AND to_ref = 'orion_want:{said[w['want_id']]['event_id']}'"):
            touch[r["from_ref"]] = (ts(r["at"]), "cited")
        after = {k: v for k, v in touch.items() if v[0] > at}
        kinds: dict[str, int] = {}
        for _, kind in after.values():
            kinds[kind] = kinds.get(kind, 0) + 1
        woke = wakes(t for t, _ in after.values())
        report.append({"name": w["name"], "said_at": at.isoformat(), "days_since": round((now - at).total_seconds() / 86400, 1),
                       "anchors": len(w.get("referents", [])) + len(w.get("subjects", [])) + int(bool(w.get("unknown_visits"))),
                       "before": len(touch) - len(after), "after": len(after), "after_by_kind": kinds,
                       "wakes": len(woke), "first_wake_hours": round((woke[0] - at).total_seconds() / 3600, 1) if woke else None,
                       "control": control(links, w.get("referents", []), at, now),
                       "touches": sorted((v[0].isoformat(), v[1], k) for k, v in after.items())})
    for r in report:
        print(json.dumps({k: v for k, v in r.items() if k != "touches"}))
    if a.json:
        Path(a.json).write_text(json.dumps(report, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
