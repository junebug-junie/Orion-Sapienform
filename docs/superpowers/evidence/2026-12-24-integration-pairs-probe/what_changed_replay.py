#!/usr/bin/env python3
"""What would Prime have been offered if an unchanged room were not offered again? Read-only, run by hand.

Rebuilds every stored regular Prime reading three times with the live candidate query and orion.temporal_self.now.build_now:
once as the code is today, once with a camera item (vision_percept) kept only when its list of things differs from the
item before it from the same camera, and a presence row kept only when from_state and to_state differ ("rule"); once with no camera item at all and only
arrivals and departures of a person ("people_only"). The filter runs
before the query's cut of 2 rows per kind, so a change earlier in the window is not lost behind unchanged newer rows.
Held and pinned rows are not rebuilt (not stored with a reading), so compare the rebuilds, not a rebuild with live.

    python3 what_changed_replay.py > what_changed.json
"""
import collections
import json
import subprocess
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
sys.path[:0] = [str(ROOT), str(ROOT / "services" / "orion-durable-runs"), str(ROOT / "scripts")]
from replay_prime_now import NOW_CANDIDATES_SQL, NOW_MAX_PER_ORGAN, _lit, _rows, build_now, load_organs  # noqa: E402

LO, HI = "2026-11-27", "2026-12-24 23:25+00"


def run(statements):
    out = subprocess.run(["docker", "exec", "-i", "-u", "postgres", "orion-athena-sql-db", "psql", "-d", "conjourney", "-Atq",
                          "-v", "ON_ERROR_STOP=1"], input="SET default_transaction_read_only = on;\n" + ";\n".join(statements) + ";\n",
                         check=True, capture_output=True, text=True).stdout
    return [json.loads(x) for x in out.splitlines() if x.strip()]


def rows_of(raw):
    out = _rows(raw)
    for r in out:
        if isinstance(r.get("ranked_at"), str):
            r["ranked_at"] = datetime.fromisoformat(r["ranked_at"])
    return out


def agg(sql):
    return "SELECT replace(coalesce(json_agg(t), '[]'::json)::text, E'\\n', ' ') FROM (" + sql + ") t"


def kind_table(reads):
    c = collections.Counter(k for r in reads for k in r)
    return dict(c.most_common())


reads, percepts, moves, used = run([
    agg(f"SELECT shown_id, since, shown_at FROM experience_shown WHERE reader_organ = 'prime' AND shown_at >= '{LO}' AND shown_at < '{HI}' ORDER BY shown_at"),
    agg(f"""SELECT e.event_id, coalesce(v.stream_id, '') AS stream, e.payload_json->>'entities' AS said, e.occurred_at FROM temporal_self_event e
        LEFT JOIN vision_events v ON v.event_id = e.source_ref WHERE e.source_kind = 'vision_percept' AND e.occurred_at >= timestamptz '{LO}' - interval '8 days'
        AND e.occurred_at < '{HI}' ORDER BY e.occurred_at, e.event_id"""),
    agg(f"""SELECT event_id, payload_json->>'from_state' AS a, payload_json->>'to_state' AS b, subject_ref AS stream, occurred_at, ingested_at FROM temporal_self_event
        WHERE source_kind = 'presence_transition' AND occurred_at >= timestamptz '{LO}' - interval '8 days' AND occurred_at < '{HI}' ORDER BY occurred_at"""),
    agg(f"""SELECT e.source_kind AS kind, count(*) AS offered, count(u.event_id) AS used FROM experience_shown s CROSS JOIN LATERAL unnest(s.event_ids) x(id)
        JOIN temporal_self_event e ON e.event_id = x.id LEFT JOIN (SELECT DISTINCT shown_id, event_id FROM experience_use) u ON u.shown_id = s.shown_id AND u.event_id = x.id
        WHERE s.reader_organ = 'prime' AND s.shown_at >= '{LO}' AND s.shown_at < '{HI}' GROUP BY 1"""),
])
last, before_last, changed, flicker = {}, {}, set(), collections.Counter()
total = collections.Counter(p["stream"] for p in percepts)
for p in percepts:
    s = p["stream"]
    if last.get(s) != p["said"]:
        changed.add(p["event_id"])
        flicker[s, "changes"] += 1
        if s in before_last and before_last[s] == p["said"]:
            flicker[s, "straight_back"] += 1
    before_last[s], last[s] = last.get(s), p["said"]
real_move = {m["event_id"] for m in moves if m["a"] != m["b"]}
arrivals = {m["event_id"]: m for m in moves if (m["a"], m["b"]) in {("absent", "present"), ("recent", "absent"), ("unknown", "present")}}
drop = sorted({p["event_id"] for p in percepts} - changed) + sorted({m["event_id"] for m in moves} - real_move)
said = {p["event_id"]: p for p in percepts}

reg = load_organs()
own = sorted(reg.kinds_of("prime"))
WHERE = "WHERE e.ingested_at > %(since)s"
assert WHERE in NOW_CANDIDATES_SQL
KEEP = ("(e.source_kind <> ALL(ARRAY['vision_percept','presence_transition']) OR e.event_id = ANY(%(keep)s)) AND e.ingested_at > %(since)s")
stm = []
for r in reads:
    p = {"since": datetime.fromisoformat(r["since"]), "as_of": datetime.fromisoformat(r["shown_at"]), "own": own, "per_kind": NOW_MAX_PER_ORGAN}
    keep = [i["event_id"] for i in percepts if i["event_id"] in changed and p["since"].timestamp() - 90000 < datetime.fromisoformat(i["occurred_at"]).timestamp() <= p["as_of"].timestamp()]
    keep += sorted(real_move)
    filtered = NOW_CANDIDATES_SQL.replace(WHERE, "WHERE " + KEEP)
    for sql, kept in ((NOW_CANDIDATES_SQL, []), (filtered, keep), (filtered, sorted(arrivals))):
        for k, v in {**p, "keep": kept}.items():
            sql = sql.replace(f"%({k})s", _lit(v))
        stm.append(agg(sql))
got = run(stm)
SIDES = ("today", "rule", "people_only")
sides = {s: [] for s in SIDES}
ids = {s: [] for s in SIDES}
for n, r in enumerate(reads):
    for i, side in enumerate(SIDES):
        now = build_now(rows_of(got[3 * n + i]), "prime", since=datetime.fromisoformat(r["since"]), as_of=datetime.fromisoformat(r["shown_at"]), shown_id="replay", registry=reg)
        sides[side].append([x.source_kind for x in now.items])
        ids[side].append([x.event_id for x in now.items])


def repeats(rows):
    n = same = 0
    prev = {}
    for row in rows:
        for i in sorted((i for i in row if i in said), key=lambda i: said[i]["occurred_at"]):
            s = said[i]["stream"]
            if s in prev:
                n += 1
                same += prev[s] == said[i]["said"]
            prev[s] = said[i]["said"]
    return {"compared": n, "same_as_one_before": same}


gone = []  # seconds until the same camera saw someone again, per departure
for m in arrivals.values():
    if m["b"] == "absent" and m["occurred_at"] >= LO:
        t = datetime.fromisoformat(m["occurred_at"])
        back = [datetime.fromisoformat(a["occurred_at"]) for a in arrivals.values() if a["b"] == "present" and a["stream"] == m["stream"]]
        gone.append(min(((b - t).total_seconds() for b in back if b > t), default=None))
rate = {u["kind"]: u for u in used}
tab = {side: kind_table(v) for side, v in sides.items()}
print(json.dumps({
    "readings": len(reads), "window": [LO, HI],
    "items": {s: sum(map(len, v)) for s, v in sides.items()},
    "full_at_24": {s: sum(len(r) >= 24 for r in v) for s, v in sides.items()},
    "camera_items_per_kind": {s: {k: tab[s].get(k, 0) for k in ("vision_percept", "presence_transition", "street_event", "room_arrival", "office_session", "camera_switch")} for s in tab},
    "gained_or_lost_by_kind": {k: {"today": tab["today"].get(k, 0), "rule": tab["rule"].get(k, 0), "people_only": tab["people_only"].get(k, 0), "live_offered": rate.get(k, {}).get("offered"), "live_used": rate.get(k, {}).get("used")}
                               for k in sorted(set().union(*tab.values())) if len({tab[s].get(k, 0) for s in SIDES}) > 1},
    "readings_with_no_camera_item": {s: sum(not any(reg.organ_of.get(k) == "camera" for k in r) for r in v) for s, v in sides.items()},
    "repeats": {s: repeats(v) for s, v in ids.items()},
    "percepts_with_person_offered": {s: sum("person" in said[i]["said"] for r in v for i in r if i in said) for s, v in ids.items()},
    "percepts_by_camera": {s: {"all": total[s], "changes": flicker[s, "changes"], "straight_back": flicker[s, "straight_back"]} for s in total},
    "departures": {"in_window": len(gone), "back_within_5_min": sum(g is not None and g <= 300 for g in gone), "back_within_30_min": sum(g is not None and g <= 1800 for g in gone)},
    "arrivals_and_departures": {"in_window": sum(m["occurred_at"] >= LO for m in arrivals.values()), **{s: len({i for r in v for i in r if i in arrivals}) for s, v in ids.items()}},
}, indent=1))
