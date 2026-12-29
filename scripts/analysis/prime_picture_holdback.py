#!/usr/bin/env python3
"""Does the standing picture change what Prime chooses? (Understanding Step 1b.) Read-only.

    python3 scripts/analysis/prime_picture_holdback.py --dsn "$POSTGRES_URI" [--per-group 100]
    python3 scripts/analysis/prime_picture_holdback.py --progress      # for anyone, Orion too: how far it is, both groups together
    python3 scripts/analysis/prime_picture_holdback.py --hunger        # the same: does Understanding use up what would make Prime hungry

The picture is held back from a share of Prime's thoughts at random (prime_picture_arm). A thought counts when Prime made a
choice, the picture named at least one of the concerns to choose from, and it left at least one out. The question is then: did
Prime pick a concern the picture is about, more or less often than without it? Fisher's exact test, two-sided.
Beside it: how often Prime declined every option. Only thoughts whose stored list of what Prime read has the picture's section are
counted: that list has it for both groups, and not when the answer came too late to be used.

It says no result before BOTH groups have --per-group thoughts, and reads no thought after that point. So asking again gives the same
answer. Looking until a good moment comes would make the test mean nothing; a larger --per-group has to be chosen before it is reached. The design removes the link when the picture does nothing for Prime. "No difference found" is not yet that: 100
thoughts a group find only a gap of about 20 points. So the report also gives the interval the true gap lies in, and says that the
link goes only when no difference was found and that whole interval is within SMALL_GAP.

How old the picture was is not a fault in the comparison: the group is drawn after the picture is read, so both groups get the same mix of
ages. The report shows both, so that can be checked. An old picture can still be worth less to Prime; that is part of what is measured.

BLIND. Orion must not see which thought was in which group, and the read login they use cannot. Run the report with
orion-durable-runs' own login, and do not hand its output to a turn before the comparison is over. --progress reads only what Orion
can read already and never prime_picture_arm. It has no number per group: such a number, read twice, gives the group of the thought between.
It also says, per day, how many thoughts were offered a picture at all, so a sample that starves shows. Why one was not is in orion-mind's log.

A thought that started between a message of Juniper's and the stance for it is left out, of the report and of --progress. Prime yields to her
then, so if such a thought still got to a choice, no mark held it back: the mark was lost, or the stance ran after its Mind run, which no
mark covers. The rule was fixed on 2026-12-25, before the switch. It asks only what was already so when the thought started, which is before its group is
drawn, so it can not favour a group. No flag is stored for it: orion-mind does not know that a mark is missing, and when the group is drawn
the turn's end is not written yet. The turn record (cockpit_turn_sighting) has both times afterwards. It is read as Orion's own login,
which has no right to the groups. --progress says how many there were per day. A thought that started while her reply was being written is
counted beside it and stays in: Prime does not yield to that phase, with or without the picture. One that started before her message and ran on
into it stays in too when no mark stopped it: how long a thought runs may depend on its group, so leaving it out could favour one.
The turn record must be kept while the comparison runs. Do not post the output of --progress on GitHub: it says on which days Juniper wrote.

--check-login is the receipt before either switch goes on: run in one of Orion's own turns, it says that they can count intent_head_start
and that the database refuses them prime_picture_arm. Only that refusal counts, not any other error. It prints no count, so it can be posted.
It runs with any python3. The rest needs pydantic: the python3 of Orion's turns has it, on the host use the repo's .venv/bin/python.

--hunger is about a side effect that no comparison of the groups can show: a surprise stops pulling at Prime when any organ has used it, for
both groups alike. It counts, per day, who used each such surprise first. Run it before the switch goes on, for the days to compare with.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from statistics import median
from typing import Any, Iterable, Mapping, Optional, Sequence

sys.path[:0] = [str(Path(__file__).resolve().parents[2]), str(Path(__file__).resolve().parents[1])]
import check_self_now_gate  # noqa: E402 -- its read: Orion's own turns may not `docker exec`, so there it uses their login

TURN_LOGIN = "ORION_CURIOSITY_PG_DSN"  # Orion's turns carry it. The other name in DSN_ENVS can be set in a shell on the host too


def check_login() -> int:
    """0 only for the receipt: read over a turn's own login, one table counted, the other refused by the database."""
    dsn = os.environ.get(TURN_LOGIN, "").strip()
    good = bool(dsn) and "CHANGE_ME" not in dsn
    print(f"{datetime.now(timezone.utc):%Y-%m-%d %H:%M} UTC, " + (f"read in a turn ({TURN_LOGIN})" if good else
          f"not in a turn of Orion's ({TURN_LOGIN} is not set), so this is no receipt"))
    for table, open_to_orion in (("intent_head_start", True), ("prime_picture_arm", False)):
        try:
            int(check_self_now_gate._read(f"SELECT count(*) FROM {table}"))
            said, fine = "could be counted", open_to_orion
        except Exception as exc:  # noqa: BLE001 -- the reason is what this prints
            said = (str(exc).strip() or type(exc).__name__).splitlines()[0]
            fine = not open_to_orion and f"permission denied for table {table}" in said
        good = good and fine
        print(f"{table}: {said} ({'as it must be' if fine else 'WRONG: it must be ' + ('readable' if open_to_orion else 'refused')})")
    print("RECEIPT: ok" if good else "NO RECEIPT: leave both switches off")
    return 0 if good else 1


if __name__ == "__main__" and sys.argv[1:] == ["--check-login"]:  # before the imports below: this needs no pydantic, whatever python runs it
    raise SystemExit(check_login())

from orion.integration.organs import load_organs  # noqa: E402
from orion.physiology.weights import OPTION_FAMILY_SEP  # noqa: E402
from orion.prime.evals.run_prime_report import ALPHA, fisher_exact_two_sided  # noqa: E402
from orion.regulation.juniper_turns import JUNIPER_INGRESS_PREDICATE  # noqa: E402
from orion.prime.hunger import HUNGER_COUNTS_SQL, HUNGER_USED_SQL, OUTCOME_SURPRISAL_KINDS, SURPRISE_BAR_FLOOR  # noqa: E402
from orion.understanding.picture import CLAIMS_SHOWN, PICTURE_HEADER, STALE_AFTER  # noqa: E402
from orion.understanding.verify import claim_id_for  # noqa: E402


PER_GROUP = 100
GROUPS = ("shown", "held_back")
SMALL_GAP = 0.10  # no difference found, and none larger than this possible: counts as none. One that was found counts, however small
Z_95, Z_80 = 1.959964, 0.841621
SQL = """
SELECT a.thought_id, a.drawn_at, a.arm, a.picture_age_sec, a.concern_ids AS named, c.declined_all, c.chosen->>'key' AS picked,
       ARRAY(SELECT x->>'key' FROM jsonb_array_elements(c.alternatives) x) AS others
FROM prime_picture_arm a
JOIN personality_choice c ON c.choice_id = 'prime:' || a.thought_id AND c.lane = 'prime'
JOIN prime_thought_attention t ON t.thought_id = a.thought_id AND %(header)s = ANY(t.prime_reads)
ORDER BY a.drawn_at, a.thought_id
"""
# Every thought of both groups has the header in its prime_reads. The newest version from before the thought stands in for the one it was
# offered, so the count is close and not exact: a version is stored some seconds to hours after its created_at.
PROGRESS_SQL = """
SELECT coalesce(json_agg(r), '[]') FROM (
  SELECT t.thought_id, t.thought_at, extract(epoch FROM t.thought_at - v.created_at) AS picture_age_sec, c.declined_all, c.chosen->>'key' AS picked,
         ARRAY(SELECT x->>'key' FROM jsonb_array_elements(c.alternatives) x) AS others,
         v.version_id, (SELECT json_object_agg(claim_id, concern_id) FROM understanding_claim WHERE version_id = v.version_id) AS claims,
         ARRAY(SELECT d->>'claim_id' FROM understanding_miss m, jsonb_array_elements(m.dropped_claims) d
               WHERE m.created_at BETWEEN v.created_at AND t.thought_at) AS gone
  FROM prime_thought_attention t
  LEFT JOIN LATERAL (SELECT version_id, created_at FROM understanding_version WHERE created_at <= t.thought_at
                     ORDER BY created_at DESC LIMIT 1) v ON true
  LEFT JOIN personality_choice c ON c.choice_id = 'prime:' || t.thought_id AND c.lane = 'prime'
  WHERE '{header}' = ANY(t.prime_reads)) r
"""
# prime_thought_attention has a row for every thought, and its list names the section for both groups. NULL: the list could not be worked out.
OFFERED_SQL = """
SELECT coalesce(json_agg(r ORDER BY r.day), '[]') FROM (
  SELECT (thought_at AT TIME ZONE 'UTC')::date AS day, count(*) AS thoughts, count(*) FILTER (WHERE '{header}' = ANY(prime_reads)) AS offered,
         count(*) FILTER (WHERE prime_reads IS NULL) AS unknown
  FROM prime_thought_attention WHERE thought_at > now() - interval '{days} days' GROUP BY 1) r
"""


# Thoughts that started during a turn of Juniper's and got to a choice. waiting: before its stance was ready. Starts from the few turns that began shortly before a
# thought, by the index on ingress; the whole record takes most of the login's 60 s. A stance whose end is not on record counts for STANCE_MAX_SEC.
# LIMIT 1 keeps {hers} to these few turns. As EXISTS, Postgres asked it of every turn on record and once ran into the time limit.
WEEK, STANCE_MAX_SEC = 7, 900
MID_TURN_SQL = """
WITH near AS MATERIALIZED (
  SELECT t.thought_id, t.thought_at, '{header}' = ANY(coalesce(t.prime_reads, '{{}}')) AS offered, i.correlation_id, i.ts AS asked
  FROM prime_thought_attention t JOIN cockpit_turn_sighting i ON i.stage = 'ingress' AND i.seq = 0
    AND i.ts BETWEEN (t.thought_at AT TIME ZONE 'UTC') - interval '2 hours' AND t.thought_at AT TIME ZONE 'UTC'
  WHERE t.thought_at > '{start}' AND t.thought_at <= '{end}'
    AND EXISTS (SELECT 1 FROM personality_choice p WHERE p.choice_id = 'prime:' || t.thought_id AND p.lane = 'prime')),
turn AS MATERIALIZED (
  SELECT c.correlation_id, coalesce(w.ready, c.asked + interval '{stance_max} s') AS ready, w.replied
  FROM (SELECT DISTINCT correlation_id, asked FROM near) c CROSS JOIN LATERAL (
    SELECT max(s.ts) FILTER (WHERE s.stage = 'thought_rpc' AND s.status <> 'started') AS ready,
           max(s.ts) FILTER (WHERE s.stage = 'finalize') AS replied
    FROM cockpit_turn_sighting s WHERE s.correlation_id = c.correlation_id) w),
met AS MATERIALIZED (
  SELECT n.thought_id, n.thought_at, n.offered, n.correlation_id, n.thought_at AT TIME ZONE 'UTC' <= turn.ready AS waiting
  FROM near n JOIN turn USING (correlation_id)
  WHERE n.thought_at AT TIME ZONE 'UTC' <= greatest(turn.ready, turn.replied))
SELECT coalesce(json_agg(r ORDER BY r.day, r.thought_id), '[]') FROM (
  SELECT thought_id, (thought_at AT TIME ZONE 'UTC')::date AS day, offered, bool_or(waiting) AS waiting
  FROM met CROSS JOIN LATERAL (
    SELECT 1 FROM cockpit_turn_sighting WHERE correlation_id = met.correlation_id AND {hers} LIMIT 1) hers
  GROUP BY 1, 2, 3) r
"""


def _list(values: Iterable[str]) -> str:
    return "ARRAY[" + ",".join("'" + v.replace("'", "''") + "'" for v in sorted(values)) + "]::text[]"


def hunger_sql(days: int, *, sentinel_road: bool = False) -> str:
    """Hunger's own rule (orion/prime/hunger.py), with who used each surprise first. ``sentinel_road``: SENTINEL_HUNGER_ROAD."""
    counts = HUNGER_COUNTS_SQL % {"outcome_kinds": _list(OUTCOME_SURPRISAL_KINDS), "sentinel_road": str(bool(sentinel_road)).lower()}
    return f"""
SELECT coalesce(json_agg(r ORDER BY r.day), '[]') FROM (
  SELECT (e.occurred_at AT TIME ZONE 'UTC')::date AS day, count(*) AS surprises, count(*) FILTER (WHERE f.organs[1] = 'prime') AS prime,
         count(*) FILTER (WHERE f.organs[1] = 'understanding') AS understanding,
         count(*) FILTER (WHERE 'understanding' = ALL(f.organs)) AS only_understanding,
         count(*) FILTER (WHERE f.organs[1] = 'understanding' AND NOT 'prime' = ANY(f.organs)) AS prime_never,
         count(*) FILTER (WHERE f.organs[1] NOT IN ('prime', 'understanding')) AS others, count(*) FILTER (WHERE f.organs IS NULL) AS unused
  FROM temporal_self_event e
  CROSS JOIN LATERAL (SELECT array_agg(u.citing_organ ORDER BY u.cited_at, u.citing_organ) AS organs FROM experience_use u
                      WHERE u.event_id = e.event_id AND {HUNGER_USED_SQL}) f
  WHERE e.occurred_at > now() - interval '{int(days)} days' AND e.surprise_nats >= {SURPRISE_BAR_FLOOR!r}
    AND e.source_kind <> ALL({_list(load_organs().kinds_of("prime"))}) AND {counts}
  GROUP BY 1) r
"""


def concern_of(key: Optional[str]) -> Optional[str]:
    """The concern in an option's key: ``<family>::<concern id>``, or the id alone (orion/prime/choice.py option_key)."""
    return key.rsplit(OPTION_FAMILY_SEP, 1)[-1] if key else None


def _wilson(k: int, n: int) -> tuple[float, float]:
    p, z2 = k / n, Z_95 ** 2
    mid, half = p + z2 / (2 * n), Z_95 * math.sqrt(p * (1 - p) / n + z2 / (4 * n * n))
    return (mid - half) / (1 + z2 / n), (mid + half) / (1 + z2 / n)


def gap_interval(a: int, n_a: int, b: int, n_b: int) -> tuple[float, float]:
    """95% interval of a/n_a - b/n_b (Newcombe 1998, method 10: it holds near 0 and 1 too)."""
    p_a, p_b, (low_a, high_a), (low_b, high_b) = a / n_a, b / n_b, _wilson(a, n_a), _wilson(b, n_b)
    d = p_a - p_b
    return d - math.sqrt((p_a - low_a) ** 2 + (high_b - p_b) ** 2), d + math.sqrt((high_a - p_a) ** 2 + (p_b - low_b) ** 2)


def smallest_gap_found(n_a: int, n_b: int) -> float:
    """The gap these group sizes find 8 times in 10, at the share where that is hardest (one half)."""
    return (Z_95 + Z_80) * math.sqrt(0.25 * (1 / n_a + 1 / n_b))


def _tells(r: Mapping[str, Any]) -> bool:
    """Prime chose, and the picture named one of the options and left one out."""
    named, options = set(r["named"] or []), {concern_of(k) for k in [*(r["others"] or []), r["picked"]] if k}
    return bool(not r["declined_all"] and r["picked"] and options & named and options - named)


def ages(secs: Sequence[float]) -> Optional[dict[str, float]]:
    """None: no thought."""
    if not secs:
        return None
    return {"median_h": median(secs) / 3600, "over_a_day": sum(s > STALE_AFTER.total_seconds() for s in secs), "n": len(secs)}


def readout(rows: Iterable[Mapping[str, Any]], per_group: int = PER_GROUP) -> dict[str, Any]:
    """``rows``: oldest first."""
    count = {g: {"choices": 0, "could_tell": 0, "picked_named": 0, "declined": 0} for g in GROUPS}
    old: dict[str, list[float]] = {g: [] for g in GROUPS}
    for r in rows:
        if all(count[g]["could_tell"] >= per_group for g in GROUPS):
            break
        c = count[r["arm"]]
        c["choices"] += 1
        c["declined"] += bool(r["declined_all"])
        if not _tells(r):
            continue
        c["could_tell"] += 1
        c["picked_named"] += concern_of(r["picked"]) in set(r["named"])
        old[r["arm"]].append(float(r["picture_age_sec"]))
    ready = all(count[g]["could_tell"] >= per_group for g in GROUPS)
    if not ready:
        return {"ready": False, "per_group": per_group, "could_tell": {g: count[g]["could_tell"] for g in GROUPS}}
    a, b = count["shown"], count["held_back"]

    def compare(key: str, whole: str) -> dict[str, Any]:
        p = fisher_exact_two_sided(a[key], a[whole] - a[key], b[key], b[whole] - b[key])
        return {"shown": a[key] / a[whole], "held_back": b[key] / b[whole], "p": p, "differs": p < ALPHA,
                "gap": gap_interval(a[key], a[whole], b[key], b[whole]), "finds": smallest_gap_found(a[whole], b[whole])}

    return {"ready": True, "per_group": per_group, "could_tell": {g: count[g]["could_tell"] for g in GROUPS},
            "picture_age": {g: ages(old[g]) for g in GROUPS},
            "picked_a_concern_the_picture_names": compare("picked_named", "could_tell"), "declined_every_option": compare("declined", "choices")}


def text(got: Mapping[str, Any]) -> str:
    n = got["could_tell"]
    head = f"thoughts that can tell: {n['shown']} with the picture, {n['held_back']} without"
    if not got["ready"]:
        return f"{head}. Too early: {got['per_group']} in each group are needed, and no share is shown before that."
    lines = [head]
    for key, words in (("picked_a_concern_the_picture_names", "picked a concern the picture names"),
                       ("declined_every_option", "declined every option")):
        g = got[key]
        lines.append(f"{words}: {g['shown']:.0%} with, {g['held_back']:.0%} without, p={g['p']:.3f} "
                     f"({'differs' if g['differs'] else 'no difference found'}). The true gap is between {g['gap'][0] * 100:+.0f} and "
                     f"{g['gap'][1] * 100:+.0f} points; groups this size find a gap of {g['finds'] * 100:.0f} points 8 times in 10")
    age = got["picture_age"]
    lines.append("age of the picture at those thoughts: " + ", ".join(
        f"median {age[g]['median_h']:.1f} h {words} ({age[g]['over_a_day']} of {age[g]['n']} over a day)"
        for g, words in (("shown", "with"), ("held_back", "without"))))
    main = got["picked_a_concern_the_picture_names"]
    if main["differs"]:
        lines.append("The picture changes what Prime picks.")
    elif max(map(abs, main["gap"])) <= SMALL_GAP:
        lines.append(f"The picture does not change what Prime picks by more than {SMALL_GAP * 100:.0f} points: by the design, the link goes.")
    else:
        lines.append("Not decided: no difference was found, but a real one of up to "
                     f"{max(map(abs, main['gap'])) * 100:.0f} points would fit these numbers. Keeping or removing the link is Juniper's call. More thoughts do not change this "
                     "answer: a second look needs a larger --per-group, chosen now.")
    return "\n".join(lines)


def shown_concerns(r: Mapping[str, Any]) -> list[str]:
    """The concerns that picture's text was about: its first claims in stored order (a claim id is made from its place), as ``for_prime``."""
    claims = r["claims"] or {}
    place = {claim_id_for(r["version_id"], i): i for i in range(len(claims))}
    stored = sorted((c for c in claims if c not in r["gone"]), key=lambda c: (place.get(c, len(claims)), c))
    return [claims[c] for c in stored[:CLAIMS_SHOWN] if claims[c]]


def progress(rows: Sequence[Mapping[str, Any]], per_group: int = PER_GROUP) -> str:
    """How far the comparison is, both groups together. ``rows``: PROGRESS_SQL."""
    if not rows:
        return "No thought of Prime's has been in the comparison yet."
    old = ages([float(r["picture_age_sec"]) for r in rows if r["picture_age_sec"] is not None])
    age = f"median {old['median_h']:.1f} h, {old['over_a_day']} of {old['n']} over a day" if old else "not known"
    return (f"thoughts in the comparison: {len(rows)}, both groups together. About {sum(map(_tells, rows))} of them can tell. "
            f"The report needs {per_group} that can tell in EACH group. Age of the picture: {age}.")


def offered_text(days: Sequence[Mapping[str, Any]]) -> str:
    """``days``: OFFERED_SQL."""
    if not days:
        return "Prime had no stored thought in these days."
    return "thoughts that were offered a picture, of all: " + ", ".join(
        f"{d['day']} {d['offered']} of {d['thoughts']}" + (f" ({d['unknown']} not known)" if d["unknown"] else "") for d in days)


def leave_out(rows: Sequence[Mapping[str, Any]], mid_turn: Sequence[Mapping[str, Any]]) -> list[Mapping[str, Any]]:
    """``rows`` without the thoughts that started while Juniper's message waited for its stance. The rule for both groups."""
    waiting = {m["thought_id"] for m in mid_turn if m["waiting"]}
    return [r for r in rows if r["thought_id"] not in waiting]


def mid_turn_text(mid_turn: Sequence[Mapping[str, Any]]) -> str:
    """``mid_turn``: MID_TURN_SQL. No group is in it."""
    def per_day(waiting: bool) -> str:
        days: dict[str, list[bool]] = {}
        for m in mid_turn:
            if bool(m["waiting"]) is waiting:
                days.setdefault(str(m["day"]), []).append(bool(m["offered"]))
        return ", ".join(f"{day} {len(got)} ({sum(got)} offered a picture)" for day, got in sorted(days.items())) or "none"

    return (f"thoughts with a choice that started between a message of Juniper's and its stance, left out of the comparison: {per_day(True)}\n"
            f"thoughts with a choice that started while her reply was being written, kept: {per_day(False)}")


def hunger_text(days: Sequence[Mapping[str, Any]]) -> str:
    """``days``: hunger_sql."""
    if not days:
        return "No surprise that can make Prime hungry in these days."
    total = {k: sum(d[k] for d in days) for k in ("surprises", "prime", "understanding", "only_understanding", "prime_never", "others", "unused")}
    say = "{surprises} surprises that can make Prime hungry; used first by Prime {prime}, by Understanding {understanding} (nobody else ever used " \
          "{only_understanding} of these, Prime never {prime_never}), by another organ {others}, by nobody yet {unused}"
    return "\n".join([*(f"{d['day']}: " + say.format(**d) for d in days), "all: " + say.format(**total)])


def _json(sql: str) -> list[dict[str, Any]]:
    """As orion_readonly: Orion can run the same."""
    try:
        # As text: over the login of Orion's turn a json value comes back as a Python list, and str() of that is no JSON.
        return json.loads(check_self_now_gate._read(f"SELECT ({' '.join(sql.split())})::text"))
    except Exception as exc:  # noqa: BLE001
        raise SystemExit(f"UNKNOWN: could not be read: {(str(exc).strip() or type(exc).__name__).splitlines()[0]}") from exc


def read_progress() -> list[dict[str, Any]]:
    return [{**r, "named": shown_concerns(r)} for r in _json(PROGRESS_SQL.format(header=PICTURE_HEADER.replace("'", "''")))]


def read_offered(days: int) -> list[dict[str, Any]]:
    return _json(OFFERED_SQL.format(header=PICTURE_HEADER.replace("'", "''"), days=days))


def mid_turn_sql(start: datetime, end: datetime) -> str:
    return MID_TURN_SQL.format(header=PICTURE_HEADER.replace("'", "''"), start=start.isoformat(), end=end.isoformat(), stance_max=STANCE_MAX_SEC,
                               hers=JUNIPER_INGRESS_PREDICATE)


def read_mid_turn(days: int) -> list[dict[str, Any]]:
    """A week at a time, each well inside the login's time limit. A week that can not be read ends the report: no thought stays in unseen."""
    now = datetime.now(timezone.utc)  # one for all weeks, so no thought is in two or in none
    return [r for end in range(0, days, WEEK) for r in _json(mid_turn_sql(now - timedelta(days=min(end + WEEK, days)), now - timedelta(days=end)))]


def days_back(first: datetime | str) -> int:
    """Whole days that reach back past ``first``, with a day to spare: a group is drawn a little after its thought started."""
    at = datetime.fromisoformat(first) if isinstance(first, str) else first
    return max(0, (datetime.now(timezone.utc) - at).days) + 2


def without_mid_turn(rows: Sequence[Mapping[str, Any]], at: str) -> list[Mapping[str, Any]]:
    return leave_out(rows, read_mid_turn(max(days_back(r[at]) for r in rows))) if rows else []


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--dsn")
    ap.add_argument("--progress", action="store_true")
    ap.add_argument("--hunger", action="store_true")
    ap.add_argument("--check-login", action="store_true", help="the receipt from Orion's own turn, before either switch")
    ap.add_argument("--days", type=int, default=7, help="for --progress and --hunger")
    ap.add_argument("--per-group", type=int, default=PER_GROUP)
    args = ap.parse_args(argv)
    if args.check_login:
        return check_login()
    if args.progress:
        print(progress(without_mid_turn(read_progress(), "thought_at"), args.per_group))
        print(offered_text(read_offered(args.days)))
        print(mid_turn_text(read_mid_turn(args.days)))
        return 0
    if args.hunger:
        print(hunger_text(_json(hunger_sql(args.days))))
        return 0
    if not args.dsn:
        ap.error("--dsn is needed for the report")
    import psycopg
    from psycopg.rows import dict_row

    with psycopg.connect(args.dsn, row_factory=dict_row, options="-c default_transaction_read_only=on") as conn:
        rows = conn.execute(SQL, {"header": PICTURE_HEADER}).fetchall()
    kept = without_mid_turn(rows, "drawn_at")
    print(f"left out, because a message of Juniper's was waiting for its stance: {len(rows) - len(kept)} of {len(rows)}, both groups together")
    print(text(readout(kept, args.per_group)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
