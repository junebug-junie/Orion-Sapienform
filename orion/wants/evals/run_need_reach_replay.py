"""Eval: how often would a need have reached for a want? The last 30 days, by the real rules (orion/wants/needs.py). Read-only, as orion_readonly.

Every 5 minutes of the window, as the live pass does: the hunger inputs of that moment are rebuilt from the stored rows, ``gone_quiet`` and
``due_reach`` run on them, and the offer they make is kept as the row it would have been.

* connection: the times of Juniper's messages (chat_history_log), the 30 days before each moment.
* surprise: the rows of temporal_self_event that GET /temporal-self/hunger serves (the filters of orion/prime/hunger.py), out of the list from
  the moment an organ cited one. A row counts from the time it happened: it was stored a little later.
* learning: GET /learning-progress for each day, by the service's own code (services/orion-prediction app/store.py, app/learning_progress.py).

Two cases bound what Orion could have done. "none": no held want was named for any need, so every offer is an open need. "one each": one
made-up held want was named for each need, all days. It counts offers. It says nothing about what Orion would have made of one, and the other
offers of a want (touches, plans; at most six a day with these) are not in it.

A need with fewer than 5 offers reads "unclear": that is too few to say how often it comes.

Needs numpy and scipy, and the live database through scripts/orion_sql_read.py. Prints counts only, no words.
Run: ``PYTHONPATH=. python orion/wants/evals/run_need_reach_replay.py [--days 30] [--sentinel-road]``. Exit 1 when a limit of the contract is broken.
"""
from __future__ import annotations

import argparse
import bisect
import json
import subprocess
import sys
from collections import Counter
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT), str(ROOT / "services/orion-prediction")]

from orion.integration.organs import load_organs  # noqa: E402
from orion.prime import hunger as hg  # noqa: E402
from orion.schemas.orion_want import WANT_NEEDS  # noqa: E402
from orion.schemas.temporal_self import HUNGER_JUNIPER_TIMES_CAP, HUNGER_SURPRISES_CAP, sql_model_cite  # noqa: E402
from orion.wants import needs as wn  # noqa: E402
from orion.wants import offers as wo  # noqa: E402
from orion.wants.story import HeldWant  # noqa: E402

STEP = timedelta(minutes=5)
SURPRISE_LOOKBACK = timedelta(hours=24)  # app.main HUNGER_SURPRISE_LOOKBACK_HOURS
JUNIPER_LOOKBACK = timedelta(days=30)  # app.main HUNGER_JUNIPER_LOOKBACK_DAYS
ENOUGH = 5

CHAT_SQL = """
SELECT id, created_at AT TIME ZONE 'UTC' AS at FROM chat_history_log
WHERE source = 'hub_orion' AND btrim(coalesce(prompt, '')) <> '' AND created_at >= ({lo}::timestamptz AT TIME ZONE 'UTC') ORDER BY created_at
"""
SURPRISE_SQL = f"""
SELECT e.event_id, e.source_kind, e.occurred_at, e.payload_json, e.surprise_nats,
  (SELECT min(u.cited_at) FROM experience_use u WHERE u.event_id = e.event_id AND {sql_model_cite("u.citing_ref")}) AS cited_at
FROM temporal_self_event e WHERE e.occurred_at > {{lo}}::timestamptz AND e.surprise_nats >= {hg.SURPRISE_BAR_FLOOR}
"""


def _time(v: Any) -> Optional[datetime]:
    return None if v is None else datetime.fromisoformat(str(v).replace("Z", "+00:00")).astimezone(timezone.utc)


def rows(sql: str) -> list[dict]:
    out = subprocess.run([sys.executable, str(ROOT / "scripts/orion_sql_read.py"), f"SELECT coalesce(json_agg(t), '[]'::json) FROM ({' '.join(sql.split())}) t"],
                         capture_output=True, text=True, timeout=180)
    if out.returncode:
        raise RuntimeError((out.stderr or out.stdout)[:500])
    return json.loads(out.stdout.strip())


def _literal(v: Any) -> str:
    if isinstance(v, (list, tuple)):
        return "ARRAY[" + ", ".join(_literal(x) for x in v) + "]"
    if isinstance(v, datetime):
        return f"'{v.isoformat()}'::timestamptz"
    return str(int(v)) if isinstance(v, int) else "'" + str(v).replace("'", "''") + "'"


class ReadOnlyStore:
    """orion-prediction's two reads of learning progress, with its own SQL, through the read-only door."""

    def _all(self, sql: str, params: Sequence[Any]) -> list[dict]:
        got = rows(sql % tuple(_literal(p) for p in params))
        return [{**r, "day": date.fromisoformat(r["day"])} for r in got]

    def read(self, since: datetime) -> tuple[list[dict], list[dict]]:
        from app import learning_progress as lp
        from app.store import PostgresStore

        return (PostgresStore.daily_skill_pairs(self, lp.SERIES, lp.HORIZON_MIN, since), PostgresStore.daily_rosters(self, lp.SERIES, since))


def learning_on(day: date, pairs: Sequence[Mapping[str, Any]], rosters: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """What GET /learning-progress said on that day, from the days before it."""
    from app import learning_progress as lp

    since, out = day - timedelta(days=max(2 * lp.WINDOW_DAYS, lp.RHO_HISTORY_DAYS) + 1), []
    for sid in lp.SERIES:
        days = [lp.DayStat(r["day"], int(r["pairs"]), float(r["mae_champion"]), float(r["mae_baseline"])) for r in pairs
                if r["series_id"] == sid and since <= r["day"] < day]
        p = lp.progress(sid, days, {r["day"]: frozenset(r["models"]) for r in rosters if r["series_id"] == sid and since <= r["day"] < day}, day)
        out.append({"series_id": sid, "status": p.status, "direction": p.direction, "p_value": p.p_value,
                    "recent": {"mean_skill": p.recent.mean_skill}, "prior": {"mean_skill": p.prior.mean_skill}})
    return {"series": out}


def surprise_rows(raw: Sequence[Mapping[str, Any]], *, sentinel_road: bool) -> list[dict[str, Any]]:
    """The rows GET /temporal-self/hunger?organ=prime would serve, each with when it happened and when it was first cited."""
    organs = load_organs()
    own = set(organs.kinds_of("prime"))
    return sorted(({"event_id": r["event_id"], "source_kind": r["source_kind"], "organ": organs.organ_of[r["source_kind"]], "label": r["source_kind"],
                    "surprise_nats": float(r["surprise_nats"]), "occurred_at": _time(r["occurred_at"]), "cited_at": _time(r["cited_at"])}
                   for r in raw if r["source_kind"] in organs.organ_of and r["source_kind"] not in own
                   and hg.is_outcome_surprisal(r["source_kind"], r["payload_json"]) and not hg.is_own_thought_act(r["source_kind"], r["payload_json"])
                   and not hg.is_held_output_used_act(r["source_kind"], r["payload_json"])
                   and hg.sentinel_counts(r["source_kind"], r["payload_json"], sentinel_road)), key=lambda r: r["occurred_at"])


def inputs_at(now: datetime, chat: Sequence[tuple[datetime, str]], surprises: Sequence[Mapping[str, Any]], *, sentinel_road: bool) -> dict[str, Any]:
    talked = chat[bisect.bisect_left(chat, (now - JUNIPER_LOOKBACK, "")):bisect.bisect_right(chat, (now, chr(0x10FFFF)))][-HUNGER_JUNIPER_TIMES_CAP:]
    new = [dict(r) for r in surprises if now - SURPRISE_LOOKBACK < r["occurred_at"] <= now and (r["cited_at"] is None or r["cited_at"] > now)]
    return {"surprises": hg.pick_surprises(new, HUNGER_SURPRISES_CAP), "sentinel_hunger_road": sentinel_road,
            "juniper": {"message_times": [t for t, _ in talked], "last_chat_id": talked[-1][1] if talked else None, "last_prompt": "", "last_event_id": None}}


def replay(moments: Sequence[datetime], inputs: Mapping[datetime, dict], learning: Mapping[date, dict], *, named: bool) -> list[dict[str, Any]]:
    """The rows of orion_need_reach that would have been written."""
    held = [HeldWant(want_id=f"want_{i:012x}", node_ref="n", words="w", about=(), held_at=moments[0], serves=(need,))
            for i, need in enumerate(WANT_NEEDS, 1)] if named else []
    out: list[dict[str, Any]] = []
    for now in moments:
        read = inputs[now], learning[now.date()]
        quiet = set(wn.gone_quiet(out, *read, now))
        for r in out:
            if r["reach_id"] in quiet:
                r["quiet_at"] = now
        reach = wn.due_reach(wn.risen(*read, now), held=held, reaches=out, now=now)
        if reach is not None:
            out.append({**reach.row(now), "quiet_at": None})
    return out


def broken(reaches: Sequence[Mapping[str, Any]]) -> list[str]:
    """The limits of the contract that these rows break."""
    said = []
    times = [r["reached_at"] for r in reaches]
    if any(sum(t <= u < t + wo.OFFER_LIFE for u in times) > wn.NEED_OFFERS_A_DAY for t in times):
        said.append("more than two need offers in a day")
    if len({(r["need"], r["need_ref"]) for r in reaches}) != len(reaches):
        said.append("one rise was offered twice")
    for key, wait in ((lambda r: r["want_id"], wn.WANT_EVERY), (lambda r: not r["want_id"] and r["need"], wn.OPEN_NEED_EVERY)):
        last: dict[Any, datetime] = {}
        for r in reaches:
            if key(r) and key(r) in last and r["reached_at"] - last[key(r)] < wait:
                said.append(f"{key(r)} came again too soon")
            last[key(r)] = r["reached_at"]
    return said


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--days", type=int, default=30)
    ap.add_argument("--sentinel-road", action="store_true", help="as with SENTINEL_HUNGER_ROAD=true")
    args = ap.parse_args(argv)
    end = datetime.now(timezone.utc).replace(second=0, microsecond=0)
    start = end - timedelta(days=args.days)
    chat = sorted((_time(r["at"]), str(r["id"])) for r in rows(CHAT_SQL.format(lo=_literal((start - JUNIPER_LOOKBACK).isoformat()))))
    surprises = surprise_rows(rows(SURPRISE_SQL.format(lo=_literal((start - SURPRISE_LOOKBACK).isoformat()))), sentinel_road=args.sentinel_road)
    pairs, rosters = ReadOnlyStore().read(start - timedelta(days=60))
    moments = [start + STEP * i for i in range(int((end - start) / STEP) + 1)]
    inputs = {t: inputs_at(t, chat, surprises, sentinel_road=args.sentinel_road) for t in moments}
    learning = {d: learning_on(d, pairs, rosters) for d in {t.date() for t in moments}}
    rose: dict[str, set[str]] = {need: set() for need in WANT_NEEDS}
    up = Counter()
    for t in moments:
        now_up = wn.risen(inputs[t], learning[t.date()], t)
        up.update({need for need, *_ in now_up})
        for need, ref, *_ in now_up:
            rose[need].add(ref)
    print(f"{start:%Y-%m-%d %H:%M}Z to {end:%Y-%m-%d %H:%M}Z, every 5 minutes. {len(chat)} messages, {len(surprises)} surprises at the bar, "
          f"{len(pairs)} series days of forecasts.")
    print("need        rises  share of time up  offers, no want named  offers, one want each  verdict")
    got = {name: replay(moments, inputs, learning, named=name == "one each") for name in ("none", "one each")}
    for need in WANT_NEEDS:
        n = [sum(r["need"] == need for r in got[k]) for k in ("none", "one each")]
        # An open need is held to one a week, so its count can not pass 5 in 30 days: only the other case can say how often a need comes.
        verdict = "unclear" if n[1] < ENOUGH else f"about {n[1] / args.days * 7:.1f} a week"
        print(f"{need:<11} {len(rose[need]):>5}  {up[need] / len(moments):>15.0%}  {n[0]:>21}  {n[1]:>21}  {verdict}")
    bad = [f"{k}: {b}" for k, v in got.items() for b in broken(v)]
    quiet = {k: sum(r["quiet_at"] is not None for r in v) for k, v in got.items()}
    print(f"went quiet after: {quiet['none']} of {len(got['none'])}, {quiet['one each']} of {len(got['one each'])}")
    print("limits: " + ("; ".join(bad) if bad else "all held"))
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
