#!/usr/bin/env python3
"""Try conversation threads on old chats (Patch 1). Reads the database read only, asks a leased local model, changes nothing live.

    fixture     the invented day, 5 runs, scored
    pick-days   which past days have most turns and most long gaps. Counts only
    counts      whose chat each saved row is, and how many turns were never saved. Counts only
    real        three real days (or --days)
    page        the private page
    report      totals

Everything with chat in it goes to ~/.orion/chat-threads-replay/ (0700, files 0600). What is printed is counts, dates, times and model names.
Run it from the repo: PYTHONPATH=. python scripts/chat_threads_replay.py fixture
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import traceback
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from orion.memory.threads.private import FOLDER, write_private
from orion.memory.threads.replay import GaveUp, LeasedAsk, World, HostEmbed, one_chat_one_thread, run_days, totals

LANE = "metacog"      # the seat behind metacog_background, the route the turn judge uses (TURN_CHANGE_CLASSIFY_ROUTE)


def say(text: str) -> None:
    print(f"{datetime.now():%H:%M:%S} {text}", file=sys.stderr, flush=True)


def show(value: Any) -> None:
    print(json.dumps(value, indent=1, default=str))


def model_used(ask: LeasedAsk) -> dict[str, Any]:
    return {"asked_for_lane": ask.lane_name, "answered_by": dict(ask.models), "seats": ask.seats, "calls": dict(ask.calls), "minutes_waited": round(ask.waited / 60, 1)}


def fixture(args: argparse.Namespace) -> int:
    from orion.memory.threads.checks import Person
    from orion.memory.threads import score, score_second

    day = score_second if args.day == "second" else score
    fixture_turns, score_run, verdict = day.fixture_turns, day.score_run, day.verdict

    folder = FOLDER / "fixture" / args.name
    people = [Person("Juniper", "she/her"), Person("Orion", "they/them")]
    embed, worlds = HostEmbed(), []
    with LeasedAsk(args.lane, wait_sec=args.wait_hours * 3600, say=say) as ask:
        for n in range(1, args.runs + 1):
            world = run_days(fixture_turns(), ask, people=people, embed=embed, run_id=f"{args.name}-{n}", say=lambda s, n=n: say(f"run {n}: {s}"))
            write_private(folder / f"run-{n}.json", world.dump())
            worlds.append(world)
    result = {"day": args.day, **verdict([score_run(w) for w in worlds]), "older_threads_found_by": "words and meaning", "meaning_server": embed.report(), "model": model_used(ask),
              "totals": [totals(w) for w in worlds]}
    write_private(folder / "result.json", json.dumps(result, indent=1, default=str))
    show(result)
    return 0 if result["passed"] else 1


def _picked(count: int) -> list[Any]:
    from orion.memory.threads.source import host_fetch, local_day, pick_days

    today = local_day(datetime.now(timezone.utc))
    return [d for d in pick_days(host_fetch(), datetime.now(timezone.utc) - timedelta(days=60)) if d.day < today][:count]


def pick(args: argparse.Namespace) -> int:
    show([vars(d) for d in _picked(args.count)])
    return 0


def counts(_args: argparse.Namespace) -> int:
    from orion.memory.threads.source import host_fetch, source_counts, unsaved_counts

    fetch = host_fetch()
    show({"rows": source_counts(fetch), "never_saved": unsaved_counts(fetch)})
    return 0


def real(args: argparse.Namespace) -> int:
    from orion.memory.threads.source import PEOPLE_SQL, host_fetch, people_from_rows, read_day

    fetch, embed = host_fetch(), HostEmbed()
    days = args.days or [d.day for d in _picked(3)]
    people = people_from_rows(fetch(PEOPLE_SQL))
    for day in days:
        done = [FOLDER / "real" / f"{day}.{kind}.json" for kind in ("threads", "chats")]
        if all(p.exists() for p in done) and not args.again:
            say(f"{day}: done before")
            continue
        turns = read_day(fetch, day)
        with LeasedAsk(args.lane, wait_sec=args.wait_hours * 3600, say=say) as ask:      # one seat, given back after each day
            write_private(done[0], run_days(turns, ask, people=people, embed=embed, run_id=str(day), say=say).dump())
            write_private(done[1], one_chat_one_thread(turns, ask, people=people).dump())
            used = {**model_used(ask), "older_threads_found_by": "words and meaning", "meaning_server": embed.report()}
        write_private(FOLDER / "real" / f"{day}.model.json", json.dumps(used, indent=1))
        show({"day": day, "model": used})
    return report(args)


def _real_days() -> list[tuple[date, World, World]]:
    found = sorted((FOLDER / "real").glob("*.threads.json"))
    return [(date.fromisoformat(p.name.split(".")[0]), World.load(p.read_text(encoding="utf-8")), World.load(p.with_name(p.name.replace("threads", "chats")).read_text(encoding="utf-8")))
            for p in found if p.with_name(p.name.replace("threads", "chats")).exists()]


def page(_args: argparse.Namespace) -> int:
    from orion.memory.threads.page import Day, build_page

    days = _real_days()
    if not days:
        print("no real day has been run", file=sys.stderr)
        return 1
    kept = FOLDER / "page-key.json"      # made again with a new layout, A and B stay what they were
    html, key = build_page([Day(*d) for d in days], key=json.loads(kept.read_text(encoding="utf-8")) if kept.exists() else None)
    show({"page": write_private(FOLDER / "page.html", html), "key": write_private(FOLDER / "page-key.json", key), "days": [d[0] for d in days]})
    return 0


def report(_args: argparse.Namespace) -> int:
    show({str(day): {"threads": totals(ours), "one_chat_one_thread": {k: v for k, v in totals(chats).items() if k in ("threads", "tellings", "tellings_refused", "tell_times")}}
          for day, ours, chats in _real_days()})
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="verb", required=True)
    for name, step in (("fixture", fixture), ("pick-days", pick), ("counts", counts), ("real", real), ("page", page), ("report", report)):
        p = sub.add_parser(name)
        p.set_defaults(step=step)
        if name in ("fixture", "real"):
            p.add_argument("--lane", default=LANE)
            p.add_argument("--wait-hours", type=float, default=2.0)
    sub.choices["fixture"].add_argument("--runs", type=int, default=5)
    sub.choices["fixture"].add_argument("--name", default="first")
    sub.choices["fixture"].add_argument("--day", choices=("first", "second"), default="first")
    sub.choices["pick-days"].add_argument("--count", type=int, default=10)
    sub.choices["real"].add_argument("--days", type=date.fromisoformat, nargs="*")
    sub.choices["real"].add_argument("--again", action="store_true")
    args = parser.parse_args()
    os.umask(0o077)
    try:
        return args.step(args)
    except GaveUp as exc:
        print(f"GAVE UP: {exc}", file=sys.stderr)
        return 2
    except Exception as exc:      # its message can hold chat text, so only what it was and where
        spots = [f"{Path(f.filename).name}:{f.lineno}" for f in traceback.extract_tb(exc.__traceback__)]
        print(f"FAILED: {type(exc).__name__} at {' > '.join(spots[-4:])}", file=sys.stderr)
        return 3


if __name__ == "__main__":
    raise SystemExit(main())
