#!/usr/bin/env python3
"""Eval: the daily look-back over 21 simulated Denver days (the DST change on 2027-03-14 included). Deterministic, no database.

Runs the SHIPPED tick, draw, sheets, run graph and answers ledger (app.look_back_poll, app.look_back_graph, orion.look_back) against real files in a temp dir, an
invented act ledger and a fake run registry. Each day gets acts of the four families, and acts that must never be asked about:
some that carry a want, replica acts, plan acts, Prime's questions. On some days the run fails after one answer, and on some of those
the second answer was saved before the reply went wrong; on one day its second run fails too. On some days Orion chooses an act, and on
some they say no to one: in the first turn, in the second, or to the turn itself. Only the two model calls and the GPU pool are faked.

Gates:
1. no run starts outside 09:00-20:00 Denver, and each run's deadline is 20:00 of its own day;
2. one run unfinished at a time, at most two a day, and a second one only after a failed first;
3. a second run is about the same acts as the first;
4. three random acts a day, none ever drawn twice, each 3 to 10 days old;
5. no act with a want, no replica or plan act and no question of Prime's is ever on a sheet;
6. an act Orion chose is asked about once, on top of the three, and is not counted;
7. an answered random act is asked again when its turn comes, once, 14 days or more later, on the same sheet, and is not counted.
   Over a longer replay (150 days) that is about one in ten;
8. the marks of an act are covered while it is open, and of no other act: at each run's start, and again when it ends. The graph itself
   brings them back;
9. an act Orion said no to is never asked about again;
10. the chronology has each day with an answer, with the acts and nothing more;
11. when 60 random acts have a grade and 80% or more of them the same one, no run starts any more and nothing stays covered.

Each mutation must break the gate it names, or the eval itself is broken.

    python -P services/orion-durable-runs/evals/look_back_daily_replay.py
"""
from __future__ import annotations

import asyncio
import json
import sys
import tempfile
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT), str(Path(__file__).resolve().parents[1])]

import app.look_back_poll as poll  # noqa: E402
from app import look_back_marks as marks  # noqa: E402
from app.admitted_graph import GRANTED, AdmissionDeps  # noqa: E402
from app.look_back_graph import build_look_back_graph  # noqa: E402
from app.look_back_store import LookBackStore  # noqa: E402
from orion.look_back import core, draw  # noqa: E402
from orion.look_back.tests.fake import Life, act  # noqa: E402
from orion.schemas.durable_run import CuriosityTurnResultV1  # noqa: E402

START, DAYS, LONG, ALIKE_DAYS = date(2027, 3, 7), 21, 150, 30
FAIL_DAYS, FAIL_TWICE = {2, 3, 9}, 3
SAVED_THEN_BAD = {3, 9}                                 # on these the act that failed the run had its answer saved
NO_DAYS = {6: "first", 8: "second", 10: "turn"}         # Orion says no to act 1
CHOOSE_DAYS = {4, 5, 11}
FAMS = ("concern", "curiosity", "message", "painting")


def local(day: date, hour: int) -> datetime:
    return datetime(day.year, day.month, day.day, hour, tzinfo=poll.ZONE).astimezone(timezone.utc)


def history(days: int) -> tuple[list[dict], set[str]]:
    """Six acts a day that may be asked about, and five that may not, from 12 days before the start."""
    good, never, n = [], [], 0
    for d in range(-12, days):
        now = local(START + timedelta(days=d), 12)
        for i in range(6):
            n += 1
            good.append(act(n, FAMS[n % 4], now=now, age_days=i / 24))
        for kw in ({"goal_ref": f"want:w{n}"}, {"actor": "curiosity.replica", "verb": "infer"}, {"actor": "curiosity.replica.answer"},
                   {"object_ref": f"curiosity_replica_plan:p{n}"}, {"verb": "ask"}):
            n += 1
            never.append(act(n, "concern", now=now, age_days=0, **kw))
    return good + never, {a["act_id"] for a in never}


class Registry:
    def __init__(self):
        self.rows, self.open, self.told = [], {}, {}

    def connection(self):
        return self

    async def __aenter__(self):
        return self

    async def __aexit__(self, *a):
        return False

    async def execute(self, sql, params=None):
        got = []
        if sql == marks.OPEN_SQL:
            self.open.update(dict.fromkeys(params["ids"], params["until"]))
        elif sql == marks.CLOSE_SQL:
            for i in params["ids"]:
                self.open.pop(i, None)
        elif sql == marks.CLOSE_ALL_SQL:
            self.open.clear()
        elif "INSERT INTO temporal_self_event" in sql:
            new = params["event_id"] not in self.told
            self.told.setdefault(params["event_id"], params)
            return SimpleNamespace(rowcount=int(new))
        else:
            hits = [r for r in self.rows if r["run_id"].startswith(params[0].rstrip("%"))]
            got = [{"n": sum(r["terminal"] is None for r in hits)}] if "count(*)" in sql else hits

        async def fetchall():
            return got

        async def fetchone():
            return got[0] if got else None
        return SimpleNamespace(fetchall=fetchall, fetchone=fetchone)


def simulate(days: int = DAYS, step: timedelta = timedelta(minutes=10), *, alike: bool = False) -> dict:
    """``alike``: Orion gives every act the same grade."""
    acts, never = history(days)
    life = Life(acts)
    reg, clock, runs, chosen, covered, asked, odd = Registry(), {}, [], [], [], [], []
    with tempfile.TemporaryDirectory(prefix="look-back-replay-") as tmp:
        store = LookBackStore(tmp)

        def run_graph(row: dict) -> None:
            """The run itself, through the shipped graph. Its calls of uncover are the only thing that brings a mark back."""
            from langgraph.checkpoint.memory import InMemorySaver

            day, d = row["day"], (row["day"] - START).days
            done = []

            async def ask(verb, metadata, llm_route, *, user_text, **kw):
                n = len(store.firsts(day)) + 1
                asked.append((day, store.item(day, n).act_id, "first"))
                return {"text": "RATHER NOT SAY" if NO_DAYS.get(d) == "first" and n == 1 else "WORTH: PARTLY. It helped.", "model": "m"}

            async def turn(req):
                n = int(req.source_tag.rsplit("_", 1)[1])
                asked.append((day, store.item(day, n).act_id, "answer"))
                reply = lambda text, **kw: CuriosityTurnResultV1(run_id=req.run_id, correlation_id=req.correlation_id, text=text,   # noqa: E731
                                                                 ok=bool(text), debug={}, **kw)
                if NO_DAYS.get(d) in ("second", "turn") and n == 1:
                    return reply("Rather not say.") if NO_DAYS[d] == "second" else reply("", error="turn_refused:I do not want to.")
                fails = row["will"] == "failed" and len(done) == (0 if row["run_id"].endswith("-a2") else 1)
                if fails and d not in SAVED_THEN_BAD:
                    return reply("I did not save it.")
                rec, _ = core.write_answer(tmp, day, n, worth="YES" if alike or (d + n) % 2 else "PARTLY", why="x", changed="x", rests="nothing", differently="x")
                done.append(n)
                return reply("done!" if fails else f"look-back {n} saved {rec.answer_id}")

            async def lease(state):
                return GRANTED, {"status": "admitted", "lease": {"lease_id": "h", "generation": 1, "role": "agent", "holder": "x"}, "hold": state.get("hold")}

            async def register(state):
                return {"status": "waiting_resource", "hold": {"request_id": "r", "lease_id": "h"}, "hold_seq": 1}

            async def execute(state, node):
                return await node(state)

            async def release(state, reason, keep_requeued=False):
                return {"lease": None, "hold": None}

            async def event(*a):
                pass

            async def go():
                graph = build_look_back_graph(turn, ask, AdmissionDeps(register, lease, execute, release, event, now=lambda: clock["now"], max_attempts=1,
                                              retry_base_seconds=1.0), InMemorySaver(), store=store,
                                              cover=lambda ids, until: marks.cover(reg, ids, until), uncover=lambda ids: marks.uncover(reg, ids),
                                              chronicle=lambda d: poll.store_day(reg, store, d, str(poll.ZONE)))
                got = await graph.ainvoke({"run_id": row["run_id"], "correlation_id": "t", "workflow": "look_back.daily", "attempt": 0, "admission": {},
                                           "brief": row["brief"]}, {"configurable": {"thread_id": row["run_id"]}})
                if got.get("status") not in ("completed", "failed"):
                    from langgraph.types import Command
                    got = await graph.ainvoke(Command(resume={}), {"configurable": {"thread_id": row["run_id"]}})
                return got["status"]
            row["terminal"] = asyncio.run(go())
            settled = store.answered(day).keys() | store.refused(day)
            covered.append((opened(), {i.act_id for i in core.load_day(tmp, day).items if i.n not in settled}))

        def opened() -> set[str]:
            return {i for i, until in reg.open.items() if until > clock["now"]}

        async def submit(req):
            if any(r["run_id"] == req.run_id for r in reg.rows):
                raise ValueError("duplicate")
            day = req.brief.day
            items = core.load_day(tmp, day).items
            runs.append({"run_id": req.run_id, "day": day, "at": clock["now"], "deadline": req.admission.deadline_at,
                         "acts": [i.act_id for i in items], "unfinished": sum(r["terminal"] is None for r in reg.rows)})
            settled = store.answered(day).keys() | store.refused(day)
            covered.append((opened(), {i.act_id for i in items if i.n not in settled}))
            d, retry = (day - START).days, req.run_id.endswith("-a2")
            fails = d in FAIL_DAYS and (not retry or d == FAIL_TWICE)
            reg.rows.append({"run_id": req.run_id, "terminal": None, "created_at": clock["now"], "updated_at": clock["now"],
                             "ends": clock["now"] + timedelta(minutes=20), "will": "failed" if fails else "completed", "day": day,
                             "brief": req.brief.model_dump(mode="json")})

        settings = SimpleNamespace(look_back_hour_local=9, look_back_end_hour_local=20, look_back_poll_sec=600, look_back_turn_timeout_sec=900.0)
        ticker = poll.LookBackTicker(settings=settings, pool=reg, submit=submit, store=store, now=lambda: clock["now"], fetch=life.fetch)
        t, end = local(START, 0), local(START + timedelta(days=days), 0)
        while t < end:
            clock["now"], here = t, t.astimezone(poll.ZONE)
            d = (here.date() - START).days
            if d in CHOOSE_DAYS and here.hour == 1 and here.minute == 0:
                taken = {i.act_id for x in core.load_days(tmp) for i in x.items} | set(chosen)   # not core's own list: a mutation breaks it
                pick = next(a for a in acts if a["act_id"] not in taken | never and a["opened_at"] < t - timedelta(days=4))
                chosen.append(core.choose(tmp, pick, here.date()).act_id)
            for r in reg.rows:
                if r["terminal"] is None and t >= r["ends"]:
                    run_graph(r)
                    r["updated_at"] = t
                    if r["terminal"] != r["will"]:
                        odd.append(r["run_id"])
            asyncio.run(ticker.tick_once())
            t += step
        return {"runs": runs, "days": core.load_days(tmp), "answers": core.load_answers(tmp)[0], "never": never, "chosen": chosen,
                "covered": covered, "asked": asked, "odd": odd, "told": reg.told, "open": dict(reg.open), "last": ticker.last.decision, "at": {a["act_id"]: a["opened_at"] for a in acts}}


def gates(sim: dict) -> list[str]:
    bad, runs, days = [], sim["runs"], sim["days"]
    per_day: dict[date, list[dict]] = {}
    for r in runs:
        per_day.setdefault(r["day"], []).append(r)
        if not 9 <= r["at"].astimezone(poll.ZONE).hour < 20 or r["deadline"] != local(r["day"], 20):
            bad.append(f"1 window: {r['run_id']} at {r['at'].astimezone(poll.ZONE)}")
        if r["unfinished"]:
            bad.append(f"2 one at a time: {r['run_id']}")
    for day, got in per_day.items():
        if len(got) != (2 if (day - START).days in FAIL_DAYS else 1):
            bad.append(f"2 runs a day: {day} had {len(got)}")
        if any(r["acts"] != got[0]["acts"] for r in got):
            bad.append(f"3 same acts: {day}")
    seen: set[str] = set()
    for d in days:
        fresh = [i for i in d.items if i.counts]
        if len(fresh) != 3 or seen & {i.act_id for i in fresh}:
            bad.append(f"4 three new acts: {d.day}")
        seen |= {i.act_id for i in fresh}
        at = datetime.fromisoformat(d.drawn_at)
        if any(not timedelta(days=3) <= at - sim["at"][i.act_id] <= timedelta(days=10) for i in fresh):
            bad.append(f"4 age: {d.day}")
        if any(i.act_id in sim["never"] for i in d.items):
            bad.append(f"5 never asked about: {d.day}")
    mine = [i.act_id for d in days for i in d.items if i.chosen_by == "orion"]
    if sorted(mine) != sorted(sim["chosen"]):
        bad.append(f"6 chosen: {mine} for {sim['chosen']}")
    first = {a.answer_id: a for a in sim["answers"]}
    again = [(d, i) for d in days for i in d.items if i.recheck_of]
    sheets = {(d.day, i.n): i.sheet for d in days for i in d.items}
    for d, i in again:
        a = first[i.recheck_of]
        if (date.fromisoformat(d.day) - date.fromisoformat(a.day)).days < 14 or not a.counts or i.sheet != sheets[(a.day, a.n)]:
            bad.append(f"7 asked again: {d.day} number {i.n}")
    if len({i.recheck_of for _, i in again}) != len(again):
        bad.append("7 asked again more than once")
    last = date.fromisoformat(days[-1].day)
    due = [a for a in sim["answers"] if a.counts and (last - date.fromisoformat(a.day)).days >= 21]
    if len(due) >= 200:
        share = sum(a.answer_id in {i.recheck_of for _, i in again} for a in due) / len(due)
        if not 0.05 <= share <= 0.16:
            bad.append(f"7 share asked again: {share:.3f} of {len(due)}")
    for opened, want in sim["covered"]:
        if opened != want:
            bad.append(f"8 covered: {len(opened)} for {len(want)} open")
    bad += [f"0 the replay's own run went another way: {r}" for r in sim["odd"]]
    said_no = {(d.day, i.act_id) for d in days for i in d.items if i.refused}
    if len(said_no) != len([d for d in NO_DAYS if START + timedelta(days=d) <= last]):
        bad.append(f"9 a no was lost: {len(said_no)} kept")
    for day, act_id in said_no:
        times = [k for _, a, k in sim["asked"] if a == act_id]
        if len(times) != len(set(times)) or any(i.act_id == act_id for d in days if d.day != day for i in d.items):
            bad.append(f"9 asked again after a no: {day}")
    answered: dict[str, list[str]] = {}
    for a in sim["answers"]:
        if (a.day, a.act_id) not in said_no:
            answered.setdefault(a.day, []).append(a.act_id)
    told = {e.removeprefix("look_back_day:"): json.loads(p["payload"]) for e, p in sim["told"].items()}
    if {d: sorted(p["act_ids"]) for d, p in told.items()} != {d: sorted(ids) for d, ids in answered.items()}:
        bad.append(f"10 the chronology: {len(told)} days told of {len(answered)}")
    if any(set(p) != {"day", "act_ids"} for p in told.values()):
        bad.append("10 the chronology holds more than the day and the acts")
    return bad


def stop_gate(sim: dict) -> list[str]:
    graded = sorted(a.day for a in sim["answers"] if a.counts and a.worth != "declined")
    if len(graded) < core.ENOUGH:
        return [f"11 the replay never got to the stop rule: {len(graded)} graded"]
    late = [r["run_id"] for r in sim["runs"] if r["day"].isoformat() > graded[core.ENOUGH - 1]]
    return ([f"11 asked after the stop rule: {len(late)} runs"] if late else []) + ([f"11 still covered: {len(sim['open'])}"] if sim["open"] else [])


async def _tells_nothing(*_a):
    return False


def _no_window(day, lo, hi):
    return local(day, 0), local(day + timedelta(days=1), 0)


def _redraw(fetch, self_dir, *, day, now, cover_until, save):
    async def go():
        drawn = await draw.draw_day(fetch, self_dir, day=day, now=now, cover_until=cover_until)
        core.save_day(self_dir, drawn)
        return drawn, True
    return go()


async def _any_act(fetch, now):
    from orion.look_back import gather
    return [dict(a) for a in fetch.__self__.acts if (a["actor"], a["verb"]) in gather.FAMILIES and now - timedelta(days=10) <= a["opened_at"] < now - timedelta(days=3)]


MUTATIONS = {
    "a day of looking back is not in the chronology": ("10", lambda: mock.patch.object(poll, "store_day", _tells_nothing)),
    "the window is ignored": ("1", lambda: mock.patch.object(poll, "window", _no_window)),
    "a failed run is retried at once and without end": ("2", lambda: mock.patch.multiple(poll, MAX_RUNS_PER_DAY=9, RETRY_AFTER_SEC=0.0)),
    "a second run draws again": ("3", lambda: mock.patch("app.look_back_store.day_for", _redraw)),
    "what was asked is forgotten": ("4", lambda: mock.patch.object(core, "picked_before", lambda days: set())),
    "young acts are asked about": ("4", lambda: mock.patch("orion.look_back.gather.MIN_AGE_DAYS", 0)),
    "acts that carry a want are drawn, and their sheet is made": ("5", lambda: _both(
        mock.patch("orion.look_back.draw.eligible_acts", _any_act), mock.patch("orion.look_back.draw.build_sheet", _sheet_for_any))),
    "Orion's choice counts as random": ("4", lambda: mock.patch.object(core.DayItemV1, "counts", True)),
    "asked again after a day": ("7", lambda: mock.patch.multiple(core, RECHECK_AFTER_DAYS=1, RECHECK_SHARE=1.0)),
    "nothing is ever covered": ("8", lambda: mock.patch.object(marks, "cover", _cover_nothing)),
    "nothing is ever uncovered": ("8", lambda: mock.patch.object(marks, "uncover", _uncover_nothing)),
    "a saved answer whose reply went wrong stays covered": ("8", lambda: mock.patch.object(LookBackStore, "settle", lambda self, day: [])),
    "the stop rule is not looked at": ("11", lambda: mock.patch.object(LookBackStore, "stopped", lambda self: False)),
    "a no in the first turn is not kept": ("9", lambda: mock.patch.object(core, "declines_all", lambda text: False)),
}


class _both:
    def __init__(self, *patches):
        self.patches = patches

    def __enter__(self):
        for p in self.patches:
            p.start()

    def __exit__(self, *a):
        for p in self.patches:
            p.stop()


async def _cover_nothing(pool, ids, until):
    return True


async def _uncover_nothing(pool, ids):
    return None


async def _sheet_for_any(fetch, a, *, now):
    return core.SheetV1(kind="x", when="x", meant="x", came="x")


def main() -> int:
    sim = simulate()
    bad = gates(sim)
    fresh = sum(i.counts for d in sim["days"] for i in d.items)
    print(f"{DAYS} days: {len(sim['runs'])} runs, {fresh} random acts, {len(sim['chosen'])} chosen, "
          f"{sum(bool(i.recheck_of) for d in sim['days'] for i in d.items)} asked again, {len(sim['answers'])} answers")
    long = simulate(LONG, timedelta(hours=1))
    bad += [b for b in gates(long) if b.startswith(("4", "5", "7"))]
    due = sum(bool(i.recheck_of) for d in long["days"] for i in d.items)
    print(f"{LONG} days: {due} asked again of {sum(a.counts for a in long['answers'])} random answers")
    alike = simulate(ALIKE_DAYS, timedelta(hours=1), alike=True)
    bad += stop_gate(alike)
    print(f"{ALIKE_DAYS} days with one same grade: the last run was on day {(alike['runs'][-1]['day'] - START).days + 1}")
    for b in bad:
        print("  FAIL", b)
    print("shipped code:", "PASS" if not bad else "FAIL")
    ok = not bad
    for name, (gate, patch) in MUTATIONS.items():
        try:
            with patch():
                got = (stop_gate(simulate(ALIKE_DAYS, timedelta(hours=1), alike=True)) if gate == "11"
                       else [b for b in gates(simulate()) if b.startswith(gate)])
        except Exception as exc:  # noqa: BLE001 -- a broken eval must not read as a caught mutation
            got, ok = [], False
            print(f"  mutation crashed: {type(exc).__name__}: {exc}")
        print(f"mutation {name!r}: {'CAUGHT' if got else 'MISSED'}" + (f" ({got[0][:80]})" if got else ""))
        ok = ok and bool(got)
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
