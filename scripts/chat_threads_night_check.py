#!/usr/bin/env python3
"""Check one night of the conversation threads with one command. Reads the database read only, asks no model, prints counts and ids and never a word.

    PYTHONPATH=. venv/bin/python scripts/chat_threads_night_check.py 2027-01-05

Run it on athena in the primary checkout: a worktree has no venv. The day is the Denver day the night looked back over. Exit 0: every check held. 1: one did not, and ``failed`` names it. 2: it could not be read.
3: nothing failed, but ``look_at`` names a telling of another thread that says both parts of a cut cause, and only a reader can tell if that is wrong.

    night        the day's row: outcome and counts, and why things were refused
    run          wall clock, calls and seconds of the GPU, from the pool's own record
    cuts         every cause Orion cut, looked for sentence by sentence in each telling this night wrote, in every telling that is shown, and in the
                 title of every thread, also of the threads the night did not touch
    recall       the very telling recall showed at each turn since the night, looked through for the causes that were cut by then
    experience   whether Orion's timeline holds this night. It must not when no message was read

What it can not see: a cause said in a way that code does not know, such as over two sentences. What is shown went through the same rule before, so
those two checks prove that the rule ran everywhere. That a cut cause is gone in meaning, a person has to read.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any, Optional, Sequence

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from orion.memory.threads.checks import cut_pairs, says_both, sentences
from orion.memory.threads.fold import fold
from orion.memory.threads.retell import current, cuts_of, family, says_a_cut_cause, tellings_of, title_of
from orion.memory.threads.source import Fetch, host_fetch
from orion.schemas.chat_thread import ChatThreadV1, ThreadMoveV1, ThreadTellingV1

NIGHT_SQL = "SELECT * FROM chat_thread_night WHERE day = '{day}'"
MOVES_SQL = "SELECT * FROM chat_thread_move ORDER BY seq"
THREADS_SQL = "SELECT * FROM chat_thread"
TELLINGS_SQL = "SELECT * FROM chat_thread_telling ORDER BY thread_id, version"
# A call of the night is a lease under its hold.
CALLS_SQL = """
SELECT h.holder, h.granted_at AS held_from, h.updated_at AS held_to, c.granted_at AS asked_at, extract(epoch FROM c.updated_at - c.granted_at) AS seconds
FROM gpu_pool_leases h LEFT JOIN gpu_pool_leases c ON c.hold_lease_id = h.lease_id AND c.granted_at IS NOT NULL
WHERE h.kind = 'hold' AND h.holder LIKE 'durable-runs:thread-night-{day}%' AND h.granted_at IS NOT NULL ORDER BY h.granted_at, c.granted_at
"""
RUNS_SQL = "SELECT run_id, terminal, created_at, updated_at FROM durable_admission_runs WHERE run_id LIKE 'thread-night-{day}%' ORDER BY created_at"
EXPERIENCE_SQL = "SELECT event_id FROM temporal_self_event WHERE source_kind = 'thread_night' AND source_ref = '{day}'"
RECALL_SQL = """
SELECT corr_id, created_at, lived_trace->'threads'->'shown' AS shown FROM recall_telemetry
WHERE created_at > '{since}' AND jsonb_typeof(lived_trace->'threads'->'shown') = 'array' AND jsonb_array_length(lived_trace->'threads'->'shown') > 0
ORDER BY created_at
"""


A_TURN = timedelta(seconds=30)             # recall reads the threads, and its own row is written a little later
POOL_KEEPS = timedelta(days=7)


def _at(value: Any) -> datetime:
    return value if isinstance(value, datetime) else datetime.fromisoformat(str(value))


def _code(reason: str) -> str:
    return ":".join(str(reason).split(":")[:2]) if str(reason).startswith("not_told:") else str(reason).split(":")[0]      # after the colon there can be a parser's words


class Tables:
    def __init__(self, threads: Sequence[ChatThreadV1], moves: Sequence[ThreadMoveV1], tellings: Sequence[ThreadTellingV1]):
        self.threads, self.moves, self.tellings = threads, moves, {}
        for t in tellings:
            self.tellings.setdefault(t.thread_id, []).append(t)

    def at(self, when: datetime) -> "Tables":
        """The tables as they stood then. Rows are only ever added."""
        return Tables([t for t in self.threads if t.created_at <= when], [m for m in self.moves if m.created_at <= when],
                      [t for told in self.tellings.values() for t in told if t.created_at <= when])


def cut_figures(tables: Tables, now: datetime) -> dict[str, Any]:
    pairs, by_id = cut_pairs(tables.moves), {m.move_id: m for m in tables.moves}
    told, checked, bad_tellings, bad_titles, replaced, near, older = 0, 0, [], [], 0, [], 0
    states = fold(tables.moves, now, tables.threads)
    for state in states.values():
        mine = cuts_of(state, pairs)
        title = title_of(state, pairs)
        replaced += title != state.title
        if mine.in_words(title):
            bad_titles.append(str(state.thread_id))
        shown = current(state, tables.tellings, tables.moves, cuts=pairs, by_id=by_id).telling
        for t in tellings_of(state, tables.tellings):
            told += 1
            parts = [t.title, *sentences(t.gist), *(x.text for x in t.story)]
            both = says_a_cut_cause(t, state, pairs, by_id)
            if shown is None or t is not shown:
                older += both      # told before the cut. The rows stay, and nobody is shown them as what holds
                continue
            checked += 1
            if both:
                bad_tellings.append(f"{t.thread_id}:v{t.version}")
            elif any(says_both(p, c) for p in parts for c in pairs):
                near.append(f"{t.thread_id}:v{t.version}")
    return {"cut_causes": len(pairs), "threads": len(states), "tellings": told, "tellings_shown_now": checked, "shown_tellings_that_say_a_cut_cause": bad_tellings,
            "titles_that_say_a_cut_cause": bad_titles, "titles_replaced_because_of_a_cut": replaced, "older_tellings_that_say_one_and_are_not_shown": older,
            "shown_tellings_of_other_threads_that_name_both_parts": near}


def night_figures(tables: Tables, run_ids: set[str]) -> list[str]:
    """Tellings this night wrote that say a cause cut before it began. The night has to refuse them, so one that is only hidden is wrong too.
    A telling is dated when the night read the tables, so a cut saved while it ran is later, and the next night's."""
    wrote = [t for told in tables.tellings.values() for t in told if t.run_id in run_ids]
    bad = []
    for when in {t.created_at for t in wrote}:
        states = fold(tables.at(when).moves, when, tables.at(when).threads)
        before = [m for m in tables.moves if m.created_at < when]
        pairs, by_id = cut_pairs(before), {m.move_id: m for m in before}
        bad += [f"{t.thread_id}:v{t.version}" for t in wrote if t.created_at == when for s in states.values() if t.thread_id in family(s) and says_a_cut_cause(t, s, pairs, by_id)]
    return bad


def recall_figures(tables: Tables, rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    shown, bad, gone, by_form = 0, [], [], Counter()
    for row in rows:
        when = _at(row["created_at"])
        then, now = tables.at(when - A_TURN), tables.at(when)
        states, pairs, by_id = fold(now.moves, when, now.threads), cut_pairs(then.moves), {m.move_id: m for m in then.moves}
        for item in row["shown"]:
            shown += 1
            by_form[str(item.get("form"))] += 1
            _, thread_id, *version = str(item.get("id")).split(":")
            state = next((s for s in states.values() if thread_id in {str(i) for i in family(s)}), None)
            # No version: what is left of a thread after a fix. That is people's own words, and no telling.
            told = [t for t in tellings_of(state, now.tellings) if f"v{t.version}" in version] if state else []
            if state is None or (version and not told):
                gone.append(f"{row['corr_id']}:{item.get('id')}")
            elif (told and says_a_cut_cause(told[-1], state, pairs, by_id)) or (not told and cuts_of(state, pairs).in_words(title_of(state, cut_pairs(now.moves)))):
                bad.append(f"{row['corr_id']}:{item.get('id')}")
    return {"turns_with_a_thread": len(rows), "threads_shown": shown, "by_form": dict(by_form), "shown_that_say_a_cut_cause": bad, "could_not_be_found_again": gone}


def run_figures(runs: Sequence[dict[str, Any]], calls: Sequence[dict[str, Any]], now: datetime) -> dict[str, Any]:
    seconds = sorted(float(c["seconds"]) for c in calls if c["seconds"] is not None)
    holds = {(c["holder"], str(c["held_from"])): _at(c["held_to"]) - _at(c["held_from"]) for c in calls}
    return {"runs": [{"run_id": r["run_id"], "ended": r["terminal"], "wall_clock_sec": round((_at(r["updated_at"]) - _at(r["created_at"])).total_seconds())} for r in runs]} | ({"calls": "not kept any more: the pool forgets a call after 7 days"} if not calls and runs and now - _at(runs[0]["created_at"]) > POOL_KEEPS else {
            "gpu_holds": len(holds), "gpu_held_sec": round(sum(holds.values(), timedelta()).total_seconds()), "calls": len(seconds),
            "call_sec": round(sum(seconds)), "longest_call_sec": round(seconds[-1], 1) if seconds else None})


def check(fetch: Fetch, day: date, now: Optional[datetime] = None) -> dict[str, Any]:
    now = now or datetime.now().astimezone()
    found = fetch(NIGHT_SQL.format(day=day))
    night = found[0] if found else None
    tables = Tables([ChatThreadV1.model_validate(r) for r in fetch(THREADS_SQL)], [ThreadMoveV1.model_validate(r) for r in fetch(MOVES_SQL)],
                    [ThreadTellingV1.model_validate(r) for r in fetch(TELLINGS_SQL)])
    out: dict[str, Any] = {"day": day.isoformat(), "night": None}
    if night:
        out["night"] = {k: night[k] for k in ("outcome", "turns_read", "turns_skipped", "moves_added", "joins", "joins_doubted", "told", "waiting", "untold", "model")}
        out["night"] |= {"finished_at": str(night["finished_at"]), "refused": dict(Counter(_code(d["reason"]) for d in night["refused"]))}
    runs = fetch(RUNS_SQL.format(day=day))
    out["run"] = run_figures(runs, fetch(CALLS_SQL.format(day=day)), now)
    out["cuts"] = {"tellings_of_this_night_that_say_a_cut_cause": night_figures(tables, {r["run_id"] for r in runs}), **cut_figures(tables, now)}
    out["recall"] = recall_figures(tables, fetch(RECALL_SQL.format(since=_at(night["finished_at"]).isoformat())) if night else [])
    events, read = len(fetch(EXPERIENCE_SQL.format(day=day))), bool(night and night["outcome"] in ("done", "partly_read") and night["turns_read"])
    out["experience"] = {"rows": events, "a_message_was_read": read}
    failed = ["no_row_for_the_day"] if not night else []
    failed += ["the_night_did_not_finish"] if night and night["outcome"] in ("failed", "not_run") else []
    failed += [k for k in ("tellings_of_this_night_that_say_a_cut_cause", "shown_tellings_that_say_a_cut_cause", "titles_that_say_a_cut_cause") if out["cuts"][k]]
    failed += ["recall_showed_a_cut_cause"] if out["recall"]["shown_that_say_a_cut_cause"] else []
    failed += ["what_recall_showed_could_not_be_found_again"] if out["recall"]["could_not_be_found_again"] else []
    failed += ["an_experience_of_a_night_that_read_nothing"] if events and not read else []
    # The timeline is read every few minutes, so a night that ended just now has none yet.
    failed += ["no_experience_an_hour_after_the_night"] if read and not events and now - _at(night["finished_at"]) > timedelta(hours=1) else []
    return out | {"failed": failed, "look_at": out["cuts"]["shown_tellings_of_other_threads_that_name_both_parts"]}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("day", type=date.fromisoformat)
    args = parser.parse_args(argv)
    try:
        result = check(host_fetch(), args.day)
    except Exception as exc:      # its message can quote a row
        print(f"could not be read: {type(exc).__name__}", file=sys.stderr)
        return 2
    print(json.dumps(result, indent=1))
    return 1 if result["failed"] else 3 if result["look_at"] else 0


if __name__ == "__main__":
    sys.exit(main())
