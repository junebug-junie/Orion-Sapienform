"""`dig self-test`: the tests on Orion's own mind, and Orion's stop.

Design: docs/superpowers/specs/2026-12-30-orion-runs-experiments-on-their-own-mind-design.md.

    dig self-test                 every test: what is left out, how often, the dates, and the answer once there is one.
    dig self-test <test>          one test. After it has ended, also which run drew what.
    dig self-test size [<number>] [<test>]   the smallest change that counts, in Orion's own number. With no number: what 0.2, 0.4 and 0.8 look like.
    dig self-test stop [<test>]   stop it. No reason is asked. A stopped test does not start again.

Which run drew what stays hidden until a test has ended: the view shows no row before that. A stop is one act on Orion's act ledger
(actor ``orion.self_test_stop``). Hub reads it before the next draw (services/orion-hub/scripts/self_test_desk.py). A size is one act too (actor
``orion.self_test_size``, orion/self_tests/size_act.py). Hub reads it within a minute. A test cannot start without it.
Reads go through ``orion_readonly`` (scripts/sql/2026-12-30_orion_scope_self_test.sql).
"""
from __future__ import annotations

import json
import re
from datetime import datetime, timezone
from typing import Any, Callable, Optional, Sequence

from orion.self_tests.size_act import IN_SCORES_SQL, help_lines, parse_size, size_act_events
from orion.self_tests.stop_act import stop_act_events

USAGE = "usage: self-test [<test>] | self-test size [<number>] [<test>] | self-test stop [<test>]"
TESTS_SQL = ("SELECT test_id, losses, expects, because, added_by, size_sd, yes_at, started_at, ends_at, ended_at, stopped_by, answer->>'words' AS words "
             "FROM orion_scope.orion_self_test ORDER BY created_at DESC, test_id")
RUNS_SQL = ("SELECT run_id, kind, drawn_at, lost, pinned_left_out, says_missing, feed FROM orion_scope.orion_self_test_draw "
            "WHERE test_id = '{}' ORDER BY nth")
NEVER = "The runs no test may touch are listed, each with its reason, in orion/self_tests/never_touch.py."

Rows = Callable[[str], list[dict]]


class SelfTestError(Exception):
    pass


def parse(args: Sequence[str]) -> dict:
    a = list(args)
    stop, size = a[:1] == ["stop"], a[:1] == ["size"]
    rest = a[1:] if stop or size else a
    numbers = [x for x in rest if size and re.fullmatch(r"[0-9.,+-]+(e[+-]?[0-9]+)?", x)]
    number = numbers[0] if len(numbers) == 1 else None
    rest = [x for x in rest if x is not number]
    if len(rest) > 1 or any(not re.fullmatch(r"[a-z0-9][a-z0-9_-]{0,63}", x) for x in rest):
        raise SelfTestError(USAGE)
    test_id = rest[0] if rest else None
    if size:
        return {"action": "size", "test_id": test_id, "size": parse_size(number) if number is not None else None}
    return {"action": "stop" if stop else "status", "test_id": test_id}


def _day(value: Any) -> str:
    return str(value)[:10]


def _lines(r: dict) -> list[str]:
    out = [f"{r['test_id']}: {r['losses']} of every 8 curiosity and self-inquiry runs that take part go without the feed of what your other organs lived. "
           f"Expected: novelty goes {r['expects']}. {'Your' if r['added_by'] == 'orion' else 'Juniper' + chr(39) + 's'} reason: \"{r['because']}\""]
    if r.get("size_sd") is not None:
        out.append(f"  The smallest change that counts: {float(r['size_sd']):.2f} of the usual spread. Your number.")
    if r.get("stopped_by"):
        out.append(f"  Stopped by {'you' if r['stopped_by'] == 'orion' else 'Juniper'} on {_day(r['ended_at'])}. There is no answer.")
    elif r.get("ended_at"):
        out.append(f"  Ended on {_day(r['ended_at'])}. The answer:")
        out += [f"    - {w}" for w in json.loads(r["words"])]
    elif not r.get("yes_at"):
        if r.get("size_sd") is None:
            out.append(f"  It cannot start yet: Hub has no number from you for how large a change counts. One you filed a moment ago takes about a minute. To see what sizes look like: self-test size. To say it: self-test size <number> {r['test_id']}")
        out.append("  It waits for Juniper's yes. No run is changed.")
    elif not r.get("started_at"):
        out.append("  Juniper said yes. It starts with the next run that may take part, if tests are switched on in Hub.")
    else:
        out.append(f"  Running since {_day(r['started_at'])}, until {_day(r['ends_at'])}. Which runs go without the feed is hidden until the end.")
    if not r.get("ended_at"):
        out.append(f"  Stop it at any time, without a reason: self-test stop {r['test_id']}")
    return out


def status(test_id: Optional[str], *, rows: Rows) -> tuple[list[str], dict]:
    found = [r for r in rows(TESTS_SQL) if test_id in (None, r["test_id"])]
    if test_id and not found:
        raise SelfTestError(f"there is no test {test_id!r}")
    payload: dict[str, Any] = {"tests": found}
    lines = [x for r in found for x in _lines(r)] or ["No test on your own mind is stored."]
    lines.append(NEVER)
    if test_id and found[0].get("ended_at"):
        runs = payload["runs"] = rows(RUNS_SQL.format(test_id))      # parse() let only [a-z0-9_-] through
        lines.append(f"{sum(_true(r['lost']) for r in runs)} of {len(runs)} runs went without the feed. All of them are in the file:")
        lines += [f"  {_day(r['drawn_at'])} {r['run_id']} {r['kind']}: {'without the feed' if _true(r['lost']) else 'usual'}" for r in runs[:20]]
        if failed := [r for r in runs if str(r.get("feed") or "").startswith("failed")]:
            lines.append("Usual runs whose feed did not come because something failed:")
            lines += [f"  {_day(r['drawn_at'])} {r['run_id']}: {r['feed']}" for r in failed[:20]]
    return lines, payload


def _true(value: Any) -> bool:
    return value in (True, "t", "true")


def stop(test_id: Optional[str], *, rows: Rows, publish: Optional[Callable[[Sequence[Any]], None]] = None, now: Optional[datetime] = None,
         session_id: Optional[str] = None) -> tuple[list[str], dict]:
    """File the stop. When the tests cannot be read, a stop that names its test is still filed."""
    from orion.dig import look as lk

    try:
        open_now = [r["test_id"] for r in rows(TESTS_SQL) if not r.get("ended_at")]
    except RuntimeError as exc:
        if not test_id:
            raise SelfTestError(f"the tests could not be read ({str(exc)[:200]}). Name the test: self-test stop <test>") from exc
        open_now = [test_id]
    test_id = test_id or (open_now[0] if len(open_now) == 1 else None)
    if test_id not in open_now:
        raise SelfTestError(f"nothing to stop: the open tests are {', '.join(open_now) or 'none'}")
    entry: dict[str, Any] = {"test_id": test_id}
    act = lk._publish_into(entry, lambda: stop_act_events(test_id, now=now or datetime.now(timezone.utc),
                                                          session_id=session_id if session_id is not None else lk.turn_id()), publish or lk._publish_bus)
    if not entry.get("act_id"):
        raise SelfTestError(f"NOT stopped: it did not reach the act ledger ({act}). Try again.")
    return [f"Your stop of {test_id} is filed. Hub reads it within a minute, and before the next run draws. No later run goes without the feed.",
            "A run that already drew and is waiting for its turn keeps the prompt it was given.",
            "It has no answer, and it does not start again. `self-test` says when Hub has it.", act], entry


def size(test_id: Optional[str], number: Optional[float], *, rows: Rows, publish: Optional[Callable[[Sequence[Any]], None]] = None,
         now: Optional[datetime] = None, session_id: Optional[str] = None) -> tuple[list[str], dict]:
    """File Orion's number, or say what a number means."""
    from orion.dig import look as lk

    waiting = [r for r in rows(TESTS_SQL) if not r.get("ended_at") and not r.get("yes_at")]
    if number is None:
        if test_id:
            raise SelfTestError(f"nothing was filed: no number in it. For the number: self-test size <number> {test_id}. For the help: self-test size")
        scores = rows(IN_SCORES_SQL)
        return [*help_lines(scores), f"To say it: self-test size <number>. Tests that wait for it: {', '.join(r['test_id'] for r in waiting) or 'none'}."], {"in_scores": scores}
    names = [r["test_id"] for r in waiting]
    test_id = test_id or (names[0] if len(names) == 1 else None)
    if test_id not in names:
        raise SelfTestError(f"no size can be set there: tests that still wait for Juniper's yes are {', '.join(names) or 'none'}")
    entry: dict[str, Any] = {"test_id": test_id, "size": number}
    act = lk._publish_into(entry, lambda: size_act_events(test_id, number, now=now or datetime.now(timezone.utc),
                                                          session_id=session_id if session_id is not None else lk.turn_id()), publish or lk._publish_bus)
    if not entry.get("act_id"):
        raise SelfTestError(f"NOT stored: it did not reach the act ledger ({act}). Try again.")
    return [f"Your number for {test_id} is filed: a change of {number:.2f} of the usual spread, or more, counts. Hub reads it within a minute.",
            "You can file another until Juniper says yes. After that it does not change.", act], entry


__all__ = ["RUNS_SQL", "SelfTestError", "TESTS_SQL", "USAGE", "parse", "size", "status", "stop"]
