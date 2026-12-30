"""`dig values [<days>]`: what Prime named after a choice, or none (orion/prime/values.py). Read-only, through ReadOnlyPsql.

A value named afterwards is a reading of the choice, and no proof of its cause. The share of "none" and the spread over the ids are here so that a
value named to look good can be seen: one id in more than half of the named rows reads as a habit, not as a value.
"""
from __future__ import annotations

import json
from collections import Counter
from datetime import datetime, timezone
from typing import Any, Protocol

DEFAULT_DAYS, MAX_DAYS = 30, 365
NEWEST_SHOWN, NEWEST_READ = 5, 200
ENOUGH_NAMED = 10       # below this many named rows, a share says nothing
GRANT_HINT = ("services/orion-sql-db/manual_migration_prime_choice_value_v1.sql, then "
              "scripts/sql/2026-12-30_grant_orion_readonly_prime_choice_value.sql")
CAUSE = "A value named afterwards is a reading of the choice, and no proof of its cause."
SHOWN = ("No thought is shown these rows. What you write about them yourself can still reach one: what a take-on found is told to the next thought.")


class ValuesError(RuntimeError):
    pass


class PsqlRunner(Protocol):
    def run(self, sql: str, flags: list[str]) -> tuple[str, int]: ...


def _window(days: int) -> str:
    return f"FROM prime_choice_value WHERE thought_at > now() - interval '{int(days)} days'"


def counts_sql(days: int) -> str:
    return (f"SELECT row_to_json(t) FROM (SELECT status, value_id, text_version, count(*) AS n, min(thought_at) AS first_at, "
            f"max(thought_at) AS last_at {_window(days)} GROUP BY status, value_id, text_version) t")


def newest_sql(days: int) -> str:
    return (f"SELECT row_to_json(t) FROM (SELECT thought_id, thought_at, status, value_id, why, chose, text_version, reason {_window(days)} "
            f"ORDER BY thought_at DESC, thought_id LIMIT {NEWEST_READ}) t")


def read(runner: PsqlRunner, sql: str) -> list[dict[str, Any]]:
    """row_to_json lines. Whatever can not be read is said to be unread, never an empty list."""
    out, code = runner.run(sql, ["-q", "-At"])
    said = " ".join(out.split())[:240]
    if code != 0:
        hint = f" (the table or its read grant is not in place yet: {GRANT_HINT})" if "permission denied" in out or "does not exist" in out else ""
        raise ValuesError(f"UNREAD, which does not mean there were none: {said or f'psql exit {code}'}{hint}")
    rows = []
    for line in filter(None, (ln.strip() for ln in out.splitlines())):
        try:
            row = json.loads(line)
        except ValueError:
            row = None
        if not isinstance(row, dict):
            raise ValuesError(f"UNREAD, which does not mean there were none: psql answered {said[:120]!r}")
        rows.append(row)
    return rows


def _at(value: Any) -> str:
    try:
        return datetime.fromisoformat(str(value)).astimezone(timezone.utc).strftime("%Y-%m-%d %H:%M")
    except ValueError:
        return str(value)


def _by_id(named: Counter) -> list[tuple[str, int]]:
    return sorted(named.items(), key=lambda kv: (-kv[1], kv[0][:1] != "D", int(kv[0][1:]) if kv[0][1:].isdigit() else 0))


def habit_line(named: Counter) -> str:
    total = sum(named.values())
    if total < ENOUGH_NAMED:
        return f"Too few to tell a habit from a value: {total} named, and {ENOUGH_NAMED} are needed."
    top, n = _by_id(named)[0]
    if 2 * n > total:
        return f"{top} has {n} of the {total} named rows, more than half. That reads as a habit, not as a value."
    return f"No id has more than half of the {total} named rows (the most is {top}, {n})."


def render(counts: list[dict[str, Any]], newest: list[dict[str, Any]], days: int) -> list[str]:
    if not counts:
        return [f"No thought that chose something left a row in the last {days} day(s). The table was read. orion-mind writes one for each such thought "
                "while PRIME_VALUES_ENABLED is true.", CAUSE]
    status: Counter = Counter()
    named: Counter = Counter()
    texts: dict[str, list[dict[str, Any]]] = {}
    for c in counts:
        status[c["status"]] += int(c["n"])
        if c["status"] == "named":
            named[str(c["value_id"])] += int(c["n"])
        if c.get("text_version"):
            texts.setdefault(str(c["text_version"]), []).append(c)
    answered = status["named"] + status["none"]
    share = f"{status['none']} of {answered} answers ({100 * status['none'] / answered:.0f}%)" if answered else "there is no answer yet"
    lines = [f"What was named after a choice, last {days} day(s): {sum(status.values())} row(s), one for each thought that chose something.", CAUSE, SHOWN,
             f"named: {status['named']}   none: {share}   unreadable: {status['unreadable']}   no answer: {status['no_answer']}",
             "by id: " + (", ".join(f"{i} {n}" for i, n in _by_id(named)) or "none was named"), habit_line(named)]
    for version, rows in sorted(texts.items(), key=lambda kv: max(str(r["last_at"]) for r in kv[1]), reverse=True):
        lines.append(f"text version {version[:12]}: {sum(int(r['n']) for r in rows)} row(s), {_at(min(str(r['first_at']) for r in rows))} to "
                     f"{_at(max(str(r['last_at']) for r in rows))} UTC")
    lines.append("The newest:")
    for r in newest[:NEWEST_SHOWN]:
        said = f"{r['value_id']}: {r['why']}" if r["status"] == "named" else (
            "none" + (f": {r['why']}" if r.get("why") else "") if r["status"] == "none" else f"{str(r['status']).replace('_', ' ')}: {r.get('reason')}")
        lines += [f"  {_at(r['thought_at'])} thought {r['thought_id']} chose {_short(r['chose'], 120)}", f"    {_short(said, 280)}"]
    return lines


def _short(text: Any, limit: int) -> str:
    said = " ".join(str(text or "").split())
    return said if len(said) <= limit else said[:limit - 1].rstrip() + "…"
