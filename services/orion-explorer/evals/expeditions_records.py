"""What the paper trial of the expeditions may read: records dated before a bet was placed, built by code (no model, read only).

Three kinds, each with a label that says kind, date and names, and never what the record says:

* ``measure``: the bet's own SQL over an earlier window. Every time in it is moved back, and every table is cut off, so no row from after the bet can count.
* ``days``: rows a day in a table the SQL reads, for the 14 days before the bet.
* ``newest``: the five newest rows of that table before the bet.

A leak is any row, or any later change of a row, from after the bet was placed. So a table is used only when that can be ruled out:

* ``TABLES`` names, for each table, the time that dates a row and every other time that is stamped when the row is stored or changed. A row counts only if all
  of them are at or before the bet.
* A table whose rows are changed with no stamp, or that has no time, is in ``LEFT_OUT``, and so is every record that would need it.
* If more than 2% of a window's rows had to be dropped, the window's number would be wrong. The record is then left out, and not shown short.
* Old rows of the tables in ``PRUNED`` are deleted. A window that starts before the oldest row left is left out. In every other table nothing was deleted, so an
  early window with no rows is what it was then, and the record says when the table was still empty.

``check_never_changed`` holds these lists against the database's own count of updates and deletes (counting since 2026-11-24, before the first bet).
"""

from __future__ import annotations

import json
import re
import subprocess
from dataclasses import asdict, dataclass
from datetime import datetime, timedelta, timezone
from typing import Any, Callable, Optional

from scripts.orion_sql_read import CONTAINER, DATABASE, ROLE, check

WINDOWS, DAYS, NEWEST, RECORDS_MAX = 6, 14, 5, 12
LATE_MAX = 0.02
ROW_WORDS = 240
UTC = timezone.utc

# table: (the time that dates a row, the other times stamped when it is stored or changed)
TABLES: dict[str, tuple[str, tuple[str, ...]]] = {
    "act_downstream_use": ("started_at", ("refreshed_at",)),
    "attention_loop_outcome": ("created_at", ("enqueued_at",)),
    "attention_salience_trace": ("created_at", ("enqueued_at",)),
    "body_change_review_event": ("created_at", ("updated_at", "written_at")),
    "bus_traffic_rollup_5m": ("bucket_start", ("bucket_end",)),
    "dreams": ("created_at", ()),
    "durable_resource_events": ("generated_at", ("published_at",)),
    "embodied_body_event": ("observed_at", ("received_at", "stored_at")),
    "endogenous_outreach_decisions": ("decided_at", ("created_at",)),
    "episode_memory": ("created_at", ("updated_at",)),
    "explore_talk_tick_log": ("decided_at", ("created_at",)),
    "field_dominance_run": ("started_at", ("ended_at",)),
    "field_goal_episode": ("first_ts", ("updated_at",)),
    "gpu_pool_events": ("created_at", ("generated_at",)),
    "hardware_watch_incident": ("opened_at", ("updated_at",)),
    "home_cooling_sample": ("ts", ()),
    "link_candidate": ("proposed_at", ("checked_at",)),
    "llm_call_usage": ("recorded_at", ("created_at",)),
    "memory_crystallizations": ("created_at", ("updated_at",)),
    "notify_requests": ("created_at", ("attention_acked_at", "attention_escalated_at", "message_first_seen_at", "message_opened_at", "message_dismissed_at",
                                       "message_escalated_at")),
    "orion_biometrics_cluster": ("observed_at", ("created_at",)),
    "orion_biometrics_summary": ("timestamp", ()),
    "orion_host_reach_census": ("created_at", ("run_at",)),
    "orion_metacog": ("timestamp", ()),
    "orion_read_grant_applied": ("applied_at", ()),
    "orion_want_touch": ("touched_at", ("written_at",)),
    "person": ("created_at", ("updated_at",)),
    "personality_choice": ("occurred_at", ("created_at",)),
    "personality_evidence": ("occurred_at", ("created_at",)),
    "physiology_need_relief": ("computed_at", ()),
    "physiology_state": ("generated_at", ("created_at",)),
    "prediction_exceedance": ("issued_at", ("scored_at",)),
    "prime_agenda_item": ("opened_at", ("closed_at", "stored_at")),
    "reverie_question": ("created_at", ("routed_at", "outcome_at")),
    "substrate_attention_broadcast_log": ("generated_at", ("created_at",)),
    "substrate_attention_frames": ("generated_at", ("created_at",)),
    "substrate_attention_self_model": ("generated_at", ("created_at",)),
    "substrate_durable_run_state": ("created_at", ("generated_at",)),
    "substrate_endogenous_curiosity_candidates": ("generated_at", ("created_at",)),
    "substrate_node_signal_history": ("observed_at", ("recorded_at",)),
    "substrate_reverie_chain": ("created_at", ("stored_at",)),
    "substrate_reverie_thought": ("created_at", ("stored_at", "expectation_scored_at")),
    "temporal_self_arc": ("began_at", ("ended_at", "updated_at")),
    "understanding_version": ("created_at", ("stored_at",)),
    "vision_percept_expectation": ("emitted_at", ("scored_at",)),
    "vision_scene_inventory": ("observed_at", ("created_at",)),
    "want_ledger": ("decided_at", ("created_at",)),
    "work_chain": ("opened_at", ("closed_at",)),
}
CHANGED = {t for t, (_, more) in TABLES.items() if {"updated_at", "refreshed_at", "scored_at", "checked_at", "closed_at", "published_at", "routed_at",
                                                    "attention_acked_at", "expectation_scored_at"} & set(more)}
PRUNED = {"attention_salience_trace", "body_change_review_event", "gpu_pool_events", "orion_biometrics_cluster", "substrate_attention_broadcast_log",
          "substrate_attention_frames", "substrate_attention_self_model", "substrate_durable_run_state", "substrate_endogenous_curiosity_candidates",
          "substrate_node_signal_history"}
LEFT_OUT = {
    "chat_history_log": "rows change with no stamp", "cognition_traces": "rows change with no stamp", "vision_events": "rows change with no stamp",
    "vision_motion_story": "rows change with no stamp", "vision_individual": "rows change with no stamp", "world_pulse_read_seed": "no time on a row",
    "vision_individual_pair_verdict": "only read together with vision_individual", "dream_replay_item": "no time on a row",
    "pg_stat_user_tables": "holds the present only", "views": "holds the present only",
    "substrate_attention_schema": "a bet may not read it", "self_concept_history": "a bet may not read it", "temporal_self_event": "a bet may not read it",
    "dream_cycle": "Orion's read login can not read it",
}

_STRING = re.compile(r"'(?:[^']|'')*'")
_ISO = re.compile(r"'(\d{4}-\d\d-\d\d(?:[T ]\d\d:\d\d(?::\d\d(?:\.\d+)?)?(?:Z|[+-]\d\d(?::?\d\d)?)?)?)'")
_EPOCH = re.compile(r"\b(1[78]\d{8})\b")
_MADE = re.compile(r"make_timestamp\(\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)\s*\)", re.I)
_SPAN = re.compile(r"interval\s+'(\d+)\s*(minute|hour|day|week)s?'", re.I)
_MADE_SPAN = re.compile(r"make_interval\(\s*(minute|hour|day|week)s\s*=>\s*(\d+)\s*\)", re.I)


class NoRecord(ValueError):
    """This record can not be had without risk of a leak, and why."""


@dataclass
class Record:
    kind: str                   # measure | days | newest
    label: str                  # what a guess may see
    words: str                  # what is seen once it is opened
    value: Optional[float]      # of a measure
    until: str


def read_sql(sql: str) -> list[dict[str, Any]]:
    """Orion's own read login, in a session that can not write."""
    query = f"SELECT coalesce(json_agg(x), '[]'::json) FROM ({check(sql)}) x"
    got = subprocess.run(["docker", "exec", "-i", "-e", "PGOPTIONS=-c default_transaction_read_only=on -c statement_timeout=60000", CONTAINER, "psql", "-X", "-q",
                          "-v", "ON_ERROR_STOP=1", "-U", ROLE, "-d", DATABASE, "-At", "-c", query], capture_output=True, text=True, timeout=120, check=False)
    if got.returncode:
        raise NoRecord(f"the read failed: {got.stderr.strip().splitlines()[0][:120] if got.stderr.strip() else 'no reason'}")
    return json.loads(got.stdout)


def _t(at: datetime) -> str:
    return at.astimezone(UTC).isoformat(timespec="microseconds")


def _parse(text: str) -> datetime:
    text = re.sub(r"([+-]\d\d)$", r"\1:00", text.replace("Z", "+00:00"))
    at = datetime.fromisoformat(text)
    return at if at.tzinfo else at.replace(tzinfo=UTC)


def tables_in(sql: str) -> list[str]:
    bare = _STRING.sub("''", sql)
    named = re.findall(r"[a-z_][a-z0-9_]*", bare.lower())
    if "relname" in named:      # a table's counters: the table is named in a string
        named += [s.strip("'") for s in _STRING.findall(sql)]
    return [t for t in dict.fromkeys(named) if t in TABLES or t in LEFT_OUT]


def moved(sql: str, by: timedelta, now: datetime) -> str:
    """The SQL with ``now()`` at ``now`` and every written time moved back by ``by``."""
    sql = _MADE.sub(lambda m: f"'{datetime(*map(int, m.groups())).isoformat()}'", sql)
    sql = _ISO.sub(lambda m: f"'{_t(_parse(m.group(1)) - by)}'", sql)
    sql = _EPOCH.sub(lambda m: str(int(m.group(1)) - int(by.total_seconds())), sql)
    return re.sub(r"\bnow\(\)", f"'{_t(now)}'::timestamptz", sql, flags=re.I)


def span(sql: str, deadline: datetime) -> Optional[timedelta]:
    """How far back from the deadline the SQL looks, or None when it counts everything."""
    unit = {"minute": 60, "hour": 3600, "day": 86400, "week": 604800}
    made = [datetime(*map(int, m.groups()), tzinfo=UTC) for m in _MADE.finditer(sql)]
    starts = made + [_parse(m.group(1)) for m in _ISO.finditer(sql)] + [datetime.fromtimestamp(int(m.group(1)), UTC) for m in _EPOCH.finditer(sql)]
    back = [deadline - s for s in starts] + [timedelta(seconds=int(n) * unit[u.lower()]) for n, u in _SPAN.findall(sql)]
    back += [timedelta(seconds=int(n) * unit[u.lower()]) for u, n in _MADE_SPAN.findall(sql)]
    return max(back) if back else None


def _col(col: str) -> str:
    return '"timestamp"::timestamptz' if col == "timestamp" else col


def dated(table: str, until: datetime, placed: datetime) -> str:
    """Rows of the table that were there, as they are now, when the bet was placed, up to ``until``."""
    main, more = TABLES[table]
    kept = [f"{_col(main)} <= '{_t(until)}'::timestamptz"] + [f"({c} IS NULL OR {c} <= '{_t(placed)}'::timestamptz)" for c in more]
    return " AND ".join(kept)


def cut(sql: str, until: datetime, placed: datetime) -> str:
    """The SQL over tables that end at ``until``: each one is replaced by a WITH query of the same name."""
    parts = []
    for t in tables_in(sql):
        if t in LEFT_OUT:
            raise NoRecord(f"{t}: {LEFT_OUT[t]}")
        name = re.compile(rf"\b((?:public|orion_scope)\.)?{t}\b(?!\s*\()", re.I)
        first = next(m for m in name.finditer(_STRING.sub(lambda m: " " * len(m.group(0)), sql)))
        parts.append(f"{t} AS (SELECT * FROM {first.group(1) or ''}{t} WHERE {dated(t, until, placed)})")
        sql = re.sub(rf"\b(?:public|orion_scope)\.{t}\b", t, sql, flags=re.I)
    if not parts:
        raise NoRecord("it reads no dated table")
    rest = re.sub(r"^\s*with\b", ",", sql, flags=re.I) if re.match(r"\s*with\b", sql, re.I) else sql
    return "WITH " + ", ".join(parts) + " " + rest


def _source(table: str, sql: str) -> str:
    m = re.search(rf"\b(public|orion_scope)\.{table}\b", sql, re.I)
    return f"{m.group(1)}.{table}" if m else table


def _whole(table: str, source: str, start: datetime, until: datetime, placed: datetime, read: Callable[[str], list[dict]]) -> datetime:
    """The window is all there: no row of it was deleted, and few were stored or changed after the bet. Gives the time of the oldest row."""
    main = _col(TABLES[table][0])
    got = read(f"SELECT (SELECT min({main}) FROM {source}) AS oldest, count(*) AS n, count(*) FILTER (WHERE NOT ({dated(table, until, placed)})) AS late "
               f"FROM {source} WHERE {main} > '{_t(start)}'::timestamptz AND {main} <= '{_t(until)}'::timestamptz")[0]
    if got["oldest"] is None:
        raise NoRecord(f"{table}: it is empty today")
    oldest = _parse(got["oldest"].replace(" ", "T"))
    if table in PRUNED and oldest > start:
        raise NoRecord(f"{table}: its old rows were deleted")
    if got["late"] > LATE_MAX * got["n"]:
        raise NoRecord(f"{table}: too many rows were stored or changed after the bet")
    return oldest


def _when(at: datetime) -> str:
    return at.astimezone(UTC).strftime("%Y-%m-%d %H:%M UTC")


def measure(bet: dict[str, Any], back: int, read: Callable[[str], list[dict]] = read_sql) -> Record:
    placed, deadline, sql = bet["placed_at"], bet["deadline"], bet["observable"]
    by = (deadline - placed) * back
    until = deadline - by
    if until > placed:
        raise NoRecord("the window ends after the bet")
    query = cut(moved(sql, by, until), until, placed)
    look = span(sql, deadline)
    empty = False
    for t in tables_in(sql):
        # Without a time in it the SQL counts every row, so every row matters.
        oldest = _whole(t, _source(t, sql), until - look if look else datetime(2000, 1, 1, tzinfo=UTC), until, placed, read)
        if oldest > until:
            if back > 1:
                raise NoRecord(f"{t}: it had no rows yet")
            empty = True
    rows = read(f"SELECT * FROM ({query}) AS observable LIMIT 2")
    if len(rows) != 1 or len(rows[0]) != 1:
        raise NoRecord("it is not one number")
    value = next(iter(rows[0].values()))
    value = None if value is None else float(value)
    label = f"The same number the question asks for, counted up to {_when(until)}" + ("" if look is None else " (its times moved back to match)")
    said = f"{label}: " + ("no value" if value is None else f"{value:.10g}") + (" (the table held no rows)" if empty else "")
    return Record("measure", label, said, value, _t(until))


def days(table: str, bet: dict[str, Any], read: Callable[[str], list[dict]] = read_sql) -> Record:
    placed, source, main = bet["placed_at"], _source(table, bet["observable"]), _col(TABLES[table][0])
    start = (placed - timedelta(days=DAYS)).replace(hour=0, minute=0, second=0, microsecond=0)
    _whole(table, source, start, placed, placed, read)
    rows = read(f"SELECT ({main})::date AS day, count(*) AS n FROM {source} WHERE {main} >= '{_t(start)}'::timestamptz AND {dated(table, placed, placed)} "
                "GROUP BY 1 ORDER BY 1")
    got = {r["day"]: r["n"] for r in rows}
    label = f"Rows stored each day in the table {table}, {start:%Y-%m-%d} to {_when(placed)}"
    lines = [f"{d:%Y-%m-%d}: {got.get(f'{d:%Y-%m-%d}', 0)} rows" for d in (start + timedelta(days=i) for i in range((placed.date() - start.date()).days + 1))]
    return Record("days", label, "\n".join([label, *lines]) + " (up to the bet)", None, _t(placed))


def newest(table: str, bet: dict[str, Any], read: Callable[[str], list[dict]] = read_sql) -> Record:
    placed, source, main = bet["placed_at"], _source(table, bet["observable"]), _col(TABLES[table][0])
    rows = read(f"SELECT left(row_to_json(t)::text, {ROW_WORDS}) AS words, {main} AS at FROM {source} t WHERE {dated(table, placed, placed)} "
                f"ORDER BY {main} DESC LIMIT {NEWEST}")
    if not rows:
        raise NoRecord(f"{table}: no row before the bet is left")
    gone = read(f"SELECT count(*) AS n FROM {source} WHERE {main} >= '{_t(_parse(str(rows[-1]['at']).replace(' ', 'T')))}'::timestamptz AND {main} <= "
                f"'{_t(placed)}'::timestamptz AND NOT ({dated(table, placed, placed)})")[0]["n"]
    if gone:        # the list would look older than the table was
        raise NoRecord(f"{table}: some of its newest rows were changed after the bet")
    label = f"The {len(rows)} newest rows of the table {table} before {_when(placed)}"
    return Record("newest", label, "\n".join([label, *(r["words"] for r in rows)]), None, _t(placed))


def records_for(bet: dict[str, Any], read: Callable[[str], list[dict]] = read_sql) -> tuple[list[Record], list[str]]:
    """(the records, why others are not there). In a fixed order: measures from the newest back, then the tables."""
    out, missing = [], []

    def take(what: str, build: Callable[[], Record]) -> None:
        try:
            out.append(build())
        except (NoRecord, subprocess.TimeoutExpired) as exc:
            missing.append(f"{what}: {exc}"[:200])

    for back in range(1, WINDOWS + 1):
        take(f"measure {back}", lambda: measure(bet, back, read))
    for t in [t for t in tables_in(bet["observable"]) if t in TABLES][:3]:
        take(f"days {t}", lambda: days(t, bet, read))
        take(f"newest {t}", lambda: newest(t, bet, read))
    missing += [f"{t}: {LEFT_OUT[t]}" for t in tables_in(bet["observable"]) if t in LEFT_OUT]
    return out[:RECORDS_MAX], missing


def leaks(bet: dict[str, Any], records: list[Record]) -> list[str]:
    """Signs that a record holds the bet itself: its run id, or 8 words in a row of its "why"."""
    why = re.findall(r"\w+", str(bet.get("why") or "").lower())
    runs = {" ".join(why[i:i + 8]) for i in range(len(why) - 7)}
    out = []
    for n, r in enumerate(records, 1):
        said = " ".join(re.findall(r"\w+", r.words.lower()))
        if bet["run_id"] in said:
            out.append(f"R{n} holds the run id")
        if any(x in said for x in runs):
            out.append(f"R{n} quotes the why")
        if r.until > _t(bet["placed_at"]):
            out.append(f"R{n} is dated after the bet")
    return out


def check_never_changed(read: Callable[[str], list[dict]] = read_sql) -> list[str]:
    """Tables this file treats as never changed or never pruned, and that the database says otherwise of."""
    got = read("SELECT relname, n_tup_upd, n_tup_del FROM pg_stat_user_tables WHERE relname IN (" + ",".join(f"'{t}'" for t in sorted(TABLES)) + ")")
    return [f"{r['relname']}: {r['n_tup_upd']} updates" for r in got if r["n_tup_upd"] and r["relname"] not in CHANGED] + [
        f"{r['relname']}: {r['n_tup_del']} deletes" for r in got if r["n_tup_del"] and r["relname"] not in PRUNED]


def as_dict(r: Record) -> dict[str, Any]:
    return asdict(r)
