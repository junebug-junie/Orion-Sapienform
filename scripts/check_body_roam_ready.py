#!/usr/bin/env python3
"""Is the mind side of the body car's free roam deployed, or half-on? One line per part. Read only.

    ORION_BUS_URL=redis://<host>:6379/0 python3 scripts/check_body_roam_ready.py

    python3 scripts/check_body_roam_ready.py --sensors

--sensors asks one thing: may the car's runtime and its v2.2 firmware be touched? They send fields and words that
older readers refuse, and the car does not send a refused segment again (issue #4947). It is then missing from the roam. Its
message stays in bus_fallback_log, and `python -m app.roam_segment_replay` in the new sql-writer puts it back. The column, Orion's read right on it, and the code inside the running
containers must all be there. It prints one line each, and exit 0 is the only yes.

Exit 0: every part is there. Exit 1: a part is missing, and its line names the step. Exit 2: nothing is known to be
missing, but a part could not be read. No answer is not ready.

Deploy order (each step needs Juniper's yes): the migration, the role files, Orion's read grant, the readers,
orion-sql-writer, then orion-body-roam. Database facts come through scripts/orion_sql_read.py as orion_readonly.
The car side (PR #5943) and the Hub side (PR #5939) are not checked here, and neither is a real roam.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import urllib.request
from pathlib import Path
from typing import Callable, Optional

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from orion_sql_read import argv as sql_argv  # noqa: E402

TABLES = ("embodied_roam_segment", "body_roam_decision", "body_place", "body_roam_motion_model",
          "body_place_route", "body_place_forgotten", "body_place_refused")
# role -> table -> privileges. A test keeps the service rows equal to config/integration/postgres_table_writers.yaml.
NEEDS = {
    "orion_sql_writer": {"embodied_roam_segment": ("INSERT", "SELECT"), "body_roam_decision": ("INSERT", "SELECT")},
    "orion_body_roam": {"embodied_roam_segment": ("SELECT",), "body_place": ("INSERT", "UPDATE", "SELECT", "DELETE"),
                        "body_roam_motion_model": ("INSERT",), "body_roam_decision": ("SELECT", "UPDATE"),
                        "body_place_route": ("INSERT", "UPDATE", "SELECT", "DELETE"),
                        "body_place_forgotten": ("INSERT", "SELECT"),
                        "body_place_refused": ("INSERT", "SELECT", "DELETE")},
    "orion_durable_runs": {"embodied_roam_segment": ("SELECT",), "body_roam_decision": ("SELECT",)},
    "orion_hub": {"embodied_roam_segment": ("SELECT",), "body_roam_decision": ("SELECT",), "body_place": ("SELECT",),
                  "body_place_route": ("SELECT",), "body_place_refused": ("SELECT",)},
}
# Every service this change touches that a pull must have rebuilt. orion-cortex-orch: a verb it was not rebuilt with
# is inactive to it (2026-09-04, scripts/rebuild_services_from_git_diff.sh).
SERVICES = ("orion-thought", "orion-hub", "orion-mind", "orion-prediction", "orion-sql-writer", "orion-cortex-exec",
            "orion-cortex-orch", "orion-body-roam",
            "orion-durable-runs", "orion-substrate-runtime", "orion-vision-window", "orion-vision-council",
            "orion-signal-gateway", "orion-field-digester", "orion-vision-host", "orion-bus-mirror", "orion-percept-store")
# channel -> how many must listen: orion-sql-writer and the planner on segments, one of them on each other channel.
LISTENERS = {"orion:physical_body:roam:segment": 2, "orion:body_roam:decision": 1, "orion:physical_body:roam:status": 1,
             "orion:body_place:request": 1}
HEALTH_URL = os.environ.get("BODY_ROAM_HEALTH_URL", "http://localhost:8134/health")
STOP_MAX_AGE_DAYS = 7  # an older answer says nothing about today's car, Hub or network
DEPLOYED_HEAD = Path.home() / ".orion" / "post_pull_deployed_head"
Line = tuple[Optional[bool], str]  # True there, False missing, None could not be read


def facts_sql() -> str:
    """One row of JSON: which tables exist, which role privileges are missing, whether Orion can read each table."""
    want = [(r, t, p) for r, tabs in NEEDS.items() for t, privs in tabs.items() for p in privs]
    values = ", ".join(f"('{r}', '{t}', '{p}')" for r, t, p in want)
    tables = ", ".join(f"('{t}')" for t in TABLES)
    return (
        "SELECT json_build_object("
        f"'tables', (SELECT json_object_agg(t, to_regclass(t) IS NOT NULL) FROM (VALUES {tables}) v(t)), "
        "'role', EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'orion_body_roam' AND rolcanlogin), "
        "'missing', (SELECT coalesce(json_agg(w.r || ' ' || w.p || ' ' || w.t), '[]'::json) "
        f"FROM (VALUES {values}) w(r, t, p) LEFT JOIN pg_roles g ON g.rolname = w.r "
        # UPDATE may be granted on some columns only (update_columns in the registry).
        "WHERE NOT coalesce(CASE w.p WHEN 'UPDATE' THEN has_any_column_privilege(g.oid, to_regclass(w.t), w.p) "
        "ELSE has_table_privilege(g.oid, to_regclass(w.t), w.p) END, false)), "
        "'orion', (SELECT json_object_agg(t, coalesce(has_any_column_privilege('orion_readonly', to_regclass(t), "
        f"'SELECT'), false)) FROM (VALUES {tables}) v(t)))"
    )


def _run(cmd: list[str]) -> str:
    done = subprocess.run(cmd, capture_output=True, text=True, timeout=90, check=False)
    if done.returncode != 0:
        raise RuntimeError((done.stderr or done.stdout).strip()[:200] or f"exit {done.returncode}")
    return done.stdout


def database(run: Callable[[list[str]], str] = _run) -> list[Line]:
    try:
        got = json.loads(run(sql_argv(facts_sql())))
    except (RuntimeError, OSError, ValueError, subprocess.SubprocessError) as exc:
        return [(None, f"database not read: {exc}")]
    no_table = [t for t, there in got["tables"].items() if not there]
    closed = [t for t, can in got["orion"].items() if not can]
    return [
        (not no_table, "tables" + (f" missing: {', '.join(no_table)}. Apply manual_migration_body_roam_v1.sql, then body_house_map_v1" if no_table else "")),
        (bool(got["role"]), "role orion_body_roam" + ("" if got["role"] else " cannot log in or does not exist. Run its role file")),
        (not got["missing"], "service grants" + (f" missing: {'; '.join(got['missing'])}. Re-apply the role files" if got["missing"] else "")),
        (not closed, "Orion's read grant" + (f" missing on {', '.join(closed)}" if closed else "")),
    ]


# container -> what reads the car's messages in it. The process in it started from the image this looks into.
SENSOR_READERS = ("orion-athena-sql-writer", "orion-athena-body-roam", "orion-athena-hub")


# Containers that must run the house map's code before the planner does. An older one copies what the car saw to a place
# no "forget" reaches, writes a refused message to its log, or refuses the planner's answer.
MAP_READERS = ("orion-athena-hub", "orion-athena-sql-writer", "orion-athena-vision-host", "orion-athena-substrate-runtime",
               "orion-athena-bus-mirror", "orion-athena-cortex-exec", "orion-athena-prediction", "orion-athena-durable-runs",
               "orion-athena-body-roam")


def map_readers(run: Callable[[list[str]], str] = _run) -> list[Line]:
    ask = "import orion.vision.stream_ids as m; print(hasattr(m, 'NEVER_BROADCAST_STREAM_IDS'))"  # new with the map
    lines: list[Line] = []
    for name in MAP_READERS:
        try:
            new = run(["docker", "exec", name, "python3", "-c", ask]).split()[-1:] == ["True"]
            lines.append((new, f"{name} runs the house map's code" + ("" if new else ": no, rebuild it before orion-body-roam")))
        except (RuntimeError, OSError, subprocess.SubprocessError) as exc:
            lines.append((None, f"{name} not read: {exc}"))
    return lines


# The planner's key for the picture store, under its name in each container. Without the same key in both, no picture can
# be deleted, so no place with a kept picture can be forgotten.
PICTURE_KEY = {"orion-athena-body-roam": "BODY_ROAM_PERCEPT_KEEP_TOKEN", "orion-athena-percept-store": "PERCEPT_KEEP_LONG_TOKEN"}


def picture_key(run: Callable[[list[str]], str] = _run) -> Line:
    """Never prints the key: the containers answer with a hash, and that is not printed either."""
    seen: dict[str, str] = {}
    for name, key in PICTURE_KEY.items():
        ask = (f"import hashlib, os; k = os.environ.get('{key}', '').strip(); "
               "print(hashlib.sha256(k.encode()).hexdigest() if k else 'empty')")
        try:
            seen[name] = (run(["docker", "exec", name, "python3", "-c", ask]).split() or ["empty"])[-1]
        except (RuntimeError, OSError, subprocess.SubprocessError) as exc:
            return None, f"picture key: {name} not read: {exc}"
    empty = [f"{PICTURE_KEY[n]} in {n}" for n, h in seen.items() if h == "empty"]
    if empty:
        return False, f"picture key not set: {', '.join(empty)}. No picture can be deleted"
    same = len(set(seen.values())) == 1
    return same, "picture key: the planner and the store hold the same one" if same else (
        "picture key: the planner and the store hold different ones. No picture can be deleted")


def sensors(run: Callable[[list[str]], str] = _run) -> list[Line]:
    sql = ("SELECT json_build_object('column', count(*) > 0, 'orion', coalesce(bool_or("
           "has_column_privilege('orion_readonly', attrelid, attnum, 'SELECT')), false)) FROM pg_attribute "
           "WHERE attrelid = to_regclass('public.embodied_roam_segment') AND attname = 'sense_trace' AND NOT attisdropped")
    try:
        got = json.loads(run(sql_argv(sql)))
        lines: list[Line] = [
            (got["column"], "column embodied_roam_segment.sense_trace" + (
                "" if got["column"] else ": not there. Apply manual_migration_body_roam_sense_trace_v1.sql")),
            (got["orion"], "Orion can read sense_trace" + (
                "" if got["orion"] else ": no. Apply 2026-12-27_grant_orion_readonly_body_roam_sense_trace.sql"))]
    except (RuntimeError, OSError, ValueError, KeyError, subprocess.SubprocessError) as exc:
        lines = [(None, f"database not read: {exc}")]
    ask = ("import orion.schemas.physical_body_roam as m; "
           "print('stuck_decision_ids' in m.PhysicalBodyRoamStatusV1.model_fields and hasattr(m, 'ROAM_SENSE_COLUMNS') "
           "and 'eyes_lost' in m.RoamEndReason.__args__)")
    for name in SENSOR_READERS:
        try:
            new = run(["docker", "exec", name, "python3", "-c", ask]).split()[-1:] == ["True"]
            lines.append((new, f"{name} runs code that knows the new fields" + ("" if new else ": no, it needs a rebuild")))
        except (RuntimeError, OSError, subprocess.SubprocessError) as exc:
            lines.append((None, f"{name} not read: {exc}"))
    return lines


def stop(run: Callable[[list[str]], str] = _run) -> Line:
    """Did the car take the newest STOP from the Hub, and was that lately? Taken means the car said yes. It does not
    prove how fast the wheels stood still, and not that it was moving."""
    sql = ("SELECT coalesce(json_agg(s), '[]'::json) FROM (SELECT asked_at, taken_at, state, "
           "taken_at IS NOT NULL AS taken, "
           "round(extract(epoch FROM taken_at - asked_at) * 1000) AS ms, "
           "extract(epoch FROM now() - asked_at) / 86400 AS days FROM body_operator_request "
           "WHERE route = 'operator' AND op = 'stop' ORDER BY asked_at DESC LIMIT 1) s")
    try:
        got = json.loads(run(sql_argv(sql)))
    except (RuntimeError, OSError, ValueError, subprocess.SubprocessError) as exc:
        return None, f"STOP not read: {exc}"
    press = "Press it once while the car stands still"
    if not got:
        return False, f"STOP: none was ever sent from the Hub. {press}"
    last = got[0]
    if not last["taken"]:
        return False, f"STOP: the car did not take the newest one, sent at {last['asked_at']} ({last['state']}). {press}"
    if last["state"] != "answered":  # the car's yes came after the Hub had stopped waiting
        return False, f"STOP: the car took the newest one late, {last['ms']:.0f} ms after the press. {press}"
    if last["days"] > STOP_MAX_AGE_DAYS:
        return False, f"STOP: the car last took one {last['days']:.0f} days ago, {STOP_MAX_AGE_DAYS} is the limit. {press}"
    return True, f"STOP from the Hub: the car took the newest one at {last['taken_at']}, {last['ms']:.0f} ms after the press"


def readers(path: Path = DEPLOYED_HEAD, run: Callable[[list[str]], str] = _run) -> Line:
    """The last finished deploy run holds this change, and it left none of the services behind."""
    try:
        lines = path.read_text().split("\n")
        head = lines[0].strip()
        run(["git", "-C", str(ROOT), "cat-file", "-e", f"{head}^{{commit}}"])
    except (OSError, RuntimeError, subprocess.SubprocessError) as exc:
        return None, f"last deployed commit not read: {exc}"
    try:
        run(["git", "-C", str(ROOT), "cat-file", "-e", f"{head}:services/orion-body-roam/app/main.py"])
    except (RuntimeError, OSError, subprocess.SubprocessError):
        return False, f"readers: the last deployed commit {head[:10]} does not hold free roam"
    pending = " ".join(x.removeprefix("pending=") for x in lines[1:]).replace(",", " ").split()
    left = [s for s in SERVICES if s in pending]
    return not left, f"readers deployed at {head[:10]}" + (f", but these failed: {', '.join(left)}" if left else "")


def bus(url: str, run: Callable[[list[str]], str] = _run) -> list[Line]:
    if not url:
        return [(None, "bus not read: set ORION_BUS_URL")]
    try:
        out = run(["redis-cli", "-u", url, "PUBSUB", "NUMSUB", *LISTENERS]).split()
        counts = {ch: int(n) for ch, n in zip(out[::2], out[1::2])}
        return [(counts[ch] >= need, f"{ch}: {counts[ch]} listening, {need} needed") for ch, need in LISTENERS.items()]
    except (RuntimeError, OSError, ValueError, KeyError, subprocess.SubprocessError) as exc:
        return [(None, f"bus not read: {type(exc).__name__}")]  # never the URL: it can hold a password


def _get(url: str) -> dict:
    with urllib.request.urlopen(url, timeout=5) as answer:  # noqa: S310 - a fixed local http address
        return json.load(answer)


def planner(get: Callable[[str], dict] = _get) -> list[Line]:
    try:
        h = get(HEALTH_URL)
    except (OSError, ValueError) as exc:
        return [(False, f"orion-body-roam does not answer at {HEALTH_URL}: {exc}")]
    return [(h.get("planner_enabled") is True, f"orion-body-roam planner_enabled={h.get('planner_enabled')}"),
            (h.get("place_store") == "up", f"orion-body-roam place_store={h.get('place_store')}")]


def verdict(lines: list[Line], what: str = "mind side") -> int:
    for ok, text in lines:
        print(f"{'ok     ' if ok else 'UNKNOWN' if ok is None else 'MISSING'} {text}")
    code = 1 if any(ok is False for ok, _ in lines) else 2 if any(ok is None for ok, _ in lines) else 0
    print({0: f"READY ({what})", 1: "NOT READY", 2: "NOT KNOWN"}[code])
    return code


if __name__ == "__main__":
    if sys.argv[1:] == ["--sensors"]:
        raise SystemExit(verdict(sensors(), "the car may send its sensors"))
    raise SystemExit(verdict([*database(), stop(), readers(), *map_readers(), picture_key(), *bus(os.environ.get("ORION_BUS_URL", "")), *planner()]))
