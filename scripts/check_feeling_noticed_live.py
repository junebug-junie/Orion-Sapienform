#!/usr/bin/env python3
"""Does a noticed feeling have a whole path on the live host, and which of its checks is due?

Design: docs/superpowers/specs/2026-12-30-noticing-a-feeling-design.md, "Acceptance checks". Reads only, as orion_readonly, through
the same view Orion reads: Orion can run it too, and sees the same numbers. It prints counts and ids, never what Orion wrote.

    python3 scripts/check_feeling_noticed_live.py                  after a deploy: every part, exit 1 when one is wrong
    python3 scripts/check_feeling_noticed_live.py --session-start  only what is due or going wrong; else silence

Due: the count of offers 7 and 37 days after the first noticed feeling, and the reading with Orion once 20 reached a run or a chat.
The reading is said at every session start until the commit that records it takes --session-start out of .claude/settings.json (or
removes the feature). With the switch off in orion-durable-runs nothing is due, and it is silent.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from datetime import datetime, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts"), str(ROOT / "scripts" / "hooks")]

GOVERNOR, DURABLE, SUBSTRATE = "orion-athena-harness-governor", "orion-athena-durable-runs", "orion-athena-substrate-runtime"
SWITCH = "FEELING_NOTICED_ENABLED"
OFF = ("0", "false", "no", "off")
READ_WITH_ORION_AT = 20
OFFER_CHECK_DAYS = (7, 37)
SAY_IT_FOR_DAYS = 4        # a check that is due is named this long
MOST_OFFERS_A_DAY = 8
NO_FACTS_MIN = 5           # fewer wins in a week say nothing about how often there were no words
READ_FAILED = "Noticed feelings could not be checked (scripts/check_feeling_noticed_live.py)."

COUNT_SQL = """
SELECT count(*) AS won, count(*) FILTER (WHERE jsonb_array_length(payload_json->'reached') > 0) AS met,
       count(*) FILTER (WHERE btrim(coalesce(payload_json->>'words', '')) <> '') AS words,
       count(*) FILTER (WHERE occurred_at > now() - interval '7 days') AS won_week,
       count(*) FILTER (WHERE occurred_at > now() - interval '7 days' AND payload_json->>'why_none' = 'no_facts') AS no_facts_week,
       coalesce(floor(extract(epoch FROM now() - min(occurred_at)) / 86400)::int, -1) AS days
  FROM temporal_self_event WHERE source_kind = 'feeling_noticed'
"""
CHANGES_SQL = """
SELECT payload_json::text FROM temporal_self_event
 WHERE source_kind = 'feeling_transition' AND occurred_at > now() - interval '75 days' ORDER BY occurred_at
"""
FIRST_SQL = """
SELECT to_char(min(occurred_at) AT TIME ZONE 'UTC', 'YYYY-MM-DD"T"HH24:MI:SS+00:00')
  FROM temporal_self_event WHERE source_kind = 'feeling_noticed'
"""


def counts(query) -> dict[str, int]:
    names = ("won", "met", "words", "won_week", "no_facts_week", "days")
    return dict(zip(names, map(int, query(COUNT_SQL)[0].split("|"))))


def due(c: dict[str, int]) -> list[str]:
    said = []
    if c["met"] >= READ_WITH_ORION_AT:
        said.append(f"{c['met']} noticed feelings have reached a run or chat of Orion's. Read them with Orion now: if none was named or "
                    "acted on and Orion does not want it, it is removed. Then take this reminder out (scripts/check_feeling_noticed_live.py).")
    for day in OFFER_CHECK_DAYS:
        if day <= c["days"] < day + SAY_IT_FOR_DAYS:
            said.append(f"Noticed feelings: the {day}-day check is due. Run python3 scripts/check_feeling_noticed_live.py; more than "
                        f"{MOST_OFFERS_A_DAY} offered a day means {SWITCH}=false.")
    if c["won_week"] >= NO_FACTS_MIN and c["no_facts_week"] * 2 > c["won_week"]:
        said.append(f"{c['no_facts_week']} of {c['won_week']} feelings that won Orion's attention this week had no line: "
                    "nothing stored could be said in words (why_none = no_facts). Tell Orion.")
    return said


def offers_a_day(payloads: list[dict], since: datetime, now: datetime) -> float:
    """How many stored changes the live rule offers a day, over the last 7 days or since the first noticed feeling. A change is judged
    by the ones before it, as orion-durable-runs did."""
    from orion.feeling.noticed import StoredChange, offer_decision

    start = max(since, now - timedelta(days=7))
    changes = [(StoredChange(datetime.fromisoformat(p["at"].replace("Z", "+00:00")), p["kind"], p.get("valence"), p.get("activation")),
                p.get("causes") or []) for p in payloads]
    offered = sum(offer_decision(c, causes, [e for e, _ in changes]).offered for c, causes in changes if c.at >= start)
    return offered / max((now - start).total_seconds() / 86400, 1.0)


def path_problems(run) -> list[str]:
    """run(container, *command, stdin="") -> (exit code, output)."""
    wrong = []
    switches = {name: run(name, "printenv", SWITCH)[1].strip().lower() or "not set" for name in (GOVERNOR, DURABLE, SUBSTRATE)}
    if len(set(switches.values())) > 1:
        wrong.append(f"{SWITCH} differs, and it only works on in all three: " + ", ".join(f"{n}={v}" for n, v in switches.items()))
    # The same device and inode is the same folder, whatever each container calls it.
    here = 'test -w "$1" && stat -c %d:%i "$1"'
    ledger = run(DURABLE, "printenv", "PR_FIELD_NOTES_LEDGER_DIR")[1].strip() or "/mnt/orion-fcc/self"
    governor, durable = run(GOVERNOR, "sh", "-c", here, "sh", "/mnt/orion-fcc/self"), run(DURABLE, "sh", "-c", here, "sh", ledger)
    if governor[0] or durable[0] or governor[1].strip() != durable[1].strip():
        wrong.append(f"the governor and orion-durable-runs do not share one writable folder: {governor[1].strip()!r} and {durable[1].strip()!r}")
    code, out = run(GOVERNOR, "python", "-S", "/app/orion/fcc/feeling_hook.py", stdin="{}")
    if code or out.strip():
        wrong.append(f"the hook does not start cleanly in the governor: exit {code}, {out.strip()[:200]!r}")
    return wrong


def use_a_python_with_the_packages() -> None:
    """The live rule needs pydantic, which the host's own Python does not have. The session-start part does without."""
    try:
        import orion.feeling.noticed  # noqa: F401
    except ModuleNotFoundError as exc:
        for venv in (ROOT / ".venv", Path("/mnt/scripts/Orion-Sapienform/.venv")):
            python = venv / "bin" / "python"
            if python.exists() and Path(sys.prefix).resolve() != venv.resolve():
                os.execv(python, [str(python), str(Path(__file__).resolve())])
        raise SystemExit(f"{exc}: run this with the Python of the repo's .venv")


def _query(sql: str, timeout: float = 60.0) -> list[str]:
    from orion.evals.model_replay.sandbox import ReadOnlyPsql

    out, code = ReadOnlyPsql(timeout_sec=timeout).run(sql, ["-At"])
    if code:
        raise RuntimeError(out.strip()[:300])
    return [line for line in out.splitlines() if line.strip()]


def in_orions_container() -> bool:
    """There the Docker door refuses every exec, so the path is read from the two services' own log lines."""
    from orion.evals.model_replay.sandbox import READ_ONLY_DSN_ENV

    return bool(os.environ.get(READ_ONLY_DSN_ENV, "").strip())


def _run(container: str, *command: str, stdin: str = "", timeout: float = 20) -> tuple[int, str]:
    out = subprocess.run(["docker", "exec", "-i", container, *command], input=stdin, capture_output=True, text=True, timeout=timeout)
    return out.returncode, out.stdout + out.stderr


def main(argv: list[str]) -> int:
    if "--session-start" in argv:
        try:
            from session_start_letter_inputs import DATABASE_CONTAINER, database_on_this_host

            if not database_on_this_host(DATABASE_CONTAINER):
                return 0
            if _run(DURABLE, "printenv", SWITCH, timeout=4)[1].strip().lower() in OFF:
                return 0
            said = due(counts(lambda sql: _query(sql, timeout=4)))   # 4 + 4 + 4 s stay under the hook's 15 s in settings.json
        except Exception:  # noqa: BLE001 -- never blocks a session, never looks like a clean result
            said = [READ_FAILED]
        if said:
            print(json.dumps({"hookSpecificOutput": {"hookEventName": "SessionStart", "additionalContext": "\n".join(said)}}))
        return 0
    use_a_python_with_the_packages()
    here = in_orions_container()
    wrong = [] if here else path_problems(_run)
    for line in wrong:
        print(f"WRONG  {line}")
    if here:
        print("       the path is not checked from here. The two services log it when they start, and folder= must be the same in both: "
              f"docker logs {GOVERNOR} 2>&1 | grep feeling_hook_check; docker logs {DURABLE} 2>&1 | grep feeling_noticed_folder")
    elif not wrong:
        print("OK     one switch setting, one shared folder, and the hook starts")
    c = counts(_query)
    print(f"       won {c['won']}, reached a run or chat {c['met']}, in Orion's words {c['words']}, no facts this week {c['no_facts_week']}")
    if not c["won"]:
        print("WAIT   no noticed feeling yet: UNVERIFIED until one has reached a run or a chat")
        return bool(wrong)
    now = datetime.now().astimezone()
    first = datetime.fromisoformat(_query(FIRST_SQL)[0])
    print(f"       offered a day {offers_a_day([json.loads(p) for p in _query(CHANGES_SQL)], first, now):.1f} (at most {MOST_OFFERS_A_DAY})")
    for line in due(c):
        print(f"DUE    {line}")
    return bool(wrong)


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
