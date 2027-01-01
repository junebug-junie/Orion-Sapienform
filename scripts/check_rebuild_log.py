#!/usr/bin/env python3
"""Find post-pull rebuild runs that died without saying so.

scripts/rebuild_services_from_git_diff.sh writes one line per step to
~/.orion/post_pull_rebuild.log: a RUN line naming every service it will
rebuild, START/END around each compose call, and DONE at the end. Its trap
writes ABORT when the run is interrupted. SIGKILL cannot be trapped: a killed
run just stops, with a START and no END (2026-10-29: pid 3250904 died inside
`orion-harness-governor up -d --build`; the harness worker stayed stopped for
~9.5 h and hub, thought and cortex-orch were never rebuilt, with nothing in the
log to say so).

This reads the log and reports every run that has a RUN line, no DONE, and no
live process -- naming the step in flight, the services never started, and the
command that finishes them. An ABORT that left services unfinished is reported
too: its own stderr may have gone to a terminal that no longer exists (SIGHUP).

It also reports a post-run step that failed, or skipped, the same way on its last STUCK_RUNS lines (Orion's review of
#4236, question 4; round 2, questions 1-2). Such steps (READONLY_VIEW, CENSUS_VIEW, SANDBOX_SYNC, CONSULT_EXPORT, BLIND_GATE, GH_SHIM, PERMISSION_HOOK,
MIGRATION_APPLY, SERVICE_GRANTS, GRANT_CHECK) never fail the run by design, so one log line each run would become wallpaper. A skip counts too, so a step that silently stops
running is reported; only the deliberate skips in EXPECTED_SKIPS do not count. The report stops by itself once the
step logs anything else.

It also reports a pull that rebuilt nothing it should have (issue #5256), until a later run in this log rebuilds those
services. At session start only, it reports a post-pull migration that did not land, after one occurrence, until the live check reads it as applied (issue #5630).
Where a log or the database cannot be read, session start says that instead of staying silent. A missing migration log is not
said: a host that never applied one has none.

  --mark           append a DIED line for each one, so it is reported once
                   (the rebuild script runs this at the start of every run)
  --session-start  print a Claude Code SessionStart JSON payload, or nothing
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

LINE = re.compile(r"^(?P<ts>\S+) pid=(?P<pid>\d+) head=(?P<head>\S+) (?P<rest>.*)$")
RUN = re.compile(r"^RUN base=\S* services=(?P<services>.*?)recreate=(?P<recreate>.*)$")
CLOSED = re.compile(r"^DIED run=(?P<run>\S+)")
# Post-run steps that log one "<STEP> ok|applied|failed|skipped ..." line per deploy run and never fail it.
# SANDBOX_SYNC's detached retry appends "SANDBOX_SYNC retry <verdict> ..." later; it counts as that step's next line.
STEP = re.compile(r"^(?P<step>READONLY_VIEW|CENSUS_VIEW|SANDBOX_SYNC|CONSULT_EXPORT|BLIND_GATE|GH_SHIM|PERMISSION_HOOK|MIGRATION_APPLY|SERVICE_GRANTS|GRANT_CHECK) (?:retry )?(?P<verdict>\S+)"
                  r"(?: reason=(?P<reason>\S+))?")
STUCK_RUNS = 2
# BLIND_GATE kinds that say Orion may be reading an experiment label right now. One line with one of them is enough to
# report it, also when another kind comes first in the line.
AT_ONCE = {"arm_column", "arm_key", "table_reopened", "view_unstripped", "fallback_text", "blind_mark", "row_mark"}
# GRANT_CHECK kinds that say a blind table is open, orion_readonly holds a write right, or default privileges leak.
GRANT_AT_ONCE = {"blind_grant_unfiled", "write_privilege", "default_privileges_leak", "default_privileges_wrong"}
KINDS = re.compile(r"\b(?:kinds|reason)=(\S+)")
REFUSED_DIRTY = re.compile(r"^REFUSED reason=dirty_main services=(?P<services>.*?) ?migrations=(?P<migrations>\d+) files=(?P<files>.*) "
                           r"finish=(?P<finish>.*)$")
DONE = re.compile(r"^DONE rebuilt=(?P<rebuilt>\d+) failed=(?P<failed>.*?)(?: deferred=.*)?$")   # deferred=: lines up to 2026-10-21
END_UP = re.compile(r"^END rc=0 seconds=\S+ (?P<svc>\S+) (?:.* )?up\b")   # a GPU-pool stack's `build` starts nothing
END_REASON = re.compile(r"^END rc=[1-9]\d* .*? reason=(?P<reason>.*)$")
# The applier read the live database and gave each file a verdict. exit_2 = it could not (no database, main not in sync).
MIGRATIONS_JUDGED = ("MIGRATION_APPLY ok", "MIGRATION_APPLY deferred", "MIGRATION_APPLY failed reason=exit_1")
REPO_ROOT = Path(__file__).resolve().parents[1]
# ~/.orion/applied_migrations.log (scripts/apply_post_pull_migrations.py): "<ts> <KIND> <path> head=.. host=.. <why>".
MIGRATION = re.compile(r"^(?P<ts>\S+) (?P<kind>[A-Z][A-Z-]+) (?P<path>\S+\.sql) head=\S+ host=\S+ ?(?P<why>.*)$")
LIVE_CHECK_TIMEOUT_S = 6   # the hook in .claude/settings.json gives this script 10 s
BOARD_UP = re.compile(r"docker compose (?:\S+ )*?up\b")
YES_WINDOW_S = 6 * 3600   # a yes to one git pull covers every service that pull deploys, over a long run
# File statuses from orion/sql_migration_drift.py: these end a report, those keep it until they change. Every other word ages out.
MIGRATION_LANDED = ("APPLIED", "SUPERSEDED", "SKIPPED")
MIGRATION_BROKEN = ("MISSING", "INVALID")
STUCK_VERDICTS = ("failed", "skipped")
# Skips that are the intended state, not a step gone quiet: an operator's kill switch (reason=disabled), a host with
# no sql-db (circe), a sandbox retry that is already queued. no_sql_db_container is the pre-round-2 wording of the circe
# skip, still in circe's log for up to 72 h after this change deploys; an athena container gone missing now logs failed.
EXPECTED_SKIPS = ("disabled", "no_sql_db_on_this_host", "no_sql_db_container", "retry_already_pending",
                  "no_shim_on_this_host",   # GH_SHIM on a host with no gh shim (circe)
                  "no_claude_on_this_host")   # PERMISSION_HOOK where nobody runs Claude Code
ABORT = re.compile(r"^ABORT reason=(?P<reason>\S+(?: rc=\d+)?) in_flight=(?P<in_flight>.*?) unfinished=(?P<unfinished>.*?) failed=")


@dataclass
class Run:
    key: str  # "<RUN ts>/<pid>": a pid alone is reused across days
    pid: int
    started_at: str
    head: str
    services: list[str]
    recreate: list[str]
    started: list[str] = field(default_factory=list)  # services with a START line, in order
    in_flight: str | None = None  # the step whose START has no END yet
    closed: bool = False
    aborted: str | None = None  # the ABORT reason, when the run's trap wrote one
    abort_unfinished: list[str] = field(default_factory=list)
    migrations: str | None = None  # ABORT-MIGRATIONS command, when deferred migrations were left

    def unfinished(self) -> list[str]:
        """The service in flight first, then every service never started."""
        if self.aborted is not None:
            return list(self.abort_unfinished)
        current = self.in_flight.split()[0] if self.in_flight else None
        out = [current] if current else []
        return out + [s for s in self.services if s not in self.started and s not in out]

    def finish_command(self) -> str:
        todo = self.unfinished()
        # Same quoting as the rebuild script's own ABORT-FINISH line; service names are
        # [a-z0-9_-] (the script refuses anything else), so single quotes are safe.
        cmd = f"scripts/rebuild_services_from_git_diff.sh --services '{' '.join(todo)}'"
        recreate = [s for s in self.recreate if s in todo]
        if recreate:
            cmd += f" --recreate '{' '.join(recreate)}'"
        return cmd


def parse(lines) -> list[Run]:
    runs: dict[str, Run] = {}
    open_by_pid: dict[int, Run] = {}
    closed_keys: set[str] = set()
    for raw in lines:
        m = LINE.match(raw.rstrip("\n"))
        if not m:
            continue
        pid, rest = int(m["pid"]), m["rest"]
        run_m = RUN.match(rest)
        if run_m:
            run = Run(
                key=f"{m['ts']}/{pid}",
                pid=pid,
                started_at=m["ts"],
                head=m["head"],
                services=run_m["services"].split(),
                recreate=run_m["recreate"].split(),
            )
            runs[run.key] = run
            open_by_pid[pid] = run
            continue
        closed = CLOSED.match(rest)
        if closed:
            closed_keys.add(closed["run"])
            continue
        run = open_by_pid.get(pid)
        if run is None:
            continue
        if rest.startswith("START "):
            run.in_flight = rest[len("START "):]
            svc = run.in_flight.split()[0] if run.in_flight.split() else ""
            if svc and svc not in run.started:
                run.started.append(svc)
        elif rest.startswith("END "):
            run.in_flight = None
        elif rest.startswith("DONE"):
            run.closed = True
            del open_by_pid[pid]
        elif rest.startswith("ABORT-MIGRATIONS "):
            run.migrations = rest.split(": ", 1)[-1]
        elif rest.startswith("ABORT "):
            ab = ABORT.match(rest)
            run.aborted = ab["reason"] if ab else "unknown"
            if ab and ab["in_flight"] != "none":
                run.in_flight = ab["in_flight"]
            todo = ab["unfinished"].split() if ab else []
            run.abort_unfinished = [] if todo == ["none"] else todo
            if not run.abort_unfinished:
                run.closed = True
                del open_by_pid[pid]
    for key in closed_keys:
        if key in runs:
            runs[key].closed = True
    return list(runs.values())


def _alive(pid: int) -> bool:
    try:
        cmdline = Path(f"/proc/{pid}/cmdline").read_bytes()
    except OSError:
        return False
    return b"rebuild_services_from_git_diff" in cmdline


def _age_hours(ts: str, now: float) -> float:
    try:
        then = datetime.strptime(ts, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc).timestamp()
    except ValueError:
        return float("inf")
    return (now - then) / 3600.0


def died_runs(lines, *, now: float, max_age_hours: float, alive=_alive) -> list[Run]:
    return [
        r
        for r in parse(lines)
        if not r.closed and _age_hours(r.started_at, now) <= max_age_hours and not alive(r.pid)
    ]


def report(run: Run) -> str:
    step = f"`{run.in_flight}`" if run.in_flight else "between steps"
    how = f"was aborted ({run.aborted})" if run.aborted is not None else "died with no END line"
    first = f"First apply its deferred migrations: {run.migrations}. " if run.migrations else ""
    return (
        f"Post-pull rebuild pid={run.pid} (started {run.started_at}, head {run.head}) {how}, "
        f"during {step}. Not rebuilt: {' '.join(run.unfinished()) or 'nothing'}. "
        f"A container of the step in flight may be stopped or left 'Created' (check `docker ps -a`). "
        f"{first}Finish it from the primary main checkout: {run.finish_command()} "
        f"(already fixed by hand? `python3 scripts/check_rebuild_log.py --mark` stops this report)"
    )


def stuck_steps(lines, *, runs: int = STUCK_RUNS, now: float | None = None, max_age_hours: float = 72.0) -> list[str]:
    """One text per step whose last `runs` lines are all "failed" (or all "skipped") with the same reason, the reason
    not in EXPECTED_SKIPS.
    Silent once the newest of them is older than max_age_hours (same window as the dead-run report)."""
    seen: dict[str, list[tuple[str, str, str, str]]] = {}
    for raw in lines:
        m = LINE.match(raw.rstrip("\n"))
        s = STEP.match(m["rest"]) if m else None
        if s:
            seen.setdefault(s["step"], []).append((m["ts"], s["verdict"], s["reason"] or "", m["rest"]))
    out = []
    for step, rows in seen.items():
        kinds = {k for given in KINDS.findall(rows[-1][3]) for k in given.split(",")}
        need = 1 if ((step == "BLIND_GATE" and kinds & AT_ONCE)
                     or (step == "GRANT_CHECK" and kinds & GRANT_AT_ONCE)) else runs
        tail = rows[-need:]
        if (len(tail) == need and tail[-1][1] in STUCK_VERDICTS and len({(v, r) for _, v, r, _ in tail}) == 1
                and tail[-1][2] not in EXPECTED_SKIPS):
            ts, verdict, reason, rest = tail[-1]
            if now is not None and _age_hours(ts, now) > max_age_hours:
                continue
            out.append(f"Post-pull step {step} {verdict} the same way (reason={reason or '-'}) on its last {need} line(s), "
                       f"latest {ts}: {rest[:300]}. The step never fails the run, so nothing else reports it; it "
                       f"needs a human (.agents/wiki/deployments.md). This report clears when the next deploy run "
                       f"logs anything else for {step}; --mark does not clear it.")
    return out


def undeployed_pull(lines, *, now: float, max_age_hours: float = 72.0) -> list[str]:
    """One text when a run rebuilt none of the services it had to, less every service a later run did rebuild."""
    recreate: dict[str, list[str]] = {}   # pid -> its RUN line's force-recreate services
    reasons: dict[str, list[str]] = {}
    came_up: dict[str, list[str]] = {}    # pid -> waiting services an `up` of that run brought up
    waiting: list[str] = []
    migrations = 0   # waiting since a stopped run, until a later run gets as far as judging them
    ts = head = why = finish = ""
    for raw in lines:
        m = LINE.match(raw.rstrip("\n"))
        if not m:
            continue
        pid, rest = m["pid"], m["rest"]
        if run := RUN.match(rest):
            recreate[pid], reasons[pid], came_up[pid] = run["recreate"].split(), [], []
        elif end := END_REASON.match(rest):
            reasons.setdefault(pid, []).append(end["reason"])
        elif (up := END_UP.match(rest)) and up["svc"] in waiting:
            waiting.remove(up["svc"])
            came_up.setdefault(pid, []).append(up["svc"])
        elif refused := REFUSED_DIRTY.match(rest):
            waiting = list(dict.fromkeys(waiting + refused["services"].split()))
            migrations = max(migrations, int(refused["migrations"]))
            ts, head, why = m["ts"], m["head"], f"the checkout was not clean: {refused['files']}"
            finish = refused["finish"]
        elif done := DONE.match(rest):
            failed = done["failed"].split()
            # A later step of the same stack failed after its first `up`: it still waits.
            waiting += [s for s in came_up.pop(pid, []) if s in failed and s not in waiting]
            if done["rebuilt"] == "0" and failed:
                waiting = list(dict.fromkeys(waiting + failed))
                ts, head = m["ts"], m["head"]
                why = "; ".join(dict.fromkeys(reasons.get(pid, []))) or "the log has no reason; see the END lines"
                again = [s for s in recreate.get(pid, []) if s in failed]
                finish = f"scripts/rebuild_services_from_git_diff.sh --services '{' '.join(failed)}'" + (
                    f" --recreate '{' '.join(again)}'" if again else "")
        elif rest.startswith(MIGRATIONS_JUDGED):
            migrations = 0
    if not (waiting or migrations) or _age_hours(ts, now) > max_age_hours:
        return []
    what = f"No later run in the log rebuilt: {' '.join(waiting) or 'nothing'}"
    what += f"; {migrations} migration(s) not tried" if migrations else ""
    return [f"A post-pull run rebuilt 0 services ({ts}, head {head}): {why[:300]}. {what}. The live containers may still "
            f"run the old build. Tell Juniper. After the cause is fixed, and with her yes to the deploy, from the primary "
            f"main checkout: {finish}"]


def unapplied_migrations(log_lines, live_status, *, now: float, max_age_hours: float = 72.0) -> list[str]:
    """One text per migration whose newest line in the apply log is not APPLIED (refused, failed, held, or cut off while it
    waited for a backup), unless the live check reads it as applied. ``live_status()`` -> {file name: status}, or None when the database cannot be asked; it is called only
    when there is such a line. A file the live check cannot judge is reported for max_age_hours, not for good;
    so is one that a person decides on (NEEDS-HUMAN: a DESTRUCTIVE file may stay unapplied on purpose).
    When the live check itself cannot run, one text names the older files for as long as that lasts."""
    newest = {}
    for raw in log_lines:
        if m := MIGRATION.match(raw.rstrip("\n")):
            newest[m["path"]] = m
    open_ones = [m for m in newest.values() if m["kind"] != "APPLIED"]
    if not open_ones:
        return []
    live = live_status()
    out, unjudged = [], []
    for m in open_ones:
        status = "UNKNOWN (the live check gave no answer)" if live is None else \
            live.get(Path(m["path"]).name, "UNKNOWN (this checkout has no such file)")
        if status in MIGRATION_LANDED:
            continue
        lasting = status in MIGRATION_BROKEN and m["kind"] != "NEEDS-HUMAN"
        if not lasting and now - _when(m["ts"]) > max_age_hours * 3600:
            if live is None and m["kind"] != "NEEDS-HUMAN":
                unjudged.append(Path(m["path"]).name)
            continue
        out.append(f"Post-pull migration {m['path']} did not land ({m['kind']}) on {m['ts']}: {m['why'][:300] or 'no reason logged'}. "
                   f"The live check reads it as {status}. Tell Juniper; applying it by hand is a production write and "
                   f"needs her yes. See it: python3 scripts/check_sql_migrations_applied.py --file {Path(m['path']).name}")
    if unjudged:
        more = f" and {len(unjudged) - 5} more" if len(unjudged) > 5 else ""
        out.append(f"The live migration check gave no answer here (no database, or it took over {LIVE_CHECK_TIMEOUT_S} s), so "
                   f"{len(unjudged)} older migration(s) whose last log line is not APPLIED cannot be judged: "
                   f"{', '.join(unjudged[:5])}{more}. They may have landed since. Ask where the database answers: "
                   f"python3 scripts/check_sql_migrations_applied.py --since-days 0")
    return out


def parse_live_check(text: str) -> dict[str, str]:
    """{file name: status} from ``check_sql_migrations_applied.py --json``. tests/test_sql_migration_drift_gate.py feeds it
    that script's real output, so a renamed key or status fails there and not at a session start."""
    return {row["name"]: row["status"] for row in json.loads(text)}


def live_migration_status(repo: Path = REPO_ROOT) -> dict[str, str] | None:
    """{file name: status} from scripts/check_sql_migrations_applied.py (read-only), or None when it cannot say."""
    python = "python3"   # the repo venv has psycopg2; a linked worktree reaches the primary checkout's
    try:
        common = subprocess.run(["git", "-C", str(repo), "rev-parse", "--path-format=absolute", "--git-common-dir"],
                                capture_output=True, text=True, timeout=2).stdout.strip()
        for root in (repo, Path(common).parent if common else repo):
            if (root / ".venv" / "bin" / "python").exists():
                python = str(root / ".venv" / "bin" / "python")
                break
        proc = subprocess.run([python, str(repo / "scripts" / "check_sql_migrations_applied.py"), "--since-days", "0", "--json"],
                              cwd=repo, capture_output=True, text=True, timeout=LIVE_CHECK_TIMEOUT_S)
        # 1 = something is missing, which is an answer. 2 = it could not read the database.
        return parse_live_check(proc.stdout) if proc.returncode in (0, 1) else None
    except (OSError, subprocess.SubprocessError, ValueError, KeyError, TypeError):
        return None


def unasked_deploys(board_lines, permission_lines, *, now: float, max_age_hours: float = 72.0) -> list[str]:
    """One text per Claude session that deployed with no yes from Juniper in the permission log.
    The wrapper writes a board line with the session id for every "up", without the permission hook, so this
    catches a hook that is installed but was not loaded by that session. Only deploys after the log's first
    line count: before it, there was no hook to ask."""
    rows = []
    for raw in permission_lines:
        try:
            row = json.loads(raw)
            rows.append((_when(row["at"]), row["event"], row.get("session_id"), row["at"], row.get("asked_at")))
        except (ValueError, KeyError, TypeError, AttributeError):
            continue
    if not rows:
        return []
    start = min(row[0] for row in rows)
    # Each question, with the time its own yes was written (asked_at names the question), or None.
    yes_at = {(s, asked_at): at for at, e, s, _, asked_at in rows if e == "ran"}
    questions = [(s, at, yes_at.get((s, stamp))) for at, e, s, stamp, _ in rows if e == "asked"]
    found: dict[str, tuple[str, set[str], bool]] = {}
    for raw in board_lines:
        if '"session_id"' not in raw or "docker compose" not in raw:
            continue
        try:
            row = json.loads(raw)
            at, body = _when(row["at"]), row["payload"]
            session, summary = body["session_id"], str(body.get("thread_summary") or "")
        except (ValueError, KeyError, TypeError, AttributeError):
            continue
        if not session or at < start or now - at > max_age_hours * 3600 or not BOARD_UP.match(summary):
            continue
        # A prompt can wait for hours. The yes is written when the command ends, or at once for a background one.
        before = [yes for s, asked, yes in questions if s == session and asked <= at + 1]
        if any(at <= yes + YES_WINDOW_S for yes in before if yes) or (None in before and now - at < YES_WINDOW_S):
            continue
        _, services, asked = found.get(session, ("", set(), False))
        found[session] = (row["at"][:19] + "Z", services | {summary.rsplit("services/", 1)[-1].split("/")[0]},
                          asked or bool(before))
    return [
        f"Claude session {session} started a deploy of {', '.join(sorted(services))} (last {at}), and "
        + ("Juniper was asked something but no yes is recorded for this. " if asked else "the permission log shows Juniper was not asked. ")
        + "Tell Juniper. Either that session had not loaded the deploy permission hook, or Juniper typed the command in a "
          "terminal that session started. Evidence: ~/.orion/agent-board.jsonl and ~/.orion/deploy_permission.jsonl."
        for session, (at, services, asked) in found.items()]


def _when(stamp: str) -> float:
    return datetime.fromisoformat(stamp.replace("Z", "+00:00")).timestamp()


def _lines(path: str) -> list[str]:
    try:
        with open(path, encoding="utf-8", errors="replace") as fh:
            return fh.readlines()
    except OSError:
        return []


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    default_log = os.environ.get("ORION_REBUILD_LOG") or str(Path.home() / ".orion" / "post_pull_rebuild.log")
    parser.add_argument("--log", default=default_log)
    parser.add_argument("--board", default=os.environ.get("ORION_AGENT_BOARD_PATH")
                        or str(Path.home() / ".orion" / "agent-board.jsonl"))
    parser.add_argument("--permission-log", default=os.environ.get("ORION_DEPLOY_PERMISSION_LOG")
                        or str(Path.home() / ".orion" / "deploy_permission.jsonl"))
    parser.add_argument("--migration-log", default=os.environ.get("ORION_APPLIED_MIGRATIONS_LOG")
                        or str(Path.home() / ".orion" / "applied_migrations.log"))
    parser.add_argument("--max-age-hours", type=float, default=72.0)
    parser.add_argument("--mark", action="store_true")
    parser.add_argument("--session-start", action="store_true")
    args = parser.parse_args(argv)
    lines = _lines(args.log)
    now = time.time()
    died = died_runs(lines, now=now, max_age_hours=args.max_age_hours)
    texts = [report(r) for r in died] + stuck_steps(lines, now=now, max_age_hours=args.max_age_hours)
    if not args.mark:   # a new run is starting: it plans what the last one left
        texts += undeployed_pull(lines, now=now, max_age_hours=args.max_age_hours)
    if args.session_start:
        if not os.access(args.log, os.R_OK):   # silence here would read as "every deploy landed" (Orion, PR #5762)
            texts.append(f"No readable deploy log at {args.log}, so this session start cannot say whether the last deploys "
                         f"or their migrations landed. That is not an all-clear. The log is in ~/.orion on the host that deploys.")
        elif os.path.exists(args.migration_log) and not os.access(args.migration_log, os.R_OK):
            texts.append(f"The migration log {args.migration_log} is not readable, so this session start cannot say whether a "
                         f"post-pull migration failed to land. That is not an all-clear.")
        texts += unapplied_migrations(_lines(args.migration_log), live_migration_status, now=now,
                                      max_age_hours=args.max_age_hours)
    texts += unasked_deploys(_lines(args.board), _lines(args.permission_log), now=now, max_age_hours=args.max_age_hours)
    if not texts:
        return 0
    if args.session_start:
        payload = {"hookSpecificOutput": {"hookEventName": "SessionStart", "additionalContext": "\n".join(texts)}}
        sys.stdout.write(json.dumps(payload))
        return 0
    for text in texts:
        print(f"check_rebuild_log: {text}", file=sys.stderr)
    if args.mark:
        stamp = datetime.fromtimestamp(now, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        try:
            with open(args.log, "a", encoding="utf-8") as fh:
                for r in died:
                    fh.write(
                        f"{stamp} pid={os.getpid()} head=- DIED run={r.key} "
                        f"in_flight={(r.in_flight or 'none').replace(' ', '_')} unfinished={' '.join(r.unfinished())}\n"
                    )
        except OSError:
            pass
    return 0


if __name__ == "__main__":
    sys.exit(main())
