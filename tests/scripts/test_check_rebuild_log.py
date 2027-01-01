"""scripts/check_rebuild_log.py: runs that died without a DONE/ABORT line."""
from __future__ import annotations

import importlib.util
import json
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
_spec = importlib.util.spec_from_file_location("check_rebuild_log", ROOT / "scripts" / "check_rebuild_log.py")
crl = importlib.util.module_from_spec(_spec)
sys.modules["check_rebuild_log"] = crl  # dataclasses resolve their module by name
_spec.loader.exec_module(crl)

# The real 2026-10-29 lines from ~/.orion/post_pull_rebuild.log (the run stops after the last START).
INCIDENT = """\
2026-10-29T07:21:06Z pid=3250904 head=b79bbb519 RUN base=default services=orion-biometrics orion-cortex-exec orion-harness-governor orion-hub orion-thought orion-cortex-orch recreate= 
2026-10-29T07:21:06Z pid=3250904 head=b79bbb519 START orion-biometrics up -d --build
2026-10-29T07:21:16Z pid=3250904 head=b79bbb519 END rc=0 seconds=10 orion-biometrics up -d --build
2026-10-29T07:21:16Z pid=3250904 head=b79bbb519 START orion-cortex-exec up -d --build cortex-exec cortex-exec-chat cortex-exec-spark cortex-exec-background
2026-10-29T07:21:39Z pid=3250904 head=b79bbb519 END rc=0 seconds=23 orion-cortex-exec up -d --build cortex-exec cortex-exec-chat cortex-exec-spark cortex-exec-background
2026-10-29T07:21:40Z pid=3250904 head=b79bbb519 START orion-harness-governor up -d --build
""".splitlines(keepends=True)
NOW = datetime(2026, 10, 29, 17, 0, tzinfo=timezone.utc).timestamp()


@pytest.fixture(autouse=True)
def _own_files(tmp_path, monkeypatch):
    """Never read this host's real agent board or permission log."""
    monkeypatch.setenv("ORION_AGENT_BOARD_PATH", str(tmp_path / "board"))
    monkeypatch.setenv("ORION_DEPLOY_PERMISSION_LOG", str(tmp_path / "permission"))
    monkeypatch.setenv("ORION_APPLIED_MIGRATIONS_LOG", str(tmp_path / "migrations"))


def _dead(_pid):
    return False


def test_the_incident_run_is_reported_with_the_step_in_flight_and_the_queue() -> None:
    [run] = crl.died_runs(INCIDENT, now=NOW, max_age_hours=72, alive=_dead)
    assert run.in_flight == "orion-harness-governor up -d --build"
    assert run.unfinished() == ["orion-harness-governor", "orion-hub", "orion-thought", "orion-cortex-orch"]
    assert run.finish_command() == (
        "scripts/rebuild_services_from_git_diff.sh --services "
        "'orion-harness-governor orion-hub orion-thought orion-cortex-orch'"
    )


def test_a_finished_or_aborted_run_is_not_reported() -> None:
    done = INCIDENT + ["2026-10-29T07:30:00Z pid=3250904 head=b79bbb519 END rc=0 seconds=9 orion-harness-governor up -d --build\n",
                       "2026-10-29T07:40:00Z pid=3250904 head=b79bbb519 DONE rebuilt=6 failed=\n"]
    assert crl.died_runs(done, now=NOW, max_age_hours=72, alive=_dead) == []
    aborted = INCIDENT + [
        "2026-10-29T07:30:00Z pid=3250904 head=b79bbb519 ABORT reason=exit rc=0 in_flight=none unfinished=none failed=\n"
    ]
    assert crl.died_runs(aborted, now=NOW, max_age_hours=72, alive=_dead) == []


def test_an_abort_that_left_services_is_reported_until_marked(tmp_path, capsys, monkeypatch) -> None:
    """SIGHUP: the ABORT stderr went to a closed terminal; the log line is the only record."""
    log = tmp_path / "log"
    log.write_text("".join(INCIDENT) + (
        "2026-10-29T07:30:00Z pid=3250904 head=b79bbb519 ABORT reason=SIGHUP in_flight=orion-harness-governor up -d --build "
        "unfinished=orion-harness-governor orion-hub failed=\n"
        "2026-10-29T07:30:00Z pid=3250904 head=b79bbb519 ABORT-MIGRATIONS run first (deferred behind a backup, not applied): "
        "python3 scripts/apply_post_pull_migrations.py services/x/sql/m.sql\n"
        "2026-10-29T07:30:00Z pid=3250904 head=b79bbb519 ABORT-FINISH scripts/rebuild_services_from_git_diff.sh --services 'orion-harness-governor orion-hub'\n"
    ))
    monkeypatch.setattr(crl, "_alive", _dead)
    monkeypatch.setattr(crl.time, "time", lambda: NOW)
    assert crl.main(["--log", str(log), "--mark"]) == 0
    err = capsys.readouterr().err
    assert "was aborted (SIGHUP)" in err
    assert "--services 'orion-harness-governor orion-hub'" in err
    assert "First apply its deferred migrations: python3 scripts/apply_post_pull_migrations.py services/x/sql/m.sql" in err
    crl.main(["--log", str(log), "--mark"])
    assert capsys.readouterr().err == ""


def test_a_running_run_is_not_reported() -> None:
    assert crl.died_runs(INCIDENT, now=NOW, max_age_hours=72, alive=lambda pid: True) == []


def test_an_old_run_is_not_reported() -> None:
    later = NOW + 73 * 3600
    assert crl.died_runs(INCIDENT, now=later, max_age_hours=72, alive=_dead) == []


def test_mark_reports_once(tmp_path, capsys, monkeypatch) -> None:
    log = tmp_path / "log"
    log.write_text("".join(INCIDENT))
    monkeypatch.setattr(crl, "_alive", _dead)
    monkeypatch.setattr(crl.time, "time", lambda: NOW)
    assert crl.main(["--log", str(log), "--mark"]) == 0
    assert "died with no END line" in capsys.readouterr().err
    assert crl.main(["--log", str(log), "--mark"]) == 0
    assert capsys.readouterr().err == ""


def test_session_start_payload_and_silence(tmp_path, capsys, monkeypatch) -> None:
    log = tmp_path / "log"
    log.write_text("".join(INCIDENT))
    monkeypatch.setattr(crl, "_alive", _dead)
    monkeypatch.setattr(crl.time, "time", lambda: NOW)
    crl.main(["--log", str(log), "--session-start"])
    payload = json.loads(capsys.readouterr().out)
    assert "orion-harness-governor" in payload["hookSpecificOutput"]["additionalContext"]
    (tmp_path / "clean").write_text("")
    crl.main(["--log", str(tmp_path / "clean"), "--session-start"])
    assert capsys.readouterr().out == ""


def test_a_log_that_cannot_be_read_is_not_silence(tmp_path, capsys, monkeypatch) -> None:
    """Orion's second review of PR #5762, question 1: in their container "no log" and "nothing is wrong" printed the same."""
    missing = str(tmp_path / "missing")
    crl.main(["--log", missing, "--session-start"])
    text = json.loads(capsys.readouterr().out)["hookSpecificOutput"]["additionalContext"]
    assert missing in text and "not an all-clear" in text
    (tmp_path / "clean").write_text("")
    (tmp_path / "migrations").write_text(MIG_REFUSED)
    monkeypatch.setattr(crl.os, "access", lambda path, _mode: not str(path).endswith("migrations"))   # chmod does not stop root
    monkeypatch.setattr(crl, "_lines", lambda _path: [])
    crl.main(["--log", str(tmp_path / "clean"), "--session-start"])
    assert "migrations is not readable" in json.loads(capsys.readouterr().out)["hookSpecificOutput"]["additionalContext"]
    crl.main(["--log", missing, "--mark"])   # the rebuild script writes the log itself: nothing to say there
    assert capsys.readouterr() == ("", "")


# --- a post-run step stuck in the same failure (Orion's review of #4236, question 4) ---

def _step(ts: str, rest: str) -> str:
    return f"{ts} pid=1 head=abc {rest}\n"


def test_a_step_failing_the_same_way_twice_is_reported_and_clears_on_ok(tmp_path, capsys) -> None:
    # session-start drops a stuck step older than 72 h, so the stamps stay inside that window.
    now = datetime.now(timezone.utc).replace(microsecond=0)
    stamps = [(now - timedelta(hours=h)).strftime("%Y-%m-%dT%H:%M:%SZ") for h in (3, 2, 1)]
    unlisted = "READONLY_VIEW failed reason=view_shows_unlisted_column secret_col (not applied: needs DROP VIEW)"
    lines = [_step(stamps[0], "READONLY_VIEW ok columns=25 orion_readonly=select"),
             _step(stamps[1], unlisted),
             _step(stamps[2], unlisted)]
    out = crl.stuck_steps(lines)
    assert len(out) == 1 and "READONLY_VIEW" in out[0] and "reason=view_shows_unlisted_column" in out[0]
    assert stamps[2] in out[0]
    log = tmp_path / "log"
    log.write_text("".join(lines))
    crl.main(["--log", str(log), "--session-start"])
    assert "view_shows_unlisted_column" in json.loads(capsys.readouterr().out)["hookSpecificOutput"]["additionalContext"]
    assert crl.stuck_steps([*lines, _step("2026-12-02T11:00:00Z", "READONLY_VIEW ok columns=25")]) == []


def test_census_view_stuck_the_same_way_is_reported() -> None:
    line = "CENSUS_VIEW failed reason=still_wrong missing sql_sha=abc"
    assert crl.stuck_steps([_step("2026-12-08T05:00:00Z", line)]) == []
    out = crl.stuck_steps([_step("2026-12-08T05:00:00Z", line), _step("2026-12-08T06:00:00Z", line)])
    assert len(out) == 1 and "CENSUS_VIEW" in out[0] and "still_wrong" in out[0]


def test_one_failure_or_two_different_failures_are_not_stuck() -> None:
    a = _step("2026-12-02T09:00:00Z", "READONLY_VIEW failed reason=apply_failed rc=3")
    b = _step("2026-12-02T10:00:00Z", "READONLY_VIEW failed reason=read_failed rc=1")
    assert crl.stuck_steps([a]) == []
    assert crl.stuck_steps([a, b]) == []
    # Deliberate skips never report: circe has no sql-db, a kill switch is an operator's choice.
    assert crl.stuck_steps([_step("2026-12-02T09:00:00Z", "READONLY_VIEW skipped reason=no_sql_db_on_this_host")] * 3) == []
    off = "SANDBOX_SYNC skipped reason=disabled (ORION_POST_PULL_SANDBOX_SYNC=0)"
    assert crl.stuck_steps([_step("2026-12-02T09:00:00Z", off)] * 3) == []


def test_a_step_skipping_the_same_way_twice_is_reported() -> None:
    """Orion's review of #4236 round 2, q1: a step that skips every run is as blind as one that fails."""
    skip = "SANDBOX_SYNC skipped reason=turn_in_flight result=skipped_turn_in_flight_external"
    out = crl.stuck_steps([_step("2026-12-02T09:00:00Z", skip), _step("2026-12-02T10:00:00Z", skip)])
    assert len(out) == 1 and "SANDBOX_SYNC skipped the same way (reason=turn_in_flight)" in out[0]
    # The pre-round-2 circe wording stays quiet while it ages out of circe's log.
    old = "READONLY_VIEW skipped reason=no_sql_db_container"
    assert crl.stuck_steps([_step("2026-12-02T09:00:00Z", old)] * 2) == []


def test_service_grants_that_wait_for_a_person_are_reported() -> None:
    line = "SERVICE_GRANTS failed reason=needs_a_person for_a_person=orion-hub"
    out = crl.stuck_steps([_step("2026-12-23T04:00:00Z", line), _step("2026-12-23T05:00:00Z", line)])
    assert len(out) == 1 and "SERVICE_GRANTS failed the same way (reason=needs_a_person)" in out[0]


def test_sandbox_sync_and_consult_export_are_watched_too() -> None:
    """Round 2, q2: the other two never-fail post-run steps. A sandbox retry line counts as the step's next line."""
    lines = [_step("2026-12-02T09:00:00Z", "SANDBOX_SYNC failed reason=no_verdict rc=137"),
             _step("2026-12-02T10:00:00Z", "SANDBOX_SYNC retry failed reason=no_verdict rc=137"),
             _step("2026-12-02T09:00:00Z", "CONSULT_EXPORT failed reason=OSError: disk full"),
             _step("2026-12-02T10:00:00Z", "CONSULT_EXPORT failed reason=OSError: disk full")]
    out = crl.stuck_steps(lines)
    assert [o.split()[2] for o in out] == ["SANDBOX_SYNC", "CONSULT_EXPORT"]
    # A retry that synced clears it; a pending retry is not a stuck step.
    synced = _step("2026-12-02T11:00:00Z", "SANDBOX_SYNC retry ok result=synced workspace=/mnt/orion-fcc/repo")
    assert [o.split()[2] for o in crl.stuck_steps([*lines, synced])] == ["CONSULT_EXPORT"]
    pending = _step("2026-12-02T11:00:00Z", "SANDBOX_SYNC retry skipped reason=retry_already_pending")
    assert crl.stuck_steps([pending, pending]) == []


def test_a_failed_then_skipped_step_with_one_reason_is_not_stuck() -> None:
    a = _step("2026-12-02T09:00:00Z", "SANDBOX_SYNC failed reason=x")
    b = _step("2026-12-02T10:00:00Z", "SANDBOX_SYNC skipped reason=x")
    assert crl.stuck_steps([a, b]) == []


def test_a_stuck_step_older_than_the_window_is_silent() -> None:
    old = _step("2026-12-02T09:00:00Z", "READONLY_VIEW failed reason=apply_failed rc=3")
    later = datetime(2026, 12, 6, 9, 0, tzinfo=timezone.utc).timestamp()  # 96 h on
    assert crl.stuck_steps([old, old], now=later, max_age_hours=72.0) == []
    assert len(crl.stuck_steps([old, old], now=later, max_age_hours=120.0)) == 1


def test_two_same_blind_gate_failures_are_reported() -> None:
    """#4303: a BLIND_GATE failure reaches the session-start report, not only the pull's terminal."""
    f = "BLIND_GATE failed reason=arm_key problems=1 first=orion_readonly can read an arm key: x unswept=0"
    out = crl.stuck_steps([_step("2026-12-02T09:00:00Z", f), _step("2026-12-02T10:00:00Z", f)])
    assert len(out) == 1 and "BLIND_GATE" in out[0] and "reason=arm_key" in out[0]
    assert crl.stuck_steps([_step("2026-12-02T09:00:00Z", f), _step("2026-12-02T10:00:00Z", "BLIND_GATE ok unswept=0")]) == []


def test_a_readable_label_is_reported_after_one_blind_gate_line() -> None:
    """Orion's review of PR #5864, round 3, question 5: a readable arm waited a second run, 2 hours, before anyone was told."""
    leak = _step("2026-12-02T09:00:00Z", "BLIND_GATE failed reason=arm_column problems=1 kinds=arm_column first=x")
    slow = _step("2026-12-02T09:00:00Z", "BLIND_GATE failed reason=unswept problems=2 kinds=unswept first=x")
    mixed = _step("2026-12-02T09:00:00Z", "BLIND_GATE failed reason=grant_missing problems=2 kinds=blind_mark,grant_missing first=x")
    assert len(crl.stuck_steps([mixed])) == 1
    mark = _step("2026-12-02T09:00:00Z", "BLIND_GATE failed reason=row_mark problems=1 kinds=row_mark first=x")
    assert len(crl.stuck_steps([mark])) == 1          # the wiki promised it, the set left it out
    assert len(crl.stuck_steps([leak])) == 1 and crl.stuck_steps([slow]) == [] and len(crl.stuck_steps([slow, slow])) == 1


# --- a Claude session that deployed with no recorded yes (Orion's review of PR #5140, round 3) ---

def _board(at: str, session: str | None, service: str = "orion-hub", verb: str = "up -d") -> str:
    payload = {"session_id": session, "thread_summary": f"docker compose {verb} for services/{service}/docker-compose.yml"}
    return json.dumps({"at": f"2026-12-16T{at}:00.5+00:00", "type": "presence_upserted",
                       "payload": payload if session else {k: v for k, v in payload.items() if k != "session_id"}}) + "\n"


def _perm(at: str, event: str, session: str = "s1", to: str = "09:59") -> str:
    row = {"at": f"2026-12-16T{at}:00Z", "event": event, "session_id": session}
    if event == "ran":
        row["asked_at"] = f"2026-12-16T{to}:00Z"
    return json.dumps(row) + "\n"


AT_20 = datetime(2026, 12, 16, 20, 0, tzinfo=timezone.utc).timestamp()
FIRST = _perm("01:00", "refused", "other")      # the log exists from 01:00


@pytest.mark.parametrize("board,log,said", [
    ([_board("10:00", "s1")], [FIRST], "shows Juniper was not asked"),                                     # hook not loaded
    ([_board("10:00", "s1")], [FIRST, _perm("09:59", "refused")], "shows Juniper was not asked"),
    ([_board("10:00", "s1")], [FIRST, _perm("09:59", "asked")], "asked something but no yes is recorded"),           # a no, then a deploy
    ([_board("10:00", "s1")], [FIRST, _perm("09:59", "asked"), _perm("10:02", "ran")], None),              # yes; ran is written at the end
    ([_board("10:00", "s1")], [FIRST, _perm("09:59", "asked", "s2"), _perm("10:02", "ran", "s2")], "not asked"),   # another session's yes
    ([_board("19:59", "s1")], [FIRST, _perm("19:58", "asked")], None),                                     # still running
    ([_board("17:00", "s1")], [FIRST, _perm("09:59", "asked"), _perm("17:05", "ran")], None),              # the prompt waited 7 h
    ([_board("10:00", "s1")], [FIRST, _perm("09:59", "asked"), _perm("11:00", "asked"), _perm("11:05", "ran", to="11:00")],
     "no yes is recorded for this"),                                                                       # a later yes to something else
    ([_board("17:00", "s1")], [FIRST, _perm("09:59", "asked"), _perm("10:02", "ran")], "no yes is recorded for this"),   # an old yes
    ([_board("10:00", None)], [FIRST], None),                                                              # not a Claude session
    ([_board("10:00", "s1", verb="build")], [FIRST], None),
    ([_board("00:30", "s1")], [FIRST], None),                                                              # before the hook existed
    ([_board("10:00", "s1")], [], None),                                                                   # no log on this host
    (["not json docker compose \"session_id\"\n", '{"at": 5, "payload": {"session_id": "docker compose"}}\n'],
     [FIRST, "broken\n", '{"at": null, "event": "x"}\n', "[]\n"], None),
])
def test_a_deploy_with_no_recorded_yes_is_reported(board, log, said) -> None:
    out = crl.unasked_deploys(board, log, now=AT_20)
    assert len(out) == (1 if said else 0)
    if said:
        assert said in out[0] and "s1 started a deploy of orion-hub" in out[0] and "Tell Juniper" in out[0]


def test_one_session_is_one_report_and_old_ones_stop() -> None:
    board = [_board("10:00", "s1"), _board("10:05", "s1", "orion-thought")]
    [text] = crl.unasked_deploys(board, [FIRST], now=AT_20)
    assert "a deploy of orion-hub, orion-thought (last 2026-12-16T10:05:00Z)" in text
    assert crl.unasked_deploys(board, [FIRST], now=AT_20 + 80 * 3600) == []


def test_the_session_start_report_carries_it_without_a_rebuild_log(tmp_path, capsys, monkeypatch) -> None:
    (tmp_path / "board").write_text(_board("10:00", "s1"))
    (tmp_path / "permission").write_text(FIRST)
    monkeypatch.setattr(crl.time, "time", lambda: AT_20)
    crl.main(["--log", str(tmp_path / "missing"), "--session-start"])
    assert "s1 started a deploy of orion-hub" in json.loads(capsys.readouterr().out)["hookSpecificOutput"]["additionalContext"]


def test_an_applier_that_cannot_log_in_twice_is_reported() -> None:
    # Orion's review of PR #5151, question 5.
    f = "MIGRATION_APPLY failed reason=exit_2"
    out = crl.stuck_steps([_step("2026-12-12T03:00:00Z", f), _step("2026-12-13T03:00:00Z", f)])
    assert len(out) == 1 and "MIGRATION_APPLY" in out[0]
    assert crl.stuck_steps([_step("2026-12-12T03:00:00Z", f), _step("2026-12-13T03:00:00Z", "MIGRATION_APPLY ok")]) == []
    waiting = "MIGRATION_APPLY deferred"
    assert crl.stuck_steps([_step("2026-12-12T03:00:00Z", waiting)] * 2) == []


# --- a pull that rebuilt nothing (issue #5256) ---------------------------------------------------

DEC16 = datetime(2026, 12, 16, 12, 0, tzinfo=timezone.utc).timestamp()


def _pull(ts: str, pid: int, rest: str) -> str:
    return f"{ts} pid={pid} head=1dd861f06 {rest}\n"


# The shape of the 2026-12-16 run, with two of its 22 services.
ALL_REFUSED = [
    _pull("2026-12-16T09:54:00Z", 2921882, "RUN base=default services=orion-hub orion-mind recreate= "),
    _pull("2026-12-16T09:54:00Z", 2921882, "START orion-hub up -d --build"),
    _pull("2026-12-16T09:54:01Z", 2921882, "END rc=1 seconds=0 orion-hub up -d --build reason=dirty_main files=python3"),
    _pull("2026-12-16T09:54:01Z", 2921882, "START orion-mind up -d --build"),
    _pull("2026-12-16T09:54:02Z", 2921882, "END rc=1 seconds=0 orion-mind up -d --build reason=dirty_main files=python3"),
    _pull("2026-12-16T09:54:02Z", 2921882, "DONE rebuilt=0 failed=orion-hub orion-mind"),
]
STOPPED = _pull("2026-12-16T09:54:00Z", 5, "REFUSED reason=dirty_main services=orion-hub orion-mind migrations=1 files=python3 "
                "finish=scripts/rebuild_services_from_git_diff.sh")


@pytest.mark.parametrize("lines", [ALL_REFUSED, [STOPPED]])
def test_a_pull_that_rebuilt_nothing_is_reported_with_the_cause(lines) -> None:
    [text] = crl.undeployed_pull(lines, now=DEC16)
    assert "rebuilt 0 services" in text and "python3" in text
    assert "No later run in the log rebuilt: orion-hub orion-mind" in text
    assert crl.undeployed_pull(lines, now=DEC16 + 80 * 3600) == []


def test_the_report_keeps_what_is_still_not_rebuilt_and_ends_when_all_are() -> None:
    one = [_pull("2026-12-16T10:00:00Z", 6, "RUN base=default services=orion-hub recreate= "),
           _pull("2026-12-16T10:01:00Z", 6, "END rc=0 seconds=60 orion-hub up -d --build"),
           _pull("2026-12-16T10:01:00Z", 6, "DONE rebuilt=1 failed=")]
    [text] = crl.undeployed_pull([STOPPED, *one], now=DEC16)
    assert "rebuilt: orion-mind; 1 migration(s) not tried" in text and text.endswith("scripts/rebuild_services_from_git_diff.sh")
    # The next run could not read the database (exit_2): the migration was still not tried.
    [text] = crl.undeployed_pull([STOPPED, *one, _pull("2026-12-16T10:05:00Z", 4, "MIGRATION_APPLY failed reason=exit_2")], now=DEC16)
    assert "1 migration(s) not tried" in text
    rest = [_pull("2026-12-16T10:10:00Z", 7, "MIGRATION_APPLY ok"),
            _pull("2026-12-16T10:10:00Z", 7, "RUN base=default services=orion-mind recreate= "),
            _pull("2026-12-16T10:11:00Z", 7, "END rc=0 seconds=60 orion-mind up -d --build")]   # then killed: no DONE
    assert crl.undeployed_pull([STOPPED, *one, *rest], now=DEC16) == []
    # A build alone starts nothing, and a stack whose later step failed still waits.
    built = [_pull("2026-12-16T10:10:00Z", 7, "MIGRATION_APPLY ok"),
             _pull("2026-12-16T10:11:00Z", 7, "END rc=0 seconds=60 orion-mind build"),
             _pull("2026-12-16T10:11:00Z", 7, "END rc=0 seconds=60 orion-hub up -d --build"),
             _pull("2026-12-16T10:12:00Z", 7, "DONE rebuilt=0 failed=orion-hub orion-mind")]
    [text] = crl.undeployed_pull([STOPPED, *built], now=DEC16)
    assert text.endswith("scripts/rebuild_services_from_git_diff.sh --services 'orion-hub orion-mind'")


def test_a_run_that_rebuilt_some_services_is_not_an_undeployed_pull() -> None:
    assert crl.undeployed_pull([
        _pull("2026-12-16T09:54:00Z", 8, "RUN base=default services=orion-hub orion-mind recreate= "),
        _pull("2026-12-16T09:55:00Z", 8, "DONE rebuilt=1 failed=orion-mind")], now=DEC16) == []


def test_an_old_deferred_word_is_not_read_as_a_failed_service() -> None:
    # Until 2026-10-21 DONE lines could end in "deferred=<services>". Read as a failed service, "deferred=orion-hub" can
    # never be rebuilt, so on 2026-12-24 every session start reported a finished 38-service deploy as missing.
    old = [_pull("2026-10-21T05:10:00Z", 5, "RUN base=default services=orion-hub recreate= "),
           _pull("2026-10-21T05:10:33Z", 5, "DONE rebuilt=0 failed= deferred=orion-hub")]
    [text] = crl.undeployed_pull([*old, STOPPED], now=DEC16)
    assert "rebuilt: orion-hub orion-mind;" in text and "deferred=" not in text
    done = [_pull("2026-12-16T10:10:00Z", 7, "MIGRATION_APPLY ok"),
            _pull("2026-12-16T10:11:00Z", 7, "END rc=0 seconds=60 orion-hub up -d --build"),
            _pull("2026-12-16T10:11:00Z", 7, "END rc=0 seconds=60 orion-mind up -d --build"),
            _pull("2026-12-16T10:12:00Z", 7, "DONE rebuilt=2 failed=")]
    assert crl.undeployed_pull([*old, STOPPED, *done], now=DEC16) == []
    # The services that did fail on such a line still count.
    [text] = crl.undeployed_pull([_pull("2026-12-16T09:55:00Z", 8, "DONE rebuilt=0 failed=orion-mind deferred=orion-hub")], now=DEC16)
    assert "rebuilt: orion-mind." in text


def test_session_start_says_a_pull_rebuilt_nothing(tmp_path, capsys, monkeypatch) -> None:
    (tmp_path / "log").write_text("".join(ALL_REFUSED))
    monkeypatch.setattr(crl.time, "time", lambda: DEC16)
    crl.main(["--log", str(tmp_path / "log"), "--session-start"])
    assert "rebuilt 0 services" in json.loads(capsys.readouterr().out)["hookSpecificOutput"]["additionalContext"]


# --- one migration that did not land (issue #5630) -----------------------------------------------

MIG = "services/orion-sql-db/manual_migration_model_call_budget_v2.sql"
MIG_REFUSED = (f"2026-12-16T09:54:00+00:00 REFUSED {MIG} head=1dd861f061 host=athena "
               "reason=not safe to auto-apply: GENERATED in: CREATE TABLE IF NOT EXISTS\n")


def test_one_refused_migration_is_reported_at_session_start_until_it_is_applied(tmp_path, capsys, monkeypatch) -> None:
    (tmp_path / "log").write_text(_pull("2026-12-16T09:54:00Z", 9, "MIGRATION_APPLY failed reason=exit_1"))
    (tmp_path / "migrations").write_text(MIG_REFUSED)
    monkeypatch.setattr(crl.time, "time", lambda: DEC16)
    live = {Path(MIG).name: "MISSING"}
    monkeypatch.setattr(crl, "live_migration_status", lambda: live)
    crl.main(["--log", str(tmp_path / "log"), "--session-start"])
    text = json.loads(capsys.readouterr().out)["hookSpecificOutput"]["additionalContext"]
    assert MIG in text and "REFUSED" in text and "GENERATED in: CREATE TABLE" in text and "MISSING" in text
    live[Path(MIG).name] = "APPLIED"   # by hand: the log never says so, only the live check can
    crl.main(["--log", str(tmp_path / "log"), "--session-start"])
    assert capsys.readouterr().out == ""


def test_the_live_database_is_not_asked_when_every_file_landed() -> None:
    def ask():
        raise AssertionError("no open migration: no query")

    applied = MIG_REFUSED.replace("REFUSED", "APPLIED").replace("09:54", "10:54")
    assert crl.unapplied_migrations([MIG_REFUSED, applied, "2026-12-18T07:12:09Z hand-applied from a branch\n"], ask, now=DEC16) == []


def test_a_migration_cut_off_while_it_waited_for_a_backup_is_reported() -> None:
    lines = [MIG_REFUSED.replace("REFUSED", kind) for kind in ("DEFERRED", "BACKUP-WAIT")]   # then Ctrl-C
    assert len(crl.unapplied_migrations(lines, lambda: {Path(MIG).name: "MISSING"}, now=DEC16)) == 1


def test_a_destructive_file_left_to_a_person_is_said_then_ages_out() -> None:
    line = MIG_REFUSED.replace("REFUSED", "NEEDS-HUMAN")
    live = {Path(MIG).name: "MISSING"}
    assert len(crl.unapplied_migrations([line], lambda: live, now=DEC16)) == 1
    assert crl.unapplied_migrations([line], lambda: live, now=DEC16 + 30 * 86400) == []


def test_a_missing_migration_stays_reported_but_an_unknown_one_ages_out() -> None:
    month = DEC16 + 30 * 86400
    held = MIG_REFUSED.replace("REFUSED", "HELD")
    assert len(crl.unapplied_migrations([held], lambda: {Path(MIG).name: "MISSING"}, now=month)) == 1
    [text] = crl.unapplied_migrations([held], lambda: None, now=DEC16)
    assert "the live check gave no answer" in text
    assert crl.unapplied_migrations([held], lambda: {}, now=month) == []   # it answered, and this checkout has no such file


def test_a_live_check_that_cannot_run_is_said_for_as_long_as_it_lasts() -> None:
    """Orion's second review of PR #5762, question 2: a dead check must not let a real failure go quiet after 72 h."""
    month = DEC16 + 30 * 86400
    lines = [MIG_REFUSED.replace("model_call_budget", f"m{i}") for i in range(7)]
    by_hand = MIG_REFUSED.replace("REFUSED", "NEEDS-HUMAN")
    [text] = crl.unapplied_migrations([*lines, by_hand], lambda: None, now=month)
    assert "gave no answer here" in text and "7 older migration(s)" in text and "and 2 more" in text
    assert crl.unapplied_migrations([by_hand], lambda: None, now=month) == []


def test_the_live_check_reads_exit_1_as_an_answer_and_exit_2_as_none(tmp_path) -> None:
    (tmp_path / "scripts").mkdir()
    checker = tmp_path / "scripts" / "check_sql_migrations_applied.py"
    checker.write_text("print('[{\"name\": \"a.sql\", \"status\": \"MISSING\"}]'); raise SystemExit(1)\n")
    assert crl.live_migration_status(tmp_path) == {"a.sql": "MISSING"}
    checker.write_text("print('could not connect'); raise SystemExit(2)\n")
    assert crl.live_migration_status(tmp_path) is None


def test_grant_check_severe_kinds_alert_on_one_line_and_ordinary_kinds_wait_two() -> None:
    severe = [_pull("2026-12-16T09:54:00Z", 9,
                    "GRANT_CHECK failed kinds=grant_columns_missing,blind_grant_unfiled findings=2 tables=4")]
    assert len(crl.stuck_steps(severe, now=DEC16)) == 1
    write_priv = [_pull("2026-12-16T09:54:00Z", 9,
                        "GRANT_CHECK failed kinds=write_privilege findings=1 tables=4")]
    assert len(crl.stuck_steps(write_priv, now=DEC16)) == 1
    ordinary = [_pull("2026-12-16T09:54:00Z", 9,
                      "GRANT_CHECK failed kinds=grant_columns_missing findings=1 tables=4")]
    assert crl.stuck_steps(ordinary, now=DEC16) == []
    assert len(crl.stuck_steps(ordinary * 2, now=DEC16)) == 1
