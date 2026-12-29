"""The ladder watch's row for Orion: what one run said, built and published from the cron path."""
from __future__ import annotations

import importlib.util
import multiprocessing
import os
import stat
import sys
from datetime import date, datetime, timezone
from pathlib import Path

import pytest
from pydantic import ValidationError

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from orion import ladder_watch_record as rec  # noqa: E402
from orion import substrate_ladder_liveness as ll  # noqa: E402
from orion.schemas.ladder_watch import (  # noqa: E402
    LADDER_WATCH_RUN_CHANNEL,
    LADDER_WATCH_RUN_KIND,
    MAX_ITEM_CHARS,
    MAX_ITEMS,
    LadderWatchRunV1,
)
from orion.schemas.registry import resolve  # noqa: E402
from orion.sql_migration_drift import DriftReport, FileResult  # noqa: E402
from orion.vision_detection_rate_watch import DetectionRateResult, SpanCount  # noqa: E402

T = datetime(2026, 12, 24, 21, 30, tzinfo=timezone.utc)
ORGANS = {
    "organs": {
        "prime": {"acts": ["prime"], "families": ["prime"]},
        "camera": {"acts": ["vision.ask", "vision.room_arrival"]},
        "reverie": {"owed_acts": "asks", "families": ["thought.reverie"]},
    },
    "unproven_acts": {"vision.room_arrival": {"until": date(2027, 1, 31), "why": "never seen"}},
}
LIVE = [("prime", 9, T), ("vision.ask", 2, T)]


def _cli():
    spec = importlib.util.spec_from_file_location(
        "check_substrate_ladder_liveness", REPO / "scripts" / "check_substrate_ladder_liveness.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _acts(rows=LIVE, today=date(2026, 12, 24)):
    return ll.evaluate_organ_acts(rows, ORGANS, today)


def test_registered_in_both_registries_and_catalogued():
    assert resolve("LadderWatchRunV1") is LadderWatchRunV1
    text = (REPO / "orion/bus/channels.yaml").read_text(encoding="utf-8")
    assert f'name: "{LADDER_WATCH_RUN_CHANNEL}"' in text and f'message_kind: "{LADDER_WATCH_RUN_KIND}"' in text
    assert f'"{LADDER_WATCH_RUN_CHANNEL}"' in (REPO / "config/integration/organs.yaml").read_text(encoding="utf-8")


def test_an_ok_run_says_what_the_check_printed():
    acts = _acts()
    row = rec.build_watch_run(ll.LadderReport(organ_acts=acts), T)
    assert (row.watch_result, row.organ_acts_verdict, row.live_actors) == ("green", "ok", 2)
    assert row.organ_acts_line == acts.summary()
    assert row.waiting == ["vision.room_arrival (until 2027-01-31)"]
    assert row.owing == ["reverie"] and row.problems == [] and row.could_not_check == []
    came = rec.build_watch_run(ll.LadderReport(organ_acts=_acts([*LIVE, ("vision.room_arrival", 1, T)])), T)
    assert came.first_seen == ["vision.room_arrival"] and came.waiting == []


def test_a_problem_run_is_red_and_names_the_problem():
    row = rec.build_watch_run(ll.LadderReport(organ_acts=_acts([*LIVE, ("mystery", 3, T)])), T)
    assert (row.watch_result, row.organ_acts_verdict) == ("red", "problem")
    assert len(row.red_checks) == 1 and "mystery" in row.red_checks[0]
    assert len(row.problems) == 1 and "mystery" in row.problems[0] and "no organ claims it" in row.problems[0]


def test_ok_acts_inside_a_red_or_blind_watch_keep_their_own_verdict():
    blind = rec.build_watch_run(ll.LadderReport(organ_acts=_acts(), cannot_check=["skew: docker unreachable"]), T)
    assert (blind.watch_result, blind.organ_acts_verdict) == ("cannot_check", "ok")
    assert blind.could_not_check == ["skew: docker unreachable"]


@pytest.mark.parametrize("cannot, line", [
    (["organ_acts: OperationalError: permission denied for table grammar_acts"], "permission denied"),
    (["postgres: OperationalError: connection refused"], "connection refused"),
    ([], "the check did not run"),
])
def test_a_failed_read_is_cannot_check_and_never_green(cannot, line):
    row = rec.build_watch_run(ll.LadderReport(cannot_check=list(cannot)), T)
    assert (row.watch_result, row.organ_acts_verdict, row.live_actors) == ("cannot_check", "cannot_check", None)
    assert line in row.organ_acts_line and row.could_not_check and row.owing == []


@pytest.mark.parametrize("kw", [
    {"watch_result": "green", "organ_acts_verdict": "cannot_check"},
    {"watch_result": "cannot_check", "organ_acts_verdict": "cannot_check", "live_actors": 3},
    {"watch_result": "cannot_check", "organ_acts_verdict": "cannot_check", "owing": ["reverie"]},
    {"watch_result": "green", "organ_acts_verdict": "ok"},  # ok with no reading
    {"watch_result": "green", "organ_acts_verdict": "ok", "live_actors": 3, "problems": ["x"]},
    {"watch_result": "red", "organ_acts_verdict": "problem", "live_actors": 3, "red_checks": ["x"], "red_checks_total": 1},
    {"watch_result": "red", "organ_acts_verdict": "ok", "live_actors": 3},  # red, and does not say why
    {"watch_result": "green", "organ_acts_verdict": "ok", "live_actors": 3, "red_checks": ["x"], "red_checks_total": 1},
    {"watch_result": "red", "organ_acts_verdict": "ok", "live_actors": 3, "red_checks": ["x"], "red_checks_total": 2},
    {"watch_result": "red", "organ_acts_verdict": "ok", "live_actors": 3, "red_checks": ["x"]},
    {"watch_result": "green", "organ_acts_verdict": "ok", "live_actors": 3, "run_seq": 4},  # whose number?
    {"watch_result": "green", "organ_acts_verdict": "problem", "live_actors": 3, "problems": ["x"]},
    {"watch_result": "green", "organ_acts_verdict": "ok", "live_actors": 3, "could_not_check": ["skew"]},
    {"watch_result": "green", "organ_acts_verdict": "ok", "live_actors": 3, "organ_acts_line": "   "},
    {"watch_result": "green", "organ_acts_verdict": "ok", "live_actors": 3, "checked_at": datetime(2026, 12, 24)},
    {"watch_result": "green", "organ_acts_verdict": "ok", "live_actors": 3, "owing": [" "]},
])
def test_bad_shapes_refused(kw):
    with pytest.raises(ValidationError):
        LadderWatchRunV1(**{"checked_at": T, "organ_acts_line": "organ_acts: said", **kw})


def test_long_lists_and_long_items_are_cut_not_refused():
    many = [f"skew: container {i} " + "x" * 2000 for i in range(200)]
    row = rec.build_watch_run(ll.LadderReport(organ_acts=_acts(), cannot_check=many), T)
    assert len(row.could_not_check) == MAX_ITEMS and row.could_not_check[-1] == f"and {200 - MAX_ITEMS + 1} more"
    assert max(len(i) for i in row.could_not_check) <= MAX_ITEM_CHARS


def test_bus_url_comes_from_the_environment_then_only_that_key_of_the_root_env(tmp_path, monkeypatch):
    monkeypatch.delenv("ORION_BUS_URL", raising=False)
    assert rec.read_bus_url(str(tmp_path)) is None
    (tmp_path / ".env").write_text("POSTGRES_URI=postgresql://x\nORION_BUS_URL='redis://100.1.2.3:6379/0'\n")
    assert rec.read_bus_url(str(tmp_path)) == "redis://100.1.2.3:6379/0"
    monkeypatch.setenv("ORION_BUS_URL", "redis://other:6379/0")
    assert rec.read_bus_url(str(tmp_path)) == "redis://other:6379/0"


def test_record_publishes_the_row_and_never_raises(tmp_path, monkeypatch):
    monkeypatch.setenv("ORION_BUS_URL", "redis://bus:6379/0")
    sent = []
    ok, detail = rec.record(ll.LadderReport(organ_acts=_acts()), T, str(tmp_path), str(tmp_path / "state"), publish=lambda row, url: sent.append((row, url)))
    assert ok and sent[0][1] == "redis://bus:6379/0" and sent[0][0].run_id in detail and "organ_acts=ok" in detail
    env = rec.build_envelope(sent[0][0])
    assert env.kind == LADDER_WATCH_RUN_KIND and str(env.correlation_id) == sent[0][0].run_id
    assert LadderWatchRunV1.model_validate(env.payload) == sent[0][0]

    def boom(row, url):
        raise TimeoutError("bus did not answer")

    assert rec.record(ll.LadderReport(), T, str(tmp_path), str(tmp_path / "state"), publish=boom) == (False, "run_seq=2 TimeoutError: bus did not answer")
    monkeypatch.delenv("ORION_BUS_URL")
    ok, detail = rec.record(ll.LadderReport(), T, str(tmp_path), str(tmp_path / "state"), publish=boom)
    assert not ok and "ORION_BUS_URL is not set" in detail


def test_only_the_record_flag_publishes_and_a_failed_publish_is_loud(tmp_path, monkeypatch, capsys):
    cli = _cli()
    calls = []
    monkeypatch.setattr(cli, "build_report", lambda args: ll.LadderReport(organ_acts=_acts()))
    monkeypatch.setattr(rec, "record", lambda report, at, repo, state_dir: calls.append((at, state_dir)) or (False, "TimeoutError: bus"))
    assert cli.main([]) == cli.EXIT_OK and calls == []  # a hand run writes no row
    # The watch's own result stands, and the counter sits beside the watch's state file, not in the checkout.
    assert cli.main(["--record", "--state-file", str(tmp_path / "state.json")]) == cli.EXIT_OK
    assert len(calls) == 1 and calls[0][0].tzinfo is not None and calls[0][1] == str(tmp_path)
    assert "LADDER WATCH RECORD FAILED: TimeoutError: bus" in capsys.readouterr().err
    monkeypatch.setattr(rec, "record", lambda report, at, repo, state_dir: (True, "run_id=r1"))
    cli.main(["--record"])
    assert "watch run recorded run_id=r1" in capsys.readouterr().err


RED = {  # every red source of the watch, as the real report builds it: (report, how its key starts)
    "red_rungs": (dict(rungs=[ll.RungResult("grammar:orion-bus", "stale", None, None, 600.0)]), "rung:"),
    "red_skew": (dict(skew=[ll.SkewResult("orion/schemas/x.py", "orion-hub", "hub", "skew", "why")]), "skew:"),
    "red_migrations": (dict(migrations=DriftReport([FileResult("m.sql", True, T, "MISSING")], 30)), "migration:"),
    "red_detection_rates": (dict(detection_rates=[DetectionRateResult(
        "cam0", "silent", SpanCount(0, 0), 0.5, 7, "why")]), "rung:detection_rate:"),
    "red_alarm_pe_absence": (dict(alarm_pe_absence=ll.AlarmPeAbsenceResult((("node:x", 2),), T)), "alarm_pe_absence"),
    "red_organ_acts": (dict(organ_acts=ll.evaluate_organ_acts([*LIVE, ("mystery", 1, T)], ORGANS, T.date())), "organ_acts:"),
    "red_chronology_liveness": (dict(chronology_liveness=ll.ChronologyLivenessResult(
        problems=(ll.ChronologyLivenessProblem("arc_silent", "street", "street: 0 rows in 14d"),),
    )), "chronology_liveness:"),
    "red_visit_writers": (dict(visit_writers=[ll.VisitWriterResult("rooms", 9, 2, T)]), "visit_writer:"),
    "red_sight_unread": (dict(sight_unread=ll.SightUnreadResult(40, 40, T)), "sight_unread"),
}


def test_every_red_source_leaves_a_red_row_that_names_it():
    """The real red and the real keys together. A new red_* source must be added here and to the README table."""
    sources = {n for n in dir(ll.LadderReport) if n.startswith("red_") and n != "red_keys"}
    assert sources == set(RED)
    readme = (REPO / "scripts/README.md").read_text(encoding="utf-8")
    for name, (fields, start) in RED.items():
        report = ll.LadderReport(**{"organ_acts": _acts(), **fields})
        assert getattr(report, name) and report.red, name
        row = rec.build_watch_run(report, T)
        assert row.watch_result == "red" and row.red_checks_total == 1, name
        assert row.red_checks[0].startswith(start) and f"| `{start}` |" in readme, name


def test_a_broad_outage_is_counted_and_never_adds_a_made_up_check():
    many = [ll.SkewResult(f"orion/schemas/{i:03}.py", "orion-hub", "hub", "skew", "why") for i in range(100)]
    row = rec.build_watch_run(ll.LadderReport(organ_acts=_acts(), skew=many), T)
    assert len(row.red_checks) == MAX_ITEMS and row.red_checks_total == 100
    assert all(k.startswith("skew:") for k in row.red_checks)


def test_a_storm_of_one_kind_never_hides_another():
    fields = {k: v for f, _ in RED.values() for k, v in f.items()}
    fields["skew"] = [ll.SkewResult(f"orion/schemas/{i:03}.py", "orion-hub", "hub", "skew", "why") for i in range(100)]
    fields["rungs"] = [ll.RungResult(f"attention:{i:03}", "stale", None, None, 600.0) for i in range(100)]
    row = rec.build_watch_run(ll.LadderReport(**fields), T)
    assert len(row.red_checks) == MAX_ITEMS and row.red_checks_total == 207
    for _, start in RED.values():
        assert any(k.startswith(start) for k in row.red_checks), start
    assert any(k.startswith("rung:attention:") for k in row.red_checks)


def test_a_lost_row_leaves_a_skipped_number_and_a_stopped_watch_does_not(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("ORION_BUS_URL", "redis://bus:6379/0")
    stored = []

    def run(publish=lambda row, url: stored.append(row.run_seq)):
        return rec.record(ll.LadderReport(organ_acts=_acts()), T, str(tmp_path), str(tmp_path / "state"), publish=publish)

    def down(row, url):
        raise ConnectionError("bus down")

    run(), run(down), run()
    assert stored == [1, 3]  # run 2 happened and its row was lost
    capsys.readouterr()

    def killed(row, url):
        assert "watch run counted run_seq=4 run_counter=" in capsys.readouterr().err  # already in the log
        raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        run(killed)
    counter = tmp_path / "state" / rec.RUN_SEQ_FILE
    for bad in ("not a number", "", "7", "athena:t -5", "athena:t 99999999999", f"athena:t {rec.MAX_RUN_SEQ}", "x" * 300 + " 4"):
        counter.write_text(bad)
        ok, detail = run()  # the row still goes out, and says it could not be counted
        assert ok and stored[-1] is None and "run_seq=none (counter failed: ValueError" in detail
        assert "LADDER WATCH COUNTER FAILED" in capsys.readouterr().err
        assert counter.read_text() == bad  # never restarted quietly


def test_a_log_that_cannot_be_written_never_costs_the_row(tmp_path, monkeypatch):
    monkeypatch.setenv("ORION_BUS_URL", "redis://bus:6379/0")
    stored = []

    class Full:
        def write(self, text):
            raise OSError(28, "No space left on device")

        flush = lambda self: None  # noqa: E731

    monkeypatch.setattr(rec.sys, "stderr", Full())
    ok, _ = rec.record(ll.LadderReport(organ_acts=_acts()), T, str(tmp_path), str(tmp_path / "state"),
                       publish=lambda row, url: stored.append(row.run_seq))
    assert ok and stored == [1]


def test_a_write_that_fails_keeps_the_last_number(tmp_path, monkeypatch):
    (tmp_path / rec.RUN_SEQ_FILE).write_text("athena:t 41\n")

    def full(fd):
        raise OSError(28, "No space left on device")

    with monkeypatch.context() as m:
        m.setattr(rec.os, "fsync", full)
        with pytest.raises(OSError):
            rec.next_run_seq(str(tmp_path))
    assert rec.next_run_seq(str(tmp_path)) == ("athena:t", 42)


def test_the_new_number_and_its_folder_reach_the_disk(tmp_path, monkeypatch):
    done = []
    fsync, replace = os.fsync, os.replace
    monkeypatch.setattr(rec.os, "fsync", lambda fd: done.append("folder" if stat.S_ISDIR(os.fstat(fd).st_mode) else "file") or fsync(fd))
    monkeypatch.setattr(rec.os, "replace", lambda a, b: done.append("rename") or replace(a, b))
    rec.next_run_seq(str(tmp_path))
    assert done == ["file", "rename", "folder"]


def test_a_lost_counter_starts_again_under_a_new_name(tmp_path):
    first, one = rec.next_run_seq(str(tmp_path))
    assert rec.next_run_seq(str(tmp_path)) == (first, one + 1)
    (tmp_path / rec.RUN_SEQ_FILE).unlink()
    again, seq = rec.next_run_seq(str(tmp_path))
    assert seq == one == 1 and again != first


def _count_many(state_dir):
    return [rec.next_run_seq(state_dir) for _ in range(50)]


def test_two_runs_at_once_never_share_a_number(tmp_path):
    with multiprocessing.get_context("fork").Pool(6) as pool:
        got = [n for part in pool.map(_count_many, [str(tmp_path)] * 6, chunksize=1) for n in part]
    assert sorted(n for _, n in got) == list(range(1, 301)) and len({c for c, _ in got}) == 1


def test_the_card_goes_out_before_the_row(monkeypatch):
    """A bus that does not answer costs up to 10 s. That must not delay a red card."""
    cli = _cli()
    order = []
    monkeypatch.setattr(cli, "build_report", lambda args: ll.LadderReport(organ_acts=_acts()))
    monkeypatch.setattr(cli, "notify", lambda *a, **k: order.append("card") or cli.Escalation())
    monkeypatch.setattr(cli, "report_escalation", lambda esc, *, red: False)
    monkeypatch.setattr(rec, "record", lambda report, at, repo, state_dir: order.append("row") or (True, "run_id=r1"))
    cli.main(["--notify", "--record"])
    assert order == ["card", "row"]


def test_a_python_that_cannot_import_the_recorder_still_runs_the_watch(monkeypatch, capsys):
    cli = _cli()
    monkeypatch.setattr(cli, "build_report", lambda args: ll.LadderReport(organ_acts=_acts()))
    import orion

    monkeypatch.delattr(orion, "ladder_watch_record", raising=False)
    monkeypatch.setitem(sys.modules, "orion.ladder_watch_record", None)
    assert cli.main(["--record"]) == cli.EXIT_OK
    assert "LADDER WATCH RECORD FAILED" in capsys.readouterr().err


def test_cron_is_the_only_caller_of_the_record_flag():
    make = (REPO / "Makefile").read_text(encoding="utf-8")
    watch = make.split("\nsubstrate-ladder-watch:\n", 1)[1].split("\n\n", 1)[0]
    check = make.split("\nsubstrate-ladder-check:\n", 1)[1].split("\n\n", 1)[0]
    assert "--notify --record" in watch and "--record" not in check
