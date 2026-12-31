import importlib.util
import pathlib

import pytest

PATH = pathlib.Path(__file__).resolve().parents[3] / "scripts" / "check_hub_freezes.py"
spec = importlib.util.spec_from_file_location("check_hub_freezes", PATH)
check = importlib.util.module_from_spec(spec)
spec.loader.exec_module(check)

NOW = 1_798_750_000.0
HOUR = 3600
INSTALLED = (NOW - HOUR, "hub_gc_watch installed set_aside_from_sec=0.25 rss_mb=300")


def let_go(at, sec=12.0, rss=13_000, rising=0):
    return (at, f"hub_gc_let_go sec={sec} set_aside_times=9 frozen=60000000 freed=400000 ordinary=20000 "
                f"rss_mb_before=13100 rss_mb={rss} rising_nights={rising}")


def run(waits, lines, failed=0, **kw):
    return check.summarize([(NOW - 100, w) for w in waits], failed, lines, NOW, **kw)


def test_one_slow_answer_fails_and_no_answer_is_not_ok():
    assert run([0.01, 1.2], [INSTALLED])[0] == 1
    assert run([0.01], [INSTALLED], failed=1)[0] == 1
    assert run([], [INSTALLED], failed=3)[0] == 2
    assert run([0.01, 0.9], [INSTALLED])[0] == 0


def test_a_wait_the_nightly_let_go_explains_is_planned():
    # asked at NOW-100, the let-go ran from NOW-101 to NOW-89
    code, out = run([11.0], [INSTALLED, let_go(NOW - 89)])
    assert code == 0 and "slower_than_1s=0 planned=1" in out[0]
    # a freeze of the same length straight after it, or straight before it, is still a freeze
    assert run([12.5], [INSTALLED, let_go(NOW - 99)])[0] == 1
    assert run([12.5], [INSTALLED, let_go(NOW - 76)])[0] == 1
    assert run([11.0], [INSTALLED, let_go(NOW - 50)])[0] == 1  # another time
    assert run([60.0], [INSTALLED, let_go(NOW - 89)])[0] == 1  # far longer than the let-go
    assert run([11.0], [INSTALLED, let_go(NOW - 89)], failed=1)[0] == 1


def test_pauses_are_counted_from_one_second_and_without_the_let_go():
    lines = [INSTALLED, (NOW - 900, "hub_gc_pause sec=11.5 generation=2"), (NOW - 800, "hub_gc_pause sec=0.6 generation=1"),
             let_go(NOW - 700), (NOW - 699, "hub_gc_pause sec=11.0 generation=2"),
             (NOW - 9 * HOUR, "hub_gc_pause sec=15.0 generation=2")]
    assert "of 1 s or more=1 longest=11.5s" in run([0.01], lines)[1][1]
    assert "of 1 s or more=2 longest=15.0s" in run([0.01], lines, log_hours=10)[1][1]


def test_a_log_without_the_new_lines_is_not_ok():
    """An unreadable log, or a Hub that runs the old code."""
    for lines in ([], [(NOW - 60, "hub_gc_pause sec=0.6 generation=1")]):
        code, out = run([0.01], lines)
        assert code == 2 and any("COULD NOT MEASURE" in o for o in out)
        assert run([5.0], lines)[0] == 1  # a freeze stays a freeze


def test_a_let_go_that_did_not_run_fails():
    aside = "hub_gc_set_aside pause_sec=0.30 set_aside_sec=0.000 times=4 rss_mb=13000 let_go_or_start={}"
    assert run([0.01], [(NOW - 60, aside.format("2026-12-30T11:30:12Z"))])[0] == 1
    on_time = (NOW - 60, aside.format("2026-12-31T11:30:12Z"))
    assert run([0.01], [INSTALLED, on_time])[0] == 0
    # The journal is cut by size: a let-go that ran but is no longer in it says nothing about memory.
    assert run([0.01], [on_time])[0] == 2


def test_the_longest_set_aside_is_named():
    line = "hub_gc_watch installed set_aside_from_sec=0.25 set_aside_sec=1.250 rss_mb=300"
    assert "setting aside itself took at most 1.250s" in run([0.01], [(NOW - 60, line)])[1]


def test_without_a_journal_it_says_where_to_run(monkeypatch, capsys):
    monkeypatch.setattr(check.shutil, "which", lambda _: None)
    monkeypatch.setattr("sys.argv", ["check_hub_freezes.py"])
    assert check.main() == 2 and "on athena itself" in capsys.readouterr().out


@pytest.mark.parametrize("rss, rising, code", [(13_000, 2, 0), (16_001, 0, 1), (13_400, 3, 1)])
def test_memory_after_the_let_go(rss, rising, code):
    assert run([0.01], [INSTALLED, let_go(NOW - 1000, rss=rss, rising=rising)])[0] == code


def test_nights_before_a_restart_do_not_count():
    assert run([0.01], [let_go(NOW - 2 * HOUR, rising=3), INSTALLED])[0] == 0


def test_journal_lines_are_read():
    text = "1798749000.123456 athena orion-athena-hub[3094]: x hub_gc_watch installed\n-- No entries --"
    assert [at for at, _ in check.parse(text)] == [1798749000.123456]
