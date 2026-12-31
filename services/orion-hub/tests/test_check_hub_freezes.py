import importlib.util
import pathlib

PATH = pathlib.Path(__file__).resolve().parents[3] / "scripts" / "check_hub_freezes.py"
spec = importlib.util.spec_from_file_location("check_hub_freezes", PATH)
check = importlib.util.module_from_spec(spec)
spec.loader.exec_module(check)
LOG = "x hub_gc_watch installed"


def test_one_slow_answer_fails_and_no_answer_is_not_ok():
    assert check.summarize([0.01, 1.2], 0, LOG)[0] == 1
    assert check.summarize([0.01], 1, LOG)[0] == 1
    assert check.summarize([], 3, LOG)[0] == 2
    assert check.summarize([0.01, 0.9], 0, LOG)[0] == 0


def test_pauses_are_counted_from_one_second():
    log = "x hub_gc_pause sec=11.5 generation=2\nx hub_gc_pause sec=0.6 generation=1\nx hub_gc_set_aside pause_sec=0.30"
    lines = check.summarize([0.01], 0, log)[1]
    assert lines[1] == "hub_gc_pause of 1 s or more=1 longest=11.5s"
    assert lines[2].startswith("hub_gc_set_aside=1 hub_gc_let_go=0")


def test_a_log_that_could_not_be_read_is_not_ok():
    for log in (None, "", "-- No entries --"):
        code, lines = check.summarize([0.01], 0, log)
        assert code == 2 and "COULD NOT MEASURE" in lines[-1]
        assert check.summarize([5.0], 0, log)[0] == 1  # a freeze stays a freeze
