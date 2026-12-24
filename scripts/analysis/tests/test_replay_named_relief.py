from scripts.analysis.replay_named_relief import GRANTED, RELEASED, fates, headroom

T = "2026-12-20T{}:00+00:00"


def run(events, terminal="completed", **kw):
    return {"run_id": "r", "created_at": T.format("10:00"), "terminal": terminal,
            "events": [{"event": e, "at": T.format(at)} for e, at in events], **kw}


def test_a_second_wait_after_a_retry_counts():
    got = headroom([run([(GRANTED, "10:10"), (RELEASED, "11:00"), (GRANTED, "11:30"), (RELEASED, "12:00")])])
    assert got["gpu_wait_min"]["max"] == 40.0  # 10 + 30; the last release is followed by no grant


def test_a_run_that_died_waiting_is_lost_and_one_still_queued_is_not():
    got = headroom([run([], terminal="failed"), run([], terminal=None), run([(GRANTED, "10:05")])])
    assert (got["runs"], got["lost"], got["still_waiting"], got["gpu_wait_min"]["n"]) == (3, ["r"], 1, 1)


def test_the_wait_before_the_run_exists_is_shown_apart():
    got = headroom([run([(GRANTED, "10:05")], taken_at=T.format("08:00"))])
    assert got["before_run_min"]["max"] == 120.0 and got["gpu_wait_min"]["max"] == 5.0


def test_no_runs_is_unknown_not_zero():
    assert headroom([])["gpu_wait_min"]["median"] is None


def test_an_open_concern_is_not_an_unserved_one():
    got = fates([
        {"closed_at": T.format("10:00"), "note": "settled: carried", "had_take_on": True},
        {"closed_at": T.format("10:00"), "note": "displaced: by x", "had_take_on": False},
        {"closed_at": None, "note": None, "had_take_on": False},
    ])
    assert (got["closed"], got["open"], got["had_take_on"]) == (2, 1, 1)
    assert got["by_end"]["displaced"] == {"n": 1, "had_take_on": 0}
