from scripts.analysis.replay_named_relief import fates, headroom

T = "2026-12-20T{}:00+00:00"


def test_headroom_counts_waits_late_starts_and_jobs_that_never_ran():
    got = headroom([
        {"first_bid": T.format("10:00"), "started": T.format("10:10"), "deadline": T.format("12:00")},
        {"first_bid": T.format("10:00"), "started": T.format("13:00"), "deadline": T.format("12:00")},
        {"first_bid": T.format("10:00"), "started": None, "deadline": T.format("12:00")},
    ])
    assert (got["jobs"], got["started"], got["never_started"], got["started_after_deadline"]) == (3, 2, 1, 1)
    assert got["wait_min_median"] == 95.0 and got["wait_min_max"] == 180.0


def test_no_jobs_is_unknown_not_zero():
    assert headroom([])["wait_min_median"] is None


def test_an_open_concern_is_not_an_unserved_one():
    got = fates([
        {"closed_at": T.format("10:00"), "note": "settled: carried", "had_take_on": True},
        {"closed_at": T.format("10:00"), "note": "displaced: by x", "had_take_on": False},
        {"closed_at": None, "note": None, "had_take_on": False},
    ])
    assert (got["closed"], got["open"], got["had_take_on"]) == (2, 1, 1)
    assert got["by_end"]["displaced"] == {"n": 1, "had_take_on": 0}
