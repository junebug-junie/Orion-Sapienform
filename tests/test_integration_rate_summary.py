"""The coverage summary splits a few high-volume writers out of the headline rate.

The counts are the same ones use_rate already returns. The 1-in-10 cut is only which names
fit on the last line. Both groups must add back up to the headline.
"""

import pytest

from orion.integration.coverage import FLOOD_DENOMINATOR, FLOOD_NUMERATOR, use_rate_summary

# Shape of the live 24 h ending 2026-12-11 18:51Z. A fixture, not a fresh read.
LIVE_DAY = [
    ("prediction", 806, 3),
    ("metacognition", 653, 2),
    ("body", 472, 1),
    ("camera", 440, 0),
    ("chat", 95, 2),
    ("reading", 75, 0),
    ("memory", 54, 1),
    ("curiosity", 15, 1),
    ("prime", 10, 1),
    ("personality", 8, 2),
    ("painting", 7, 0),
    ("wants", 3, 1),
    ("dream", 2, 0),
    ("intention", 1, 1),
    ("day_letter", 1, 0),
    ("field_goals", 1, 0),
    ("projects", 1, 1),
    ("rhythm", 1, 0),
]


def _organs(rows):
    return [{"organ": name, "experiences": n, "cites_received": used} for name, n, used in rows]


def _summary(**kwargs):
    return use_rate_summary(**kwargs)


def test_live_day_names_the_four_volume_organs_and_the_rest_adds_up():
    lines = _summary(used=16, experiences=2645, closed=["curiosity", "body"], registered=21,
                     organs=_organs(LIVE_DAY))
    assert lines[0].startswith("experience use rate: 16 / 2645 = 0.60%")
    assert "Cited at least once: 2 of 21 (curiosity, body)." in lines[0]
    flood = lines[1]
    assert flood.startswith(
        "flood, each wrote at least 1 in 10 of this window's registered rows: "
        "prediction 3/806, metacognition 2/653, body 1/472, camera 0/440 "
        "(together 6/2371 = 0.25%). The rest: 10/274 = 3.65%."
    )
    assert "chat" not in flood.split("The rest:")[0]


def test_a_quiet_window_does_not_invent_a_flood():
    # 15 organs, 2 rows each. 2 is under 1 in 10 of 30, so nobody is named.
    rows = [(f"o{i}", 2, 0) for i in range(15)]
    lines = _summary(used=0, experiences=30, closed=[], registered=15, organs=_organs(rows))
    assert lines[1] == "no organ wrote 1 in 10 of this window's registered rows."


def test_no_experiences_is_one_line():
    lines = _summary(used=0, experiences=0, closed=[], registered=4, organs=_organs([("prime", 0, 0)]))
    assert lines == [
        "experience use rate: 0 / 0 = n/a (cited by another organ within 24 h). "
        "Cited at least once: 0 of 4 (none)."
    ]


def test_an_organ_at_exactly_one_in_ten_is_named():
    assert (FLOOD_NUMERATOR, FLOOD_DENOMINATOR) == (1, 10)
    rows = [("camera", 10, 0), ("chat", 90, 9)]
    lines = _summary(used=9, experiences=100, closed=["chat"], registered=2, organs=_organs(rows))
    assert "chat 9/90, camera 0/10" in lines[1]
    assert "The rest: 0/0." in lines[1]
    assert "1 in 10 of this window's registered rows" in lines[1]


def test_a_row_with_no_used_count_is_refused():
    with pytest.raises(ValueError, match="no used count"):
        _summary(used=5, experiences=100, closed=[], registered=2, organs=[
            {"organ": "a", "experiences": 60},
            {"organ": "b", "experiences": 40, "cites_received": 0},
        ])


def test_a_flood_line_is_withheld_when_the_rows_do_not_add_up():
    # Neither live caller builds this input. The letter passes use_rate objects. The report
    # copies cites_received from the same use_rate headline. This is insurance, not coverage
    # of a path that runs today.
    lines = _summary(used=5, experiences=100, closed=["a"], registered=2,
                     organs=_organs([("a", 60, 0), ("b", 40, 0)]))
    assert lines[1] == "flood line withheld: organ rows 0/100, headline 5/100."
    assert "together" not in lines[1]


def test_one_use_rate_result_is_not_withheld():
    from datetime import datetime, timezone

    from orion.integration.organs import load_organs
    from orion.temporal_self.now import use_rate

    rate = use_rate(
        {"reading_turn": 4, "gpu_wait": 2},
        [("reading_turn:a", "reading_turn", "prime")],
        window_start=datetime(2026, 12, 10, tzinfo=timezone.utc),
        window_end=datetime(2026, 12, 11, tzinfo=timezone.utc),
        registry=load_organs(),
    )
    shared = dict(used=rate.used_by_other, experiences=rate.experiences,
                  closed=list(rate.closed_organs), registered=rate.registered_organs)
    from_objects = use_rate_summary(**shared, organs=rate.organs)
    from_dicts = use_rate_summary(**shared, organs=[
        {"organ": o.organ, "experiences": o.experiences, "cites_received": o.used_by_other}
        for o in rate.organs])
    assert from_objects == from_dicts
    assert not any("withheld" in line for line in from_objects)


def test_two_used_counts_that_disagree_are_refused():
    with pytest.raises(ValueError, match="cites_received"):
        _summary(used=1, experiences=10, closed=[], registered=1, organs=[{
            "organ": "a", "experiences": 10, "used_by_other": 1, "cites_received": 0,
        }])
    lines = _summary(used=1, experiences=10, closed=["a"], registered=1, organs=[{
        "organ": "a", "experiences": 10, "used_by_other": 1, "cites_received": 1,
    }])
    assert "withheld" not in lines[1]


def test_a_row_missing_its_name_or_its_experiences_is_refused():
    with pytest.raises(ValueError, match="missing organ or experiences"):
        _summary(used=0, experiences=1, closed=[], registered=1,
                 organs=[{"experiences": 1, "cites_received": 0}])


def test_the_read_clock_is_printed_on_the_headline():
    from datetime import datetime, timezone

    when = datetime(2026, 12, 11, 7, 24, 58, tzinfo=timezone.utc)
    lines = _summary(used=23, experiences=2679, closed=["dream"], registered=21,
                     organs=_organs([("dream", 1, 1), ("prediction", 2678, 22)]),
                     read_at=when)
    assert lines[0].endswith(" Read at 2026-12-11T07:24:58+00:00.")
    with pytest.raises(ValueError, match="timezone"):
        _summary(used=0, experiences=0, closed=[], registered=1, organs=[],
                 read_at=datetime(2026, 12, 11, 7, 24, 58))


def test_a_window_under_ten_rows_does_not_call_every_writer_a_flood():
    lines = _summary(used=1, experiences=6, closed=["reading"], registered=2,
                     organs=_organs([("reading", 4, 1), ("body", 2, 0)]))
    assert lines[1] == (
        "this window has 6 registered rows, under 10, so the cut of "
        "1 in 10 of this window's registered rows is not applied."
    )
    assert "flood," not in lines[1]


def test_the_summary_refuses_positional_arguments():
    with pytest.raises(TypeError):
        use_rate_summary(9, 100, ["chat"], 2, _organs([("chat", 90, 9)]))
