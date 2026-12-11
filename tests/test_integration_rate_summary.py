"""The coverage summary splits a few high-volume writers out of the headline rate.

The counts are the same ones use_rate already returns. The 1-in-10 cut is only which names
fit on the last line. Both groups must add back up to the headline.
"""

from orion.integration.coverage import FLOOD_SHARE, use_rate_summary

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


def test_live_day_names_the_four_volume_organs_and_the_rest_adds_up():
    lines = use_rate_summary(16, 2645, ["curiosity", "body"], 21, _organs(LIVE_DAY))
    assert lines[0].startswith("experience use rate: 16 / 2645 = 0.60%")
    assert "Cited at least once: 2 of 21 (curiosity, body)." in lines[0]
    flood = lines[1]
    assert flood.startswith(
        "flood, each wrote at least 1 in 10 of the rows: "
        "prediction 3/806, metacognition 2/653, body 1/472, camera 0/440 "
        "(together 6/2371 = 0.25%). The rest: 10/274 = 3.65%."
    )
    assert "chat" not in flood.split("The rest:")[0]


def test_a_quiet_window_does_not_invent_a_flood():
    # 15 organs, 2 rows each. 2 is under 1 in 10 of 30, so nobody is named.
    rows = [(f"o{i}", 2, 0) for i in range(15)]
    lines = use_rate_summary(0, 30, [], 15, _organs(rows))
    assert lines[1] == "no organ wrote 1 in 10 of the rows."


def test_no_experiences_is_one_line():
    lines = use_rate_summary(0, 0, [], 4, _organs([("prime", 0, 0)]))
    assert lines == [
        "experience use rate: 0 / 0 = n/a (cited by another organ within 24 h). "
        "Cited at least once: 0 of 4 (none)."
    ]


def test_an_organ_at_exactly_one_in_ten_is_named():
    assert FLOOD_SHARE == 0.10  # the integer compare in use_rate_summary is n * 10 >= total
    rows = [("camera", 10, 0), ("chat", 90, 9)]
    lines = use_rate_summary(9, 100, ["chat"], 2, _organs(rows))
    assert "chat 9/90, camera 0/10" in lines[1]
    assert "The rest: 0/0." in lines[1]
