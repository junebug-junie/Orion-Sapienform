"""orion.rhythm.bands.band_verdict: the band check the measure pass logs, as a value the census can carry
(Orion's review of PR #4859, round 3, question 3)."""
from orion.rhythm.bands import BAND_MAX_SEC, BAND_MIN_SEC, SOURCE_MISMATCH_FACTOR, band_verdict


def test_in_band_is_none_and_each_edge_names_its_side():
    assert band_verdict(1, 120.0, 200.0, False) is None
    assert band_verdict(1, 120.0, BAND_MIN_SEC[1], False) is None and band_verdict(1, 120.0, BAND_MAX_SEC[1], False) is None
    assert band_verdict(1, 120.0, 60.0, False) == "below_band"
    assert band_verdict(1, 300.0, 720.0, False) == "above_band"  # live physiology on 2026-12-09


def test_a_gap_ten_times_the_period_is_a_source_mismatch_not_a_band_alarm():
    assert band_verdict(1, 300.0, SOURCE_MISMATCH_FACTOR * 300.0 + 1, False) == "source_mismatch"
    assert band_verdict(1, 300.0, 3616.0, False) == "source_mismatch"  # live curiosity_investigation


def test_unchecked_clocks_get_no_verdict():
    assert band_verdict(1, None, 9999.0, False) is None   # event-driven
    assert band_verdict(1, 120.0, 9999.0, True) is None   # burst
    assert band_verdict(1, 120.0, None, False) is None    # no gap
    assert band_verdict(99, 120.0, 200.0, False) is None  # band with no range
