"""What a stored motion fit says the pace table and the stillness threshold should be (policy.py),
and the numbers that reasoning put into pace_policy.py — re-derived here, with no database.

The point of these tests is not that the arithmetic runs. It is that the two numbers the car runs on
are the ones the receipts support, that a bin too thin to describe anything sets nothing, and that a
fit which cannot support a number says so instead of inventing one.
"""

from __future__ import annotations

import pytest

from orion.embodiment.roam import learn, pace_policy, policy

TICK = 0.25


def _bin(lo, hi, samples, per_s, stuck=0.0, p95=None):
    b = {"speed_lo": lo, "speed_hi": hi, "samples": samples, "seconds": samples * TICK,
         "shift_per_s": per_s, "stuck_share": stuck}
    if p95 is not None:
        b["shift_p95_per_s"] = p95
    return b


def _fit(*bins):
    return {"model_id": "motion-test", "fitted_at": "2026-12-28T00:00:00+00:00", "segments": 1,
            "samples": sum(b["samples"] for b in bins), "bins": list(bins)}


# The live row pace_policy.py was derived from: motors off reads 1.99 px/s, 65-96 is tiny-n,
# 97-128 and 129-160 are the two speeds the body has actually driven at.
LIVE = pace_policy.BINS


# ---------------------------------------------------------------- the pins that tie it together
def test_the_checked_in_numbers_are_what_the_fit_derives() -> None:
    """pace_policy.py is not allowed to drift from the fit row it quotes. Clean still camera p95 is
    quantized zero, so pace speeds are endorsed while stall_shift_px stays on the 0.5 fallback."""
    assert sum(b["samples"] for b in pace_policy.BINS) == pace_policy.SAMPLES
    pol = policy.policy_from_fit(pace_policy.FIT, tick_s=pace_policy.TICK_S, table=pace_policy.PACE_SPEEDS)
    assert pol.fallback is True
    assert pol.endorsed == ("97-128", "129-160")
    assert pol.pace_speeds == pace_policy.PACE_SPEEDS == {"slow": 110, "cruise": 150, "fast": 160}
    assert pol.stall_shift_px == pace_policy.STALL_SHIFT_PX == 0.5
    assert pol.diff_against(pace_policy.PACE_SPEEDS, pace_policy.STALL_SHIFT_PX) == ()


def test_the_same_fit_moves_the_hand_picked_table_and_says_which_way() -> None:
    """Read against the constants the body ran on before this change, the clean fit moves only
    fast 200 -> 160; slow, cruise, and stall_shift_px (0.5) stand."""
    pol = policy.policy_from_fit(pace_policy.FIT, table=policy.FALLBACK_PACE_SPEEDS)
    assert pol.pace_speeds == {"slow": 110, "cruise": 150, "fast": 160}
    assert pol.diff_against(policy.FALLBACK_PACE_SPEEDS, policy.FALLBACK_STALL_SHIFT_PX) == (
        "fast: 200 -> 160",)


def test_the_pace_words_and_the_fallbacks_match_the_table_they_read() -> None:
    from orion.embodiment.body_motion_table import ROAM_PACE_ORDER, ROAM_PACE_SPEEDS

    assert policy.PACE_ORDER == ROAM_PACE_ORDER
    assert policy.FALLBACK_PACE_SPEEDS == {"slow": 110, "cruise": 150, "fast": 200}, "the hand values stay the hand values"
    assert pace_policy.PACE_SPEEDS == ROAM_PACE_SPEEDS, "the car and the receipts file agree"
    assert pace_policy.TICK_S == TICK


# ------------------------------------------------------------------- what a bin may set
def test_a_bin_too_thin_to_describe_anything_sets_nothing() -> None:
    """The live fit's 65-96 bin has 23 samples, a 34.8% stuck share and about 122 px of travel — the
    starting point nobody reached. Quoting it as a finding is how a number gets a body."""
    keep, notes = policy.endorsed_bins(policy.bins_of(_fit(*LIVE)), TICK)
    assert [b.name for b in keep] == ["97-128", "129-160"]
    assert notes == ["65-96: 23 samples is under 30, sets nothing"]


def test_a_speed_the_fit_watched_the_car_move_at_keeps_its_number() -> None:
    keep, _ = policy.endorsed_bins(policy.bins_of(_fit(*LIVE)), TICK)
    speeds, why = policy.pace_speeds(keep, {"slow": 110, "cruise": 150, "fast": 160}, tick_s=TICK)
    assert speeds == {"slow": 110, "cruise": 150, "fast": 160}
    assert sum(1 for w in why if "measured in the" in w) == 3, "each one names the bin that receipts it"


def test_a_pace_with_no_receipt_becomes_the_fastest_edge_the_fit_has() -> None:
    """200 was in the table for a year and no segment has ever recorded a speed above 160. A bin
    cannot resolve an interior number, so the edge is the only honest replacement."""
    pol = policy.policy_from_fit(_fit(_bin(0, 0, 100, 2.0), _bin(129, 160, 200, 16.0)),
                                table=policy.FALLBACK_PACE_SPEEDS)
    assert pol.pace_speeds == {"slow": 160, "cruise": 160, "fast": 160}
    assert any("no receipt for that speed" in n and "129-160 at 160" in n for n in pol.notes)


def test_a_pace_is_never_slower_than_the_one_before_it() -> None:
    """A ceiling below a standing pace is not this module's business (the Pi cuts it), but a
    replacement never leaves the table running backwards."""
    speeds, why = policy.pace_speeds(policy.bins_of(_fit(_bin(0, 0, 100, 2.0), _bin(129, 160, 200, 16.0))),
                                     {"slow": 110, "cruise": 150, "fast": 200}, tick_s=TICK, ceiling=140)
    assert speeds == {"slow": 140, "cruise": 150, "fast": 150}
    assert any("never slower than the one before it" in w for w in why)


def test_a_bin_that_does_not_clear_the_noise_is_not_called_a_mover() -> None:
    """Motors-off p95 jitter of 2.5 px/tick and a "driving" bin at 3.0 px/tick: that is not a speed, it
    is the camera moving on its own. Refusing it is what keeps the stuck clock from being reset."""
    keep, notes = policy.endorsed_bins(
        policy.bins_of(_fit(_bin(0, 0, 100, 2.0, p95=10.0), _bin(129, 160, 200, 12.0))), TICK)
    assert keep == []
    assert notes == ["129-160: 3.00px/tick is not 2.0x the noise floor 2.50px, sets nothing"]


# ------------------------------------------------------- the stillness threshold and its bounds
def test_the_threshold_sits_between_the_noise_and_the_slowest_thing_that_moves() -> None:
    bins = policy.bins_of(_fit(
        _bin(0, 0, 163, 1.0, p95=1.991), _bin(97, 128, 565, 20.0342), _bin(129, 160, 1145, 16.1375)))
    value, note = policy.stall_shift_px(bins, TICK)
    assert value == 1.42
    noise = policy.noise_per_tick(bins, TICK)
    assert round(noise, 4) == 0.4978
    assert value >= policy.STALL_MIN_OVER_NOISE * noise, "not noise"
    assert value <= policy.STALL_MAX_SHARE_OF_SLOWEST * (16.1375 * TICK), "not a car that is moving"
    assert "noise floor 0.50px/tick" in note and "slowest mover 4.03px/tick" in note and "(129-160)" in note


def test_quantized_zero_noise_floor_keeps_fallback_without_zero_division() -> None:
    """When the clean still camera reads 0.0 px/tick at p95, stall_shift_px returns None (honest
    fallback) instead of dividing by zero or inventing a threshold."""
    bins = policy.bins_of(_fit(*LIVE))
    assert policy.noise_per_tick(bins, TICK) == 0.0
    value, note = policy.stall_shift_px(bins, TICK)
    assert value is None and "quantized zero" in note


def test_coasting_ticks_after_driving_are_excluded_from_stopped_noise_floor() -> None:
    """A stopped sample immediately after a non-zero motor command is coasting, not camera noise."""
    trace = [
        [0, 150, 150, 80, 40, 0],
        [250, 0, 0, 80, 160, 0],   # coasting tick: prev_speed=150 -> excluded
        [500, 0, 0, 80, 0, 0],     # truly still
        [750, 0, 0, 80, 0, 0],     # truly still
        [1000, 0, 0, 80, 0, 0],
    ]
    model = learn.fit([{"segment_id": "s1", "roam_id": "r1", "trace": trace, "events": []}])
    stopped = next(b for b in model["bins"] if b["speed_hi"] == 0)
    assert stopped["samples"] == 2
    assert stopped["shift_p95_per_s"] == 0.0


def test_the_noise_floor_requires_p95_and_refuses_mean_only_rows() -> None:
    """A pre-percentile row without shift_p95_per_s cannot set a stillness threshold (never falls
    back to the mean)."""
    with_spread = policy.bins_of(_fit(_bin(0, 0, 163, 1.0, p95=3.0), _bin(129, 160, 200, 20.0)))
    without = policy.bins_of(_fit(_bin(0, 0, 163, 1.0), _bin(129, 160, 200, 20.0)))
    assert policy.noise_per_tick(with_spread, TICK) == 0.75
    assert policy.noise_per_tick(without, TICK) is None
    assert policy.stall_shift_px(with_spread, TICK)[0] == 1.94
    assert policy.stall_shift_px(without, TICK)[0] is None


def test_a_fit_with_no_room_between_the_two_refuses_the_number() -> None:
    """Noise p95 1.0 px/tick, slowest mover 2.5: any threshold would sit on one of them. The honest
    answer is that this fit cannot set the threshold, not a number that happens to be between."""
    value, note = policy.stall_shift_px(
        policy.bins_of(_fit(_bin(0, 0, 100, 1.0, p95=4.0), _bin(97, 128, 100, 10.0))), TICK)
    assert value is None
    assert "leave no room" in note


def test_a_fit_with_nothing_stopped_learned_says_nothing_about_stillness() -> None:
    """Without a motors-off bin there is no noise floor, so nothing here may name a threshold. The
    fallback is used, and flagged as used."""
    pol = policy.policy_from_fit(_fit(_bin(129, 160, 200, 16.0)))
    assert pol.fallback is True
    assert pol.stall_shift_px == policy.FALLBACK_STALL_SHIFT_PX
    assert "sets no stillness threshold" in pol.notes[0]
    assert pol.noise_per_tick is None


def test_a_fit_of_nothing_at_all_falls_back_and_says_so() -> None:
    for empty in (_fit(), None, []):
        pol = policy.policy_from_fit(empty)
        assert pol.fallback and pol.endorsed == () and pol.pace_speeds == policy.FALLBACK_PACE_SPEEDS
        assert pol.stall_shift_px == policy.FALLBACK_STALL_SHIFT_PX


# ------------------------------------------------------------------- reading a stored row
def test_a_row_is_read_in_order_and_the_stopped_bin_is_named() -> None:
    bins = policy.bins_of(_fit(_bin(129, 160, 5, 1.0), _bin(0, 0, 3, 1.0), _bin(97, 128, 4, 1.0)))
    assert [b.name for b in bins] == ["stopped", "97-128", "129-160"]
    assert [b.hi for b in bins] == [0, 128, 160]
    assert policy.bins_of([{"speed_lo": 1, "speed_hi": 2, "samples": 1}])[0].name == "1-2"
    assert policy.bins_of({"bins": [{"speed_lo": 0, "speed_hi": 0, "samples": 2}]})[0].stopped


def test_an_unmeasured_shift_is_never_read_as_zero_motion() -> None:
    """A sample where the camera shift was not measured is missing, not still. A bin made only of
    those sets nothing."""
    keep, notes = policy.endorsed_bins(policy.bins_of(_fit(_bin(0, 0, 100, 1.0), _bin(129, 160, 100, None))), TICK)
    assert keep == [] and notes == ["129-160: no camera shift measured, sets nothing"]


def test_the_printed_policy_carries_the_receipts_and_the_refusals() -> None:
    pol = policy.policy_from_fit(pace_policy.FIT, table=policy.FALLBACK_PACE_SPEEDS)
    out = policy.format_policy(pol, fit_id=pace_policy.FIT_ID, fitted_at=pace_policy.FITTED_AT)
    assert "pace speeds: slow=110 cruise=150 fast=160" in out
    assert "stall_shift_px: 0.5" in out
    assert "endorsed bins: 97-128, 129-160" in out
    assert "65-96: 23 samples is under 30" in out
    assert "noise floor 0.000px/tick" in out


def test_the_percentiles_learn_now_stores_are_nearest_rank() -> None:
    assert policy.iter_rate_percentiles([]) == (None, None)
    p50, p95 = policy.iter_rate_percentiles([1.0] * 19 + [9.0])
    assert (p50, p95) == (1.0, 1.0), "1 in 20 does not reach the 95th rank"
    p50, p95 = policy.iter_rate_percentiles([1.0] * 19 + [9.0, 9.0])
    assert (p50, p95) == (1.0, 9.0)
    assert policy.iter_rate_percentiles([3.0, 1.0, 2.0]) == (2.0, 3.0)


# ---------------------------------------------------- the fit writer and the policy, end to end
def _segment(speed, shifts):
    """One segment: 0.25 s samples at `speed`, with the given per-sample camera shifts. A sample
    takes its duration from the NEXT row and the last row is dropped, so len(shifts) - 1 samples."""
    trace = [[i * 250, speed, speed, 80, int(round(s * 10)), 0] for i, s in enumerate(shifts)]
    return {"segment_id": f"s{speed}", "roam_id": "r1", "trace": trace, "events": []}


def _repeated(value, samples):
    return [value] * (samples + 1)


def test_a_fitted_row_records_the_spread_the_policy_needs() -> None:
    """learn.py stores p50/p95 of the per-sample shift rate now. Without them the noise floor's mean
    is all policy.py gets, and a mean is not what a threshold has to clear."""
    noisy = [0.2] * 90 + [2.0] * 11          # a stopped car that occasionally reads a big shift
    model = learn.fit([_segment(0, noisy), _segment(150, _repeated(10.0, 100))])
    stopped, mover = model["bins"]
    assert stopped["speed_hi"] == 0 and stopped["samples"] == 100 and mover["samples"] == 100
    assert stopped["shift_p50_per_s"] == 0.8 and stopped["shift_p95_per_s"] == 8.0
    assert stopped["shift_per_s"] == 1.52, "the mean sits far under the spread it has to clear"
    assert mover["shift_p95_per_s"] == 40.0
    assert "8.00" in learn.format_table(model), "the spread is printed, not only stored"

    bins = policy.bins_of(model)
    assert policy.noise_per_tick(bins, TICK) == 2.0, "the p95, not the mean"
    value, note = policy.stall_shift_px(bins, TICK)
    assert value == 4.47 and "noise floor 2.00px/tick" in note


def test_the_roam_service_prints_what_a_new_fit_implies() -> None:
    """services/orion-body-roam logs learn_once's whole text after every roam, so this is what lands
    in the record: the implied numbers, the drift from what the body runs on, and what was refused."""
    model = learn.fit([_segment(0, _repeated(0.2, 100)), _segment(150, _repeated(4.0, 100))])
    out = learn.implied_text(model)
    assert "the fit implies:" in out
    assert "pace slow=160 cruise=160 fast=160" in out, "a pace with no bin of its own loses its number"
    assert "stall_shift_px=0.89" in out
    assert "drift from pace_policy.py" in out
    assert "slow: 110 -> 160" in out and "cruise: 150 -> 160" in out
    assert "stall_shift_px: 0.5 -> 0.89" in out
    assert "refused:" not in out, "both bins in this fit are endorsed"


def test_a_fit_that_derives_nothing_does_not_claim_match() -> None:
    """8 samples cannot endorse a bin. The fallback appears with the word "fallback" on it, and
    implied_text prints NOT KNOWN instead of claiming it matches pace_policy.py."""
    model = learn.fit([_segment(150, _repeated(4.0, 8))])
    out = learn.implied_text(model)
    assert "hand-picked fallback, not a finding" in out
    assert "NOT KNOWN: this fit endorses no bins" in out
    assert "matches pace_policy.py" not in out
    assert "refused: 129-160:" in out


# --- scripts/check_body_roam_pace_policy.py: the thing that keeps a checked-in fit from going stale.
# The numbers age on purpose (a new fit lands after every roam), so the only defence is a check that
# says so out loud. A checker that reports MATCH when the numbers have moved would be worse than none.

def _checker():
    import importlib
    import sys
    from pathlib import Path

    root = Path(policy.__file__).resolve().parents[3]
    if str(root / "scripts") not in sys.path:
        sys.path.insert(0, str(root / "scripts"))
    return importlib.import_module("check_body_roam_pace_policy")


def test_the_drift_checker_agrees_with_quiet_camera_and_pre_percentile_rows(monkeypatch, capsys) -> None:
    """Quiet camera (p95=0.0) or pre-percentile row with endorsed pace speeds matching pace_policy.py
    exits 0 (MATCH) instead of falsely reporting DRIFT -> 1.42 or NOT KNOWN."""
    checker = _checker()
    monkeypatch.setattr(checker, "_read_dsn", lambda dsn: pace_policy.FIT)
    assert checker.main(["--dsn", "postgresql://nobody@nowhere/none"]) == 0
    assert "MATCH: pace speeds match" in capsys.readouterr().out

    pre_pct = _fit(_bin(0, 0, 163, 1.991), _bin(97, 128, 565, 20.0342), _bin(129, 160, 1145, 16.1375))
    monkeypatch.setattr(checker, "_read_dsn", lambda dsn: pre_pct)
    assert checker.main(["--dsn", "postgresql://nobody@nowhere/none"]) == 0
    out = capsys.readouterr().out
    assert "MATCH: pace speeds match" in out and "1.42" not in out


def test_the_drift_checker_falls_back_to_read_door_when_tcp_read_fails(monkeypatch, capsys) -> None:
    """When an env DSN fails (e.g. sqlalchemy missing), fall back to _read_door instead of exiting 1."""
    checker = _checker()
    monkeypatch.setenv("ORION_CURIOSITY_PG_DSN", "postgresql://nobody@nowhere/none")
    monkeypatch.setattr(checker, "_read_dsn", lambda dsn: None)
    monkeypatch.setattr(checker, "_read_door", lambda: pace_policy.FIT)
    assert checker.main([]) == 0
    out = capsys.readouterr().out
    assert "falling back to scripts/orion_sql_read.py" in out and "MATCH" in out


def test_the_drift_checker_agrees_with_the_numbers_that_are_checked_in(monkeypatch, capsys) -> None:
    """A fit with non-zero noise floor that derives the checked-in numbers exits 0 (MATCH)."""
    checker = _checker()
    monkeypatch.setattr(checker, "_read_dsn", lambda dsn: _fit(
        _bin(0, 0, 163, 0.4, p95=0.8), _bin(97, 128, 565, 20.0), _bin(129, 160, 1145, 16.0)))
    monkeypatch.setattr(pace_policy, "STALL_SHIFT_PX", 0.89)
    assert checker.main(["--dsn", "postgresql://nobody@nowhere/none"]) == 0
    out = capsys.readouterr().out
    assert "MATCH" in out


def test_the_drift_checker_names_the_number_that_moved(monkeypatch, capsys) -> None:
    """Put the old hand-picked fast back and it must exit 1, say DRIFT, and name fast — not the whole
    table. A vague alarm gets ignored; the line that says `fast: 200 -> 160` gets read."""
    checker = _checker()
    monkeypatch.setattr(checker, "_read_dsn", lambda dsn: _fit(
        _bin(0, 0, 163, 0.4, p95=0.8), _bin(97, 128, 565, 20.0), _bin(129, 160, 1145, 16.0)))
    monkeypatch.setattr(pace_policy, "STALL_SHIFT_PX", 0.89)
    monkeypatch.setitem(pace_policy.PACE_SPEEDS, "fast", 200)
    assert checker.main(["--dsn", "postgresql://nobody@nowhere/none"]) == 1
    out = capsys.readouterr().out
    tail = out.split("DRIFT", 1)[1]
    assert "fast: 200 -> 160" in tail and "slow:" not in tail and "cruise:" not in tail


def test_the_drift_checker_says_not_known_instead_of_agreeing(monkeypatch, capsys) -> None:
    """A fit with nothing in it supports no numbers. Exit 2, never 0: "cannot tell" is not agreement."""
    checker = _checker()
    monkeypatch.setattr(checker, "_read_dsn", lambda dsn: _fit(_bin(0, 32, 40, 0.0)))
    assert checker.main(["--dsn", "postgresql://nobody@nowhere/none"]) == 2
    assert "NOT KNOWN" in capsys.readouterr().out


def test_the_drift_checker_says_no_fit_rather_than_no_drift(monkeypatch, capsys) -> None:
    checker = _checker()
    monkeypatch.setattr(checker, "_read_dsn", lambda dsn: {})
    assert checker.main(["--dsn", "postgresql://nobody@nowhere/none"]) == 2
    assert "no fit" in capsys.readouterr().out


def test_the_drift_checker_reads_only_one_row(monkeypatch) -> None:
    """Read-only by construction: one select over the newest fit, no writes anywhere in the SQL."""
    checker = _checker()
    sql = checker.SQL.lower()
    assert sql.count("select") == 1 and "insert" not in sql and "update" not in sql
    assert "body_roam_motion_model" in sql and "limit 1" in sql
