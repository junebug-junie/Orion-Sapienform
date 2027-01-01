from __future__ import annotations

from datetime import datetime, timedelta, timezone

import numpy as np

from app import reachable as R

T0 = datetime(2026, 9, 1, tzinfo=timezone.utc)


def _bursty(days: int, seed: int = 0, local_hours=(19, 20, 21)) -> list[datetime]:
    """Juniper-like: on ~1 day in 3, a burst of 2-5 messages a few minutes apart, at an evening hour."""
    rng = np.random.default_rng(seed)
    out = []
    for d in range(days):
        if rng.random() < 0.33:
            day = (T0 + timedelta(days=d)).astimezone(R.LOCAL_TZ).replace(hour=int(rng.choice(local_hours)),
                                                                          minute=int(rng.integers(0, 40)))
            t = day.astimezone(timezone.utc)
            for _ in range(int(rng.integers(2, 6))):
                out.append(t)
                t += timedelta(minutes=int(rng.integers(5, 25)))
    return out


def test_no_history_returns_prior_for_all_three():
    f = R.forecast([], T0)
    assert f["p"] == f["p_state"] == f["p_baseline"] == R.PRIOR_POS / R.PRIOR_HOURS
    assert f["state_bucket"] == len(R.STATE_EDGES_H) and f["hours_since"] is None


def test_forecast_ignores_messages_and_typing_at_or_after_origin():
    msgs = _bursty(30)
    origin = R.hour_floor(msgs[-1])
    typed = [(m - timedelta(minutes=20), 3) for m in msgs]
    a = R.forecast(msgs, origin, typed)
    later = [origin + timedelta(minutes=m) for m in (0, 5, 70)]
    b = R.forecast([m for m in msgs if m < origin] + later, origin,
                   [t for t in typed if t[0] < origin] + [(t, 9) for t in later])
    assert a == b


def _typing_leads(days: int, seed: int = 0):
    """Messages to Orion come in hours right after Juniper typed to Claude, never otherwise; she types to
    Claude on most days, and the messages follow only some of those sessions (so cold hours exist)."""
    rng = np.random.default_rng(seed)
    msgs, typed = [], []
    for d in range(days):
        for _ in range(int(rng.integers(1, 3))):
            t = T0 + timedelta(days=d, hours=int(rng.integers(14, 23)), minutes=int(rng.integers(0, 50)))
            typed.append((t, int(rng.integers(1, 6))))
            if rng.random() < 0.4:
                msgs.append(R.hour_floor(t) + timedelta(hours=1, minutes=int(rng.integers(0, 50))))
    return sorted(msgs), sorted(typed)


def test_typing_to_claude_raises_p_in_cold_hours():
    msgs, typed = _typing_leads(60)
    origin = T0 + timedelta(days=61, hours=10)
    quiet = R.forecast(msgs, origin, typed)
    busy = R.forecast(msgs, origin, typed + [(origin - timedelta(minutes=15), 4)])
    assert quiet["state_bucket"] >= R.COLD_BUCKET and busy["state_bucket"] == quiet["state_bucket"]
    assert busy["features"]["claude_1h"] and not quiet["features"]["claude_1h"]
    assert busy["p"] > 3 * quiet["p"]


def test_asleep_hours_read_lower_than_daytime():
    # messages at daytime AND evening hours, never 03-08: asleep must be learned on its own, not via
    # the evening feature (review 2026-11-10)
    msgs = sorted(_bursty(60, local_hours=(10, 13, 16)) + _bursty(60, seed=5, local_hours=(19, 21)))
    day = (T0 + timedelta(days=61)).astimezone(R.LOCAL_TZ)
    night = R.forecast(msgs, day.replace(hour=5).astimezone(timezone.utc))
    morning = R.forecast(msgs, day.replace(hour=10).astimezone(timezone.utc))
    assert night["features"]["asleep"] and not morning["features"]["asleep"]
    assert not night["features"]["evening"] and not morning["features"]["evening"]
    assert night["state_bucket"] == morning["state_bucket"]
    assert night["p"] < morning["p"]


def test_uncovered_typing_log_is_not_read_as_not_typing():
    msgs, typed = _typing_leads(60)
    origin = T0 + timedelta(days=61, hours=10)
    full = [(T0 - timedelta(days=1), origin)]
    covered = R.forecast(msgs, origin, typed, full)
    assert covered["typing_log_covered"] and covered["p"] != covered["p_state"]
    # log down for the last 6 h: no typing evidence either way -> the state model is served
    gap = [(T0 - timedelta(days=1), origin - timedelta(hours=6))]
    down = R.forecast(msgs, origin, typed, gap)
    assert not down["typing_log_covered"] and down["p"] == down["p_state"]
    assert covered["activity_ran"] and not down.get("activity_ran")


def test_hours_before_the_log_existed_are_left_out_of_training():
    msgs, typed = _typing_leads(60)
    origin = T0 + timedelta(days=61, hours=10)
    # a pre-log stretch full of messages with no typing: with coverage it is masked, so the
    # typing lead keeps its full weight
    early = [T0 - timedelta(days=d, hours=4) for d in range(1, 30)]
    log = [(T0, origin)]
    busy = typed + [(origin - timedelta(minutes=15), 4)]
    masked = R.forecast(sorted(early + msgs), origin, busy, log)
    unmasked = R.forecast(sorted(early + msgs), origin, busy, [(T0 - timedelta(days=40), origin)])
    assert masked["p"] > unmasked["p"]


def test_covered_seconds_merges_overlaps():
    t = T0
    cov = R._covered([(t, t + timedelta(hours=2)), (t + timedelta(hours=1), t + timedelta(hours=3)),
                      (t + timedelta(hours=5), t + timedelta(hours=6))])
    a = np.array([R._ns(t - timedelta(hours=1)), R._ns(t + timedelta(hours=2, minutes=30))])
    b = np.array([R._ns(t + timedelta(hours=7)), R._ns(t + timedelta(hours=5, minutes=30))])
    assert list(cov(a, b)) == [4 * 3600.0, 30 * 60.0 + 30 * 60.0]


def test_state_is_hours_since_last_message_and_local_hour_is_denver():
    m = datetime(2026, 11, 10, 2, 30, tzinfo=timezone.utc)   # 19:30 MST on 11-09
    f = R.forecast([m], datetime(2026, 11, 10, 4, 0, tzinfo=timezone.utc))
    assert f["hours_since"] == 1.5 and f["state_bucket"] == 1
    assert f["local_hour"] == 21


def test_mid_conversation_reads_far_higher_than_after_two_quiet_days():
    msgs = _bursty(60)
    last = msgs[-1]
    hot = R.forecast(msgs, R.hour_floor(last) + timedelta(hours=1))
    cold = R.forecast(msgs, R.hour_floor(last) + timedelta(days=3))
    assert hot["state_bucket"] == 0 and cold["state_bucket"] == 4
    assert hot["p"] > 5 * cold["p"]


def test_outcome_window_is_half_open():
    o = T0
    assert R.outcome([o], o) == (True, 1)
    assert R.outcome([o + R.WINDOW], o) == (False, 0)
    assert R.outcome([o - timedelta(seconds=1)], o) == (False, 0)


def _replay(msgs, days):
    rows = []
    for h in range(24 * 7, 24 * days):
        o = T0 + timedelta(hours=h)
        f = R.forecast(msgs, o)
        rows.append({**f, "happened": R.outcome(msgs, o)[0]})
    return rows


def test_grade_has_no_comparison_below_min_days():
    msgs = _bursty(20)
    v = R.verdict(_replay(msgs, 20))
    assert v["all"]["vs_baseline"] is None and v["all"]["n_days"] < R.MIN_DAYS
    assert v["served"] == R.MODEL


def _replay_typed(msgs, typed, days):
    rows = []
    for h in range(24 * 7, 24 * days):
        o = T0 + timedelta(hours=h)
        rows.append({**R.forecast(msgs, o, typed), "happened": R.outcome(msgs, o)[0]})
    return rows


def test_typing_lead_gives_cold_hour_skill_on_replay():
    msgs, typed = _typing_leads(50, seed=4)
    v = R.verdict(_replay_typed(msgs, typed, 50))
    # a planted, strong signal: near-certain, and the gap is several standard errors below zero
    c = v["cold"]["vs_baseline"]
    assert c["prob_better"] > 0.99 and c["gap_per_day"] < -3 * c["gap_se"], v["cold"]


def test_bursty_history_beats_base_rate_overall_on_replay():
    msgs = _bursty(70, seed=1)
    v = R.verdict(_replay(msgs, 70))
    assert v["all"]["vs_baseline"]["prob_better"] > 0.99, v["all"]
    assert v["all"]["skill_vs_baseline"] > 0
    # cold hours exist and are graded separately
    assert v["cold"]["n_hours"] > 0 and v["cold"]["n_hours"] < v["all"]["n_hours"]


def test_random_messages_are_not_better_than_base_rate():
    rng = np.random.default_rng(3)
    msgs = sorted(T0 + timedelta(minutes=int(x)) for x in rng.integers(0, 70 * 1440, 40))
    v = R.verdict(_replay(msgs, 70))
    # nothing to learn: the grade must not claim near-certainty
    assert v["all"]["vs_baseline"]["prob_better"] < 0.9, v["all"]


def test_served_is_always_the_rules_model_and_comparisons_are_only_reported():
    msgs = _bursty(40, seed=2)
    rows = _replay(msgs, 40)
    bad = [{**r, "p": 0.9 if not r["happened"] else 0.01} for r in rows]   # confidently wrong
    v = R.verdict(bad)
    assert v["all"]["vs_baseline"]["gap_per_day"] > 0 and v["all"]["vs_baseline"]["prob_better"] < 0.01
    assert v["served"] == R.MODEL
    assert R.served_p(bad[0], v["served"]) == bad[0]["p"]


def test_rules_hold_where_there_is_no_data_and_bend_where_data_disagrees():
    rng = np.random.default_rng(0)
    n = 3000
    X = np.zeros((n, len(R.FEATURES)))
    y = (rng.random(n) < 0.03).astype(float)
    w = np.ones(n)
    # 'pickup' never on in the data: its coefficient stays at Juniper's prior
    beta = R.fit_logit(X, y, w)
    k = R.FEATURES.index("pickup")
    assert abs(beta[1 + k] - R.PRIORS["pickup"][0]) < 1e-3
    # 'pickup' on in 600 hours where she messaged MORE than usual: the data pulls it up from -1.5
    X[:600, k] = 1
    y2 = y.copy()
    y2[:600] = (rng.random(600) < 0.15).astype(float)
    beta2 = R.fit_logit(X, y2, w)
    assert beta2[1 + k] > R.PRIORS["pickup"][0] + 1.0

def test_calibration_bins_cover_every_row():
    rows = _replay(_bursty(30), 30)
    assert sum(b["n"] for b in R.calibration(rows)) == len(rows)


def _hub_leads(days: int, seed: int = 0):
    """Juniper looks at the Hub on most days, late in an hour; a message to Orion follows some of those
    looks in the next hour, never otherwise (cold hours exist: most looks have no message)."""
    rng = np.random.default_rng(seed)
    msgs, hub = [], []
    for d in range(days):
        for _ in range(int(rng.integers(1, 3))):
            t = T0 + timedelta(days=d, hours=int(rng.integers(14, 23)), minutes=int(rng.integers(45, 55)))
            hub += [t + timedelta(minutes=k) for k in range(int(rng.integers(2, 6)))]
            if rng.random() < 0.4:
                msgs.append(R.hour_floor(t) + timedelta(hours=1, minutes=int(rng.integers(0, 50))))
    return sorted(msgs), sorted(set(hub))


def test_hub_minutes_at_or_after_origin_change_nothing():
    msgs, hub = _hub_leads(40)
    origin = T0 + timedelta(days=41, hours=10)
    a = R.forecast(msgs, origin, hub=hub, hub_since=T0)
    b = R.forecast(msgs, origin, hub=hub + [origin, origin + timedelta(minutes=1), origin + timedelta(minutes=70)],
                   hub_since=T0)
    assert a == b and not a["features"]["hub_lt15m"]


def test_hub_windows_are_half_open_on_minute_start_and_end_five_minutes_early():
    origin = T0 + timedelta(days=41, hours=10)
    f = lambda m: R.forecast([T0], origin, hub=[origin - timedelta(minutes=m)], hub_since=T0)["features"]  # noqa: E731
    # [h-20m, h-5m): the last 5 min before the hour are composing spill, not looking (#3945)
    for m in (1, 5):
        assert not f(m)["hub_lt15m"] and not f(m)["hub_15_60m"]
    assert f(6)["hub_lt15m"] and f(20)["hub_lt15m"] and not f(20)["hub_15_60m"]
    assert f(21)["hub_15_60m"] and not f(21)["hub_lt15m"]
    assert f(65)["hub_15_60m"] and not f(66)["hub_15_60m"] and not f(66)["hub_lt15m"]
    both = R.forecast([T0], origin, hub=[origin - timedelta(minutes=m) for m in (10, 30)], hub_since=T0)["features"]
    assert both["hub_lt15m"] and not both["hub_15_60m"]        # the far window excludes the near one


def test_a_hub_minute_in_the_last_five_minutes_changes_nothing():
    msgs, hub = _hub_leads(40)
    origin = T0 + timedelta(days=41, hours=10)
    a = R.forecast(msgs, origin, hub=hub, hub_since=T0)
    b = R.forecast(msgs, origin, hub=hub + [origin - timedelta(minutes=m) for m in (1, 3, 5)], hub_since=T0)
    assert a == b


def test_hours_before_the_hub_sensor_read_unknown_not_not_looking():
    msgs, hub = _hub_leads(40)
    origin = T0 + timedelta(days=41, hours=10)
    since = T0 + timedelta(days=20)
    early = [o for o in hub if o >= since]
    before = R.forecast(msgs, since + timedelta(minutes=30), hub=early, hub_since=since)
    assert before["features"]["hub_unknown"] and not before["features"]["hub_lt15m"]
    after = R.forecast(msgs, origin, hub=early, hub_since=since)
    assert not after["features"]["hub_unknown"]
    # no sensor at all: every hour unknown, hub features off
    none = R.forecast(msgs, origin, hub=hub, hub_since=None)
    assert none["features"]["hub_unknown"] and not none["features"]["hub_15_60m"]
    # the pre-sensor stretch is kept in training (not masked) but cannot teach "not looking": messages
    # there with no hub rows must not drag the hub lift below what the sensor-era data alone shows
    busy = early + [origin - timedelta(minutes=10)]
    with_unknown = R.forecast(msgs, origin, hub=busy, hub_since=since)
    as_not_looking = R.forecast(msgs, origin, hub=busy, hub_since=T0 - timedelta(days=200))
    assert with_unknown["p"] > as_not_looking["p"]


def test_hub_attention_raises_p_in_cold_hours():
    msgs, hub = _hub_leads(60)
    origin = T0 + timedelta(days=61, hours=20)        # 14:00 Denver: awake, cold (no message for a day)
    quiet = R.forecast(msgs, origin, hub=hub, hub_since=T0)
    looking = R.forecast(msgs, origin, hub=hub + [origin - timedelta(minutes=10)], hub_since=T0)
    assert quiet["state_bucket"] >= R.COLD_BUCKET and looking["state_bucket"] == quiet["state_bucket"]
    assert looking["features"]["hub_lt15m"] and not quiet["features"]["hub_lt15m"]
    assert looking["p"] > 3 * quiet["p"]


def test_no_hub_arm_is_blind_to_hub_minutes_and_differs_from_served():
    msgs, hub = _hub_leads(60)
    origin = T0 + timedelta(days=61, hours=20)
    quiet = R.forecast(msgs, origin, hub=hub, hub_since=T0)
    looking = R.forecast(msgs, origin, hub=hub + [origin - timedelta(minutes=10)], hub_since=T0)
    assert quiet["p_no_hub"] == looking["p_no_hub"]
    assert looking["p"] > 3 * looking["p_no_hub"]
    assert 0 < quiet["p_no_hub"] < 1


def test_no_hub_arm_follows_the_state_fallback():
    assert R.forecast([], T0)["p_no_hub"] == R.PRIOR_POS / R.PRIOR_HOURS
    msgs, typed = _typing_leads(60)
    origin = T0 + timedelta(days=61, hours=10)
    down = R.forecast(msgs, origin, typed, [(T0 - timedelta(days=1), origin - timedelta(hours=6))])
    assert down["p"] == down["p_no_hub"] == down["p_state"]


def _replay_hub(msgs, hub, days):
    rows = []
    for h in range(24 * 7, 24 * days):
        o = T0 + timedelta(hours=h)
        rows.append({**R.forecast(msgs, o, hub=hub, hub_since=T0), "happened": R.outcome(msgs, o)[0]})
    return rows


def _full_days(rows):
    by = {}
    for r in rows:
        by.setdefault(r["origin"].astimezone(R.LOCAL_TZ).date(), []).append(r)
    return [r for rs in by.values() if len(rs) >= R.FULL_DAY_HOURS for r in rs]


def test_hub_vs_no_hub_grades_a_planted_hub_signal_and_skips_rows_without_the_arm():
    msgs, hub = _hub_leads(45, seed=3)
    rows = _replay_hub(msgs, hub, 45)
    v = R.verdict(rows)["hub_vs_no_hub"]
    full = _full_days(rows)
    assert v["all"]["n_hours"] == len(full) < len(rows) and v["n_partial_days_dropped"] >= 1
    assert v["cold"]["n_hours"] < len(full)
    assert v["hub_on"]["n_hours"] == v["all"]["n_hours_hub_on"] > R.HUB_MIN_ON_HOURS
    assert v["all"]["log_loss"]["hub"] < v["all"]["log_loss"]["no_hub"]
    assert v["all"]["prob_better"] > 0.99 and v["cold"]["prob_better"] > 0.99, v
    # the effect lives where the input is on
    assert v["hub_on"]["gap_per_day"] < v["all"]["gap_per_day"]
    # rows issued before the arm existed carry no p_no_hub: they are not graded as a tie
    old = [{**r, "p_no_hub": None} for r in rows[:300]]
    v2 = R.verdict(old + rows[300:])["hub_vs_no_hub"]
    assert v2["all"]["n_hours"] == len(_full_days(rows[300:]))
    assert v2["all"]["first_origin"] >= rows[300]["origin"]


def test_a_silent_hub_sensor_gives_counts_not_a_verdict():
    msgs, hub = _hub_leads(45, seed=3)
    rows = _replay_hub(msgs, [], 45)          # sensor "up" since T0 but never a minute
    v = R.verdict(rows)["hub_vs_no_hub"]
    assert v["all"]["n_days"] >= R.HUB_MIN_DAYS and v["all"]["n_hours_hub_on"] == 0
    assert v["all"]["prob_better"] is None and v["hub_on"]["n_hours"] == 0


def test_silent_tracker_counts_message_hours_without_attention_minutes():
    # Issue #3926: message in [h-15m, h-5m) + no hub_attention_minute in that window = silent hour.
    hub_since = T0
    h1 = T0 + timedelta(days=1, hours=3)
    h2 = T0 + timedelta(days=1, hours=5)
    h3 = T0 + timedelta(days=1, hours=7)
    msgs = [
        h1 - timedelta(minutes=8),   # silent: message in [h-15,h-5), no minute
        h2 - timedelta(minutes=8),   # ok: message + minute in window
        h2 - timedelta(minutes=2),   # inside last 5 min: compose spill, not a message_hour
        h3 - timedelta(minutes=20),  # outside [h-15m, h-5m); not a message_hour
    ]
    hub = [h2 - timedelta(minutes=10)]
    until = h3 + timedelta(minutes=30)
    out = R.count_silent_tracker_hours(msgs, hub, until=until, hub_since=hub_since, lookback_days=2)
    assert out["message_hours"] == 2
    assert out["silent_hours"] == 1
    assert out["silent_rate"] == 0.5
    # n=2 is under the sample floor: the rate is real, the alarm is not
    assert out["status"] == "thin_sample"
    assert out["min_message_hours"] == R.SILENT_TRACKER_MIN_MESSAGE_HOURS
    assert out["attention_minutes"] == 1
    assert out["window"] == R.SILENT_TRACKER_WINDOW
    (origin,) = out["silent_origins"]
    assert origin["origin"] == h1.isoformat()
    assert origin["messages"] == 1 and origin["attention_minutes"] == 0
    assert origin["window_start"] == (h1 - R.SILENT_TRACKER_LOOK).isoformat()
    assert origin["window_end"] == (h1 - R.SILENT_TRACKER_END).isoformat()
    # Both message hours have a minute, but n is still too small to call the tracker healthy
    matched = R.count_silent_tracker_hours(
        msgs, hub + [h1 - timedelta(minutes=9)], until=until, hub_since=hub_since, lookback_days=2)
    assert matched["silent_hours"] == 0 and matched["status"] == "thin_sample" and matched["silent_rate"] == 0.0
    assert matched["silent_origins"] == []
    # No sensor yet: nothing to flag
    none = R.count_silent_tracker_hours(msgs, hub, until=until, hub_since=None)
    assert none["silent_hours"] == 0 and none["status"] == "no_sensor" and none["silent_rate"] is None
    assert none["attention_minutes"] == 0 and none["silent_origins"] == []
    # Hours whose [h-15m, h-5m) starts before the sensor do not count
    before_sensor = R.count_silent_tracker_hours(
        [T0 + timedelta(hours=3, minutes=52)], [], until=T0 + timedelta(hours=4),
        hub_since=T0 + timedelta(hours=5), lookback_days=2)
    assert before_sensor["checked_hours"] == 0 and before_sensor["status"] == "no_hours"


def _planted_message_hours(n: int, silent_n: int, until: datetime):
    """n message hours ending at ``until``'s hour, the newest ``silent_n`` of them with no minute."""
    last = R.hour_floor(until)
    msgs, hub = [], []
    for i in range(n):
        h = last - timedelta(hours=i)
        msgs.append(h - timedelta(minutes=8))
        if i >= silent_n:
            hub.append(h - timedelta(minutes=10))
            hub.append(h - timedelta(minutes=12))
    return msgs, hub


def test_silent_tracker_speaks_only_past_the_sample_and_rate_floors():
    # Live shape, 2026-12-07: 21 message hours, 1 structural miss. That must stay ok.
    until = T0 + timedelta(days=2)
    msgs, hub = _planted_message_hours(21, 1, until)
    one = R.count_silent_tracker_hours(msgs, hub, until=until, hub_since=T0, lookback_days=2)
    assert one["message_hours"] == 21 and one["silent_hours"] == 1
    assert one["silent_rate"] < R.SILENT_TRACKER_RATE_FLOOR
    assert one["status"] == "ok"
    assert one["attention_minutes"] == 40  # two minutes on each of the 20 matched hours
    assert len(one["silent_origins"]) == 1
    assert one["silent_origins"][0]["attention_minutes"] == 0
    assert one["silent_origins"][0]["messages"] == 1
    # 2/20 = 0.10 stays under 0.15. 3/20 = 0.15 is the first rate that speaks.
    msgs_under, hub_under = _planted_message_hours(20, 2, until)
    low = R.count_silent_tracker_hours(msgs_under, hub_under, until=until, hub_since=T0, lookback_days=2)
    assert low["silent_hours"] == 2 and low["silent_rate"] == 0.1 and low["status"] == "ok"
    msgs_at, hub_at = _planted_message_hours(20, 3, until)
    at = R.count_silent_tracker_hours(msgs_at, hub_at, until=until, hub_since=T0, lookback_days=2)
    assert at["silent_hours"] == 3 and at["silent_rate"] == 0.15 and at["status"] == "silent_tracker"
    assert len(at["silent_origins"]) == 3
    assert all(o["attention_minutes"] == 0 and o["messages"] == 1 for o in at["silent_origins"])


def test_fallback_hours_are_counted_as_ties_and_the_row_says_why():
    msgs, hub = _hub_leads(45, seed=3)
    rows = _replay_hub(msgs, hub, 45)
    forced = [{**r, "p": r["p_state"], "p_no_hub": r["p_state"], "fit": {**r["fit"], "arm": "state_fallback"}}
              for r in rows[-48:]]
    v = R.verdict(rows[:-48] + forced)["hub_vs_no_hub"]
    assert v["all"]["n_tied"] >= sum(1 for r in _full_days(rows[:-48] + forced) if r in forced)
    f = rows[-1]["fit"]
    assert f["arm"] == "rules" and f["hub_window"] == R.HUB_WINDOW
    assert "hub_lt15m" in f["coef"] and "hub_lt15m" not in f["coef_no_hub"]
    assert "hub_unknown" in f["coef_no_hub"] and "bias" in f["coef_no_hub"]
    assert R.forecast([], T0)["fit"]["arm"] == "prior"
    # the same read without the tied hours, so their dilution is visible (Orion r2 q7)
    assert v["all"]["gap_untied"]["gap_per_day"] is not None


def test_each_subset_needs_its_own_fourteen_days():
    msgs, hub = _hub_leads(45, seed=3)
    few = [m for m in hub if m < T0 + timedelta(days=7 + 10)]     # the Hub ran only for 10 graded days
    v = R.verdict(_replay_hub(msgs, few, 45))["hub_vs_no_hub"]
    assert v["all"]["prob_better"] is not None and v["all"]["n_hours_hub_on"] >= R.HUB_MIN_ON_HOURS
    assert v["hub_on"]["n_days"] < R.HUB_MIN_DAYS and v["hub_on"]["prob_better"] is None


def test_outreach_exposure_window_reaches_back_with_the_hub_and_through_the_hour():
    o = T0 + timedelta(days=3)
    row = {"origin": o}
    at = lambda m: R.mark_outreach([row], [o + timedelta(minutes=m)])[0]["outreach"]  # noqa: E731
    assert at(-65) and at(0) and at(59)
    assert not at(-66) and not at(60)


def test_no_outreach_subset_drops_exposed_hours_and_is_absent_when_unmarked():
    msgs, hub = _hub_leads(45, seed=3)
    rows = _replay_hub(msgs, hub, 45)
    assert R.verdict(rows)["hub_vs_no_hub"]["no_outreach"] is None
    sent = [r["origin"] + timedelta(minutes=30) for r in rows[::5]]
    v = R.verdict(R.mark_outreach(rows, sent))["hub_vs_no_hub"]
    assert v["all"]["n_hours_outreach"] > 0
    assert v["no_outreach"]["n_hours"] == v["all"]["n_hours"] - v["all"]["n_hours_outreach"]


def _replies_follow_pokes(days: int, seed: int = 0):
    """Orion pokes at 14:00 Denver on most days and she always answers; on her own she writes only at 20:00,
    on about one day in three."""
    rng = np.random.default_rng(seed)
    msgs, pokes = [], []
    for d in range(days):
        day = (T0 + timedelta(days=d)).astimezone(R.LOCAL_TZ)
        if rng.random() < 0.7:
            pokes.append(day.replace(hour=14, minute=5).astimezone(timezone.utc))
            msgs.append(pokes[-1] + timedelta(minutes=10))
        if rng.random() < 0.33:
            msgs.append(day.replace(hour=20, minute=15).astimezone(timezone.utc))
    return sorted(msgs), pokes


def _afternoon(days):
    return (T0 + timedelta(days=days)).astimezone(R.LOCAL_TZ).replace(hour=14, minute=0).astimezone(timezone.utc)


def test_replies_to_outreach_move_p_and_not_p_no_outreach():
    msgs, pokes = _replies_follow_pokes(60)
    own = [m for m in msgs if m - timedelta(minutes=10) not in pokes]
    origin = _afternoon(61)
    with_pokes = R.forecast(msgs, origin, outreach=pokes)
    without = R.forecast(own, origin, outreach=pokes)          # the same life, had she never answered one
    assert with_pokes["fit"]["outreach_arm"] == without["fit"]["outreach_arm"] == "excluded_train"
    assert with_pokes["p"] > 2.5 * without["p"]                # the loop: her replies raise the served p
    assert with_pokes["p_no_outreach"] < 1.3 * without["p_no_outreach"]
    assert with_pokes["p_no_outreach"] < 0.5 * with_pokes["p"]


LONG_AGO = [T0 - timedelta(days=200)]      # read, and older than every training hour: the mask drops nothing


def test_outreach_arm_equals_served_when_no_training_hour_was_touched():
    msgs = _bursty(60)
    f = R.forecast(msgs, _afternoon(61), outreach=LONG_AGO)
    assert f["p_no_outreach"] == f["p"] and f["fit"]["n_train_outreach_excluded"] == 0
    assert f["fit"]["n_train_cold_positives_kept"] == f["fit"]["n_train_cold_positives"] > 0


def test_train_mask_has_the_grade_edges_and_sees_nothing_from_the_origin_on():
    msgs, origin = _bursty(60), _afternoon(61)
    h = origin - timedelta(days=5)
    # nothing from the origin on: true by construction (training hours end at the origin); pinned here so a
    # change to that shows. The before-origin filter in forecast is a second lock this cannot tell apart.
    dropped = lambda m: R.forecast(msgs, origin, outreach=[h + timedelta(minutes=m)])["fit"]["n_train_outreach_excluded"]  # noqa: E731
    assert dropped(0) == 2           # its own hour, and the next (the poke is 60 min before it)
    assert dropped(-5) == 3          # h-1, h, and h+1: exactly 65 min before h+1 still counts
    assert dropped(-6) == 2          # 66 min before h+1 does not
    at_origin = R.forecast(msgs, origin, outreach=[*LONG_AGO, origin, origin + timedelta(minutes=5)])
    assert at_origin == R.forecast(msgs, origin, outreach=LONG_AGO) and at_origin["p_no_outreach"] > 0


def test_timing_refuses_an_hour_that_opens_with_outreach_already_waiting():
    msgs, origin = _bursty(60), _afternoon(61)
    at = lambda m: R.forecast(msgs, origin, outreach=[origin - timedelta(minutes=m)])  # noqa: E731
    for m, open_ in ((1, True), (65, True), (66, False)):
        f = at(m)
        assert f["fit"]["outreach_arm"] == "excluded_train" and f["p_no_outreach"] > 0      # still a forecast
        assert f["fit"]["outreach_open"] is open_ and f["fit"]["hours_since_outreach"] == round(m / 60, 2)
        assert (R.outreach_timing_p(f) is None) is open_
    # a row that does not say whether one is open is refused too
    assert R.outreach_timing_p({"p_no_outreach": 0.4, "fit": {"outreach_arm": "excluded_train"}}) is None


def test_every_way_the_outreach_arm_is_not_a_fit_is_refused_for_timing():
    msgs, typed = _typing_leads(60)
    origin = T0 + timedelta(days=61, hours=10)
    fitted = R.forecast(msgs, origin, typed, outreach=LONG_AGO)
    assert R.outreach_timing_p(fitted) == fitted["p_no_outreach"] > 0
    prior = R.forecast([], T0, outreach=[])
    unread = R.forecast(msgs, origin, typed)
    down = R.forecast(msgs, origin, typed, [(T0 - timedelta(days=1), origin - timedelta(hours=6))], outreach=LONG_AGO)
    unstamped = R.forecast(msgs, origin, typed, outreach=[])      # nothing read: the fit would be a copy of p
    # a poke before every message: nothing natural left to learn from
    all_poked = R.forecast(msgs, origin, typed, outreach=[m - timedelta(minutes=1) for m in msgs])
    assert [f["fit"]["outreach_arm"] for f in (prior, unread, down, all_poked, unstamped)] == \
        ["prior", "unavailable", "state_fallback", "state_fallback", "no_outreach_read"]
    # never a stand-in: a number in the column always means a real fit
    assert all(f["p_no_outreach"] is None for f in (prior, unread, down, all_poked, unstamped))
    assert all_poked["fit"]["arm"] == "rules" and all_poked["fit"]["n_train_cold_positives_kept"] == 0
    assert all(R.outreach_timing_p(f) is None for f in (prior, unread, down, all_poked, unstamped, {"p": 0.5}))
    assert R.outreach_timing_p({"p_no_outreach": 0.4, "fit": {"outreach_arm": "state_fallback"}}) is None


def test_grade_flags_an_outreach_stamp_that_went_missing():
    # The Hub stops stamping client_meta.unsolicited: the read is empty, every row refuses, and the grade says so.
    msgs, pokes = _replies_follow_pokes(45, seed=2)

    def grade(seen, days):
        rows = []
        for h in range(24 * 10, 24 * (10 + days), 5):      # 5, not 6: every hour of the day comes up
            o = T0 + timedelta(hours=h)
            rows.append({**R.forecast(msgs, o, outreach=seen), "happened": R.outcome(msgs, o)[0]})
        return rows, R.verdict(R.mark_outreach(rows, seen))["outreach_vs_served"]

    rows, v = grade([], 30)
    assert all(r["p_no_outreach"] is None and r["fit"]["n_outreach_read"] == 0 for r in rows)
    assert v["arms"] == {"no_outreach_read": len(rows)} and v["fallback_rate"] == 1 and v["no_outreach_seen"] is True and v["last_exposed_origin"] is None
    assert grade([], 10)[1]["no_outreach_seen"] is False          # too few days to say
    rows, v = grade(pokes, 30)
    assert rows[-1]["fit"]["n_outreach_read"] == sum(1 for t in pokes if t < rows[-1]["origin"]) > 0
    assert v["no_outreach_seen"] is False
    assert v["last_exposed_origin"] == max(r["origin"] for r in R.mark_outreach(rows, pokes) if r["outreach"])
    assert R.verdict(rows)["outreach_vs_served"]["no_outreach_seen"] is None      # never marked


def test_grade_counts_the_hours_that_have_no_row():
    msgs = _bursty(20)
    row = lambda h: {**R.forecast(msgs, T0 + timedelta(hours=h)), "happened": False}  # noqa: E731
    v = R.verdict([row(h) for h in (243, 240, 241, 246)])["missing_hours"]
    assert v == {"n": 3, "last": T0 + timedelta(hours=245)}       # 242, 244, 245
    assert R.verdict([row(240), row(241)])["missing_hours"] == R.verdict([])["missing_hours"] == {"n": 0, "last": None}


def test_grade_survives_a_row_the_marking_missed():
    msgs, pokes = _replies_follow_pokes(20)
    rows = [{**R.forecast(msgs, T0 + timedelta(days=d), outreach=pokes), "happened": False} for d in (12, 13)]
    v = R.verdict([*R.mark_outreach(rows[:1], pokes), rows[1]])["outreach_vs_served"]
    assert v["natural"]["n_hours"] + v["exposed"]["n_hours"] == 2


def test_grade_reports_the_outreach_arm_and_its_fallback_rate():
    msgs, pokes = _replies_follow_pokes(45, seed=2)
    rows = []
    for h in range(24 * 10, 24 * 45):
        o = T0 + timedelta(hours=h)
        rows.append({**R.forecast(msgs, o, outreach=pokes), "happened": R.outcome(msgs, o)[0]})
    forced = [{**r, "fit": {**r["fit"], "outreach_arm": "state_fallback"}} for r in rows[:84]]
    old = [{**r, "p_no_outreach": None, "fit": None} for r in rows[84:100]]      # before the column
    v = R.verdict(R.mark_outreach(forced + old + rows[100:], pokes))["outreach_vs_served"]
    fitted = len(rows) - 100
    assert v["arms"] == {"state_fallback": 84, "excluded_train": fitted}
    assert abs(v["fallback_rate"] - 84 / (84 + fitted)) < 1e-9
    waiting = sum(1 for r in rows[100:] if r["fit"]["outreach_open"])
    assert waiting > 0 and abs(v["timing_refused_rate"] - (84 + waiting) / (84 + fitted)) < 1e-9
    assert v["all"]["n_hours"] == fitted == v["natural"]["n_hours"] + v["exposed"]["n_hours"]
    assert v["exposed"]["n_hours"] > 0 and v["cold"]["n_hours"] < fitted
    # on hours no poke touched, the arm that never learned the pokes is the better forecast
    assert v["natural"]["log_loss"]["no_outreach"] < v["natural"]["log_loss"]["served"]
    assert v["natural"]["prob_better"] > 0.9
    # the base rate on the same hours, by hand: the floor the arm has to beat to be worth reading
    base = float(np.mean([R.log_loss(r["p_baseline"], r["happened"], R.P_CLIP) for r in rows[100:]]))
    assert abs(v["all"]["log_loss"]["baseline"] - base) < 1e-12 and base != v["all"]["log_loss"]["served"]
    none = R.verdict([])["outreach_vs_served"]
    assert none["arms"] == {} and none["fallback_rate"] is None and none["natural"] is None


def test_outreach_sql_counts_messages_sent_with_no_browser_open():
    # Issue #4582: those are stored under session orion_outreach, and an orion_* filter dropped them.
    import sqlite3

    from app import store

    # psycopg's %% is a plain wildcard here too; Postgres's default LIKE escape has to be spelled out
    lite = lambda sql: sql.replace("%%'", "%%' ESCAPE '\\'")  # noqa: E731
    db = sqlite3.connect(":memory:")
    db.execute("CREATE TABLE chat_message (id text, role text, session_id text, metadata text, correlation_id text)")
    db.execute("CREATE TABLE chat_history_log (correlation_id text, speaker text)")
    poke, plain = '{"client_meta": {"unsolicited": "true"}}', '{"client_meta": {}}'
    db.executemany("INSERT INTO chat_message (id, role, session_id, metadata) VALUES (?, ?, ?, ?)", [
        ("browser", "assistant", "abc", poke), ("no_browser", "assistant", "orion_outreach", poke),
        ("no_session", "assistant", None, poke), ("reply", "assistant", "abc", plain),
        ("hers", "user", "abc", plain), ("not_hers", "user", "orion_journal", plain)])
    ids = lambda where: {r[0] for r in db.execute(f"SELECT id FROM chat_message WHERE {lite(where)}")}  # noqa: E731
    assert ids(store.ORION_OUTREACH_SQL) == {"browser", "no_browser", "no_session"}
    assert ids(store.JUNIPER_MESSAGE_SQL) == {"hers"}


def test_tick_stores_the_outreach_arm_from_the_live_read():
    msgs, pokes = _replies_follow_pokes(60)
    origin = _afternoon(61)
    store = _Store(msgs, outreach=pokes)
    R.Reachable(store).tick(origin + timedelta(minutes=2))
    (row,) = store.rows.values()
    assert row["fit"]["outreach_arm"] == "excluded_train" and row["fit"]["n_train_outreach_excluded"] > 0
    assert row["p_no_outreach"] < row["p"]


def test_base_rate_drift_at_sensor_start_is_not_credited_to_the_hub():
    # summer 2 %/h, then 10 %/h from the day the sensor starts, and no Hub minute ever: the Hub cannot
    # have helped, so the arm must tie (review 2026-12-01)
    rng = np.random.default_rng(7)
    since = T0 + timedelta(days=40)
    msgs = sorted(T0 + timedelta(hours=h, minutes=10) for h in range(24 * 60)
                  if rng.random() < (0.10 if T0 + timedelta(hours=h) >= since else 0.02))
    rows = []
    for h in range(24 * 41, 24 * 60):
        o = T0 + timedelta(hours=h)
        rows.append({**R.forecast(msgs, o, hub=(), hub_since=since), "happened": R.outcome(msgs, o)[0]})
    assert all(abs(r["p"] - r["p_no_hub"]) < 1e-6 for r in rows)


def test_hub_vs_no_hub_reads_none_before_any_arm_row():
    v = R.verdict([{**r, "p_no_hub": None} for r in _replay(_bursty(25), 25)])["hub_vs_no_hub"]
    assert v["all"]["n_hours"] == 0 and v["all"]["prob_better"] is None
    # fewer than HUB_MIN_DAYS days with the arm: counts shown, no P
    rows = _replay(_bursty(15), 15)
    early = R.verdict(rows)["hub_vs_no_hub"]["all"]
    assert early["n_days"] < R.HUB_MIN_DAYS and early["n_hours"] == len(_full_days(rows)) and early["prob_better"] is None


class _Store:
    def __init__(self, msgs, hub=(), hub_since=None, outreach=()):
        self.msgs, self.rows, self.outreach = msgs, {}, list(outreach)
        self.hub, self.hub_since = list(hub), hub_since

    def juniper_messages(self, start, end):
        return [m for m in self.msgs if start <= m < end]

    def juniper_claude_typed(self, start, end):
        return []

    def juniper_typing_coverage(self, start, end):
        return [(start, end)]

    def juniper_hub_minutes(self, start, end):
        return [m for m in self.hub if start <= m < end]

    def juniper_hub_since(self):
        return self.hub_since

    def orion_outreach_times(self, start, end):
        return [t for t in self.outreach if start <= t < end]

    def reachable_exists(self, origin):
        return any(r["origin"] == origin for r in self.rows.values())

    def insert_reachable(self, row):
        if row["forecast_id"] in self.rows:
            return None
        self.rows[row["forecast_id"]] = dict(row)
        return row["forecast_id"]

    def pending_reachable(self, before):
        return [r for r in self.rows.values() if r["settled_at"] is None and r["window_end"] <= before]

    def settle_reachable(self, fid, happened, n, now):
        r = self.rows[fid]
        if r["settled_at"] is not None:
            return 0
        r.update(happened=happened, n_in_window=n, settled_at=now)
        return 1

    def reachable_rows(self, since, settled_only):
        return [r for r in self.rows.values() if r["origin"] >= since and (r["settled_at"] or not settled_only)]


def test_tick_issues_once_per_hour_only_early_and_settles_after_grace():
    o = datetime(2026, 11, 10, 3, 0, tzinfo=timezone.utc)
    store = _Store([o - timedelta(minutes=30), o + timedelta(minutes=20)],
                   hub=[o - timedelta(hours=3), o - timedelta(minutes=40), o - timedelta(minutes=3),
                        o + timedelta(minutes=1)],
                   hub_since=o - timedelta(days=2), outreach=[o - timedelta(days=100)])
    rc = R.Reachable(store)
    assert rc.tick(o + timedelta(minutes=2))["issued"] == "reachable:2026-11-10T03"
    assert rc.tick(o + timedelta(minutes=5))["issued"] is None              # already issued
    assert rc.tick(o + timedelta(minutes=30))["issued"] is None             # too late in the hour
    assert rc.tick(o + timedelta(minutes=65))["settled"] == 0               # inside the grace
    at = o + R.WINDOW + R.SETTLE_GRACE
    assert rc.tick(at - timedelta(minutes=1))["settled"] == 0
    p = rc.tick(at + timedelta(minutes=15))              # past the issue window, so no new hour is issued
    assert p["settled"] == 1
    row = store.rows["reachable:2026-11-10T03"]
    assert row["happened"] is True and row["n_in_window"] == 1
    # the 03:00 forecast saw only the 02:30 message
    assert row["n_messages"] == 1 and row["state_bucket"] == 0
    # ... and the 02:20 Hub minute (far window), not 02:57 (last 5 min: spill) nor 03:01
    assert row["features"]["hub_15_60m"] and not row["features"]["hub_lt15m"] and not row["features"]["hub_unknown"]
    assert row["p_no_hub"] is not None and row["fit"]["hub_window"] == R.HUB_WINDOW
    live = rc.live(o + timedelta(hours=1, minutes=12))
    cur = live["current"]                                         # outreach timing can follow the rule over HTTP
    assert cur["outreach_timing_p"] == R.outreach_timing_p(cur) == cur["p_no_outreach"] > 0
    # 05:05, no 05:00 row yet: the 04:00 one is still shown, but it is not an answer for this hour
    late = rc.live(o + timedelta(hours=2, minutes=5))["current"]
    assert late["origin"] == o + timedelta(hours=1) and late["outreach_timing_p"] is None
    assert live["current"]["served_p"] > 0 and live["grade"]["all"]["vs_baseline"] is None
    # Message at o-30m sits in [03:00-15m, 03:00)? No — silent check is per origin; the 03:00
    # origin's window is [02:45, 03:00). Store also has a hub minute at o-40m (outside) and at
    # o-3m (inside current hour, not that window). Integrity field must still be present.
    assert "silent_tracker" in live
    assert live["silent_tracker"]["window"] == R.SILENT_TRACKER_WINDOW
    assert live["silent_tracker"]["status"] in (
        "ok", "silent_tracker", "thin_sample", "no_hours", "no_sensor")
    assert "silent_rate" in live["silent_tracker"]
    assert "attention_minutes" in live["silent_tracker"]
    assert "message_hours" in live["silent_tracker"]
    # Fixture has no message inside a check window: nothing to alarm on.
    assert live["silent_tracker"]["status"] == "ok"
    assert live["silent_tracker"]["silent_hours"] == 0
    assert live["silent_tracker"]["message_hours"] == 0
    # The hourly loop, not only GET /reachable, carries the same count.
    assert rc.last_pass["silent_tracker"]["message_hours"] == live["silent_tracker"]["message_hours"]
    assert "attention_minutes" in rc.last_pass["silent_tracker"]


def test_a_message_saved_long_after_its_hour_still_counts_in_the_hour_she_sent_it():
    # Issue #5797: the row carries the send time but lands when the reply ends, here 97 min later. An hour is
    # settled once, so settling 10 min after it would have called this hour silent for good.
    o = datetime(2026, 11, 10, 3, 0, tzinfo=timezone.utc)
    store = _Store([])
    rc = R.Reachable(store)
    rc.tick(o + timedelta(minutes=2))
    assert rc.tick(o + timedelta(minutes=71))["settled"] == 0
    store.msgs.append(o + timedelta(minutes=55))                  # saved at o + 152 min
    rc.tick(o + R.WINDOW + R.SETTLE_GRACE + timedelta(minutes=1))
    row = store.rows["reachable:2026-11-10T03"]
    assert row["happened"] is True and row["n_in_window"] == 1


def test_a_row_that_lands_after_the_hour_was_graded_is_noticed(caplog):
    # Orion's review of PR #5806: settling again is a no-op, so without this the hour is silent and nobody knows.
    o = datetime(2026, 11, 10, 3, 0, tzinfo=timezone.utc)
    store = _Store([o + timedelta(minutes=70)])                   # in 04:00, there from the start: never late
    rc = R.Reachable(store)
    rc.tick(o + timedelta(minutes=2))
    rc.tick(o + timedelta(minutes=62))
    graded = o + 2 * R.WINDOW + R.SETTLE_GRACE + timedelta(minutes=1)
    assert rc.tick(graded)["late_rows"] == [] and store.rows["reachable:2026-11-10T03"]["happened"] is False
    store.msgs.append(o + timedelta(minutes=59))                  # sent at 03:59, saved only now
    assert rc.tick(graded + timedelta(minutes=5))["late_rows"] == []          # counted once an hour
    for hours in (1, 2):
        assert rc.tick(graded + timedelta(hours=hours))["late_rows"] == [o.isoformat()]
    assert caplog.text.count("reachable_late_rows") == 1
    assert store.rows["reachable:2026-11-10T03"]["happened"] is False         # noticed, not rewritten
    assert rc.tick(graded + R.LATE_ROW_LOOK)["late_rows"] == []


def test_send_time_replay_moves_a_late_row_and_hides_an_unsaved_message():
    from evals.run_reachable_replay_eval import send_time_report, send_times
    o = datetime(2026, 11, 10, 3, 0, tzinfo=timezone.utc)
    slow, plain = o + timedelta(minutes=20), o - timedelta(hours=5)     # stored times
    saved, step = slow + timedelta(milliseconds=300), o - timedelta(minutes=10)
    sent = send_times([(slow, "slow"), (plain, "old lane")], {"slow": (saved, step), "not hers": (o, o)})
    assert sent == [(plain, plain, plain), (step, saved, slow)]
    hours = [o - R.WINDOW, o]
    stored = [{**R.forecast([plain, slow], h, outreach=()), "happened": R.outcome([plain, slow], h)[0]} for h in hours]
    live = [{**r, "settled_at": o} for r in stored]
    rep = send_time_report(sent, hours, stored, ((), None, (), None, ()), live)
    assert (rep["with_send_time"], rep["moved_to_another_hour"], rep["unsaved_at_next_origin"]) == (1, 1, 1)
    assert rep["service_rows"]["outcome_flipped"] == 2             # 02:00 was a message hour, 03:00 was not
    # at 03:00 she had written, but the row was not there yet: the forecast must not see it
    seen = R.forecast([s for s, v, _ in sent if s < o and v < o], o, outreach=())
    assert seen["n_messages"] == 1
    # 03:00 is not cold: she wrote at 02:50. Each arm's own view calls it cold, and only the service's grade keeps that.
    cold = lambda g: g["cold"]["n_hours"]  # noqa: E731
    assert [cold(rep["replay"][k]) for k in ("stored_times", "send_times", "stored_times_forecast_on_true_outcomes")] == [1] * 3
    assert cold(rep["service_rows"]["as_settled"]) == cold(rep["service_rows"]["on_true_outcomes"]) == 1
    assert cold(rep["service_rows"]["as_the_service_grades_them"]) == 2
    # the two flips cancel in a plain count, so the report says which way each went
    assert rep["service_rows"]["flips"]["all"] == {"message_to_silent": 1, "silent_to_message": 1}
    assert rep["service_rows"]["flips"]["cold"] == {"message_to_silent": 0, "silent_to_message": 1}


def test_send_times_sql_finds_the_steps_of_a_reply_that_runs_under_its_own_id():
    # Live 2026-12-24 to 12-31: none of the 65 newest chat turns had a step under their own correlation id.
    import sqlite3
    from evals.run_reachable_replay_eval import SEND_TIMES_SQL
    db = sqlite3.connect(":memory:")
    db.execute("CREATE TABLE chat_history_log (correlation_id, reply_turn_id, created_at, prompt)")
    db.execute("CREATE TABLE cockpit_turn_sighting (correlation_id, ts)")
    db.executemany("INSERT INTO chat_history_log VALUES (?, ?, ?, 'hi')", [("old", None, 20), ("new", "run", 40)])
    db.executemany("INSERT INTO cockpit_turn_sighting VALUES (?, ?)", [("old", 10), ("run", 30), ("run", 35)])
    inner = SEND_TIMES_SQL[SEND_TIMES_SQL.index(" FROM "):]
    got = db.execute("SELECT x.correlation_id, x.saved_at, x.t" + inner + " ORDER BY 1").fetchall()
    assert got == [("new", 40, 30), ("old", 20, 10)]


def test_send_time_replay_grades_the_hub_bar_on_the_hours_that_stored_it(monkeypatch):
    # Orion's review of PR #6128: the Hub bar was only ever graded on stored times, and the 60-day grade beside it
    # covers other hours. Every arm of hub_bar must cover exactly the hours that stored p_no_hub.
    from evals.run_reachable_replay_eval import send_time_report, send_times
    monkeypatch.setattr(R, "FULL_DAY_HOURS", 2)
    o = datetime(2026, 11, 10, 9, 0, tzinfo=timezone.utc)
    late = o + timedelta(minutes=20)                               # sent 08:50, stored 09:20
    sent = send_times([(late, "c")], {"c": (late, o - timedelta(minutes=10))})
    hours = [o - 3 * R.WINDOW, o - 2 * R.WINDOW, o - R.WINDOW, o]      # 06:00Z is the day before in Denver: a stub
    stored = [{**R.forecast([late], h, outreach=()), "happened": R.outcome([late], h)[0]} for h in hours]
    live = [{**r, "settled_at": o, "p_no_hub": None if r["origin"] == hours[1] else 0.5} for r in stored]
    bar = send_time_report(sent, hours, stored, ((), None, (), None, ()), live)["hub_bar"]
    assert (bar["flips"]["n"], bar["flips"]["first_origin"]) == (2, hours[2])        # 07:00 stored no p_no_hub
    arms = ("service_as_settled", "service_on_true_outcomes", "replay_stored_times",
            "replay_stored_times_on_true_outcomes", "replay_send_times")
    assert [bar[a]["all"]["n_hours"] for a in arms] == [2] * 5
    # 08:00 is the message hour on send times, and it is cold; 09:00 is not cold
    assert [bar[a]["cold"]["n_hours_with_message"] for a in arms] == [0, 1, 0, 1, 1]
    assert bar["service_vs_base"]["on_true_outcomes"]["all"]["n_hours"] == 2


def test_send_time_replay_reads_a_row_saved_after_the_fix():
    # The stored time is now the send time, 20 min before the turn's first step (it waited for its lane), and the
    # row landed an hour later. It must not count as seen, or as saved, at the send time.
    from evals.run_reachable_replay_eval import send_times
    sent = datetime(2026, 12, 28, 3, 0, tzinfo=timezone.utc)
    step, saved = sent + timedelta(minutes=20), sent + timedelta(minutes=80)
    assert send_times([(sent, "c")], {"c": (saved, step)}) == [(sent, saved, sent)]



def test_tick_stamps_the_model_whose_p_the_row_holds(monkeypatch):
    # Orion's review of #4100: when the activity model did not run, p is the state model's, and the row
    # must say so in served (the self-monitor grades only activity-model hours, by that field).
    o = datetime(2026, 11, 10, 3, 0, tzinfo=timezone.utc)
    msgs = _bursty(40)
    ran = _Store(msgs)
    R.Reachable(ran).tick(o + timedelta(minutes=2))
    (row,) = ran.rows.values()
    assert row["served"] == R.MODEL and row["p"] != row["p_state"]
    monkeypatch.setattr(R, "fit_logit", lambda *a, **k: None)
    failed = _Store(msgs)
    R.Reachable(failed).tick(o + timedelta(minutes=2))
    (row,) = failed.rows.values()
    assert row["served"] == R.STATE_MODEL and R.served_p(row, row["served"]) == row["p_state"]
    empty = _Store([])
    R.Reachable(empty).tick(o + timedelta(minutes=2))
    assert next(iter(empty.rows.values()))["served"] == R.STATE_MODEL


def test_gap_se_is_direct_not_capped_and_matches_paired_win_p():
    from scipy import stats

    from app.backtest import paired_gap, paired_win_p
    rng = np.random.default_rng(0)
    ref = rng.uniform(0.05, 0.1, 40)
    cand = ref - 0.03 + rng.normal(0, 0.001, 40)       # |t| far above 10
    mean, se, n = paired_gap(cand, ref)
    p, _ = paired_win_p(cand, ref)
    assert abs(mean / se) > 30
    assert p == stats.t.cdf(mean / se, df=n - 1)
    g = R._gap(cand, ref)
    assert g["gap_se"] == se and g["prob_better"] > 0.999
    same = R._gap(np.full(40, 0.25), np.full(40, 0.5))  # every day exactly 0.25 better
    assert same["gap_se"] == 0 and same["prob_better"] == 1.0
