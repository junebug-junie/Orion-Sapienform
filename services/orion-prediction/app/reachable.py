"""Juniper reachable: will Juniper send Orion a message in the next hour?

Spec: docs/superpowers/specs/2026-11-10-juniper-reachable-forecast-design.md (prediction-error suite,
family B). No consumer yet; outreach timing is the intended one, in a later patch.

One forecast per hour, issued at the top of the hour for the window ``[origin, origin + 1 h)``. The
outcome arrives on its own: a message from Juniper in the window, or none. A message is a
``chat_message`` row with ``role = 'user'`` outside Orion's own sessions (``store.JUNIPER_MESSAGE_SQL``).
Its ``timestamp`` is when her message reached Hub, from the deploy of issue #5797 on. Rows saved before that
carry the time Orion's reply ended (median 4 min later over 60 days, longest 122 min), and they stay as
they are. The row is still saved only when the reply ends, so settling waits SETTLE_GRACE for it, and a
message whose reply is not finished at the origin is not seen by that hour's forecast.

Every model is fit from scratch at each origin, from data strictly before the origin. Training rows
are the past hours; weight = 0.5 ** (age / 60 days).

    reachable_base_rate       baseline. Weighted rate over every past hour, smoothed toward 2 %.
    reachable_state           Markov state only: hours since her last message, 5 buckets, backed off
                              to the base rate.
    reachable_activity_logit  SERVED. Logistic regression on the inputs below, each coefficient
                              starting from Juniper's own rule (PRIORS) and moved by the data:
        state buckets          <1 h, 1-3, 3-12, 12-48 (reference: >48 h or never)
        asleep                 03:00-08:00 Denver (her word: asleep by 3; 0 messages in 510 h)
        weekend_morning        Sat/Sun before noon (0 in 361 h)
        evening                18:00-03:00 Denver
        monday                 out of Claude tokens until the reset (0.4x)
        pickup                 weekdays 15:00-17:00 Denver, driving the kids (her word; the data has
                               seen 4 messages there, so the data may pull this one back)
        claude_1h / claude_1_3h / no_claude_6h
                               Juniper typed to Claude Code in the last hour / 1-3 h ago / not for
                               6 h: juniper_affective_state_log.message_count, her own typed words
                               only (orion-cocreation-signals). 4x lift overall, 3x in cold hours.
        hub_lt15m / hub_15_60m Juniper had the Hub open and in view in [h-20m, h-5m) / in [h-65m, h-20m)
                               and not in the nearer window (hub_attention_minute, orion-hub #3179, live
                               2026-11-11). Both windows end 5 min before the origin (HUB_GAP, #3945): a
                               message typed in the first minutes of the hour starts before the hour, and
                               that composing must not count as "looking" (8 of 29 warm Hub message hours
                               had their first message in the first 5 min). Her rule: looking at the Hub
                               means reachable. First sign of cold-hour skill (#3578; 14 days, P 0.87).
        hub_unknown            the hour's 60 min window starts before the sensor's first minute: hub
                               features are 0 there and this flag soaks it up, so the months before the
                               sensor still train every other rule without reading as "not looking". It
                               is an era flag, so it also absorbs base-rate drift between then and now;
                               harmless, since a live origin is always after the sensor started.
    Integrity (not a feature): GET /reachable → silent_tracker counts hours with a Hub chat_message in
    [h-15m, h-5m) and no hub_attention_minute in that same window (#3926). Ends at h-5m for the same
    composing-spill reason as the looking features (HUB_GAP). The reachable loop refreshes it once an
    hour (also on /health via last_pass). It speaks status=silent_tracker only when message_hours is at
    least SILENT_TRACKER_MIN_MESSAGE_HOURS and silent_rate is at least SILENT_TRACKER_RATE_FLOOR. One
    structural miss stays status=ok: the browser drops beats unless the page is visible, focused, and
    had input in the last 120s, so a message can sit in the 10-minute window with the nearest minute
    just outside (live 2026-12-01, 1/21). The payload prints message_hours, attention_minutes, and each
    silent hour's own message count and attention-minute count.
    Office camera and walkway/doorbell presence were tested and dropped (1.2-1.4x, no replay gain).

Grade: log loss per hour. The unit of the test is the local DAY (its mean log loss), because hours
inside a conversation are not independent. Overlap-aware paired test (backtest.paired_win_p) over
>= MIN_DAYS days. Reported as the daily loss gap, its standard error and the chance the model is really
better -- no alpha, no pass/fail. Two subsets:

    all     every hour
    cold    hours with no message in the 3 h before the origin: the question outreach timing needs
            ("will she come back?"). The Hub attention inputs are the first sign of skill here.

A Wilcoxon / sign test on daily differences is the wrong test here: most days have no message, the
model wins each of them by a hair, and the sign test calls that significant even where the mean loss
is worse (seen in the replay). The paired test is on the mean.

Hub arm (#3945): every forecast also stores p_no_hub, the same model refit at the same origin without the
two Hub looking columns (hub_unknown, an era flag, stays in both). verdict()["hub_vs_no_hub"] grades the served p against it on the same hours (all and
cold). Pre-registered bar (2026-11-25): read at 14 and 28 live days after deploy, the 28-day read is
final; live P(hub better) below 0.5 on all hours means the Hub inputs may not be cited as helping. They
stay in either way: they are Juniper's prior.

Outreach arm (issue #3944): every forecast also stores p_no_outreach, the served model refit without the past
hours Orion's own outreach touched. Her reply to a poke is a true positive for "will she write", and the
wrong lesson for whatever timed the poke. THE RULE: code that times outreach reads p_no_outreach and never p.
It is NULL unless fit.outreach_arm is "excluded_train", a real fit. orion/prediction/outreach_timing.py is the
reader to import, and it also refuses an hour that opens with outreach already waiting; GET /reachable gives the same number as current.outreach_timing_p.
tests/test_reachable_forecast_readers.py fails when a new reader of this forecast appears.
Spec: docs/superpowers/specs/2026-12-06-reachable-outreach-confound-design.md.

Served: always the model with Juniper's rules. State and base are graded beside it, never instead of
it. More data moves each rule; nothing waits for a significance line.
Next inputs, not yet in the DB this service reads: git pulls (~/.orion/post_pull_rebuild.log), PR
merges and the Claude limit reset time (orion:substrate:claude_limit, bus only).
"""
from __future__ import annotations

import logging
from datetime import datetime, timedelta, timezone
from typing import Iterable, Sequence
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit

from app.backtest import paired_gap
from orion.prediction.grading import calibration as grading_calibration
from orion.prediction.grading import log_loss  # always clipped with P_CLIP here; evals read R.log_loss
from orion.prediction.outreach_timing import OUTREACH_FIT, outreach_timing_p

logger = logging.getLogger("orion-prediction.reachable")

MODEL = "reachable_activity_logit"
STATE_MODEL = "reachable_state"
BASELINE = "reachable_base_rate"
LOCAL_TZ = ZoneInfo("America/Denver")        # Juniper's clock; the hosts run UTC
WINDOW = timedelta(hours=1)
LOOKBACK = timedelta(days=120)
HALF_LIFE_DAYS = 60.0
K = 8.0                                      # state backoff strength, in weighted hours
L2 = 1.0                                     # logistic ridge penalty (bias unpenalized)
PRIOR_POS, PRIOR_HOURS = 0.5, 25.0           # base-rate prior: 2 % from 25 pseudo-hours
STATE_EDGES_H = (1.0, 3.0, 12.0, 48.0)       # buckets: <1 h, 1-3, 3-12, 12-48, >48 h (or never)
COLD_BUCKET = 2                              # bucket >= 2: no message in the 3 h before the origin
P_CLIP = 1e-4
MIN_DAYS = 20                                # settled local days before a verdict is read
FEATURES = ("state_lt1h", "state_1_3h", "state_3_12h", "state_12_48h", "asleep", "weekend_morning", "evening",
            "monday", "pickup", "claude_1h", "claude_1_3h", "no_claude_6h", "hub_lt15m", "hub_15_60m", "hub_unknown")
# Juniper's own rules (2026-11-10) as STARTING BELIEFS, not features the data may veto: each coefficient
# is pulled toward its prior mean (log-odds) with the given strength (ridge precision 2 x strength; at a
# ~2 % rate, strength 1 is worth ~50 hours of data, strength 4 ~200). Data moves a rule only as far as
# the evidence pushes it. Her words:
#   asleep          "usually asleep by 3am most nights"                         -> 03:00-08:00 Denver
#   weekend_morning "weekends, I'm never coding before noon"
#   evening         "only periodic late chats" / evenings are when she builds   -> 18:00-03:00
#   monday          "mondays I'm usually out of tokens till Claude resets"
#   pickup          "always picking up kids between 3-4:30 during the week, driving" -> weekday 15:00-17:00
#                   origins (the 16:00 hour is half pickup). The replay saw 4 messages there in 144 h;
#                   the prior holds her word, the data will move it if that keeps happening.
#   claude_*        "correlate my Claude tokens ... and me reaching out"
#   hub_*           "looking at the Hub means reachable" (2026-11-25, #3578)
#   hub_unknown     no prior belief: it only soaks up the hours before the Hub attention sensor existed
# The state buckets start neutral: there is plenty of data on them.
PRIORS = {
    "state_lt1h": (0.0, 1.0), "state_1_3h": (0.0, 1.0), "state_3_12h": (0.0, 1.0), "state_12_48h": (0.0, 1.0),
    "asleep": (-3.0, 4.0), "weekend_morning": (-3.0, 4.0), "evening": (1.0, 4.0), "monday": (-1.0, 4.0),
    "pickup": (-1.5, 4.0), "claude_1h": (1.0, 1.0), "claude_1_3h": (0.5, 1.0), "no_claude_6h": (-0.5, 1.0),
    "hub_lt15m": (1.0, 1.0), "hub_15_60m": (0.5, 1.0), "hub_unknown": (0.0, 1.0),
}
_PRIOR_MEAN = np.array([PRIORS[f][0] for f in FEATURES])
_PRIOR_STRENGTH = np.array([PRIORS[f][1] for f in FEATURES])
HUB_GAP = timedelta(minutes=5)               # both hub windows end at h - 5 min (composing spill, #3945)
HUB_RECENT = timedelta(minutes=15)           # hub_lt15m: an attended minute in [h - 20 min, h - 5 min)
HUB_BACK = timedelta(minutes=60)             # hub_15_60m: in [h - 65 min, h - 20 min) and not in the nearer window
HUB_REACH = HUB_GAP + HUB_BACK               # how far before the origin the hub inputs look
# The no-Hub arm drops the two looking inputs only. hub_unknown stays: it is an era flag (1 before the
# sensor, 0 at every live origin), not a Hub reading, and dropping it would credit any base-rate drift
# between the eras to the Hub (review 2026-12-01: a synthetic 2% -> 10% step with no Hub minutes at all
# read P(hub better) 0.996 with it dropped, an exact tie with it kept).
HUB_LOOKING = ("hub_lt15m", "hub_15_60m")
_NO_HUB = np.array([f not in HUB_LOOKING for f in FEATURES])
HUB_MIN_DAYS = 14                            # the first pre-registered live read (#3945); none shown before
HUB_MIN_ON_HOURS = 20                        # fewer hours with a looking input on: the Hub barely ran, no P
FULL_DAY_HOURS = 20                          # a local day with fewer graded hours is a stub (deploy day, outage)
HUB_WINDOW = "v2:[h-20m,h-5m),[h-65m,h-20m)" # stored per row: v1 rows (before #3945) used [h-15m,h),[h-60m,h-15m)
# Silent-tracker integrity (#3926): hours with a Hub chat_message in [h-15m, h-5m) but no
# hub_attention_minute in that same window. Healthy tracker → silent_hours ~= 0. Same h-5m end as the
# looking features (HUB_GAP): a message that lands in the last 5 min can be compose spill after her
# hands left the keyboard, which must not count as "tracker silent while she typed".
SILENT_TRACKER_LOOK = timedelta(minutes=15)
SILENT_TRACKER_END = HUB_GAP  # compose spill; same cut as looking features
SILENT_TRACKER_WINDOW = "v2:[h-15m,h-5m)"
SILENT_TRACKER_DAYS = 14
# Do not call the tracker broken on a thin sample. Same order as HUB_MIN_ON_HOURS: the Hub clock
# withholds a grade below 20 hub-on hours. Live 2026-12-07 had 21 message hours in this window.
SILENT_TRACKER_MIN_MESSAGE_HOURS = 20
# Share floor, not "exactly 0". One miss in ~20 message hours is what the input/focus/120s gate
# already did on 2026-12-01 (rate ≈ 0.048) and that hour stays in the 14-day window until it rolls
# off. 0.15 is 3 silent hours out of 20: above that one structural miss, below a writer that misses
# most message hours. Under the floor, status stays ok and the warning does not fire.
SILENT_TRACKER_RATE_FLOOR = 0.15
# An hour is outreach-exposed when an unsolicited Orion message landed in [h - HUB_REACH, h + 1 h): far
# enough back that a notification could have opened the Hub inside the looking windows, and through the
# hour itself, where it could have drawn her reply. Exposure, not "her message was a reply", so dropping
# these hours does not select on the outcome.
COVERED_FRAC = 0.9                           # share of the prior 6 h the typing log must cover
CALIBRATION_BINS = (0.0, 0.02, 0.05, 0.15, 0.4, 1.0)
_HOUR_NS = 3_600_000_000_000


def _ns(ts: datetime) -> int:
    return int(ts.astimezone(timezone.utc).timestamp() * 1e9)


def _ns_td(td: timedelta) -> int:
    return td // timedelta(microseconds=1) * 1000


def hour_floor(ts: datetime) -> datetime:
    return ts.astimezone(timezone.utc).replace(minute=0, second=0, microsecond=0)


def _in_window(ns: np.ndarray, lo: int, hi: int) -> int:
    if not len(ns):
        return 0
    return int(np.searchsorted(ns, hi, side="left") - np.searchsorted(ns, lo, side="left"))


def _silent_tracker_result(
    *,
    silent: int,
    checked: int,
    message_hours: int,
    attention_minutes: int,
    silent_origins: list,
    lookback_days: int,
    hub_since: datetime | None,
) -> dict:
    """Status is a claim about a big enough sample, not a raw zero-check.

    ``attention_minutes`` counts hub minutes inside every checked hour's window (those windows do
    not overlap). ``silent_origins`` lists only the silent hours, each with its own message count
    and attention-minute count, so a reader who cannot open ``chat_message`` can still see both
    denominators for the hour the check flagged.
    """
    rate = (silent / message_hours) if message_hours else None
    if hub_since is None:
        status = "no_sensor"
    elif checked == 0:
        status = "no_hours"
    elif message_hours <= 0:
        status = "ok"
    elif message_hours < SILENT_TRACKER_MIN_MESSAGE_HOURS:
        status = "thin_sample"
    elif rate is not None and rate >= SILENT_TRACKER_RATE_FLOOR:
        status = "silent_tracker"
    else:
        status = "ok"
    return {
        "silent_hours": silent,
        "checked_hours": checked,
        "message_hours": message_hours,
        "attention_minutes": attention_minutes,
        "silent_rate": rate,
        "min_message_hours": SILENT_TRACKER_MIN_MESSAGE_HOURS,
        "rate_floor": SILENT_TRACKER_RATE_FLOOR,
        "window": SILENT_TRACKER_WINDOW,
        "lookback_days": lookback_days,
        "hub_since": hub_since.isoformat() if hub_since is not None else None,
        "status": status,
        "silent_origins": silent_origins,
    }


def count_silent_tracker_hours(
    messages: Sequence[datetime],
    hub_minutes: Sequence[datetime],
    *,
    until: datetime,
    hub_since: datetime | None,
    lookback_days: int = SILENT_TRACKER_DAYS,
) -> dict:
    """Count hour origins where Juniper messaged from the Hub in ``[h-15m, h-5m)`` but no
    ``hub_attention_minute`` fell in that window (issue #3926).

    ``chat_message`` rows with ``role = 'user'`` outside Orion sessions *are* Hub messages
    (``store.JUNIPER_MESSAGE_SQL``). A message in that window means she was on the Hub; a missing
    attention minute means the tracker may have missed that hour. The window ends at ``h-5m``
    (``SILENT_TRACKER_END``, same as HUB_GAP) so compose-spill after she hit send does not count
    as silence.

    ``status`` is ``silent_tracker`` only when ``message_hours`` >= ``SILENT_TRACKER_MIN_MESSAGE_HOURS``
    and ``silent_rate`` >= ``SILENT_TRACKER_RATE_FLOOR``. Fewer message hours is ``thin_sample`` (counts
    still returned, no alarm). A rate under the floor is ``ok`` even when ``silent_hours`` > 0, so one
    structural miss does not alarm for the rest of the 14-day window. ``attention_minutes`` is the
    minute count across every checked window. Each entry in ``silent_origins`` carries that hour's
    ``messages`` and ``attention_minutes``.

    Only origins whose check window has closed (``h <= hour_floor(until)``) and whose window start
    is at or after ``hub_since`` are checked. Not a forecast input — integrity only. Mobile client
    beats are sparse; a phone-only hour can false-positive until messages carry client. This does
    not see Hub log lines (``hub_attention_write_failed``); a skipped heartbeat and a failed upsert
    look the same here.
    """
    empty_kwargs = dict(
        silent=0, checked=0, message_hours=0, attention_minutes=0, silent_origins=[],
        lookback_days=lookback_days, hub_since=hub_since,
    )
    if hub_since is None:
        return _silent_tracker_result(**empty_kwargs)
    # Window [h-15m, h-5m) needs h - 15m >= hub_since so the sensor could have written.
    first = hour_floor(hub_since + SILENT_TRACKER_LOOK)
    if first < hub_since + SILENT_TRACKER_LOOK:
        first += timedelta(hours=1)
    last = hour_floor(until)  # inclusive: at top of hour h the window [h-15m, h-5m) is closed
    start = max(first, last - timedelta(days=lookback_days) + timedelta(hours=1))
    if start > last:
        return _silent_tracker_result(**empty_kwargs)

    msg_ns = np.array(sorted(_ns(m) for m in messages), dtype=np.int64) if messages else np.empty(0, dtype=np.int64)
    hub_ns = np.array(sorted(_ns(m) for m in hub_minutes), dtype=np.int64) if hub_minutes else np.empty(0, dtype=np.int64)
    look_ns = int(SILENT_TRACKER_LOOK.total_seconds() * 1_000_000_000)
    end_ns = int(SILENT_TRACKER_END.total_seconds() * 1_000_000_000)

    silent = message_hours = checked = attention_minutes = 0
    silent_origins: list[dict] = []
    h = start
    while h <= last:
        h_ns = _ns(h)
        lo = h_ns - look_ns
        hi = h_ns - end_ns  # [h-15m, h-5m); closed at h so the window has finished
        n_msg = _in_window(msg_ns, lo, hi)
        n_hub = _in_window(hub_ns, lo, hi)
        checked += 1
        attention_minutes += n_hub
        if n_msg:
            message_hours += 1
            if n_hub == 0:
                silent += 1
                silent_origins.append({
                    "origin": h.isoformat(),
                    "window_start": (h - SILENT_TRACKER_LOOK).isoformat(),
                    "window_end": (h - SILENT_TRACKER_END).isoformat(),
                    "messages": n_msg,
                    "attention_minutes": 0,
                })
        h += timedelta(hours=1)

    return _silent_tracker_result(
        silent=silent, checked=checked, message_hours=message_hours,
        attention_minutes=attention_minutes, silent_origins=silent_origins,
        lookback_days=lookback_days, hub_since=hub_since,
    )


def state_bucket(hours_since: float | None) -> int:
    return int(np.digitize([np.inf if hours_since is None else hours_since], STATE_EDGES_H)[0])


def _local(origins_ns: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(hour, weekday) in Denver, DST-aware."""
    t = pd.DatetimeIndex(pd.to_datetime(origins_ns, utc=True)).tz_convert(LOCAL_TZ)
    return t.hour.to_numpy(), t.dayofweek.to_numpy()


def _count_before(ev_ns: np.ndarray, ev_w: np.ndarray, at: np.ndarray, back_h: float, skip_h: float = 0.0):
    """Sum of ev_w over events in [at - back_h, at - skip_h)."""
    cum = np.concatenate([[0.0], np.cumsum(ev_w)])
    # round, not int(): 65 min = 1.08333 h, and int() of 1.08333 h in ns lands 1 ns short of the edge
    hi = np.searchsorted(ev_ns, at - round(skip_h * _HOUR_NS), side="left")
    lo = np.searchsorted(ev_ns, at - round(back_h * _HOUR_NS), side="left")
    return cum[hi] - cum[lo]


def features(hours: np.ndarray, msg_ns: np.ndarray, typed_ns: np.ndarray,
             typed_n: np.ndarray, hub_ns: np.ndarray | None = None,
             hub_since_ns: int | None = None) -> tuple[np.ndarray, np.ndarray]:
    """(feature matrix len(hours) x len(FEATURES), state bucket per hour), from events strictly
    before each hour.

    ``hub_ns``: start times of minutes Juniper had the Hub open and in view (sorted). A minute row is
    stamped at its start, so the minute [m, m + 1 min) counts in a window [a, b) when a <= m < b. The
    hub windows end HUB_GAP before the hour: [h - 20 min, h - 5 min) and [h - 65 min, h - 20 min).
    ``hub_since_ns``: the sensor's first minute. Hours whose window starts before it (or every hour,
    when None) read hub_unknown = 1 with both hub features 0, so the months before the sensor do not
    teach "not looking"."""
    if len(msg_ns):
        i_last = np.searchsorted(msg_ns, hours, side="left") - 1
        since = np.where(i_last >= 0, (hours - msg_ns[np.maximum(i_last, 0)]) / _HOUR_NS, np.inf)
    else:
        since = np.full(len(hours), np.inf)
    b = np.digitize(since, STATE_EDGES_H)
    hr, wd = _local(hours)
    c1 = _count_before(typed_ns, typed_n, hours, 1.0) > 0
    c13 = _count_before(typed_ns, typed_n, hours, 3.0, 1.0) > 0
    c6 = _count_before(typed_ns, typed_n, hours, 6.0) > 0
    if hub_since_ns is None:
        hub_known = np.zeros(len(hours), bool)
    else:
        hub_known = hours - _ns_td(HUB_REACH) >= hub_since_ns
    hub = np.zeros(0, dtype=np.int64) if hub_ns is None else hub_ns
    ones = np.ones(len(hub))
    hr_ = lambda td: td / timedelta(hours=1)  # noqa: E731
    h15 = hub_known & (_count_before(hub, ones, hours, hr_(HUB_GAP + HUB_RECENT), hr_(HUB_GAP)) > 0)
    h60 = hub_known & ~h15 & (_count_before(hub, ones, hours, hr_(HUB_REACH), hr_(HUB_GAP + HUB_RECENT)) > 0)
    cols = [b == 0, b == 1, b == 2, b == 3, (hr >= 3) & (hr < 8), (wd >= 5) & (hr < 12),
            (hr >= 18) | (hr < 3), wd == 0, (wd < 5) & ((hr == 15) | (hr == 16)), c1, c13 & ~c1, ~c6,
            h15, h60, ~hub_known]
    return np.column_stack(cols).astype(float), b


def fit_logit(X: np.ndarray, y: np.ndarray, w: np.ndarray, prior_mean: np.ndarray | None = None,
              strength: np.ndarray | None = None) -> np.ndarray | None:
    """Weighted logistic regression with a Gaussian prior on each coefficient (MAP): penalty
    strength_j * (beta_j - prior_mean_j)^2, bias unpenalized. Defaults: Juniper's PRIORS.
    [bias, *coefs], or None when the optimiser fails."""
    mu = _PRIOR_MEAN if prior_mean is None else prior_mean
    lam = L2 * (_PRIOR_STRENGTH if strength is None else strength)
    Xb = np.column_stack([np.ones(len(X)), X])

    def f(beta):
        z = Xb @ beta
        dev = beta[1:] - mu
        # log(1 + e^z) - y z: exact log loss, no overflow, no clip
        loss = (w * (np.logaddexp(0.0, z) - y * z)).sum() + float(lam @ (dev * dev))
        g = Xb.T @ (w * (expit(z) - y))
        g[1:] += 2 * lam * dev
        return loss, g

    start = np.concatenate([[np.log(max(y @ w, 0.5) / max(w.sum(), 1.0))], mu])
    res = minimize(f, start, jac=True, method="L-BFGS-B")
    if not res.success:
        logger.warning("reachable_logit_fit_failed %s", res.message)
        return None
    return res.x


def _covered(intervals: Sequence[tuple[datetime, datetime]]):
    """Function (a_ns, b_ns arrays) -> seconds of [a, b) covered by the union of the intervals."""
    iv = sorted((_ns(a), _ns(b)) for a, b in intervals if b > a)
    merged: list[list[int]] = []
    for a, b in iv:
        if merged and a <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], b)
        else:
            merged.append([a, b])
    starts = np.array([a for a, _ in merged], dtype=np.int64)
    ends = np.array([b for _, b in merged], dtype=np.int64)
    cum = np.concatenate([[0], np.cumsum(ends - starts)]).astype(float)

    def upto(t: np.ndarray) -> np.ndarray:      # covered ns in (-inf, t)
        i = np.searchsorted(starts, t, side="right")          # intervals starting before t
        full = cum[np.maximum(i - 1, 0)]
        part = np.where(i > 0, np.minimum(t, ends[np.maximum(i - 1, 0)]) - starts[np.maximum(i - 1, 0)], 0)
        return np.where(i > 0, full + part, 0.0)

    return lambda a, b: (upto(b) - upto(a)) / 1e9


def _ns_sorted(ts: Iterable[datetime], before_ns: int) -> np.ndarray:
    a = np.array([_ns(t) for t in ts], dtype=np.int64)
    return np.sort(a[a < before_ns]) if len(a) else np.zeros(0, dtype=np.int64)


def _exposed(hours_ns: np.ndarray, outreach_ns: np.ndarray) -> np.ndarray:
    """Per hour h: did an unsolicited Orion message land in [h - HUB_REACH, h + WINDOW)? ``outreach_ns`` sorted.
    One predicate for the training mask and the grade (mark_outreach)."""
    lo = np.searchsorted(outreach_ns, hours_ns - _ns_td(HUB_REACH), side="left")
    hi = np.searchsorted(outreach_ns, hours_ns + _ns_td(WINDOW), side="left")
    return hi > lo


def forecast(messages: Sequence[datetime], origin: datetime,
             typed: Sequence[tuple[datetime, int]] = (),
             coverage: Sequence[tuple[datetime, datetime]] | None = None,
             hub: Sequence[datetime] = (), hub_since: datetime | None = None,
             outreach: Sequence[datetime] | None = None) -> dict:
    """p of a message in ``[origin, origin + 1 h)`` from data strictly before ``origin``.

    ``typed``: (window_until, message_count) rows of Juniper's typed Claude Code messages; each count
    is placed at its window's end, so nothing typed after the origin can leak in. "claude_1h" therefore
    means "a ~15 min window ended in the last hour" (typing up to ~75 min ago; 1 h cold-start windows).
    A live forecast can miss a window that lands late (3 of 1,482 rows landed > 10 min late).

    ``coverage``: (window_since, window_until) of EVERY typing-log row, zero counts included. An hour
    whose prior 6 h the log covers < 90 % (before the producer existed, 2026-08-14, or an outage) does
    not know whether she typed: it is left out of training, and when the origin itself is uncovered the
    served p is the state model's. None = treat everything as covered (tests).

    ``hub``: start times of attended Hub minutes (hub_attention_minute, any client); ``hub_since``: the
    sensor's first minute, None = no sensor (every hour hub_unknown). A Hub that is down reads as "not
    looking", which is true: she cannot look at a Hub that is down. Unlike the typing log, hours before
    the sensor are NOT dropped from training (that would drop ~3 months): hub_unknown marks them.

    ``outreach``: times of Orion's unsolicited messages; only those before the origin are used. The hours they
    touched (_exposed) are left out of the p_no_outreach fit, and of nothing else. None = not read: the arm
    is "unavailable" and p_no_outreach is None."""
    origin = hour_floor(origin)
    o_ns = _ns(origin)
    ts = _ns_sorted(messages, o_ns)
    tw = sorted((_ns(t), int(n)) for t, n in typed if _ns(t) < o_ns and int(n) > 0)
    typed_ns = np.array([t for t, _ in tw], dtype=np.int64)
    typed_n = np.array([n for _, n in tw], dtype=float)
    hub_ns = _ns_sorted(hub, o_ns)
    hub_since_ns = None if hub_since is None else _ns(hub_since)
    x0 = features(np.array([o_ns], dtype=np.int64), ts, typed_ns, typed_n, hub_ns, hub_since_ns)[0][0]
    last = ts[-1] if len(ts) else None
    hours_since = None if last is None else (o_ns - last) / _HOUR_NS
    bucket = state_bucket(hours_since)
    out = {"origin": origin, "window_end": origin + WINDOW, "hours_since": hours_since, "state_bucket": bucket,
           "local_hour": datetime.fromtimestamp(o_ns / 1e9, tz=LOCAL_TZ).hour, "n_messages": int(len(ts)),
           "features": {k: bool(v) for k, v in zip(FEATURES, x0)}}
    has_outreach = outreach is not None
    out["fit"] = {"hub_window": HUB_WINDOW, "arm": "prior", "typing_log_covered": None,
                  "outreach_arm": "prior" if has_outreach else "unavailable"}
    if not len(ts):
        p0 = PRIOR_POS / PRIOR_HOURS
        return {**out, "p": p0, "p_state": p0, "p_baseline": p0, "p_no_hub": p0,
                "p_no_outreach": None}
    # Fixed window, not "from the first message": live reads exactly LOOKBACK of messages, and the
    # replay must train on the same rows (review 2026-11-10).
    start = o_ns - int(LOOKBACK.total_seconds() * 1e9)
    start -= start % _HOUR_NS
    hours = np.arange(start, o_ns, _HOUR_NS, dtype=np.int64)
    # outcome per past hour: any message in [h, h + 1 h); every hour here ends at or before the origin
    y = (np.searchsorted(ts, hours + _HOUR_NS, side="left") > np.searchsorted(ts, hours, side="left")).astype(float)
    X, b = features(hours, ts, typed_ns, typed_n, hub_ns, hub_since_ns)
    w = 0.5 ** (((o_ns - hours) / (24 * _HOUR_NS)) / HALF_LIFE_DAYS)
    base = float((w @ y + PRIOR_POS) / (w.sum() + PRIOR_HOURS))
    m = b == bucket
    p_state = float((w[m] @ y[m] + K * base) / (w[m].sum() + K))
    if coverage is None:
        known, origin_known = np.ones(len(hours), bool), True
    else:
        cov = _covered(coverage)
        six = 6 * _HOUR_NS
        known = cov(hours - six, hours) >= COVERED_FRAC * six / 1e9
        origin_known = bool(cov(np.array([o_ns - six]), np.array([o_ns]))[0] >= COVERED_FRAC * six / 1e9)
    out["typing_log_covered"] = origin_known
    out["fit"] = {**out["fit"], "arm": "state_fallback", "typing_log_covered": origin_known}
    if has_outreach:
        out_ns = _ns_sorted(outreach, o_ns)
        natural = known & ~_exposed(hours, out_ns)
        out["fit"].update({
            # none read in LOOKBACK: the mask would be empty and the fit a copy of p, so there is no clean number.
            # Far likelier a Hub that stopped stamping client_meta.unsolicited than 120 days of silence.
            "outreach_arm": "state_fallback" if len(out_ns) else "no_outreach_read",
            "n_outreach_read": int(len(out_ns)),
            # a stamp that stopped shows here within days, on the row itself; the count takes 120
            "hours_since_outreach": round((o_ns - int(out_ns[-1])) / _HOUR_NS, 2) if len(out_ns) else None,
            # one is already open at the origin: outreach_timing_p refuses a second
            "outreach_open": bool(len(out_ns) and out_ns[-1] >= o_ns - _ns_td(HUB_REACH)),
            "n_train_outreach_excluded": int(known.sum() - natural.sum()),
            # the examples a cold-hour outreach timer would lean on: no floor yet (issue #4583), so show them
            "n_train_cold_positives": int(y[known & (b >= COLD_BUCKET)].sum()),
            "n_train_cold_positives_kept": int(y[natural & (b >= COLD_BUCKET)].sum())})
    fallback = {"p": p_state, "p_state": p_state, "p_baseline": base, "p_no_hub": p_state,
                "p_no_outreach": None}
    if not origin_known or y[known].sum() == 0:
        return {**out, **fallback}
    beta = fit_logit(X[known], y[known], w[known])
    out["activity_ran"] = beta is not None  # every return above serves p_state as p (tick reads this)
    if beta is None:
        return {**out, **fallback}
    p = float(expit(beta[0] + x0 @ beta[1:]))
    # The no-Hub arm (#3945): the same rows, weights and priors, without the two Hub looking columns. When
    # its own fit fails it reads None, never the served p: a copy would grade as a tie.
    b2 = fit_logit(X[known][:, _NO_HUB], y[known], w[known], _PRIOR_MEAN[_NO_HUB], _PRIOR_STRENGTH[_NO_HUB])
    p_no_hub = None if b2 is None else float(expit(b2[0] + x0[_NO_HUB] @ b2[1:]))
    # The outreach arm (#3944): same columns, weights and priors, only the hours no outreach touched. With no
    # message left in them, or a failed fit, it stays state_fallback and p_no_outreach is None: never a stand-in.
    b3 = fit_logit(X[natural], y[natural], w[natural]) if has_outreach and len(out_ns) and y[natural].sum() else None
    p_no_outreach = None if b3 is None else float(expit(b3[0] + x0 @ b3[1:]))
    # Both arms' fitted coefficients, so a reader can see where the gap comes from (intercept and
    # hub_unknown shift when the looking columns leave; Orion's review of #4099).
    coef = lambda b, names: {"bias": round(float(b[0]), 4), **{k: round(float(v), 4) for k, v in zip(names, b[1:])}}  # noqa: E731
    out["fit"] = {**out["fit"], "arm": "rules", "coef": coef(beta, FEATURES),
                  "coef_no_hub": None if b2 is None else coef(b2, [f for f in FEATURES if f not in HUB_LOOKING])}
    if b3 is not None:
        out["fit"].update({"outreach_arm": OUTREACH_FIT, "coef_no_outreach": coef(b3, FEATURES)})
    return {**out, "p": p, "p_state": p_state, "p_baseline": base, "p_no_hub": p_no_hub,
            "p_no_outreach": p_no_outreach}


def outcome(messages: Iterable[datetime], origin: datetime) -> tuple[bool, int]:
    end = origin + WINDOW
    n = sum(1 for m in messages if origin <= m < end)
    return n > 0, n


def _day_means(rows: Sequence[dict], key: str) -> dict:
    by: dict = {}
    for r in rows:
        day = r["origin"].astimezone(LOCAL_TZ).date()
        by.setdefault(day, []).append(log_loss(r[key], r["happened"], P_CLIP))
    return {d: float(np.mean(v)) for d, v in by.items()}


def _gap(cand: np.ndarray, ref: np.ndarray) -> dict:
    """Daily mean log-loss gap (cand - ref; negative = cand better), its overlap-aware standard error,
    and the chance cand is really better, P(true gap < 0)
    under a flat prior with the same t approximation (backtest.paired_gap). No threshold is applied here."""
    from scipy import stats

    mean, se, n = paired_gap(cand, ref, lag=1)
    if mean is None:
        return {"gap_per_day": None, "gap_se": None, "prob_better": None}
    prob = (1.0 if mean < 0 else 0.0) if se == 0 else float(stats.t.cdf(-mean / se, df=n - 1))
    return {"gap_per_day": mean, "gap_se": se, "prob_better": prob}


def _subset_verdict(rows: Sequence[dict]) -> dict:
    model, base = _day_means(rows, "p"), _day_means(rows, "p_baseline")
    state = _day_means(rows, "p_state")
    days = sorted(model)
    m = np.array([model[d] for d in days]); b = np.array([base[d] for d in days])
    s = np.array([state[d] for d in days])
    n_pos = int(sum(1 for r in rows if r["happened"]))
    ll = lambda key: float(np.mean([log_loss(r[key], r["happened"], P_CLIP) for r in rows])) if rows else None  # noqa: E731
    out = {"n_hours": len(rows), "n_days": len(days), "n_hours_with_message": n_pos,
           "log_loss": {"model": ll("p"), "state": ll("p_state"), "baseline": ll("p_baseline")},
           "skill_vs_baseline": None, "vs_baseline": None, "activity_vs_state": None}
    if rows and out["log_loss"]["baseline"]:
        out["skill_vs_baseline"] = 1 - out["log_loss"]["model"] / out["log_loss"]["baseline"]
    if len(days) >= MIN_DAYS and n_pos:
        out["vs_baseline"] = _gap(m, b)
        out["activity_vs_state"] = _gap(m, s)    # do the clock rules and Claude typing add anything?
    return out


def _hub_on(r: dict) -> bool:
    f = r.get("features") or {}
    return bool(f.get("hub_lt15m") or f.get("hub_15_60m"))


def mark_outreach(rows: Sequence[dict], outreach: Sequence[datetime]) -> list[dict]:
    """Each row with ``outreach`` set: True when an unsolicited Orion message landed in
    [origin - HUB_REACH, origin + WINDOW)."""
    ts = np.array(sorted(_ns(t) for t in outreach), dtype=np.int64)
    hit = _exposed(np.array([_ns(r["origin"]) for r in rows], dtype=np.int64), ts)
    return [{**r, "outreach": bool(h)} for r, h in zip(rows, hit)]


def outreach_vs_served(rows: Sequence[dict]) -> dict:
    """p_no_outreach against the served p on the same settled hours, and how often the arm was a real fit.

    ``arms`` counts every row that names an outreach_arm; ``fallback_rate`` is the share that is not
    excluded_train; ``timing_refused_rate`` adds the hours that opened with a message waiting: what a timer gets
    None for. The loss comparison uses the
    excluded_train rows only. Descriptive: no bar, and a worse loss on exposed hours is expected (the arm
    does not know about the poke). ``log_loss.baseline`` is the base rate on the same hours: the arm is worth
    reading only while it beats that. ``natural`` / ``exposed`` need mark_outreach; None without it.
    ``no_outreach_seen``: over MIN_DAYS days with not one exposed hour. Read it as "the outreach stamp is missing";
    ``last_exposed_origin`` shows a stamp that stopped partway. Both read every named row, fitted or not."""
    named = [r for r in rows if (r.get("fit") or {}).get("outreach_arm")]
    arms: dict = {}
    for r in named:
        arm = r["fit"]["outreach_arm"]
        arms[arm] = arms.get(arm, 0) + 1
    # the fit, not outreach_timing_p: that also refuses hours with a message open, and those are graded here
    fitted = [r for r in named if r["fit"]["outreach_arm"] == OUTREACH_FIT and r.get("p_no_outreach") is not None]
    marked = any("outreach" in r for r in named)
    touched = [r for r in named if r.get("outreach")]

    def one(sub):
        arm, served = _day_means(sub, "p_no_outreach"), _day_means(sub, "p")
        days = sorted(arm)
        ll = lambda key: float(np.mean([log_loss(r[key], r["happened"], P_CLIP) for r in sub])) if sub else None  # noqa: E731
        out = {"n_hours": len(sub), "n_days": len(days), "n_hours_with_message": sum(1 for r in sub if r["happened"]),
               "log_loss": {"no_outreach": ll("p_no_outreach"), "served": ll("p"), "baseline": ll("p_baseline")},
               "gap_per_day": None, "gap_se": None, "prob_better": None}
        if len(days) >= MIN_DAYS and out["n_hours_with_message"]:
            out.update(_gap(np.array([arm[d] for d in days]), np.array([served[d] for d in days])))
        return out

    return {"arms": arms, "fallback_rate": 1 - arms.get(OUTREACH_FIT, 0) / len(named) if named else None,
            "timing_refused_rate": (sum(1 for r in named if outreach_timing_p(r) is None) / len(named)
                                    if named else None),
            "all": one(fitted), "cold": one([r for r in fitted if r["state_bucket"] >= COLD_BUCKET]),
            "natural": one([r for r in fitted if not r.get("outreach")]) if marked else None,
            "exposed": one([r for r in fitted if r.get("outreach")]) if marked else None,
            "no_outreach_seen": (not touched and len(_day_means(named, "p")) >= MIN_DAYS) if marked else None,
            "last_exposed_origin": max((r["origin"] for r in touched), default=None)}


def hub_vs_no_hub(rows: Sequence[dict]) -> dict:
    """The served p (with the hub inputs) against p_no_hub on the same settled hours.

    Only rows that carry p_no_hub (issued after #3945, so all on the v2 Hub windows) count, and only
    full local days (>= FULL_DAY_HOURS graded hours): a 2-hour deploy-day stub would otherwise weigh as
    much as a full day. Subsets: all, cold, and hub_on (hours with a looking input on: where a real Hub
    effect has to live; outside them the two arms differ only by refit). The gap is hub - no hub per
    local day in nats (negative = the hub inputs help); prob_better = P(hub better). Gap and P appear
    only from HUB_MIN_DAYS days, with a message hour and HUB_MIN_ON_HOURS hub-on hours: a silent Hub
    sensor makes both arms converge and P drift to 0.5 for a reason that is not predictive value.
    n_tied counts hours where the two arms are equal by construction (state fallback); gap_untied is the
    same read without them, so their dilution shows. Each subset needs its own HUB_MIN_DAYS full days.
    no_outreach drops outreach-exposed hours (mark_outreach); it is absent when rows were not marked.
    Pre-registered (spec): only ``all`` carries the bar; cold, hub_on and no_outreach are descriptive."""
    paired = [r for r in rows if r.get("p_no_hub") is not None]
    per_day: dict = {}
    for r in paired:
        per_day.setdefault(r["origin"].astimezone(LOCAL_TZ).date(), []).append(r)
    full = [r for d, rs in per_day.items() if len(rs) >= FULL_DAY_HOURS for r in rs]
    n_on_all = sum(1 for r in full if _hub_on(r))
    per_day_full = {d for d, rs in per_day.items() if len(rs) >= FULL_DAY_HOURS}
    marked = any("outreach" in r for r in full)

    def one(sub):
        hub, nohub = _day_means(sub, "p"), _day_means(sub, "p_no_hub")
        days = sorted(hub)
        ll = lambda key: float(np.mean([log_loss(r[key], r["happened"], P_CLIP) for r in sub])) if sub else None  # noqa: E731
        out = {"n_hours": len(sub), "n_days": len(days), "n_hours_with_message": sum(1 for r in sub if r["happened"]),
               "n_hours_hub_on": sum(1 for r in sub if _hub_on(r)), "n_tied": sum(1 for r in sub if r["p"] == r["p_no_hub"]),
               "n_hours_outreach": sum(1 for r in sub if r.get("outreach")),
               "first_origin": min(r["origin"] for r in sub) if sub else None,
               "log_loss": {"hub": ll("p"), "no_hub": ll("p_no_hub")},
               "gap_per_day": None, "gap_se": None, "prob_better": None, "gap_untied": None}
        if len(days) >= HUB_MIN_DAYS and out["n_hours_with_message"] and n_on_all >= HUB_MIN_ON_HOURS:
            out.update(_gap(np.array([hub[d] for d in days]), np.array([nohub[d] for d in days])))
            untied = [r for r in sub if r["p"] != r["p_no_hub"]]
            uh, un = _day_means(untied, "p"), _day_means(untied, "p_no_hub")
            ud = sorted(uh)
            out["gap_untied"] = _gap(np.array([uh[d] for d in ud]), np.array([un[d] for d in ud])) if len(ud) >= 2 else None
        return out

    return {"n_partial_days_dropped": len(per_day) - len(per_day_full), "hub_window": HUB_WINDOW,
            "all": one(full), "cold": one([r for r in full if r["state_bucket"] >= COLD_BUCKET]),
            "hub_on": one([r for r in full if _hub_on(r)]),
            "no_outreach": one([r for r in full if not r.get("outreach")]) if marked else None}


def calibration(rows: Sequence[dict], key: str = "p") -> list[dict]:
    """The grader's binary bins (orion.prediction.grading.calibration) on this forecast's own edges, in
    the shape the live grade has always shown."""
    bins = grading_calibration([r[key] for r in rows], [r["happened"] for r in rows], CALIBRATION_BINS)
    return [{"bin": [b["from"], b["to"]], "n": b["n"], "mean_p": b["mean_p"], "observed_rate": b["observed"]}
            for b in bins]


def missing_hours(origins: Sequence[datetime]) -> list[datetime]:
    """Hours between the first and last of ``origins`` with no row: the loop was down for all of ISSUE_SLACK. No row
    can say so itself. An outage still running is after the last row: ``current`` goes empty at two hours, and its
    hours are counted here once the first row after it settles."""
    have = set(origins)
    if not have:
        return []
    n = int((max(have) - min(have)) / WINDOW)
    return [h for h in (min(have) + i * WINDOW for i in range(n)) if h not in have]


def verdict(rows: Iterable[dict]) -> dict:
    """``rows``: settled forecasts {origin, p, p_state, p_baseline, state_bucket, happened}.

    Reports how much better the model is and how sure that is; it draws no pass/fail line (any alpha
    would be a convention, not a cost). Served: always the model with Juniper's rules; the
    state model and the base rate are reported for comparison. A consumer that acts on the forecast sets its own bar on ``prob_better`` from the
    cost of acting wrongly."""
    rows = [r for r in rows if r.get("happened") is not None]
    missing = missing_hours([r["origin"] for r in rows])
    out = {"missing_hours": {"n": len(missing), "last": missing[-1] if missing else None},
           "all": _subset_verdict(rows), "cold": _subset_verdict([r for r in rows if r["state_bucket"] >= COLD_BUCKET])}
    out["calibration"] = calibration(rows)
    out["hub_vs_no_hub"] = hub_vs_no_hub(rows)
    out["outreach_vs_served"] = outreach_vs_served(rows)
    # Always the model that carries Juniper's rules (2026-11-10: "why are you going for perfection?").
    # State and base stay as reported comparisons; they do not veto it.
    out["served"] = MODEL
    return out


def served_p(row: dict, served: str) -> float:
    return {BASELINE: row["p_baseline"], STATE_MODEL: row["p_state"]}.get(served, row["p"])


ISSUE_SLACK = timedelta(minutes=10)    # a forecast is issued only in the first 10 min of its hour
# Her row carries its send time but is saved only when Orion's reply ends, and an hour is settled once, so a row that
# lands after this is lost (issue #5797). Hub lets one reply run 149 min (HUB_HARNESS_GOVERNOR_RPC_MAX_WAIT_SEC), and
# her message can first wait behind another turn on its lane: 300 covers about two such replies. Longest seen in 60
# days to 2026-12-23: 122 min over 446 turns, counted from the turn's first step, so without the lane wait.
SETTLE_GRACE = timedelta(minutes=300)
LATE_ROW_LOOK = timedelta(days=2)       # how far back settled hours are counted again, to notice a row that came later still
VERDICT_DAYS = 60


class Reachable:
    """Issues the hourly forecast and settles past ones. Store: app/store.py (reachable section)."""

    def __init__(self, store):
        self.store = store
        self.last_pass: dict = {}
        self._silent_logged_hour: datetime | None = None
        self._silent_cache_hour: datetime | None = None
        self._silent_cache: dict | None = None
        self._late_hour: datetime | None = None
        self._late: list[str] = []

    def silent_tracker(self, now: datetime, *, fresh: bool = False, log: bool = False) -> dict:
        """Integrity count for the closed hours before ``now``.

        The 60-second reachable loop calls this once an hour (cached on the hour) and emits the
        hourly log lines when ``log=True``. ``GET /reachable`` passes ``fresh=True`` so a reader sees
        a current count, but it does not emit warning logs (to avoid a human/agent GET consuming the
        only push channel).
        """
        hour = hour_floor(now)
        if not fresh and self._silent_cache is not None and self._silent_cache_hour == hour:
            if log:
                self._log_silent_tracker(self._silent_cache, hour)
            return self._silent_cache
        look_start = now - timedelta(days=SILENT_TRACKER_DAYS) - SILENT_TRACKER_LOOK
        silent = count_silent_tracker_hours(
            self.store.juniper_messages(look_start, now),
            self.store.juniper_hub_minutes(look_start, now),
            until=now,
            hub_since=self.store.juniper_hub_since(),
        )
        self._silent_cache = silent
        self._silent_cache_hour = hour
        if log:
            self._log_silent_tracker(silent, hour)
        return silent

    def _log_silent_tracker(self, silent: dict, hour: datetime) -> None:
        if self._silent_logged_hour == hour:
            return
        self._silent_logged_hour = hour
        logger.info(
            "reachable_silent_tracker status=%s silent_hours=%s message_hours=%s "
            "attention_minutes=%s silent_rate=%s min_message_hours=%s rate_floor=%s window=%s",
            silent.get("status"), silent.get("silent_hours"), silent.get("message_hours"),
            silent.get("attention_minutes"), silent.get("silent_rate"),
            silent.get("min_message_hours"), silent.get("rate_floor"), silent.get("window"),
        )
        if silent.get("status") != "silent_tracker":
            return
        origins = silent.get("silent_origins") or []
        shown = ",".join(str(o.get("origin")) for o in origins[:6])
        logger.warning(
            "reachable_silent_tracker status=silent_tracker silent_hours=%s message_hours=%s "
            "attention_minutes=%s silent_rate=%s origins=%s",
            silent.get("silent_hours"), silent.get("message_hours"),
            silent.get("attention_minutes"), silent.get("silent_rate"), shown,
        )

    def late_rows(self, now: datetime) -> list[str]:
        """Settled hours of the last two days that hold more of her messages now than when they were graded: a row landed
        after SETTLE_GRACE, so the stored grade is wrong. Counted once an hour from chat_message, logged when an hour is
        new, and shown on /health. The grade is not rewritten."""
        hour = hour_floor(now)
        if self._late_hour != hour:
            rows = self.store.reachable_rows(hour - LATE_ROW_LOOK, settled_only=True)
            msgs = self.store.juniper_messages(hour - LATE_ROW_LOOK, now) if rows else []
            late = [r["origin"].isoformat() for r in rows if outcome(msgs, r["origin"])[1] > r["n_in_window"]]
            new = [o for o in late if o not in self._late]
            if new:
                logger.warning("reachable_late_rows n=%d origins=%s: her message was saved after the hour was graded "
                               "(issue #5816)", len(new), ",".join(new[:6]))
            self._late, self._late_hour = late, hour
        return self._late

    def _verdict(self, now: datetime) -> dict:
        since = now - timedelta(days=VERDICT_DAYS)
        rows = self.store.reachable_rows(since, settled_only=True)
        return verdict(mark_outreach(rows, self.store.orion_outreach_times(since - HUB_REACH, now)))

    def tick(self, now: datetime | None = None) -> dict:
        now = now or datetime.now(timezone.utc)
        origin = hour_floor(now)
        issued = None
        if now - origin <= ISSUE_SLACK and not self.store.reachable_exists(origin):
            msgs = self.store.juniper_messages(origin - LOOKBACK, origin)
            typed = self.store.juniper_claude_typed(origin - LOOKBACK, origin)
            coverage = self.store.juniper_typing_coverage(origin - LOOKBACK - timedelta(hours=6), origin)
            hub = self.store.juniper_hub_minutes(origin - LOOKBACK - HUB_REACH, origin)
            outreach = self.store.orion_outreach_times(origin - LOOKBACK - HUB_REACH, origin)
            f = forecast(msgs, origin, typed, coverage, hub, self.store.juniper_hub_since(), outreach)
            # The row says which model's p it holds: when the activity model did not run (no messages, origin
            # uncovered, no known message hour, or the fit failed), p is the state model's and served says so.
            served = self._verdict(now)["served"] if f.get("activity_ran") else STATE_MODEL
            row = {**f, "forecast_id": f"reachable:{origin.strftime('%Y-%m-%dT%H')}", "issued_at": now,
                   "model": MODEL, "served": served, "settled_at": None, "happened": None, "n_in_window": None}
            issued = self.store.insert_reachable(row)
        settled = 0
        for r in self.store.pending_reachable(now - SETTLE_GRACE):
            msgs = self.store.juniper_messages(r["origin"], r["window_end"])
            happened, n = outcome(msgs, r["origin"])
            settled += self.store.settle_reachable(r["forecast_id"], happened, n, now)
        # Integrity (#3926) rides the loop that already runs every 60s. The count itself refreshes
        # once per hour and lands on last_pass, which /health already returns. No separate cron.
        silent = self.silent_tracker(now, log=True)
        self.last_pass = {"at": now, "issued": issued, "settled": settled, "silent_tracker": silent,
                          "late_rows": self.late_rows(now)}
        return self.last_pass

    def live(self, now: datetime | None = None) -> dict:
        now = now or datetime.now(timezone.utc)
        latest = self.store.reachable_rows(now - timedelta(hours=2), settled_only=False)
        current = max(latest, key=lambda r: r["origin"]) if latest else None
        v = self._verdict(now)
        if current is not None:
            current = {**current, "served_p": served_p(current, current["served"]),
                       # last hour's row cannot say whether a message is open now
                       "outreach_timing_p": outreach_timing_p(current) if current["origin"] == hour_floor(now) else None}
        # Integrity only (#3926): not a forecast input. Fresh so a GET is not stuck on the hourly cache.
        silent = self.silent_tracker(now, fresh=True, log=False)
        return {"model": MODEL, "baseline": BASELINE, "current": current, "grade": v,
                "window_days": VERDICT_DAYS, "silent_tracker": silent}
