"""orion-prediction bus payloads: the latest served forecast per series, and its monitoring alerts.

Spec: docs/superpowers/specs/2026-10-15-orion-prediction-service-design.md.

``orion-prediction`` publishes one ``PredictionForecastV1`` on ``orion:prediction:forecast`` each
time a new grain bucket completes for a target series. Each horizon is served by the model that
passed the backtest gate there, else by the better of the two baselines (persistence or
same-time-yesterday); ``model`` lists the per-horizon assignment, and ``served_baseline=true`` means
every horizon is a baseline. Quantiles are split-conformal from the served models' backtest
residual paths, not the models' internal intervals.

``exceedance.probability`` is the share of backtest residual *paths* that, added to this forecast,
reach the threshold at any step inside the window. It is about the series' own aggregate (for the
cabinet: 5-minute MEAN temperature), so it understates the chance that a single raw reading
crosses the line, which is what the 34 C reflex acts on. ``None`` means too few complete residual paths
to say -- never read it as 0.

Monitoring alerts are not a bus event (nothing would consume one): they are in orion-prediction's
/health and /series/{id}/live, and logged as ``prediction_alerts_changed`` when the set changes.
"""

from __future__ import annotations

from typing import Literal
from uuid import UUID

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, model_validator

PREDICTION_FORECAST_CHANNEL = "orion:prediction:forecast"
PREDICTION_FORECAST_KIND = "prediction.forecast.v1"


class PredictionStepV1(BaseModel):
    model_config = ConfigDict(extra="forbid")

    target_ts: AwareDatetime
    horizon_min: int = Field(..., ge=1)
    point: float
    # Quantile level as a string key ("0.1") -> value. Monotone non-decreasing in level.
    quantiles: dict[str, float]


class PredictionExceedanceV1(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str
    threshold: float
    window_min: int = Field(..., ge=1)
    probability: float | None = Field(None, ge=0.0, le=1.0)
    n_paths: int = Field(..., ge=0)


class PredictionForecastV1(BaseModel):
    model_config = ConfigDict(extra="forbid")

    series_id: str
    model: str
    served_baseline: bool
    run_id: str
    issued_at: AwareDatetime
    origin_ts: AwareDatetime  # start of the last complete grain bucket
    grain_min: int = Field(..., ge=1)
    claim_kind: Literal["forecast"] = "forecast"
    steps: list[PredictionStepV1]
    exceedance: list[PredictionExceedanceV1] = Field(default_factory=list)


# --- Surprise (docs/superpowers/specs/2026-11-08-prediction-error-suite-rebuild-design.md) --------

PREDICTION_SURPRISE_CHANNEL = "orion:prediction:surprise"
PREDICTION_SURPRISE_KIND = "prediction.surprise.v1"


class PredictionSurpriseV1(BaseModel):
    """One scored forecast outcome, as surprise (services/orion-prediction/app/surprise.py).

    Published only when the outcome passes the issue-time gate (``surprise.event_gate``): a
    champion row, issued by a real (non-baseline) forecaster for this horizon in the run that
    ISSUED it, with a volatility-adaptive range (``interval_source == "adaptive"``), and a real
    actual. A missing bucket never publishes: missing is "no data", never surprise and never calm.

    ``excess`` = surprisal - calm_surprisal. It rests at 0 by theory when the forecaster is
    calibrated (probability integral transform). ``p_censored``: the value fell outside the 95 %
    range, so the true p is at or below the floor (0.05).
    """

    model_config = ConfigDict(extra="forbid")

    forecast_id: str
    series_id: str
    horizon_min: int = Field(..., ge=1)
    origin_ts: AwareDatetime
    issued_at: AwareDatetime
    target_ts: AwareDatetime
    scored_at: AwareDatetime
    issuing_model: str
    interval_source: Literal["adaptive"]
    point: float
    actual: float
    p_value: float = Field(..., ge=0.0, le=1.0)
    p_censored: bool = False
    surprisal: float = Field(..., ge=0.0)
    calm_surprisal: float = Field(..., ge=0.0)
    excess: float



# --- Turn surprise (chat turns; services/orion-prediction/app/turn_surprise.py) -------------------

PREDICTION_TURN_SURPRISE_CHANNEL = "orion:prediction:turn_surprise"
PREDICTION_TURN_SURPRISE_KIND = "prediction.turn_surprise.v1"


class PredictionTurnSurpriseBetV1(BaseModel):
    """One stance bet of the turn, scored. ``calibrated_p`` = the stated p through a logistic map fit
    on earlier settled chat bets only (held out by time). ``excess`` = surprisal - expected_surprisal
    (mean 0 under calibration); ``calm_var`` = its variance under calibration."""

    model_config = ConfigDict(extra="forbid")

    faculty: Literal["turn.self.asks_question", "turn.self.more_steps_than_usual"]
    stated_p: float = Field(..., ge=0.0, le=1.0)
    calibrated_p: float = Field(..., gt=0.0, lt=1.0)
    happened: bool
    surprisal: float = Field(..., ge=0.0)
    expected_surprisal: float = Field(..., ge=0.0)
    excess: float
    calm_var: float = Field(..., ge=0.0)


class PredictionTurnSurpriseV1(BaseModel):
    """How much one settled chat turn surprised Orion's own stance bets (successor of
    ``node:substrate.chat``). Published by orion-prediction once per settled chat turn that has at least
    one used bet with information; substrate-runtime folds it into ``node:prediction.chat_turn``.

    ``z`` = excess / sqrt(calm_var), summed over the turn's bets: about N(0, 1) when the bets are
    calibrated; a turn that went the likely way reads below 0 (the node stores clip(z / 3, 0, 1), so
    calm rests at exactly 0). No turn = no event: the node goes stale, never calm. Carries no text.
    """

    model_config = ConfigDict(extra="forbid")

    correlation_id: str = Field(..., min_length=1, max_length=128)
    caller: Literal["chat"]
    placed_at: AwareDatetime
    settled_at: AwareDatetime
    bets: list[PredictionTurnSurpriseBetV1] = Field(..., min_length=1, max_length=8)
    excess: float
    calm_var: float = Field(..., gt=0.0)
    z: float


# --- Joint surprise (family A groups; services/orion-prediction/app/family_a_live.py) ---------------

PREDICTION_JOINT_SURPRISE_CHANNEL = "orion:prediction:joint_surprise"
PREDICTION_JOINT_SURPRISE_KIND = "prediction.joint_surprise.v1"


class PredictionJointSurpriseV1(BaseModel):
    """One scored joint-group bucket of family A (every raw body / room reading forecast at once), as surprise.

    ``group`` (config/prediction/family_a.v1.yaml, #3580): ``body`` = Orion's machines, cabinet, closet, AC and
    office temp; ``room`` = office air and light, sound after #3581 (a world source). ``d2`` = squared Mahalanobis miss of
    the group's readings under the group's residual covariance: misses on coupled readings count once.
    ``p`` = adaptive conformal p of d^2 (scaled by the hour-before difficulty) against ``n_cal`` calibration
    rows; ``excess`` = -ln p - ``calm_point`` (E[-ln p] for a uniform p on that grid), 0 on average when the
    forecaster is calibrated. ``top_shares``: which readings carried the miss (a hint, not a cause).

    Published only for scored rows with the adaptive p whose target is <= 30 min old. substrate-runtime folds
    it into ``node:prediction.body_joint`` / ``node:prediction.room_joint`` (successor of
    ``node:substrate.biometrics``). Kill switch ``PREDICTION_JOINT_SURPRISE_EVENTS_ENABLED``.
    """

    model_config = ConfigDict(extra="forbid")

    joint_id: str = Field(..., min_length=1, max_length=64)
    family: Literal["family_a"]
    group: Literal["body", "room"]
    run_id: str = Field(..., min_length=1, max_length=64)
    horizon_min: int = Field(..., ge=1)
    origin_ts: AwareDatetime
    target_ts: AwareDatetime
    scored_at: AwareDatetime
    calibration: Literal["adaptive"]
    n_observed: int = Field(..., ge=1)
    n_cal: int = Field(..., ge=1)
    d2: float = Field(..., ge=0.0)
    p: float = Field(..., gt=0.0, le=1.0)
    calm_point: float = Field(..., ge=0.0)
    excess: float
    top_shares: dict[str, float] = Field(default_factory=dict, max_length=8)


# --- Street rhythm surprise (walkway rhythm forecast; services/orion-prediction/app/street_rhythm.py) ----

PREDICTION_STREET_RHYTHM_SURPRISE_CHANNEL = "orion:prediction:street_rhythm_surprise"
PREDICTION_STREET_RHYTHM_SURPRISE_KIND = "prediction.street_rhythm_surprise.v1"


class PredictionStreetRhythmSurpriseV1(BaseModel):
    """How surprised the walkway rhythm forecast was by one closed expectation: who did or didn't appear.

    The sql-writer rhythm learner stated, before the window opened, probability ``stated_p`` that a known
    subject (``individual:<id>``, or a kind over a part of the day, ``band:<kind>``) appears on the walkway in
    [window_start, window_end],
    and scored it after: ``happened`` = met. ``p`` = stated_p clamped to [0.02, 0.98] (no recalibration,
    design rev 4). ``surprisal`` = -ln p(outcome); ``calm_surprisal`` = the binary entropy of p (its mean when
    p is right); ``excess`` = surprisal - calm_surprisal (mean 0 under calibration); ``calm_var`` = its
    variance under calibration. ``key_age_days``: days from the individual's first sighting to the window
    (None for a label subject).

    Published by orion-prediction once per scored outcome (unscorable windows and individuals unseen for 7+
    days are refused, never published), only while ``scored_at`` is <= 30 min old. substrate-runtime folds it
    into ``node:prediction.street_rhythm`` (a WORLD node, shadow until its 7-day calm check passes).
    Kill switch ``PREDICTION_STREET_RHYTHM_EVENTS_ENABLED``. Carries no names: subject_key is a hex id or a
    class label.
    """

    model_config = ConfigDict(extra="forbid")

    expectation_id: str = Field(..., min_length=1, max_length=128)
    stream_id: Literal["walkway"]
    subject_key: str = Field(..., min_length=1, max_length=128)
    subject_kind: Literal["individual", "label", "band"]
    window_start: AwareDatetime
    window_end: AwareDatetime
    scored_at: AwareDatetime
    stated_p: float = Field(..., ge=0.0, le=1.0)
    p: float = Field(..., ge=0.02, le=0.98)
    happened: bool
    surprisal: float = Field(..., ge=0.0)
    calm_surprisal: float = Field(..., ge=0.0)
    excess: float
    calm_var: float = Field(..., ge=0.0)
    key_age_days: float | None = Field(None, ge=0.0)


# --- Action bets (docs/superpowers/specs/2026-10-23-embodied-experience-learning-design.md) -------
#
# HTTP contracts only (orion-prediction :8132, /action-bets/*); no bus channel in v1. A body asks for
# a quote on its options, places a bet on the one it chose (the service computes ``p`` itself at
# placing, so no caller can supply a probability after the fact) and settles it. ``skill`` and
# ``context`` use the game-free vocabulary in orion/embodiment/skills.py; the service treats them
# as opaque keys. Settled bets are graded with orion/prediction/grading.py like every other probability.

ACTION_BET_MAX_OPTIONS = 20
ActionBetResult = Literal["success", "failure", "void"]
ActionBetLevel = Literal["place", "situation", "skill", "prior"]


class ActionBetPriorV1(BaseModel):
    """Starting belief (pseudo-counts) for a way from Juniper, e.g. 3/3 = successes=3, failures=0."""
    model_config = ConfigDict(extra="forbid")

    successes: float = Field(..., ge=0.0, le=100.0)
    failures: float = Field(..., ge=0.0, le=100.0)


class ActionBetOptionV1(BaseModel):
    model_config = ConfigDict(extra="forbid")

    option_id: str = Field(..., min_length=1, max_length=64)
    skill: str = Field(..., min_length=1, max_length=32)
    context: dict[str, str] = Field(default_factory=dict, max_length=8)
    place: str | None = Field(None, max_length=128)
    prior: ActionBetPriorV1 | None = None


class ActionBetQuoteRequestV1(BaseModel):
    model_config = ConfigDict(extra="forbid")

    domain: str = Field(..., min_length=1, max_length=64)   # 'retro:zelda'
    body: str = Field(..., min_length=1, max_length=32)     # 'retro'
    options: list[ActionBetOptionV1] = Field(..., min_length=1, max_length=ACTION_BET_MAX_OPTIONS)


class ActionBetCountsV1(BaseModel):
    model_config = ConfigDict(extra="forbid")

    level: ActionBetLevel
    # Above the place level each place counts as ONE unit (its bets weigh 1/n each), so one stubborn
    # wall cannot teach a body that a whole skill fails: these may be fractional there.
    successes: float = Field(..., ge=0)
    failures: float = Field(..., ge=0)


class ActionBetQuoteV1(BaseModel):
    model_config = ConfigDict(extra="forbid")

    option_id: str
    model: str                       # 'action_beta_backoff', or the baseline when the gate serves it
    p: float = Field(..., ge=0.0, le=1.0)
    p_baseline: float = Field(..., ge=0.0, le=1.0)
    interval80: tuple[float, float]
    eig_nats: float = Field(..., ge=0.0)
    level: ActionBetLevel            # deepest level with at least one settled bet
    counts: list[ActionBetCountsV1]  # skill first, then situation, then place (those that apply)


class ActionBetPlaceV1(BaseModel):
    model_config = ConfigDict(extra="forbid")

    bet_id: str = Field(..., min_length=1, max_length=200)
    domain: str = Field(..., min_length=1, max_length=64)
    body: str = Field(..., min_length=1, max_length=32)
    skill: str = Field(..., min_length=1, max_length=32)
    context: dict[str, str] = Field(default_factory=dict, max_length=8)
    place: str | None = Field(None, max_length=128)
    action: dict = Field(default_factory=dict)       # the body's own goal, for inspection only
    chosen_rank: int | None = Field(None, ge=1, le=ACTION_BET_MAX_OPTIONS)
    session_id: str | None = Field(None, max_length=128)
    # Body-level transition inputs (orion/embodiment/transition.py, zelda_features) for the world-model
    # shadow; the service scores them only when feature_version matches its loaded weights.
    features: list[float] | None = Field(None, max_length=64)
    feature_version: str | None = Field(None, max_length=64)
    prior: ActionBetPriorV1 | None = None
    ttl_sec: float | None = Field(None, gt=0.0, le=90 * 86400.0)
    prompted: bool | None = None


class ActionBetSettleV1(BaseModel):
    model_config = ConfigDict(extra="forbid")

    result: ActionBetResult
    outcome: str = Field(..., min_length=1, max_length=64)   # the body's own words
    detail: dict = Field(default_factory=dict)
    settled_by: Literal["code", "orion"] | None = None


class ActionBetForgetV1(BaseModel):
    """Orion forgot a place of the car's house map: its bets go too. Car bets only, so there is no body field."""
    model_config = ConfigDict(extra="forbid")

    domain: Literal["car:home"]
    # A bet's place is "<place_id>|<way>", so an id never holds a "|".
    place_id: str = Field(..., min_length=1, max_length=120, pattern=r"^[^|]+$")
    dry_run: bool                    # true: only count. No default: a delete is asked for in words


class ActionBetForgottenV1(BaseModel):
    model_config = ConfigDict(extra="forbid")

    bets: int = Field(..., ge=0)     # how many would go (dry run), or how many went
    deleted: bool


class HouseMapCheckV1(BaseModel):
    """The offline test of the car's house map on new roams (services/orion-body-roam/evals/house_map_replay.py)."""
    model_config = ConfigDict(extra="forbid")

    what: Literal["check"] = "check"
    roams: int = Field(..., ge=1)
    minutes: float = Field(..., gt=0, allow_inf_nan=False)      # of new driving
    # The map's loss minus counting's, and its 97 percent range. Below zero: the map guesses better.
    effect: float = Field(..., allow_inf_nan=False)
    ci_lo: float = Field(..., allow_inf_nan=False)
    ci_hi: float = Field(..., allow_inf_nan=False)

    @model_validator(mode="after")
    def _range_in_order(self) -> "HouseMapCheckV1":
        if self.ci_lo > self.ci_hi:
            raise ValueError("ci_lo is above ci_hi")
        return self


class HouseMapEndV1(BaseModel):
    """The house map used up its driving time or its days. The planner says so, with or without a roam."""
    model_config = ConfigDict(extra="forbid")

    what: Literal["end"] = "end"
    why: Literal["minutes", "days"]
    first_look_at: AwareDatetime
    minutes_used: float = Field(..., ge=0, allow_inf_nan=False)
    minutes_allowed: float = Field(..., gt=0, allow_inf_nan=False)
    days: int = Field(..., ge=1)


class HouseMapAskedV1(BaseModel):
    """Juniper was asked what to do after this end. Stored so that she is asked once."""
    model_config = ConfigDict(extra="forbid")

    what: Literal["asked"] = "asked"
    end_id: UUID


class HouseMapResultV1(BaseModel):
    model_config = ConfigDict(extra="forbid")

    result_id: UUID
    stored: bool                     # False: this id was there already, and the first row stays
    verdict: str | None = None       # of the stored row
    summary: str | None = None
    asked: bool = False              # for an end: Juniper was asked already


class ActionBetV1(BaseModel):
    """One stored bet, as returned by place, settle and the list endpoints."""
    model_config = ConfigDict(extra="forbid")

    bet_id: str
    domain: str
    body: str
    skill: str
    context: dict[str, str]
    place: str | None = None
    action: dict
    model: str
    p: float = Field(..., ge=0.0, le=1.0)
    p_baseline: float = Field(..., ge=0.0, le=1.0)
    level: ActionBetLevel
    counts: list[ActionBetCountsV1]
    chosen_rank: int | None = None
    session_id: str | None = None
    placed_at: AwareDatetime
    expires_at: AwareDatetime | None = None
    settled_at: AwareDatetime | None = None
    result: ActionBetResult | None = None
    shadow: dict | None = None       # world-model shadow at placing: {model, tag, p, heads}; never served
    prior: ActionBetPriorV1 | None = None
    settled_by: Literal["code", "orion"] | None = None
    prompted: bool | None = None
    outcome: str | None = None
    detail: dict = Field(default_factory=dict)
