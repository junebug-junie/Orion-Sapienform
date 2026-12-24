"""orion-prediction settings. Behaviour flags default ON (they are the rollback lever, not the rollout gate)."""
from __future__ import annotations

from functools import lru_cache

from pydantic import Field, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    # env_ignore_empty: an empty ORION_SITUATION_WEATHER_LAT= (the template default) means "unset",
    # not a float that fails to parse and stops the service at boot.
    model_config = SettingsConfigDict(extra="ignore", populate_by_name=True, env_ignore_empty=True)

    service_name: str = Field("orion-prediction", alias="SERVICE_NAME")
    service_version: str = Field("0.1.0", alias="SERVICE_VERSION")
    node_name: str = Field("athena", alias="NODE_NAME")
    log_level: str = Field("INFO", alias="LOG_LEVEL")

    orion_bus_url: str = Field(..., alias="ORION_BUS_URL")
    orion_bus_enabled: bool = Field(True, alias="ORION_BUS_ENABLED")
    heartbeat_interval_sec: float = Field(10.0, alias="HEARTBEAT_INTERVAL_SEC")
    postgres_uri: str = Field(..., alias="POSTGRES_URI")

    series_path: str = Field("/app/config/prediction/series.v1.yaml", alias="PREDICTION_SERIES_PATH")

    # --- kill switches ---
    enabled: bool = Field(True, alias="PREDICTION_ENABLED")                  # run the forecast loop at all
    publish_enabled: bool = Field(True, alias="PREDICTION_PUBLISH_ENABLED")  # publish forecasts/alerts on the bus

    tick_sec: float = Field(30.0, gt=0, alias="PREDICTION_TICK_SEC")
    # A bucket counts as complete this long after it ends (late readings still land).
    settle_sec: float = Field(60.0, ge=0, alias="PREDICTION_SETTLE_SEC")
    select_interval_sec: float = Field(21600.0, gt=0, alias="PREDICTION_SELECT_INTERVAL_SEC")
    backtest_windows: int = Field(40, ge=12, le=200, alias="PREDICTION_BACKTEST_WINDOWS")
    backtest_step_min: int = Field(180, ge=5, alias="PREDICTION_BACKTEST_STEP_MIN")

    # Forecast every contender model in the shadow and grade it live; the gate uses the live verdicts.
    shadow_enabled: bool = Field(True, alias="PREDICTION_SHADOW_ENABLED")
    # Champion ranges from recent live scores, scaled by the last hour's miss size (app/adaptive.py).
    adaptive_intervals_enabled: bool = Field(True, alias="PREDICTION_ADAPTIVE_INTERVALS_ENABLED")
    # Publish prediction.surprise.v1 on orion:prediction:surprise for each scored row that passes the
    # issue-time gate (app/surprise.py event_gate). Kill switch for Orion's node:prediction.room/.body
    # (substrate-runtime folds these events into them). Needs PREDICTION_PUBLISH_ENABLED too.
    surprise_events_enabled: bool = Field(True, alias="PREDICTION_SURPRISE_EVENTS_ENABLED")

    # World-model shadow for action bets: the exported TransitionModel weights (written by
    # services/orion-world-model/scripts/train_transition.py --publish). Scored, stored, graded; never served.
    world_model_shadow_enabled: bool = Field(True, alias="PREDICTION_WORLD_MODEL_SHADOW_ENABLED")
    world_model_weights: str = Field("/models/transition.npz", alias="PREDICTION_WORLD_MODEL_WEIGHTS")

    # Turn self-bets (app/turn_self_bets.py, unified-turn spec A3): settle stance's private bets about
    # its own turn against the turn record, and grade them. false = no settle loop (/turn-self-bets still
    # reads what was settled).
    turn_self_bets_enabled: bool = Field(True, alias="PREDICTION_TURN_SELF_BETS_ENABLED")
    turn_self_bets_settle_sec: float = Field(60.0, ge=5, alias="PREDICTION_TURN_SELF_BETS_SETTLE_SEC")
    # Publish prediction.turn_surprise.v1 on orion:prediction:turn_surprise for each settled chat turn
    # (app/turn_surprise.py). substrate-runtime folds it into node:prediction.chat_turn (successor of
    # node:substrate.chat). false = kill switch: the node goes stale (absent), never calm.
    turn_surprise_events_enabled: bool = Field(True, alias="PREDICTION_TURN_SURPRISE_EVENTS_ENABLED")

    # Juniper reachable (app/reachable.py): an hourly forecast of "Juniper messages Orion in the next
    # hour", settled against chat_message and graded vs a base rate. false = no issue/settle loop.
    reachable_enabled: bool = Field(True, alias="PREDICTION_REACHABLE_ENABLED")

    # Act chain (app/act_chain.py, family B): every 15 min, a forecast of which act Orion does next,
    # settled from grammar_acts. GET /act-chain. false = no issue/settle loop.
    act_chain_enabled: bool = Field(True, alias="PREDICTION_ACT_CHAIN_ENABLED")

    # Power-bill bet (app/bill_forecast.py): once a day, Orion's projection of the current RMP bill (kWh,
    # pre-tax $) with an 80 % range, settled when the bill lands (energy_bill_actual). false = no loop.
    bill_forecast_enabled: bool = Field(True, alias="PREDICTION_BILL_FORECAST_ENABLED")
    bill_forecast_tick_sec: float = Field(900.0, ge=60, alias="PREDICTION_BILL_FORECAST_TICK_SEC")
    # Same keys and values as orion-energy's (services/orion-energy/.env_example): the bill is priced and
    # its cycle cut exactly as orion-energy does. tests/test_bill_forecast.py checks the defaults agree.
    energy_tariff_path: str = Field("/app/config/energy/tariff.rmp_ut_sch1.2026-08-10.r3.yaml",
                                    alias="ENERGY_TARIFF_PATH")
    energy_timezone: str = Field("America/Denver", alias="ENERGY_TIMEZONE")
    energy_billing_cycle_start_day: int = Field(18, ge=1, le=31, alias="ENERGY_BILLING_CYCLE_START_DAY")
    energy_usage_point_id: str = Field("", alias="ENERGY_USAGE_POINT_ID")

    # Family A (app/family_a_live.py): every raw body and room reading forecast at once, 5 and 15 min
    # ahead, with the hygiene gate on every issue and one joint surprise per bucket
    # (prediction_joint_surprise). Rides PREDICTION_TICK_SEC / _SETTLE_SEC / _SELECT_INTERVAL_SEC.
    # false = no family A loop (the other forecasts are unaffected).
    family_a_enabled: bool = Field(True, alias="PREDICTION_FAMILY_A_ENABLED")
    family_a_config_path: str = Field("/app/config/prediction/family_a.v1.yaml", alias="PREDICTION_FAMILY_A_CONFIG_PATH")
    # Publish prediction.joint_surprise.v1 (orion:prediction:joint_surprise) for each scored family A joint-group
    # row (body / room) with the adaptive p and a target <= 30 min old. substrate-runtime folds it into
    # node:prediction.body_joint / node:prediction.room_joint (successor of node:substrate.biometrics).
    # false = rows are still stored, nothing is published (both nodes age to stale = absent, never calm).
    joint_surprise_events_enabled: bool = Field(True, alias="PREDICTION_JOINT_SURPRISE_EVENTS_ENABLED")

    # Street rhythm surprise (app/street_rhythm.py; PE retire design rev 4, item 5): every tick, read the
    # walkway rhythm expectations orion-sql-writer scored (vision_percept_expectation, read-only), score the
    # raw stated p and publish prediction.street_rhythm_surprise.v1 (orion:prediction:street_rhythm_surprise)
    # per scored outcome. substrate-runtime folds it into node:prediction.street_rhythm (shadow until its
    # 7-day calm check passes). false = kill switch: no loop, the node ages to absent, never calm.
    street_rhythm_events_enabled: bool = Field(True, alias="PREDICTION_STREET_RHYTHM_EVENTS_ENABLED")
    street_rhythm_tick_sec: float = Field(60.0, ge=10, alias="PREDICTION_STREET_RHYTHM_TICK_SEC")

    # Organ sentinels (app/scouts/, issue #5157): one loop forecasts how many rows each kind of chronicle event should leave in
    # 6 hours, looks, and grades itself into scout_look. At most 60 looks a day, no model call. Prime's presence off (or not
    # saved for 3 ticks) starts no look. false = no loop and no routes' data; every other forecast is unaffected.
    scouts_enabled: bool = Field(True, alias="SCOUTS_ENABLED")

    # Expecting (app/mind_expectations.py; mind design step 3). READ THIS BEFORE TURNING IT ON: the replay of 2026-12-24 said NO. On 147 past
    # moments, guesses made with Orion's standing picture did not beat the usual rate (PR #5885). It was built switched off. true: this service
    # answers orion-durable-runs with a menu, keeps the guesses placed there, and settles them every 5 minutes from stored rows. The same key
    # must be true in orion-durable-runs. Apply manual_migration_mind_expectation_v1.sql and its grants first. A missing table stops this only.
    understanding_expecting_enabled: bool = Field(False, alias="UNDERSTANDING_EXPECTING_ENABLED")

    # --- weather covariates (shared Open-Meteo client, orion/weather/openmeteo.py) ---
    weather_enabled: bool = Field(True, alias="PREDICTION_WEATHER_ENABLED")
    weather_refresh_sec: float = Field(3600.0, ge=300, alias="PREDICTION_WEATHER_REFRESH_SEC")
    # Same keys and values as the situation layer's location (orion-hub's .env); empty = weather off.
    weather_lat: float | None = Field(None, alias="ORION_SITUATION_WEATHER_LAT")
    weather_lon: float | None = Field(None, alias="ORION_SITUATION_WEATHER_LON")

    # --- switchback experiment runner (app/experiment_runner.py, POST /experiments/run) ---
    # Performs vision.focus:<stream_id> experiments: holds orion:vision:experiment:<stream_id> = on
    # (bus Redis, ORION_BUS_URL) during ON blocks. false = POST /experiments/run answers 503; the
    # design/log/analyze endpoints still work for hand-run experiments, and the queue below is off too.
    experiment_runner_enabled: bool = Field(True, alias="PREDICTION_EXPERIMENT_RUNNER_ENABLED")
    # The frame router's /healthz (per-stream dispatch tier counts = the manipulation check).
    vision_router_url: str = Field("http://orion-vision-frame-router:8010", alias="PREDICTION_VISION_ROUTER_URL")
    # TTL on the override key, refreshed every tick: a dead runner leaves focus on for at most this long.
    experiment_override_ttl_sec: int = Field(90, ge=30, le=600, alias="PREDICTION_EXPERIMENT_OVERRIDE_TTL_SEC")
    experiment_tick_sec: float = Field(30.0, ge=5, le=60, alias="PREDICTION_EXPERIMENT_TICK_SEC")
    # Re-run the experiment guard (a forecast build) this often during a run, and before every ON block.
    experiment_guard_every_sec: float = Field(300.0, ge=60, le=1800, alias="PREDICTION_EXPERIMENT_GUARD_EVERY_SEC")
    # --- Family C Experiment 1: the town-hold runner (app/town_hold.py, POST /experiments/town-hold/run) ---
    # Holds orion:physiology:run_cap:aitown.session during OFF blocks (TTL = PREDICTION_EXPERIMENT_OVERRIDE_TTL_SEC,
    # refreshed every PREDICTION_EXPERIMENT_TICK_SEC). Never starts on its own: an operator starts a run, and a
    # scheduled run resumes after a restart from its next night. false = the endpoints answer 503 and a
    # scheduled run does not resume.
    town_hold_enabled: bool = Field(True, alias="PREDICTION_TOWN_HOLD_ENABLED")
    # orion-embodiment /health (the town's own start gate: start_eligible_at, start_in_flight, run_cap_override).
    embodiment_url: str = Field("http://orion-athena-embodiment:8130", alias="PREDICTION_EMBODIMENT_URL")

    # --- the experiment queue (app/experiment_queue.py, GET /experiments/queue) ---
    # Starts randomised experiments by itself: at most two a day, behind the heat guard, only for act families
    # Juniper approved (today: pausing world pulse reading). false = only an operator starts a run.
    experiment_queue_enabled: bool = Field(True, alias="PREDICTION_EXPERIMENT_QUEUE_ENABLED")
    experiment_queue_path: str = Field("/app/config/prediction/experiment_queue.v1.yaml",
                                       alias="PREDICTION_EXPERIMENT_QUEUE_PATH")

    @model_validator(mode="after")
    def _ttl_covers_two_ticks(self) -> "Settings":
        # The runner refreshes the focus key once per tick; a TTL under two ticks lets it lapse mid-block.
        if self.experiment_override_ttl_sec < 2 * self.experiment_tick_sec:
            raise ValueError("PREDICTION_EXPERIMENT_OVERRIDE_TTL_SEC must be >= 2 x PREDICTION_EXPERIMENT_TICK_SEC")
        return self


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
