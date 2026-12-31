"""orion-body-roam settings. Every switch ships ON: the same value here and in .env_example."""
from __future__ import annotations

from functools import lru_cache

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

from orion.embodiment.roam.kev import FAST_FREE_DEFAULT, SLOW_FREE_DEFAULT
from orion.embodiment.roam.options import BLOCKED_FREE_DEFAULT
from orion.embodiment.roam.places import PLACE_DISTANCE_THRESHOLD_DEFAULT

# The detector's word list: the vision host's own default prompts (config/vision_profiles.yaml retina_fast).
# A request's prompts replace the host's, so the planner sends them all, plus the roam's intent.
DEFAULT_DETECT_PROMPTS = (
    "person,door,screen,laptop,keyboard,desk,table,chair,whiteboard,guitar,backpack,bag,box,bin,book,lamp,"
    "window,plant,cup,bottle,shoe,clothing,cable,phone,package"
)
DEFAULT_CAPTION_PROMPT = "You are a small robot car on the floor. In one sentence, say what is in front of you."


def csv(value: str) -> list[str]:
    return [v.strip() for v in (value or "").split(",") if v.strip()]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(extra="ignore", populate_by_name=True)

    service_name: str = Field("orion-body-roam", alias="SERVICE_NAME")
    service_version: str = Field("0.1.0", alias="SERVICE_VERSION")
    node_name: str = Field("athena", alias="NODE_NAME")
    log_level: str = Field("INFO", alias="LOG_LEVEL")
    orion_bus_url: str = Field(..., alias="ORION_BUS_URL")
    orion_bus_enabled: bool = Field(True, alias="ORION_BUS_ENABLED")
    heartbeat_interval_sec: float = Field(10.0, alias="HEARTBEAT_INTERVAL_SEC")
    # Own role orion_body_roam (compose copies BODY_ROAM_PG_DSN here). Empty: nothing is remembered.
    postgres_uri: str = Field("", alias="POSTGRES_URI")

    # --- switches ---
    # false: the planner looks at nothing and steers nothing. The Pi still roams by its own reflex.
    planner_enabled: bool = Field(True, alias="BODY_ROAM_PLANNER_ENABLED")
    # false: no speed table is fitted when a roam ends. python -m orion.embodiment.roam.learn still works.
    learn_on_roam_end: bool = Field(True, alias="BODY_ROAM_LEARN_ON_ROAM_END")

    # --- the loop ---
    plan_period_s: float = Field(3.0, gt=0, alias="BODY_ROAM_PLAN_PERIOD_S")
    # A steer lives about two periods on the Pi, so one missed step does not drop it.
    steer_ttl_s: float = Field(6.0, gt=0, le=20, alias="BODY_ROAM_STEER_TTL_S")
    # Never steer a roam whose last status is older than this.
    status_max_age_s: float = Field(5.0, gt=0, alias="BODY_ROAM_STATUS_MAX_AGE_S")
    learn_delay_s: float = Field(20.0, ge=0, alias="BODY_ROAM_LEARN_DELAY_S")

    # --- the Pi (orion-body-retina on hermes, Tailscale) ---
    pi_url: str = Field("http://100.124.50.72:8733", alias="BODY_ROAM_PI_URL")
    pi_timeout_s: float = Field(1.5, gt=0, alias="BODY_ROAM_PI_TIMEOUT_S")
    # A frame older than this is no frame.
    frame_max_age_ms: int = Field(1500, gt=0, alias="BODY_ROAM_FRAME_MAX_AGE_MS")

    # Never steer from a frame older than this. The models take time: the frame is checked again before the steer.
    steer_frame_max_age_s: float = Field(5.0, gt=0, alias="BODY_ROAM_STEER_FRAME_MAX_AGE_S")

    # --- vision on athena ---
    percept_store_url: str = Field("http://100.92.216.81:8021/percepts", alias="BODY_ROAM_PERCEPT_STORE_URL")
    percept_store_token: str = Field("", alias="BODY_ROAM_PERCEPT_STORE_TOKEN")
    # The planner's own key: PERCEPT_KEEP_LONG_TOKEN of orion-percept-store. Empty: no picture is kept longer than an
    # hour, and none can be deleted, so a place with pictures cannot be forgotten.
    percept_keep_token: str = Field("", alias="BODY_ROAM_PERCEPT_KEEP_TOKEN")
    vision_host_url: str = Field("http://100.92.216.81:32797", alias="BODY_ROAM_VISION_HOST_URL")
    caption_host_url: str = Field("http://100.92.216.81:6602", alias="BODY_ROAM_CAPTION_HOST_URL")
    vision_timeout_s: float = Field(4.0, gt=0, alias="BODY_ROAM_VISION_TIMEOUT_S")
    caption_timeout_s: float = Field(4.0, gt=0, alias="BODY_ROAM_CAPTION_TIMEOUT_S")
    caption_prompt: str = Field(DEFAULT_CAPTION_PROMPT, alias="BODY_ROAM_CAPTION_PROMPT")
    detect_prompts: str = Field(DEFAULT_DETECT_PROMPTS, alias="BODY_ROAM_DETECT_PROMPTS")

    # --- Kev on circe ---
    kev_url: str = Field("http://100.112.254.99:8009", alias="BODY_ROAM_KEV_URL")
    kev_model: str = Field("jaredpalmer/kev-0.8b", alias="BODY_ROAM_KEV_MODEL")
    kev_timeout_s: float = Field(2.0, gt=0, alias="BODY_ROAM_KEV_TIMEOUT_S")

    # --- the house map (docs/superpowers/specs/2026-12-29-body-house-map-design.md) ---
    # Minutes of driving the map may write for. 0: it never starts. The code stops at 180 whatever this says.
    map_minutes: float = Field(30.0, ge=0, alias="BODY_ROAM_MAP_MINUTES")
    prediction_url: str = Field("http://orion-athena-prediction:8132", alias="BODY_ROAM_PREDICTION_URL")
    prediction_timeout_s: float = Field(3.0, gt=0, alias="BODY_ROAM_PREDICTION_TIMEOUT_S")

    # orion-notify: one Hub card for Juniper when the map's time is up.
    notify_base_url: str = Field("http://orion-athena-notify:7140", alias="NOTIFY_BASE_URL")
    notify_api_token: str = Field("", alias="NOTIFY_API_TOKEN")

    # --- thresholds. All UNVERIFIED until real frames and /nav readings exist (see the README). ---
    place_distance_threshold: float = Field(PLACE_DISTANCE_THRESHOLD_DEFAULT, gt=0, lt=2,
                                            alias="BODY_ROAM_PLACE_DISTANCE_THRESHOLD")
    blocked_free: float = Field(BLOCKED_FREE_DEFAULT, ge=0, le=1, alias="BODY_ROAM_BLOCKED_FREE")
    slow_free: float = Field(SLOW_FREE_DEFAULT, ge=0, le=1, alias="BODY_ROAM_SLOW_FREE")
    fast_free: float = Field(FAST_FREE_DEFAULT, ge=0, le=1, alias="BODY_ROAM_FAST_FREE")

    @property
    def forget_timeout_s(self) -> float:
        return max(20.0, self.prediction_timeout_s)

    @property
    def detect_prompt_list(self) -> list[str]:
        return csv(self.detect_prompts)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
