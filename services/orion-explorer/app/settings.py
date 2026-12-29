"""orion-explorer settings. Behaviour flags default ON (they are the rollback lever, not the rollout gate). EXPLORER_WORDS_ENABLED is the exception:
Juniper asked for it to be built and left off (2026-12-24)."""

from __future__ import annotations

from functools import lru_cache

from pydantic import Field, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from orion.exploration.rules import mode_shares


def parse_shares(text: str) -> dict[str, float]:
    """``40/40/20``: context-led, coverage, wandering."""
    parts = [float(p) for p in str(text).split("/")]
    if len(parts) != 3 or min(parts) < 0 or abs(sum(parts) - 100) > 1e-6:
        raise ValueError("three shares that add up to 100: context-led/coverage/wandering")
    return dict(zip(("context_led", "coverage", "wandering"), (p / 100 for p in parts)))


class Settings(BaseSettings):
    model_config = SettingsConfigDict(extra="ignore", populate_by_name=True, env_ignore_empty=True)

    service_name: str = Field("orion-explorer", alias="SERVICE_NAME")
    service_version: str = Field("0.1.0", alias="SERVICE_VERSION")
    node_name: str = Field("athena", alias="NODE_NAME")
    log_level: str = Field("INFO", alias="LOG_LEVEL")

    orion_bus_url: str = Field(..., alias="ORION_BUS_URL")
    orion_bus_enabled: bool = Field(True, alias="ORION_BUS_ENABLED")
    heartbeat_interval_sec: float = Field(10.0, alias="HEARTBEAT_INTERVAL_SEC")
    postgres_uri: str = Field(..., alias="POSTGRES_URI")

    # false: no look starts. The routes still answer.
    enabled: bool = Field(True, alias="EXPLORER_ENABLED")
    # Sentinel looks make no finding while this is true. An organ look may still start from one.
    scouts_shadow: bool = Field(True, alias="SCOUTS_SHADOW")
    candidates_enabled: bool = Field(True, alias="EXPLORER_CANDIDATES_ENABLED")
    # What a model that picks a next step reads of a record, and GET /exploration/chain of a finding (issues #5717 and #5744). false: only the
    # labels the chronicle holds, as before.
    words_enabled: bool = Field(False, alias="EXPLORER_WORDS_ENABLED")
    # A start whose graph look failed while the graph login was gone is looked at again, and after 3 tries written off in its own row
    # (issue #6025). false: only the ordinary rules bring such a start back, which is what left 43 of them unlooked at.
    graph_debt_enabled: bool = Field(True, alias="EXPLORER_GRAPH_DEBT_ENABLED")

    pass_sec: float = Field(15.0, gt=0, alias="EXPLORER_PASS_SEC")
    workers: int = Field(1, ge=1, le=4, alias="EXPLORER_WORKERS")
    db_seconds_per_day: float = Field(600.0, gt=0, alias="EXPLORER_DB_SECONDS_PER_DAY")
    look_steps: int = Field(6, ge=1, le=6, alias="EXPLORER_LOOK_STEPS")
    look_db_seconds: float = Field(30.0, gt=0, le=30, alias="EXPLORER_LOOK_DB_SECONDS")
    look_wall_seconds: float = Field(300.0, gt=0, le=300, alias="EXPLORER_LOOK_WALL_SECONDS")
    # Shares in percent: context-led/coverage/wandering. Context-led is refused until the replay passes.
    shares_resting: str = Field("40/40/20", alias="EXPLORER_SHARES_RESTING")
    shares_aroused: str = Field("70/15/15", alias="EXPLORER_SHARES_AROUSED")
    # Work in line that cannot run is stopped after this long, counted only while Prime is present.
    waiting_expires_hours: float = Field(72.0, gt=0, alias="EXPLORER_WAITING_EXPIRES_HOURS")

    # Who makes the one small model call when next steps are tied (issue #5619). Its share of the day is set there and is 0 until Juniper
    # raises it: at 0 code always picks.
    pick_url: str = Field("http://orion-athena-durable-runs:8121", alias="EXPLORER_PICK_URL")

    # The record of the investigations Prime asks for (issue #5159, step 7b; app/investigations.py). false: its routes answer 503 and nothing is
    # stored. The run is in orion-durable-runs, behind its own switch.
    investigations_enabled: bool = Field(False, alias="EXPLORER_INVESTIGATIONS_ENABLED")

    falkordb_uri: str = Field("redis://orion-athena-falkordb:6379", alias="EXPLORER_FALKORDB_URI")
    falkordb_graph: str = Field("orion_substrate", alias="EXPLORER_FALKORDB_GRAPH")
    # The read-only graph user (config/falkordb/orion_explorer.acl.md). Without it every graph read is unavailable.
    falkordb_user: str = Field("", alias="EXPLORER_FALKORDB_USER")
    falkordb_password: str = Field("", alias="EXPLORER_FALKORDB_PASSWORD")
    chroma_url: str = Field("http://orion-athena-vector-db:8000", alias="EXPLORER_CHROMA_URL")

    @field_validator("shares_resting", "shares_aroused")
    @classmethod
    def _shares(cls, text: str) -> str:
        mode_shares(parse_shares(text))
        return text

    @model_validator(mode="after")
    def _a_day_holds_one_look(self) -> "Settings":
        if self.db_seconds_per_day < self.look_db_seconds:
            raise ValueError("EXPLORER_DB_SECONDS_PER_DAY is less than one look may take: no look would ever start")
        return self

    def shares(self, activation: str) -> dict[str, float]:
        return parse_shares(self.shares_resting if activation == "low_activity" else self.shares_aroused)


@lru_cache
def get_settings() -> Settings:
    return Settings()
