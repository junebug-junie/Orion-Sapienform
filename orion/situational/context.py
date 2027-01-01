from __future__ import annotations

import asyncio
import json
import logging
import math
import os
import threading
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from typing import Any, Optional, get_args
from zoneinfo import ZoneInfo

from .conversation_clock import classify_conversation_phase
from .identity_ask_cooldown import try_claim_identity_ask
from .face_names import FaceNames, arrived, fetch_face_names
from .juniper_affect_state import read_latest_juniper_affect
from .perception_reader import (
    coarse_duration,
    fetch_latest_percept,
    fetch_newest_caption,
    fetch_presence_resolved,
    fetch_room_visits,
    fetch_street_summary,
    percept_age_seconds,
    presence_fragment,
    presence_row_age_seconds,
)
from .cabinet_sound_reader import fetch_cabinet_sound_history
from .office_sound_reader import fetch_office_sound
from .camera_eyes import CAMERA_EYES_DEADLINE_SEC, build_senses, describe_camera, fetch_camera_eyes, senses_line, street_framing
from .presence import companions_phrase, is_child, normalize_presence_context
from .reverie_reader import fetch_recent_reverie_snippets
from .street_material import recency_phrase as _recency_phrase
from .session_turn_phase import read_session_turn_state, write_session_turn_state
from orion.curiosity.worldview import (
    LIVE_NON_SELF_PRIORS_CYPHER,
    LIVE_PRIORS_LIMIT,
    Prior,
    WorldviewReader,
    read_snapshot,
)
from orion.telemetry.cabinet_sensors import (
    CabinetPressureConfig,
    CabinetSensorTracker,
    compute_cabinet_pressures,
    extract_cabinet_measurements,
)
from orion.telemetry.ambient_audio import load_ambient_audio_snapshot, pcm16_to_dbfs
from orion.telemetry.cabinet_snapshot_merge import (
    device_label_from_sources,
    load_merged_cabinet_sensors,
)
from orion.vision.room_visit import FRESH as VISIT_FRESH
from orion.vision.room_visit import LOOK, RoomVisit
from orion.weather import openmeteo
from orion.schemas.situation import (
    FaceNameToldV1,
    AffectContextV1,
    AgendaContextV1,
    CabinetContextV1,
    CameraSenseV1,
    ConversationPhaseContextV1,
    CuriosityPriorContextV1,
    CuriosityPriorSummaryV1,
    EnvironmentContextV1,
    OfficeSoundContextV1,
    PerceptionContextV1,
    PlaceContextV1,
    PresenceContextV1,
    RequestorContextV1,
    ReverieContextV1,
    ReverieSnippetV1,
    RuntimeContextV1,
    SituationAffordanceV1,
    SituationBriefV1,
    SituationDiagnosticsV1,
    SituationPromptFragmentV1,
    SurfaceContextV1,
    TimeContextV1,
    WeatherCurrentV1,
    WeatherForecastWindowV1,
    WeatherPracticalFlagsV1,
)


_LOCK = threading.Lock()
logger = logging.getLogger(__name__)

_WHO_IS_HERE_CACHE_SEC = 60.0
_SITUATION_CACHE: dict[str, tuple[datetime, SituationBriefV1, SituationPromptFragmentV1]] = {}
_WEATHER_CACHE: dict[str, tuple[datetime, EnvironmentContextV1]] = {}
_RUNTIME_CACHE: dict[str, tuple[datetime, RuntimeContextV1]] = {}
_CURIOSITY_CACHE: dict[str, tuple[datetime, CuriosityPriorContextV1]] = {}
_REVERIE_CACHE: dict[str, tuple[datetime, ReverieContextV1]] = {}
_CABINET_CACHE: dict[str, tuple[datetime, CabinetContextV1]] = {}
# Private, module-local EWMA baseline for the cabinet `*_activity` pressures
# below -- same "operator-debug approximation, not shared with biometrics'
# own baseline" caveat cabinet_sensors_routes.py's own `_TRACKER` singleton
# carries (see that module's docstring). Deliberately a THIRD independent
# tracker (biometrics' ingest pipeline has one, Hub's own /api/cabinet/
# sensors/* routes have another) -- sharing state across processes/purposes
# would mean one consumer's read cadence silently perturbs another's
# baseline.
_CABINET_TRACKER = CabinetSensorTracker(CabinetPressureConfig())
# `_fetch_cabinet_context` runs inside `asyncio.to_thread` (review finding,
# 2026-08-31): two chat turns landing within the same TTL window right as
# the cache expires can both miss the cache and both call
# `compute_cabinet_pressures` concurrently on different pool threads, doing
# a non-atomic read-modify-write on `_CABINET_TRACKER`'s shared
# `EwmaBand`/`InductionTracker` state. A separate lock from `_LOCK` above --
# that one already guards every OTHER provider's cache dict, and reusing it
# here would serialize this tracker's mutation with all of those for no
# reason.
_CABINET_TRACKER_LOCK = threading.Lock()

# 2026-08-30, Juniper's explicit request: raised from the original 1200 (6x)
# now that the harness runs a large-context model -- the old cap was sized
# for a much smaller context window and was already tight enough to drop a
# caution line on a single long affect summary (see
# test_situation_input_modality.py's own regression test). Still a real
# ceiling, not a removal of the truncation logic below: this only widens the
# room the existing "cautions survive whole, body gets truncated first"
# algorithm has to work with. Single source of truth for both defaulting
# paths below (settings_from_runtime's own getattr default and
# hub_settings_to_runtime_namespace's fallback) so they cannot drift apart.
# hub_settings_to_runtime_namespace previously hardcoded a bare `1200` with
# no env override at all (unlike cortex-exec, which has always had
# ORION_SITUATION_PROMPT_MAX_CHARS) -- this patch both raises the default
# and gives Hub the same env-configurable key cortex-exec already had.
_DEFAULT_PROMPT_MAX_CHARS = 7200

# Internal caps -- not env keys. Both providers below are "color, not a
# dump" by design (see the schema docstrings), so how many items survive
# into the prompt is a fixed, small constant rather than another knob.
#
# `_CURIOSITY_PRIOR_POOL_SAMPLE` is the pool `read_snapshot` selects from
# BEFORE this module re-ranks by confidence. MUST be read_snapshot's own
# `LIVE_PRIORS_LIMIT`, not a small number (review finding, 2026-08-30): the
# Cypher query underneath `read_snapshot` already fetches every live prior
# up to that limit regardless of what `sample` is, but `select_priors` then
# SLICES that full set down to `sample` items sorted MOST-UNCERTAIN-FIRST
# (it exists to pick what to TEST next) before this module ever sees it. A
# `sample` smaller than the live pool silently excludes every genuinely
# confident prior from the slice -- passing e.g. 20 here meant a graph with
# more than 20 live priors could NEVER surface its most-confident ones,
# because they never survive `select_priors`' own uncertainty-ascending cut
# to reach this module's later confidence re-rank. Using the same limit the
# underlying query already applies costs nothing extra (no new query, no
# larger result set) and guarantees this module's re-rank sees the true full
# live pool.
_CURIOSITY_PRIOR_POOL_SAMPLE = LIVE_PRIORS_LIMIT
# _CURIOSITY_PRIOR_STALE_AFTER (was a hardcoded 6, no rationale ever
# recorded) removed 2026-09-05 -- see _fetch_curiosity_context()'s
# `stale_after=0` for why this consumer needs no staleness gate at all,
# not a differently-sourced number.
_CURIOSITY_MAX_PRIORS = 2
# Kept tight relative to worldview.py's own `_clip(text, limit=240)` (used
# for Orion's SELF-STUDY prompt, a much larger budget than this 1200-char
# shared fragment): 2 priors at this cap plus wrapper text and the reverie
# section below should stay a modest fraction of the total budget, not crowd
# out the cautions the way a single maximal-length section could.
_CURIOSITY_CLAIM_MAX_CHARS = 110
_REVERIE_MAX_SNIPPETS = 2
_REVERIE_SNIPPET_MAX_CHARS = 110
# NOTE: session turn-timestamp state (_SESSION_LAST_USER_TURN /
# _SESSION_LAST_ORION_TURN, formerly in-process dicts here) now lives in
# Redis via session_turn_phase.py -- see that module's docstring for why.
# _SITUATION_CACHE/_WEATHER_CACHE/_RUNTIME_CACHE above are unaffected: they
# are legitimate per-process TTL caches for external calls with no
# cross-process consistency requirement, not the bug this fixes.


@dataclass
class SituationSettings:
    enabled: bool
    ttl_seconds: int
    prompt_max_chars: int
    timezone: str
    location_label: str
    locality: str | None
    region: str | None
    country: str | None
    location_precision: str
    weather_enabled: bool
    weather_provider: str
    weather_lat: float | None
    weather_lon: float | None
    weather_ttl_seconds: int
    umbrella_prob_threshold: int
    jacket_temp_f_threshold: int
    high_wind_mph_threshold: int
    hot_car_temp_f_threshold: int
    agenda_enabled: bool
    cabinet_enabled: bool
    cabinet_ttl_seconds: int
    cabinet_sensors_path: str
    cabinet_sensors_b_path: str
    cabinet_stale_after_sec: float
    # Cabinet USB mic: live snapshot file + the biometrics node whose stored
    # readings give the 24 h "usual" band. Empty path = no mic for this
    # process (only Hub mounts /run/orion-audio).
    ambient_audio_path: str
    ambient_audio_stale_after_sec: float
    ambient_audio_history_node: str
    # Office sound meter (dBA, office_env_sample). Empty node = off.
    office_sound_node: str
    office_sound_stale_after_sec: float
    perception_enabled: bool
    perception_max_age_seconds: int
    perception_stream_id: str
    # Every camera whose presence row may speak for "where is Juniper".
    # perception_stream_id stays the single-camera fallback and the tiebreak
    # default; this is the resolution set. See fetch_presence_resolved.
    perception_stream_ids: list[str]
    # Walkway (street) cameras whose summary joins the brief. Empty disables.
    street_stream_ids: list[str]
    identity_ask_cooldown_seconds: int
    identity_ask_unconfirmed_cooldown_seconds: int
    identity_ask_max_presence_age_seconds: int
    affect_enabled: bool
    affect_max_age_seconds: int
    curiosity_enabled: bool
    curiosity_ttl_seconds: int
    curiosity_graph_host: str
    curiosity_graph_port: int
    curiosity_graph_name: str
    reverie_enabled: bool
    reverie_ttl_seconds: int
    runtime_enabled: bool
    runtime_route: str
    runtime_ttl_seconds: int
    runtime_probe_timeout_sec: float
    default_requestor: str
    presence_persist_allowed: bool
    home_location: str | None = None
    physical_location: str | None = None


def _clean_optional_str(raw: Any) -> str | None:
    text = str(raw).strip() if raw is not None else ""
    return text or None


def _split_stream_ids(raw: Any) -> list[str]:
    """Comma-separated stream ids -> ordered, de-duplicated list.

    Order is preserved because it is the documented tiebreak in
    `fetch_presence_resolved`: when no camera is fresh-and-occupied, the
    first configured stream wins.
    """
    if raw is None:
        return []
    if isinstance(raw, (list, tuple)):
        parts = [str(x).strip() for x in raw]
    else:
        parts = [part.strip() for part in str(raw).split(",")]
    out: list[str] = []
    for part in parts:
        if part and part not in out:
            out.append(part)
    return out


def settings_from_runtime(settings: Any) -> SituationSettings:
    return SituationSettings(
        enabled=bool(getattr(settings, "orion_situation_enabled", True)),
        ttl_seconds=int(getattr(settings, "orion_situation_ttl_seconds", 300)),
        prompt_max_chars=int(
            getattr(settings, "orion_situation_prompt_max_chars", _DEFAULT_PROMPT_MAX_CHARS)
        ),
        timezone=str(getattr(settings, "orion_situation_timezone", "America/Denver")),
        location_label=str(getattr(settings, "orion_situation_location_label", None) or "Unknown").strip() or "Unknown",
        locality=getattr(settings, "orion_situation_locality", None),
        region=getattr(settings, "orion_situation_region", None),
        country=getattr(settings, "orion_situation_country", None),
        home_location=_clean_optional_str(getattr(settings, "orion_situation_home_location", None)),
        physical_location=_clean_optional_str(getattr(settings, "orion_situation_physical_location", None)),
        location_precision=str(getattr(settings, "orion_situation_location_precision", "city")),
        weather_enabled=bool(getattr(settings, "orion_situation_weather_enabled", True)),
        weather_provider=str(getattr(settings, "orion_situation_weather_provider", "stub")),
        weather_lat=getattr(settings, "orion_situation_weather_lat", None),
        weather_lon=getattr(settings, "orion_situation_weather_lon", None),
        weather_ttl_seconds=int(getattr(settings, "orion_situation_weather_ttl_seconds", 600)),
        umbrella_prob_threshold=int(getattr(settings, "orion_situation_umbrella_precip_prob_threshold", 40)),
        jacket_temp_f_threshold=int(getattr(settings, "orion_situation_jacket_temp_f_threshold", 55)),
        high_wind_mph_threshold=int(getattr(settings, "orion_situation_high_wind_mph_threshold", 25)),
        hot_car_temp_f_threshold=int(getattr(settings, "orion_situation_hot_car_temp_f_threshold", 80)),
        agenda_enabled=bool(getattr(settings, "orion_situation_agenda_enabled", False)),
        # Default OFF: this puts camera-derived content about a private home
        # into the prompt, so it is opt-in rather than opt-out.
        perception_enabled=bool(
            getattr(settings, "orion_situation_perception_enabled", False)
        ),
        # 900s. Live vision_events arrive roughly every 5 min on a static scene
        # (measured 2026-08-13), so this tolerates a few missed windows without
        # letting an hour-old percept read as current.
        perception_max_age_seconds=int(
            getattr(settings, "orion_situation_perception_max_age_seconds", 900)
        ),
        perception_stream_id=str(
            getattr(settings, "orion_situation_perception_stream_id", "cam0")
        ),
        # Comma-separated. Falls back to the single-stream setting above only
        # when a caller supplies no value at all -- note that cortex-exec's own
        # Settings ships a real default of "carbon,cam0", so unsetting the env
        # var there does NOT restore cam0-only behavior (review finding,
        # 2026-08-29: an earlier comment here claimed it did, which would have
        # misled anyone trying to roll back). To pin one camera, set the key
        # explicitly rather than removing it.
        perception_stream_ids=_split_stream_ids(
            getattr(settings, "orion_situation_perception_stream_ids", None)
        )
        or [str(getattr(settings, "orion_situation_perception_stream_id", "cam0"))],
        # Comma-separated walkway camera stream ids. Unlike the room camera,
        # an explicit empty string DISABLES the street line (the default is
        # used only when a caller supplies no value at all).
        street_stream_ids=_split_stream_ids(
            getattr(settings, "orion_situation_street_stream_ids", None)
            if getattr(settings, "orion_situation_street_stream_ids", None) is not None
            else os.getenv("ORION_SITUATION_STREET_STREAM_IDS", "doorbell,walkway,cam0,carbon")
        ),
        # 1200s (20min): see identity_ask_cooldown.py's module docstring for
        # the reasoning -- long enough that "ask once per sit-down" is the
        # felt experience, short enough that a fixed lighting/angle issue
        # doesn't leave someone silently mis-recognized all day.
        identity_ask_cooldown_seconds=int(
            getattr(settings, "orion_situation_identity_ask_cooldown_seconds", 1200)
        ),
        # 21600s (6h), deliberately ~18x the unmatched-face cooldown.
        # "No fresh confirmed read" is a background CONDITION, not an event:
        # with the lid shut it stays true for as long as the lid is shut, so
        # the 20-minute cadence that suits a transient mis-recognition would
        # produce roughly nine "is that you?" questions across one evening.
        # Six hours makes it about once per sitting.
        identity_ask_unconfirmed_cooldown_seconds=int(
            getattr(
                settings,
                "orion_situation_identity_ask_unconfirmed_cooldown_seconds",
                21600,
            )
        ),
        # 120s. orion-vision-window rewrites a presence row roughly every 5s
        # while its camera is alive (WINDOW_PRESENCE_WRITE_MIN_INTERVAL_SEC),
        # so anything older than two minutes means that camera has stopped
        # reporting -- which is the signal, not an edge case. Far tighter
        # than perception_max_age_seconds (900s) on purpose: that bound is
        # about how old a SCENE DESCRIPTION may be before it misleads, this
        # one is about how quickly a closed lid should register as "I can no
        # longer see you".
        identity_ask_max_presence_age_seconds=int(
            getattr(
                settings,
                "orion_situation_identity_ask_max_presence_age_seconds",
                120,
            )
        ),
        # Default ON, unlike perception: the capture that produces this is
        # already an explicit Juniper action (Hub's "Check now"/ambient
        # toggle), so folding the result into the prompt is not new
        # surveillance, just surfacing what was already deliberately
        # captured. See juniper_affect_state.py + AffectContextV1's
        # docstrings for the privacy contract (excerpt only, never the
        # verbatim transcript).
        affect_enabled=bool(getattr(settings, "orion_situation_affect_enabled", True)),
        # 300s: matches Hub's ambient-capture cadence (~5min). Tighter than
        # perception's 900s on purpose -- a stale mood read is more likely
        # to mislead a reply than a stale room description is.
        affect_max_age_seconds=int(
            getattr(settings, "orion_situation_affect_max_age_seconds", 300)
        ),
        # Default ON (Juniper's explicit call, 2026-08-30) -- unlike
        # perception, this carries no private-home content: Orion's own
        # world-priors, read read-only from Orion's own graph. Degrades to
        # unconfigured, not an error, when no graph host is set (see
        # `_build_curiosity_context`) -- e.g. cortex-exec has no established
        # connection to `orion_worldview` today, only Hub does.
        curiosity_enabled=bool(
            getattr(settings, "orion_situation_curiosity_enabled", True)
        ),
        # 180s: priors change slowly (Orion tests one at a time, at most a
        # few per day per curiosity_investigation.py's own cadence), so this
        # is looser than affect/perception on purpose.
        curiosity_ttl_seconds=int(
            getattr(settings, "orion_situation_curiosity_ttl_seconds", 180)
        ),
        # Reuses HUB_CURIOSITY_GRAPH_* wiring rather than a new dedicated
        # key set -- see hub_settings_to_runtime_namespace()'s mapping.
        curiosity_graph_host=str(
            getattr(settings, "orion_situation_curiosity_graph_host", "") or ""
        ),
        curiosity_graph_port=int(
            getattr(settings, "orion_situation_curiosity_graph_port", 0) or 0
        ),
        curiosity_graph_name=str(
            getattr(settings, "orion_situation_curiosity_graph_name", "orion_worldview")
        ),
        # Default ON (Juniper's explicit call, 2026-08-30). SQL-only (no bus
        # consumer) -- see ReverieContextV1's docstring.
        reverie_enabled=bool(getattr(settings, "orion_situation_reverie_enabled", True)),
        reverie_ttl_seconds=int(
            getattr(settings, "orion_situation_reverie_ttl_seconds", 180)
        ),
        # Conservative generic default (False), same as perception above
        # -- the file-based read below only works where `cabinet_sensors_
        # path` is actually mounted (orion-hub's `network_mode: host` +
        # `/run/orion-sensors:ro` bind), which
        # `hub_settings_to_runtime_namespace` flips ON explicitly. Any other
        # caller (e.g. cortex-exec, with no such mount) stays off with an
        # empty path either way.
        cabinet_enabled=bool(getattr(settings, "orion_situation_cabinet_enabled", False)),
        # 30s: local file read, cheap to poll often, but throttled well
        # below the ~few-seconds-per-tick Nano write cadence so this doesn't
        # over-drive `_CABINET_TRACKER`'s EWMA baseline on every chat turn.
        cabinet_ttl_seconds=int(getattr(settings, "orion_situation_cabinet_ttl_seconds", 30)),
        cabinet_sensors_path=str(getattr(settings, "orion_situation_cabinet_sensors_path", "") or ""),
        cabinet_sensors_b_path=str(
            getattr(settings, "orion_situation_cabinet_sensors_b_path", "") or ""
        ),
        # Plain getattr default, no `or` fallback (review finding,
        # 2026-08-31: `x or DEFAULT` silently discards an explicitly
        # configured 0.0 -- see feedback_or_default_silently_eats_a_
        # configured_zero.md). Matches every sibling ttl/max-age field in
        # this function.
        cabinet_stale_after_sec=float(
            getattr(settings, "orion_situation_cabinet_stale_after_sec", 10.0)
        ),
        ambient_audio_path=str(getattr(settings, "orion_situation_ambient_audio_path", "") or ""),
        ambient_audio_stale_after_sec=float(
            getattr(settings, "orion_situation_ambient_audio_stale_after_sec", 5.0)
        ),
        ambient_audio_history_node=str(
            getattr(settings, "orion_situation_ambient_audio_history_node", "athena") or "athena"
        ),
        # Off ("") by default like cabinet; Hub turns it on with its own
        # OFFICE_ENV_NODE in `hub_settings_to_runtime_namespace`.
        office_sound_node=str(getattr(settings, "orion_situation_office_sound_node", "") or ""),
        office_sound_stale_after_sec=float(
            getattr(settings, "orion_situation_office_sound_stale_after_sec", 90.0)
        ),
        runtime_enabled=bool(getattr(settings, "orion_situation_runtime_enabled", True)),
        runtime_route=str(getattr(settings, "orion_situation_runtime_route", "chat")),
        runtime_ttl_seconds=int(getattr(settings, "orion_situation_runtime_ttl_seconds", 120)),
        runtime_probe_timeout_sec=float(
            getattr(settings, "orion_situation_runtime_probe_timeout_sec", 2.0)
        ),
        default_requestor=str(getattr(settings, "orion_presence_default_requestor", "Juniper")),
        presence_persist_allowed=bool(getattr(settings, "orion_presence_persist_allowed", False)),
    )


def hub_settings_to_runtime_namespace(cfg: Any) -> SimpleNamespace:
    """Adapt orion-hub's `Settings` object into the lowercase-attribute shape
    `settings_from_runtime` (above) already expects.

    orion-hub's `Settings` class (services/orion-hub/app/settings.py)
    declares its own `ORION_SITUATION_*`/`ORION_PRESENCE_*` fields
    UPPERCASE, matching that file's existing local convention (and its own
    live consumers -- services/orion-hub/scripts/api_routes.py's
    `/api/situation/*` routes already read them that way; do not rename).
    `settings_from_runtime` reads lowercase attribute names via `getattr`,
    matching cortex-exec's `Settings` convention instead -- passing an
    UPPERCASE settings object straight in would silently miss every field
    (getattr is case-sensitive) and fall back to hardcoded literal defaults
    with no visible error. This bridges the two conventions explicitly
    rather than making `settings_from_runtime` guess casings.

    Place fields (location label/locality/region/country/home/physical) are
    read from orion-hub's own ORION_SITUATION_* settings: before 2026-10-05
    they were hardcoded "Unknown", so the unified turn carried a timezone
    but no place and Orion resolved "the camera outside" against a travel
    city in recent chat (correlation 5063fb71).

    Perception (2026-10-07) IS enabled here now, via Hub's own
    ORION_SITUATION_PERCEPTION_ENABLED (default ON, Juniper's standing flag
    rule). It was a literal False while Hub had no vetted DB path for its
    event loop; every perception read now runs in `asyncio.to_thread`
    (`_build_room_perception_context`, `_resolve_presence_and_identity_ask`,
    `_build_street_fields`), and Hub already holds POSTGRES_URI. It is the
    same builder cortex-exec runs -- not a fork. Privacy: this puts
    camera-derived text about the home into Hub chat prompts (room
    narrative, presence fragment, street summary, identity-ask caution);
    the kill switch is ORION_SITUATION_PERCEPTION_ENABLED=false.

    Weather and the runtime probe (which
    model is currently serving `chat`) ARE enabled -- weather now reads
    orion-hub's own ORION_SITUATION_WEATHER_* fields (added alongside this
    adapter's weather wiring; same provider/coordinates/TTL as cortex-exec's
    already-configured values), and the runtime probe reads GPU pool state
    over the bus RPC orion-hub binds for it (`bind_situation_state_buses`,
    GPU pool stage 6.3; it no longer calls the gateway's GET /routes).
    `_build_environment_context` awaits its blocking `urlopen` via
    `asyncio.to_thread`, and the runtime read is an async RPC, so a cache-miss
    fetch cannot stall the event loop.

    Affect (2026-08-25) IS enabled here -- orion-hub
    is the MOST verified host for it, not the least: Hub owns the capture
    loop that produces the read in the first place
    (`services/orion-hub/scripts/vision_affect_ambient.py`) and already
    holds a connected bus (`bind_juniper_affect_state_bus` is called at
    startup in `services/orion-hub/scripts/main.py`). No new DSN/HTTP
    egress is needed -- `juniper_affect_state.py`'s read side is a plain
    Redis GET on the bus connection this process already owns.

    Curiosity priors and reverie (2026-08-30) ARE enabled here, same
    "no private-home content, no new dependency" reasoning as affect: Hub
    already owns the `HUB_CURIOSITY_GRAPH_*` connection to Orion's own
    `orion_worldview` graph (curiosity_investigation.py) and already reads
    Postgres for the reverie cockpit's own routes. Both are ON by default
    per Juniper's explicit request, unlike every other section in this
    adapter.

    Cabinet sensors (2026-08-31) ARE enabled here too, same reasoning again:
    Hub is the one process with the `/run/orion-sensors:ro` host bind mount
    (`network_mode: host`) that `services/orion-hub/scripts/
    cabinet_sensors_routes.py`'s own `/api/cabinet/sensors/*` routes already
    read from, and this reuses that SAME `CABINET_SENSORS_PATH`/
    `CABINET_SENSORS_B_PATH`/`CABINET_SENSORS_STALE_AFTER_SEC` env config --
    no new sensor-path keys, just a new `ORION_SITUATION_CABINET_*` on/off +
    TTL pair. This is Orion's own physical housing, not private-home
    content, same "no new dependency, no privacy concern" shape as affect/
    curiosity/reverie above.
    """
    return SimpleNamespace(
        orion_situation_enabled=bool(getattr(cfg, "ORION_SITUATION_ENABLED", True)),
        orion_situation_ttl_seconds=int(getattr(cfg, "ORION_SITUATION_TTL_SECONDS", 300)),
        # 2026-08-30: previously a bare hardcoded `1200` with no env override
        # at all -- now reads Hub's own ORION_SITUATION_PROMPT_MAX_CHARS,
        # same key cortex-exec has always had.
        orion_situation_prompt_max_chars=int(
            getattr(cfg, "ORION_SITUATION_PROMPT_MAX_CHARS", _DEFAULT_PROMPT_MAX_CHARS)
        ),
        orion_situation_timezone=str(getattr(cfg, "ORION_SITUATION_TIMEZONE", "America/Denver")),
        orion_situation_location_label=str(getattr(cfg, "ORION_SITUATION_LOCATION_LABEL", None) or "Unknown"),
        orion_situation_locality=getattr(cfg, "ORION_SITUATION_LOCALITY", None),
        orion_situation_region=getattr(cfg, "ORION_SITUATION_REGION", None),
        orion_situation_country=getattr(cfg, "ORION_SITUATION_COUNTRY", None),
        orion_situation_home_location=getattr(cfg, "ORION_SITUATION_HOME_LOCATION", None),
        orion_situation_physical_location=getattr(cfg, "ORION_SITUATION_PHYSICAL_LOCATION", None),
        orion_situation_location_precision=str(getattr(cfg, "ORION_SITUATION_LOCATION_PRECISION", "city")),
        orion_situation_weather_enabled=bool(getattr(cfg, "ORION_SITUATION_WEATHER_ENABLED", True)),
        orion_situation_weather_provider=str(getattr(cfg, "ORION_SITUATION_WEATHER_PROVIDER", "stub")),
        orion_situation_weather_lat=getattr(cfg, "ORION_SITUATION_WEATHER_LAT", None),
        orion_situation_weather_lon=getattr(cfg, "ORION_SITUATION_WEATHER_LON", None),
        orion_situation_weather_ttl_seconds=int(getattr(cfg, "ORION_SITUATION_WEATHER_TTL_SECONDS", 600)),
        # Practical-flag thresholds are shared policy constants, not
        # location data -- cortex-exec's own defaults, not worth a separate
        # hub env key each until an operator actually wants them to diverge.
        orion_situation_umbrella_precip_prob_threshold=40,
        orion_situation_jacket_temp_f_threshold=55,
        orion_situation_high_wind_mph_threshold=25,
        orion_situation_hot_car_temp_f_threshold=80,
        orion_situation_agenda_enabled=False,
        # 2026-08-31, same "no private-home content" call as curiosity/
        # reverie: default ON. Reuses Hub's EXISTING CABINET_SENSORS_PATH/
        # CABINET_SENSORS_B_PATH/CABINET_SENSORS_STALE_AFTER_SEC (already
        # wired for cabinet_sensors_routes.py's own /api/cabinet/sensors/*
        # routes) rather than a second, parallel set of sensor-path keys.
        orion_situation_cabinet_enabled=bool(
            getattr(cfg, "ORION_SITUATION_CABINET_ENABLED", True)
        ),
        orion_situation_cabinet_ttl_seconds=int(
            getattr(cfg, "ORION_SITUATION_CABINET_TTL_SECONDS", 30)
        ),
        # Plain getattr defaults, no `or` fallback (review finding,
        # 2026-08-31: `x or DEFAULT` silently discards an explicit "" (an
        # operator's deliberate way to disable the sensor-file read, same
        # meaning `_fetch_cabinet_context`'s own "unconfigured" state
        # already gives an empty path) or 0.0 -- see
        # feedback_or_default_silently_eats_a_configured_zero.md).
        orion_situation_cabinet_sensors_path=str(
            getattr(cfg, "CABINET_SENSORS_PATH", "/run/orion-sensors/latest.json")
        ),
        orion_situation_cabinet_sensors_b_path=str(getattr(cfg, "CABINET_SENSORS_B_PATH", "")),
        orion_situation_cabinet_stale_after_sec=float(
            getattr(cfg, "CABINET_SENSORS_STALE_AFTER_SEC", 10.0)
        ),
        # Cabinet mic: Hub's EXISTING ambient-audio keys (already used by
        # cabinet_ambient_routes.py), same no-new-keys reuse as the sensors.
        orion_situation_ambient_audio_path=str(
            getattr(cfg, "AMBIENT_AUDIO_PATH", "/run/orion-audio/latest.json")
        ),
        orion_situation_ambient_audio_stale_after_sec=float(
            getattr(cfg, "AMBIENT_AUDIO_STALE_AFTER_SEC", 5.0)
        ),
        orion_situation_ambient_audio_history_node=str(
            getattr(cfg, "CABINET_AMBIENT_HISTORY_NODE", "athena")
        ),
        # Office sound meter: Hub's EXISTING office-env keys (already used by
        # office_env_routes.py), no new keys.
        orion_situation_office_sound_node=str(getattr(cfg, "OFFICE_ENV_NODE", "pan-1")),
        orion_situation_office_sound_stale_after_sec=float(
            getattr(cfg, "OFFICE_ENV_STALE_AFTER_SEC", 90.0)
        ),
        # 2026-10-07: was a literal False. Reads Hub's own
        # ORION_SITUATION_PERCEPTION_* keys (same names and defaults as
        # cortex-exec's) into the SAME shared builder cortex-exec uses --
        # no forked perception path. Default ON per Juniper's standing flag
        # rule; ORION_SITUATION_PERCEPTION_ENABLED=false is the kill switch.
        orion_situation_perception_enabled=bool(
            getattr(cfg, "ORION_SITUATION_PERCEPTION_ENABLED", True)
        ),
        orion_situation_perception_max_age_seconds=int(
            getattr(cfg, "ORION_SITUATION_PERCEPTION_MAX_AGE_SECONDS", 900)
        ),
        orion_situation_perception_stream_id="cam0",
        orion_situation_perception_stream_ids=getattr(
            cfg, "ORION_SITUATION_PERCEPTION_STREAM_IDS", "carbon,cam0"
        ),
        # Plain getattr, no `or` fallback: an explicit "" disables the
        # Street line (settings_from_runtime's own contract).
        orion_situation_street_stream_ids=getattr(
            cfg, "ORION_SITUATION_STREET_STREAM_IDS", "doorbell,walkway,cam0,carbon"
        ),
        orion_situation_identity_ask_cooldown_seconds=1200,
        orion_situation_affect_enabled=bool(getattr(cfg, "ORION_SITUATION_AFFECT_ENABLED", True)),
        orion_situation_affect_max_age_seconds=int(
            getattr(cfg, "ORION_SITUATION_AFFECT_MAX_AGE_SECONDS", 300)
        ),
        # 2026-08-30, Juniper's explicit call: default ON, unlike perception
        # above -- carries no private-home content. Reuses Hub's
        # EXISTING HUB_CURIOSITY_GRAPH_* connection config (already asserted
        # against `orion_worldview` by curiosity_investigation.py) rather
        # than a second, parallel set of graph keys.
        orion_situation_curiosity_enabled=bool(
            getattr(cfg, "ORION_SITUATION_CURIOSITY_ENABLED", True)
        ),
        orion_situation_curiosity_ttl_seconds=int(
            getattr(cfg, "ORION_SITUATION_CURIOSITY_TTL_SECONDS", 180)
        ),
        orion_situation_curiosity_graph_host=str(
            getattr(cfg, "HUB_CURIOSITY_GRAPH_HOST", "") or ""
        ),
        orion_situation_curiosity_graph_port=int(
            getattr(cfg, "HUB_CURIOSITY_GRAPH_PORT", 6380) or 6380
        ),
        orion_situation_curiosity_graph_name=str(
            getattr(cfg, "HUB_CURIOSITY_GRAPH_OWN", "orion_worldview")
        ),
        # 2026-08-30, Juniper's explicit call: default ON. Hub already reads
        # Postgres (POSTGRES_URI) for the reverie cockpit's own routes -- see
        # reverie_reader.py's DSN resolution.
        orion_situation_reverie_enabled=bool(
            getattr(cfg, "ORION_SITUATION_REVERIE_ENABLED", True)
        ),
        orion_situation_reverie_ttl_seconds=int(
            getattr(cfg, "ORION_SITUATION_REVERIE_TTL_SECONDS", 180)
        ),
        orion_situation_runtime_enabled=True,
        orion_situation_runtime_route="chat",
        orion_situation_runtime_ttl_seconds=120,
        orion_situation_runtime_probe_timeout_sec=2.0,
        orion_presence_default_requestor=str(getattr(cfg, "ORION_PRESENCE_DEFAULT_REQUESTOR", "Juniper")),
        orion_presence_persist_allowed=bool(getattr(cfg, "ORION_PRESENCE_PERSIST_ALLOWED", False)),
    )


def _presence_cache_fingerprint(ctx: dict[str, Any], cfg: SituationSettings) -> str:
    """Fingerprint of the presence-relevant fields that should bust the
    situation cache when they meaningfully change.

    MUST be idempotent under executor.py's own `ctx["presence_context"] =
    situation_brief.get("presence")` self-mutation (executor.py
    ~3029, `call_step_services`), which round-trips this function's OWN
    prior *output* back in as if it were fresh caller *input* on the
    second+ service iteration of the same step within one turn. That means
    every default this function applies has to match `_presence_from_ctx`'s
    defaults byte-for-byte -- fingerprint(raw_caller_input) must equal
    fingerprint(that_same_input_after_one_round_trip_through_the_defaults),
    or a same-turn re-entry within the cache's own TTL window "changes"
    fingerprint purely because a None got filled in with its default value,
    never actually hitting the cache. Confirmed live: an earlier version of
    this function used `raw.get(...)` with no defaulting (or a defaulting
    scheme that didn't match `_presence_from_ctx`), so requestor and
    privacy_mode alone differed enough to bust the cache on literally every
    call within a turn. Consequence when the cache never hits:
    _build_conversation_phase runs again, reads back the
    last_user_turn_at the FIRST call in this turn just wrote to Redis (now
    == "a moment ago"), computes delta_user≈0, and silently reclassifies a
    genuine long_gap/stale_thread as same_breath mid-turn -- exactly the
    kind of masking this whole patch exists to prevent. submitted_at/
    expires_at are excluded entirely rather than defaulted-and-matched:
    they carry microsecond precision and no real caller ever sets them on
    genuine input, so there is no meaningful signal to preserve there.
    """
    # Same normalizer as _presence_from_ctx, so the two agree by construction.
    presence = normalize_presence_context(ctx.get("presence_context"), default_requestor=cfg.default_requestor)
    fingerprint = {
        "audience_mode": presence["audience_mode"],
        "companions": [
            {k: c[k] for k in ("display_name", "relationship", "role", "age_band", "context_note")}
            for c in presence["companions"]
        ],
        "requestor": {
            "display_name": presence["requestor"]["display_name"],
            "relationship_to_orion": presence["requestor"]["relationship_to_orion"],
        },
        "privacy_mode": presence["privacy_mode"],
    }
    return json.dumps(fingerprint, sort_keys=True, separators=(",", ":"))


def _situation_cache_key(ctx: dict[str, Any], cfg: SituationSettings) -> str:
    session_key = str(ctx.get("session_id") or "global")
    # input_modality is part of the key, not just part of the brief.
    #
    # The brief is cached per session for ttl_seconds (300 default), so
    # without this a spoken turn's cached brief is replayed for the next
    # turn even if that one was TYPED -- and the prompt would tell Orion
    # "Juniper SPOKE this turn aloud ... read through the transcription
    # artifacts" about a sentence she typed. The reverse order suppresses
    # the line on a genuinely spoken turn.
    #
    # This was invisible before 2026-08-26 because the value was a
    # constant "typed" on every unified turn (nothing ever supplied
    # surface_context), so the key never needed to distinguish it. Making
    # the field observable is what made the key wrong -- a real review
    # finding, not a hypothetical.
    # The surface is in the brief too: the Hub chat and the Embodiment panel share one session.
    where = _build_surface_context(ctx)
    key = f"{session_key}:{where.surface}:{where.input_modality}:{_presence_cache_fingerprint(ctx, cfg)}"
    # The GPU pool placement is per turn (one turn holds agent, the next agent-gpu2), so a
    # cached brief must never carry another turn's "you are running on" line.
    placement = _gpu_placement_from_ctx(ctx)
    if placement is not None:
        key = (f"{key}:gpu={placement.get('role')}|{placement.get('model')}|{placement.get('profile')}"
               f"|{placement.get('status')}")
    elif _harness_owns_runtime_line(ctx):
        key = f"{key}:runtime=harness"
    if ctx.get("leave_names_out"):      # a game turn never gets a cached brief that holds names
        key = f"{key}:no_names"
    # A read-only build (an Orion-authored unified turn, e.g. outreach) must
    # not share an entry with the user's own turns: a cache hit skips
    # _build_conversation_phase entirely, so an outreach-built entry would
    # silently swallow the user-turn record of her real reply minutes later.
    return key if _records_user_turn(ctx) else f"{key}:no_user_turn"


def _records_user_turn(ctx: dict[str, Any]) -> bool:
    """Whether building this brief means the user just took a turn.

    Defaults to True -- every legacy cortex-exec chat-verb build is a user
    turn. The Hub unified-turn path sets ``record_user_turn`` explicitly:
    only Juniper's own messages record; turns Orion authors itself
    (endogenous outreach, curiosity, world-pulse reads) still READ the phase
    but must not stamp "Juniper just spoke" -- otherwise an outreach tick
    six hours into her absence makes her reply 30 minutes later read as
    resumed_thread instead of long_gap.
    """
    return ctx.get("record_user_turn", True) is not False


def _phase_stamp_from_cached_brief(brief: Any, ctx: dict[str, Any], now_utc: datetime) -> dict[str, Any]:
    """Re-read the wall clock for a turn served from the situation cache.

    A cache hit skips ``_build_conversation_phase``, so the cached brief's
    phase is the phase of the turn that BUILT the entry, up to ``ttl_seconds``
    (300 s live) ago. Stamping that onto this turn would be wrong in the way
    that matters most for episode boundaries: the morning's first turn reads
    ``next_day``, and Juniper's second message four minutes later would
    inherit ``next_day`` and look like a new conversation.

    The cache key splits user turns from Orion-authored turns, so the last
    user turn is recoverable without another Redis read:
    - a user-turn entry was built by a user turn that wrote
      ``last_user_turn_at = generated_at``;
    - a no-user-turn entry only read the clock, so its own
      ``last_user_turn_at`` is still the last user turn.
    """
    phase = brief.conversation_phase
    if _records_user_turn(ctx):
        last_user = brief.generated_at
    else:
        last_user = phase.last_user_turn_at
    return conversation_phase_stamp(
        classify_conversation_phase(last_user, now_utc, brief.time.timezone),
        source="situation_cache",
    )


def _cached_percept_outlived_gate(brief: Any, cached_age: float, cfg: SituationSettings) -> bool:
    """True when a cached brief's room percept has aged past the staleness
    gate since it was built (review finding, 2026-10-07).

    Without this the effective bound was max_age + ttl: a percept 899 s old
    at build time kept rendering "seen 15 min ago" for another 300 s of cache
    hits, the exact stale-scene-as-current failure the gate exists to stop.
    A miss here just rebuilds, which re-applies the gate fresh.

    Same rule for the cabinet mic (review finding, 2026-10-09): its 5 s
    staleness gate is meaningless if a 300 s brief cache replays "heard just
    now" -- fans can spin up between turns.
    """
    try:
        perception = brief.perception
        if (
            perception.available
            and perception.observation_age_seconds is not None
            and perception.observation_age_seconds + cached_age > cfg.perception_max_age_seconds
        ):
            return True
        # A camera called "live" in a cached brief must still be inside its
        # window, or "newest within the last 15 min" outlives its truth.
        for cam in perception.cameras:
            if (
                cam.status == "live"
                and cam.last_frame_age_seconds is not None
                and cam.last_frame_age_seconds + cached_age > cam.live_window_seconds
            ):
                return True
        # "In view now: Juniper" is rewritten every minute: a cached one may not outlive that minute.
        status = getattr(getattr(brief, "diagnostics", None), "provider_status", None) or {}
        if "perception_who_row" in status and cached_age > _WHO_IS_HERE_CACHE_SEC:
            return True
        cabinet = brief.cabinet
        if (
            cabinet.sound_available
            and cabinet.sound_age_seconds is not None
            and cabinet.sound_age_seconds + cached_age > cfg.ambient_audio_stale_after_sec
        ):
            return True
        # Office sound meter: a cached "it's 45 dBA" must not outlive the
        # meter's own freshness window.
        office = getattr(brief, "office_sound", None)
        return bool(
            office is not None
            and office.available
            and office.age_seconds is not None
            and office.age_seconds + cached_age > cfg.office_sound_stale_after_sec
        )
    except Exception:  # noqa: BLE001 -- a malformed cache entry is just a miss
        return True


async def build_situation_for_ctx(
    ctx: dict[str, Any],
    runtime_settings: Any,
    *,
    phase_stamp_out: dict[str, Any] | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Build (or serve from cache) the situation brief and its prompt fragment.

    ``phase_stamp_out``: optional dict the caller owns. When given, it is filled
    with this turn's conversation-phase stamp (see ``conversation_phase_stamp``),
    correct on both a fresh build and a cache hit. The Hub persists it on the
    chat turn as ``spark_meta.conversation_phase``.
    """
    cfg = settings_from_runtime(runtime_settings)
    if not cfg.enabled:
        return {}, {}
    cache_key = _situation_cache_key(ctx, cfg)
    with _LOCK:
        cached = _SITUATION_CACHE.get(cache_key)
        cached_age = (
            (datetime.now(timezone.utc) - cached[0]).total_seconds() if cached else None
        )
        if (
            cached
            and cached_age is not None
            and cached_age < cfg.ttl_seconds
            and not _cached_percept_outlived_gate(cached[1], cached_age, cfg)
        ):
            if phase_stamp_out is not None:
                try:
                    phase_stamp_out.update(
                        _phase_stamp_from_cached_brief(cached[1], ctx, datetime.now(timezone.utc))
                    )
                except Exception:
                    phase_stamp_out.clear()
            return cached[1].model_dump(mode="json"), cached[2].model_dump(mode="json")

    now = datetime.now(timezone.utc)
    diagnostics = SituationDiagnosticsV1()
    presence = _presence_from_ctx(ctx, cfg, now)
    time_ctx = _build_time_context(cfg, diagnostics)
    phase_ctx = await _build_conversation_phase(ctx, time_ctx, now)
    if phase_stamp_out is not None:
        phase_stamp_out.update(
            conversation_phase_stamp(
                {
                    "phase_change": phase_ctx.phase_change,
                    "delta_user_seconds": phase_ctx.time_since_last_user_turn_seconds,
                    "crossed_day": phase_ctx.crossed_day_boundary,
                },
                source="situation_build",
            )
        )
    place_ctx = _build_place_context(cfg)
    env_ctx = await _build_environment_context(cfg, diagnostics)
    agenda_ctx = AgendaContextV1(available=False, source="stub")
    cabinet_ctx = await _build_cabinet_context(cfg, diagnostics)
    office_sound_ctx = await _build_office_sound_context(cfg, diagnostics)
    # Only a turn Juniper actually took may spend the shared identity-ask
    # cooldown (review finding, 2026-10-07): Hub also builds briefs for turns
    # Orion authors itself (endogenous outreach), and claiming the slot there
    # would open an unprompted message with "is that you?" and burn the ask
    # her next real turn should get.
    perception_ctx = await _build_perception_context(
        cfg, diagnostics, allow_identity_ask=_records_user_turn(ctx), face_names=not ctx.get("leave_names_out")
    )
    affect_ctx = await _build_affect_context(cfg, diagnostics)
    curiosity_ctx = await _build_curiosity_context(cfg, diagnostics)
    reverie_ctx = await _build_reverie_context(cfg, diagnostics)
    runtime_ctx = _runtime_from_gpu_placement(ctx, cfg, diagnostics) or await _build_runtime_context(
        cfg, diagnostics
    )
    surface_ctx = _build_surface_context(ctx)
    affordances = _build_affordances(ctx, presence, phase_ctx, env_ctx, surface_ctx, time_ctx)
    diagnostics.relevance_reasons = [a.kind for a in affordances if a.trigger_relevance == "active"]

    brief = SituationBriefV1(
        generated_at=now,
        ttl_seconds=cfg.ttl_seconds,
        source_summary={
            "weather": env_ctx.source,
            "presence": presence.source,
            "phase": phase_ctx.phase_change,
            "surface": surface_ctx.surface,
            "perception": perception_ctx.source,
            "affect": affect_ctx.source,
            "curiosity": curiosity_ctx.source,
            "reverie": reverie_ctx.source,
            "runtime": runtime_ctx.source,
            "cabinet": cabinet_ctx.source,
            "office_sound": "ok" if office_sound_ctx.available else "unavailable",
        },
        requestor=presence.requestor,
        presence=presence,
        time=time_ctx,
        conversation_phase=phase_ctx,
        place=place_ctx,
        environment=env_ctx,
        agenda=agenda_ctx,
        cabinet=cabinet_ctx,
        office_sound=office_sound_ctx,
        perception=perception_ctx,
        affect=affect_ctx,
        curiosity=curiosity_ctx,
        reverie=reverie_ctx,
        runtime=runtime_ctx,
        surface=surface_ctx,
        affordances=affordances,
        diagnostics=diagnostics,
    )
    fragment = _build_prompt_fragment(brief, cfg.prompt_max_chars)
    _note_cut_face_names(brief, fragment)

    # The identity ask is a ONE-SHOT claim, so it must not be cached (review
    # finding, 2026-08-29). The cooldown is claimed exactly once in Redis, but
    # the brief that carries the resulting caution is cached for ttl_seconds
    # (300 default) and replayed to every subsequent turn that hits the same
    # key -- so a single claim produced the same "is that you?" instruction
    # over and over, and the only thing standing against repetition was the
    # caution's own "do not repeat it again once asked", which is model
    # compliance rather than a gate. What gets cached is the same brief with
    # the ask cleared: this turn asks, later cache hits do not.
    with _LOCK:
        if brief.perception.presence_identity_ask:
            cacheable = brief.model_copy(
                update={
                    "perception": brief.perception.model_copy(
                        update={"presence_identity_ask": None, "presence_identity_uncertain": False}
                    )
                }
            )
            _SITUATION_CACHE[cache_key] = (
                now,
                cacheable,
                _build_prompt_fragment(cacheable, cfg.prompt_max_chars),
            )
        else:
            _SITUATION_CACHE[cache_key] = (now, brief, fragment)
    return brief.model_dump(mode="json"), fragment.model_dump(mode="json")


def _note_cut_face_names(brief: SituationBriefV1, fragment: SituationPromptFragmentV1) -> None:
    """"names=2" counts rows read. When a full brief cut the line, the status says so: it does not prove the names arrived,
    and a name whose entry was cut does not count as told (face_names_told, read by the temporal_self source name_told)."""
    line = brief.perception.face_names
    if line and line not in fragment.compact_text:
        brief.diagnostics.provider_status["perception_face_names"] += " cut"
        told = brief.diagnostics.face_names_told
        brief.diagnostics.face_names_told = told[:arrived(line, [t.person_label for t in told], fragment.compact_text)]


def _presence_from_ctx(ctx: dict[str, Any], cfg: SituationSettings, now: datetime) -> PresenceContextV1:
    # Normalized first: a hand-typed bad value used to raise here and drop the
    # whole situation brief (corr 21c8a610, 2026-10-14). See presence.py.
    presence = normalize_presence_context(ctx.get("presence_context"), default_requestor=cfg.default_requestor)
    presence["persist_to_memory"] = presence["persist_to_memory"] and cfg.presence_persist_allowed
    return PresenceContextV1(**presence, submitted_at=now, expires_at=now + timedelta(hours=4))

def _build_time_context(cfg: SituationSettings, diagnostics: SituationDiagnosticsV1) -> TimeContextV1:
    tz = ZoneInfo(cfg.timezone)
    now_local = datetime.now(tz)
    hour = now_local.hour
    minute = now_local.minute
    tod = _time_of_day_label(hour)
    day_phase = _day_phase_label(hour, minute)
    sunrise = None
    sunset = None
    sun_phase = "unknown"
    season = _season_label(now_local.month)
    return TimeContextV1(
        timezone=cfg.timezone,
        local_datetime=now_local.isoformat(),
        local_date=now_local.strftime("%Y-%m-%d"),
        local_time=now_local.strftime("%H:%M"),
        weekday=now_local.strftime("%A"),
        is_weekend=now_local.weekday() >= 5,
        season_local=season,
        time_of_day_label=tod,
        day_phase=day_phase,
        sun_phase=sun_phase,
        sunrise_local=sunrise,
        sunset_local=sunset,
    )


def _time_of_day_label(hour: int) -> str:
    if hour < 5:
        return "pre_dawn"
    if hour < 8:
        return "early_morning"
    if hour < 10:
        return "mid_morning"
    if hour < 12:
        return "late_morning"
    if hour < 14:
        return "midday"
    if hour < 16:
        return "early_afternoon"
    if hour < 18:
        return "late_afternoon"
    if hour < 21:
        return "evening"
    if hour < 23:
        return "late_evening"
    return "night"


def _day_phase_label(hour: int, minute: int) -> str:
    hm = hour * 60 + minute
    if hm < 300:
        return "pre_dawn"
    if hm < 420:
        return "dawn"
    if hm < 720:
        return "morning"
    if hm < 840:
        return "midday"
    if hm < 1080:
        return "afternoon"
    if hm < 1200:
        return "dusk"
    return "night"


def _season_label(month: int) -> str:
    if month in {12, 1, 2}:
        return "winter"
    if month in {3, 4, 5}:
        return "spring"
    if month in {6, 7, 8}:
        return "summer"
    return "autumn"


def conversation_phase_stamp(
    phase: dict[str, Any], *, source: str
) -> dict[str, Any]:
    """The persisted per-turn form: ``{phase_change, delta_user_seconds, crossed_day, source}``.

    ``source`` says how the stamp was obtained (``situation_build``,
    ``situation_cache``, ``session_state_read``) so a reader can tell a fresh
    clock read from a reconstructed one.
    """
    return {
        "phase_change": str(phase.get("phase_change") or "unknown"),
        "delta_user_seconds": phase.get("delta_user_seconds"),
        "crossed_day": bool(phase.get("crossed_day")),
        "source": source,
    }


async def read_conversation_phase_stamp(
    session_id: str | None,
    *,
    tz_name: str,
    now_utc: datetime | None = None,
) -> dict[str, Any] | None:
    """Read-only wall-clock stamp for a turn that does not build a situation brief.

    Used for turns Juniper did not author through the unified lane: Orion's
    unprompted outreach and legacy-lane workflow commands. Never writes the
    session clock (same rule as ``_records_user_turn``). Returns None when the
    session state cannot be read, so a caller never persists a guessed phase.
    """
    try:
        state = await read_session_turn_state(str(session_id or "global"))
    except Exception:
        return None
    if not getattr(state, "ok", False):
        return None
    now = now_utc or datetime.now(timezone.utc)
    return conversation_phase_stamp(
        classify_conversation_phase(state.last_user_turn_at, now, tz_name),
        source="session_state_read",
    )


async def _build_conversation_phase(ctx: dict[str, Any], time_ctx: TimeContextV1, now_utc: datetime) -> ConversationPhaseContextV1:
    session_id = str(ctx.get("session_id") or "global")
    state = await read_session_turn_state(session_id)
    last_user = state.last_user_turn_at
    last_orion = state.last_orion_turn_at
    clock = classify_conversation_phase(last_user, now_utc, time_ctx.timezone)
    delta_user = clock["delta_user_seconds"]
    phase = clock["phase_change"]
    continuity = clock["continuity_mode"]
    risk = clock["topic_staleness_risk"]
    adjustments = list(clock["response_adjustments"])
    crossed_day = bool(clock["crossed_day"])
    out = ConversationPhaseContextV1(
        last_user_turn_at=last_user,
        last_orion_turn_at=last_orion,
        time_since_last_user_turn_seconds=delta_user,
        time_since_last_orion_turn_seconds=int((now_utc - last_orion).total_seconds()) if last_orion else None,
        crossed_day_boundary=crossed_day,
        phase_change=phase,  # type: ignore[arg-type]
        continuity_mode=continuity,  # type: ignore[arg-type]
        topic_staleness_risk=risk,  # type: ignore[arg-type]
        response_adjustments=adjustments,
    )
    # Read-modify-write: preserve last_orion_turn_at exactly as read above --
    # this call only ever advances the user side of the pair. Skip the write
    # entirely if the read itself failed (state.ok is False): last_orion is
    # None in that case because it's UNKNOWN, not because it's genuinely
    # empty, and writing it back would silently clobber a real value on a
    # field this call never intended to touch. Losing this turn's
    # last_user_turn_at update is an acceptable, strictly-better-than-before
    # degradation -- clobbering last_orion_turn_at would not be. A turn the
    # user did not author (see _records_user_turn) reads but never writes.
    if state.ok and _records_user_turn(ctx):
        await write_session_turn_state(
            session_id,
            last_user_turn_at=now_utc,
            last_orion_turn_at=last_orion,
        )
    return out


async def mark_orion_turn(session_id: str | None) -> None:
    sid = str(session_id or "global")
    state = await read_session_turn_state(sid)
    if not state.ok:
        # Same clobber hazard as _build_conversation_phase above, mirrored:
        # skip the write rather than risk overwriting a real
        # last_user_turn_at with an unknown-vs-empty None.
        return
    # Read-modify-write: preserve last_user_turn_at exactly as read above --
    # this call only ever advances the Orion side of the pair.
    await write_session_turn_state(
        sid,
        last_user_turn_at=state.last_user_turn_at,
        last_orion_turn_at=datetime.now(timezone.utc),
    )


def _build_place_context(cfg: SituationSettings) -> PlaceContextV1:
    return PlaceContextV1(
        coarse_location=cfg.location_label,
        locality=cfg.locality,
        region=cfg.region,
        country=cfg.country,
        home_location=cfg.home_location,
        physical_location=cfg.physical_location,
        timezone=cfg.timezone,
        precision=cfg.location_precision,  # type: ignore[arg-type]
        source="configured_home" if cfg.location_label != "Unknown" else "unknown",
        confidence="medium" if cfg.location_label != "Unknown" else "low",
    )


async def _build_environment_context(cfg: SituationSettings, diagnostics: SituationDiagnosticsV1) -> EnvironmentContextV1:
    if not cfg.weather_enabled:
        diagnostics.provider_status["weather"] = "disabled"
        return EnvironmentContextV1(available=False, source="disabled")
    cache_key = f"{cfg.weather_provider}:{cfg.weather_lat}:{cfg.weather_lon}"
    with _LOCK:
        cached = _WEATHER_CACHE.get(cache_key)
        if cached and (datetime.now(timezone.utc) - cached[0]).total_seconds() < cfg.weather_ttl_seconds:
            return cached[1]
    try:
        # `_fetch_weather` is a plain blocking `urlopen` call -- offloaded to a
        # thread for the same reason `_build_runtime_context` already is:
        # this now runs inside orion-hub's single shared WebSocket event loop
        # (execute_unified_turn awaits build_situation_for_ctx directly), not
        # just cortex-exec's per-turn dispatch, so a cache-miss call here must
        # not stall every other concurrent client's turn.
        env = await asyncio.to_thread(_fetch_weather, cfg)
        with _LOCK:
            _WEATHER_CACHE[cache_key] = (datetime.now(timezone.utc), env)
        diagnostics.provider_status["weather"] = "ok"
        return env
    except Exception as exc:
        diagnostics.provider_status["weather"] = "error"
        diagnostics.provider_errors["weather"] = str(exc)
        return EnvironmentContextV1(available=False, source="error")


def _fetch_weather(cfg: SituationSettings) -> EnvironmentContextV1:
    provider = cfg.weather_provider.lower().strip()
    if provider in {"none", "stub"}:
        return EnvironmentContextV1(available=False, source=provider)
    if provider != "openmeteo" or cfg.weather_lat is None or cfg.weather_lon is None:
        return EnvironmentContextV1(available=False, source="misconfigured")
    payload = openmeteo.forecast(
        cfg.weather_lat, cfg.weather_lon,
        current=("temperature_2m", "apparent_temperature", "weather_code", "wind_speed_10m", "wind_gusts_10m"),
        hourly=("precipitation_probability", "temperature_2m", "wind_speed_10m"),
        forecast_days=2, tz="auto", timeout=4,
    )
    current = payload.get("current") or {}
    hourly = payload.get("hourly") or {}
    # Hourly arrays start at local midnight today, not now -- without this
    # offset "next 6h" read 00:00-05:00 of the current day (seen live
    # 2026-10-27: a 21:00 turn reported the overnight low as its window).
    start = _current_hour_index(hourly.get("time") or [], current.get("time"))
    probs = (hourly.get("precipitation_probability") or [])[start:]
    temps = (hourly.get("temperature_2m") or [])[start:]
    winds = (hourly.get("wind_speed_10m") or [])[start:]
    flag = WeatherPracticalFlagsV1(
        take_umbrella=_window_max(probs, 6) >= cfg.umbrella_prob_threshold,
        take_jacket=(current.get("temperature_2m") or 999) <= cfg.jacket_temp_f_threshold,
        high_wind=(current.get("wind_speed_10m") or 0) >= cfg.high_wind_mph_threshold,
        icy_roads=(_window_min(temps, 6) <= 32 and _window_max(probs, 6) >= 20),
        hot_car_risk=_window_max(temps, 6) >= cfg.hot_car_temp_f_threshold,
        severe_weather=False,
    )
    out = EnvironmentContextV1(
        available=True,
        source="openmeteo",
        confidence="medium",
        source_age_seconds=0,
        current_weather=WeatherCurrentV1(
            temperature_f=_to_float(current.get("temperature_2m")),
            feels_like_f=_to_float(current.get("apparent_temperature")),
            condition=f"code:{current.get('weather_code', 'unknown')}",
            wind_mph=_to_float(current.get("wind_speed_10m")),
            wind_gust_mph=_to_float(current.get("wind_gusts_10m")),
        ),
        forecast_next_2h=WeatherForecastWindowV1(
            window_label="next_2h",
            summary="Near-term conditions",
            precipitation_probability_pct=_window_max(probs, 2),
            wind_max_mph=_to_float(_window_max(winds, 2)),
            temperature_low_f=_to_float(_window_min(temps, 2)),
            temperature_high_f=_to_float(_window_max(temps, 2)),
        ),
        forecast_next_6h=WeatherForecastWindowV1(
            window_label="next_6h",
            summary="Short-range weather window",
            precipitation_probability_pct=_window_max(probs, 6),
            wind_max_mph=_to_float(_window_max(winds, 6)),
            temperature_low_f=_to_float(_window_min(temps, 6)),
            temperature_high_f=_to_float(_window_max(temps, 6)),
        ),
        forecast_next_24h=WeatherForecastWindowV1(
            window_label="next_24h",
            summary="Day weather window",
            precipitation_probability_pct=_window_max(probs, 24),
            wind_max_mph=_to_float(_window_max(winds, 24)),
            temperature_low_f=_to_float(_window_min(temps, 24)),
            temperature_high_f=_to_float(_window_max(temps, 24)),
        ),
        practical_flags=flag,
    )
    return out


def _current_hour_index(times: list[Any], current_time: Any) -> int:
    """Index of the hourly slot containing `current_time` (both local ISO
    strings from the same Open-Meteo response, e.g. "2026-10-26T21:15" vs
    "2026-10-26T21:00"); 0 when either is missing."""
    hour = str(current_time or "")[:13]
    if not hour:
        return 0
    for i, t in enumerate(times):
        if str(t)[:13] >= hour:
            return i
    return 0


def _window_max(values: list[Any], count: int) -> int:
    nums = [_to_float(v) for v in values[:count] if _to_float(v) is not None]
    return int(max(nums)) if nums else 0


def _window_min(values: list[Any], count: int) -> int:
    nums = [_to_float(v) for v in values[:count] if _to_float(v) is not None]
    return int(min(nums)) if nums else 0


def _to_float(value: Any) -> float | None:
    try:
        out = float(value)
    except Exception:
        return None
    if math.isnan(out):
        return None
    return out




def _parse_cabinet_received_at(value: str) -> Optional[datetime]:
    """Same one-line ISO parse `cabinet_sensors_routes.py`'s own
    `_parse_received_at` and `cabinet_snapshot_merge.py`'s own
    `_parse_received_at` already duplicate -- a third small private copy
    here rather than importing either (one is services/-owned, the other is
    a private helper of a module this file already imports the public API
    of)."""
    try:
        dt = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except (TypeError, ValueError):
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def _cabinet_sound_fields(cfg: SituationSettings) -> dict[str, Any]:
    """Cabinet mic loudness for `CabinetContextV1`'s `sound_*` fields, or {}
    when there is no fresh mic reading.

    Live level comes from the host reader's snapshot file (same loader and
    staleness rule orion-biometrics uses). "Usual" comes from the last 24 h
    of stored readings (`cabinet_sound_reader`); if that history is
    unavailable the live level is still reported, just without a band.
    """
    if not cfg.ambient_audio_path:
        return {}
    snap = load_ambient_audio_snapshot(
        cfg.ambient_audio_path, stale_after_sec=cfg.ambient_audio_stale_after_sec
    )
    if snap is None or snap.get("stale"):
        return {}
    received_dt = _parse_cabinet_received_at(snap.get("received_at"))
    rms = float(snap["rms"])
    fields: dict[str, Any] = {
        "sound_available": True,
        "sound_age_seconds": float(percept_age_seconds(received_dt)) if received_dt else None,
        "sound_dbfs": round(pcm16_to_dbfs(rms), 1),
        "sound_peak_dbfs": round(pcm16_to_dbfs(float(snap["peak"])), 1),
    }
    history = fetch_cabinet_sound_history(node=cfg.ambient_audio_history_node)
    if history is None:
        return fields
    level = history.recent_median_rms if history.recent_median_rms is not None else rms
    fields.update(
        sound_usual_low_dbfs=round(pcm16_to_dbfs(history.p10_rms), 1),
        sound_usual_dbfs=round(pcm16_to_dbfs(history.median_rms), 1),
        sound_usual_high_dbfs=round(pcm16_to_dbfs(history.p90_rms), 1),
        sound_recent_dbfs=(
            round(pcm16_to_dbfs(history.recent_median_rms), 1)
            if history.recent_median_rms is not None
            else None
        ),
        # Judged on the last-10-min median when there is one (review finding,
        # 2026-10-09): a single 0.5 s window flips on one clank or word.
        # Compared in raw RMS so rounding can't flip a reading on a band edge.
        sound_vs_usual=(
            "quieter" if level < history.p10_rms else "louder" if level > history.p90_rms else "usual"
        ),
    )
    return fields


def _fetch_cabinet_context(cfg: SituationSettings) -> CabinetContextV1:
    """Nano sensor read plus the cabinet mic. The two sources are
    independent: a stale Nano frame does not hide a fresh mic reading."""
    ctx = _fetch_cabinet_sensor_context(cfg)
    try:
        sound = _cabinet_sound_fields(cfg)
    except Exception as exc:  # noqa: BLE001 -- a mic/DB fault must not take the Nano read with it
        logger.warning("situation_cabinet_sound_failed err=%s", exc)
        sound = {}
    return ctx.model_copy(update=sound) if sound else ctx


def _fetch_cabinet_sensor_context(cfg: SituationSettings) -> CabinetContextV1:
    """Sync read of Orion's own physical cabinet sensors -- called via
    `asyncio.to_thread` below, same reasoning as `_fetch_runtime_context`/
    `_fetch_weather` (blocking file I/O must not run on this module's
    shared event loop).

    Reuses the exact same shared `orion.telemetry.cabinet_sensors` /
    `cabinet_snapshot_merge` helpers `services/orion-hub/scripts/
    cabinet_sensors_routes.py`'s `build_cabinet_sensors_latest` already uses
    for Hub's own `/api/cabinet/sensors/latest` route -- not an import of
    that route module itself (`orion/` is shared code services import FROM,
    never the reverse -- same rule `ReverieContextV1`'s docstring
    documents).
    """
    if not cfg.cabinet_sensors_path:
        # A real, distinct state, same as curiosity's "unconfigured" -- no
        # sensor-file mount known to this process (e.g. cortex-exec has no
        # `/run/orion-sensors` bind today, only Hub does).
        return CabinetContextV1(available=False, source="unconfigured")

    merged = load_merged_cabinet_sensors(
        cfg.cabinet_sensors_path,
        secondary_path=cfg.cabinet_sensors_b_path or None,
        stale_after_sec=cfg.cabinet_stale_after_sec,
    )
    if merged is None:
        return CabinetContextV1(available=False, source="unavailable")

    frame = merged.get("frame")
    received_at = merged.get("received_at")
    stale = bool(merged.get("stale"))
    age_seconds: Optional[float] = None
    if isinstance(received_at, str) and received_at.strip():
        received_dt = _parse_cabinet_received_at(received_at)
        if received_dt is not None:
            age_seconds = float(percept_age_seconds(received_dt))

    if stale or not isinstance(frame, dict):
        return CabinetContextV1(available=False, source="stale", age_seconds=age_seconds)

    measurements = extract_cabinet_measurements(
        {"frame": frame, "received_at": received_at, "stale": stale}
    )
    if not measurements:
        return CabinetContextV1(available=False, source="empty", age_seconds=age_seconds)

    # `_CABINET_TRACKER` is process-persistent by design (module-level
    # singleton) -- the EWMA baseline it maintains is only meaningful if fed
    # every real sample this process reads, not reset per call. Locked
    # (review finding, 2026-08-31): this function runs inside
    # `asyncio.to_thread`, and the tracker's own read-modify-write is not
    # atomic -- see `_CABINET_TRACKER_LOCK`'s own comment.
    with _CABINET_TRACKER_LOCK:
        pressures = compute_cabinet_pressures(measurements, _CABINET_TRACKER)

    device = device_label_from_sources(merged.get("sources"))

    return CabinetContextV1(
        available=True,
        source="cabinet_sensors",
        age_seconds=age_seconds,
        device=device,
        temp_c=measurements.get("cabinet_temp_c"),
        humidity_pct=measurements.get("cabinet_humidity_pct"),
        pressure_hpa=measurements.get("cabinet_pressure_hpa"),
        gas_resistance_ohm=measurements.get("cabinet_gas_resistance_ohm"),
        uv_raw=measurements.get("cabinet_uv_raw"),
        als_raw=measurements.get("cabinet_als_raw"),
        magnetic_ut=measurements.get("cabinet_magnetic_ut"),
        pm1_ug_m3=measurements.get("cabinet_pm1_ug_m3"),
        pm25_ug_m3=measurements.get("cabinet_pm25_ug_m3"),
        pm10_ug_m3=measurements.get("cabinet_pm10_ug_m3"),
        lidar_mm=measurements.get("cabinet_lidar_mm"),
        vibration_g=measurements.get("cabinet_vibration_g"),
        imu_yaw_deg=measurements.get("cabinet_imu_yaw_deg"),
        imu_pitch_deg=measurements.get("cabinet_imu_pitch_deg"),
        imu_roll_deg=measurements.get("cabinet_imu_roll_deg"),
        climate_activity=pressures.get("cabinet_climate_activity"),
        particulate_activity=pressures.get("cabinet_particulate_activity"),
        em_activity=pressures.get("cabinet_em_activity"),
        uv_activity=pressures.get("cabinet_uv_activity"),
        vibration_activity=pressures.get("cabinet_vibration_activity"),
        proximity_activity=pressures.get("cabinet_proximity_activity"),
    )


def _record_cabinet_sound_status(ctx: CabinetContextV1, diagnostics: SituationDiagnosticsV1) -> None:
    diagnostics.provider_status["cabinet_sound"] = (
        "ok" if ctx.sound_usual_dbfs is not None
        else "no_history" if ctx.sound_available
        else "unavailable"
    )


async def time_and_cabinet_text(runtime_settings: Any, *, cabinet: bool) -> str:
    """The Situation block for a turn somebody other than Juniper hears (orion/common_ground): date and time, and for people
    Orion knows the air in the cabinet Orion's machines stand in. Its own small build: nothing about home, weather, who is home,
    the cameras or the sound in the rooms, and nothing read from or written to the session's cache."""
    cfg = settings_from_runtime(runtime_settings)
    now = _build_time_context(cfg, SituationDiagnosticsV1())
    lines = [f"Situation: it is {now.weekday} {now.local_date}, {now.local_time} ({now.time_of_day_label})."]
    if cabinet:
        air = await _build_cabinet_context(cfg, SituationDiagnosticsV1())
        measured = [text.format(value) for value, text in (
            (air.temp_c, "{:.1f} °C"), (air.humidity_pct, "{:.0f} % humidity")) if value is not None]
        if air.available and measured:
            lines.append(f"The cabinet your machines stand in: {', '.join(measured)}.")
    return "\n".join(lines)


async def _build_cabinet_context(
    cfg: SituationSettings, diagnostics: SituationDiagnosticsV1
) -> CabinetContextV1:
    """Orion's own physical cabinet sensors -- the real read the old lab
    stub (removed 2026-10-27) was a stand-in for.

    Fail-open like every other provider here -- a missing/unreadable
    snapshot file, a stale frame, or an empty measurement set all yield
    `available=False`, never a guessed reading.
    """
    if not cfg.cabinet_enabled:
        diagnostics.provider_status["cabinet"] = "disabled"
        return CabinetContextV1(available=False, source="disabled")

    cache_key = (
        f"{cfg.cabinet_sensors_path}:{cfg.cabinet_sensors_b_path}:"
        f"{cfg.ambient_audio_path}:{cfg.ambient_audio_history_node}"
    )
    with _LOCK:
        cached = _CABINET_CACHE.get(cache_key)
        if cached and (datetime.now(timezone.utc) - cached[0]).total_seconds() < cfg.cabinet_ttl_seconds:
            _record_cabinet_sound_status(cached[1], diagnostics)
            return cached[1]
    try:
        ctx = await asyncio.to_thread(_fetch_cabinet_context, cfg)
    except Exception as exc:  # noqa: BLE001 -- provider contract is fail-open
        diagnostics.provider_status["cabinet"] = "error"
        diagnostics.provider_errors["cabinet"] = str(exc)
        return CabinetContextV1(available=False, source="error")
    with _LOCK:
        _CABINET_CACHE[cache_key] = (datetime.now(timezone.utc), ctx)
    diagnostics.provider_status["cabinet"] = "ok" if ctx.available else ctx.source
    _record_cabinet_sound_status(ctx, diagnostics)
    return ctx


def _fetch_office_sound_context(cfg: SituationSettings) -> OfficeSoundContextV1:
    """Office sound meter level (dBA) and how it compares with the office's
    last 24 h. Unavailable when the newest reading is older than
    `office_sound_stale_after_sec`: an old number is history, not "now"."""
    reading = fetch_office_sound(node=cfg.office_sound_node)
    if reading is None:
        return OfficeSoundContextV1()
    age = float(percept_age_seconds(reading.received_at))
    if age > cfg.office_sound_stale_after_sec:
        return OfficeSoundContextV1()
    ctx = OfficeSoundContextV1(
        available=True,
        age_seconds=age,
        dba=round(reading.dba, 1),
        recent_dba=(
            round(reading.recent_median_dba, 1) if reading.recent_median_dba is not None else None
        ),
    )
    if reading.median_dba is None:
        return ctx
    # Judged on the last-10-min median when there is one, like the cabinet
    # mic: one door slam should not flip "louder than usual".
    level = reading.recent_median_dba if reading.recent_median_dba is not None else reading.dba
    return ctx.model_copy(
        update={
            "usual_low_dba": round(reading.p10_dba, 1),
            "usual_dba": round(reading.median_dba, 1),
            "usual_high_dba": round(reading.p90_dba, 1),
            "vs_usual": (
                "quieter" if level < reading.p10_dba
                else "louder" if level > reading.p90_dba
                else "usual"
            ),
        }
    )


async def _build_office_sound_context(
    cfg: SituationSettings, diagnostics: SituationDiagnosticsV1
) -> OfficeSoundContextV1:
    """Fail-open: an unset node, a DB fault, or a stale meter all yield
    available=False, never a guessed level. No provider cache: one indexed
    query, and the brief cache already gates on the reading's age."""
    if not cfg.office_sound_node:
        diagnostics.provider_status["office_sound"] = "disabled"
        return OfficeSoundContextV1()
    try:
        ctx = await asyncio.to_thread(_fetch_office_sound_context, cfg)
    except Exception as exc:  # noqa: BLE001 -- provider contract is fail-open
        diagnostics.provider_status["office_sound"] = "error"
        diagnostics.provider_errors["office_sound"] = str(exc)
        return OfficeSoundContextV1()
    diagnostics.provider_status["office_sound"] = (
        "ok" if ctx.usual_dba is not None else "no_history" if ctx.available else "unavailable"
    )
    return ctx


async def _fetch_runtime_context(cfg: SituationSettings) -> RuntimeContextV1:
    """What model a call on `cfg.runtime_route` would land on right now, from GPU pool state.

    GPU pool stage 6.3: this used to read orion-llm-gateway's GET /routes, a compatibility view
    the gateway generated from pool state anyway and which stage 6.5 deletes. It now asks the
    pool directly (`orion.situational.runtime_route_view`: one `orion:gpu_pool:state` RPC with
    the pool's config) and builds the same per-route view (`orion.gpu_pool.route_view`). Raises
    when the pool cannot be asked or the route is not in its config, so the caller's except
    degrades to unavailable (and does not cache it) rather than stating a guessed model.
    """
    from orion.gpu_pool.route_view import SOURCE_UNAVAILABLE, route_entry
    from orion.situational.runtime_route_view import read_route_view

    view = await read_route_view(timeout_sec=cfg.runtime_probe_timeout_sec)
    if view.get("source") == SOURCE_UNAVAILABLE:
        raise ValueError("gpu pool state unavailable")
    entry = route_entry(view, cfg.runtime_route)
    if entry is None:
        raise ValueError(f"route {cfg.runtime_route!r} not in the GPU pool's routes")
    model_id = entry.get("model")
    return RuntimeContextV1(
        available=bool(entry.get("status") == "up" and isinstance(model_id, str) and model_id.strip()),
        route=cfg.runtime_route,
        model_id=model_id if isinstance(model_id, str) and model_id.strip() else None,
        served_by=entry.get("served_by"),
        backend=entry.get("backend"),
        source="gpu_pool",
    )


def _gpu_placement_from_ctx(ctx: dict[str, Any]) -> Optional[dict[str, Any]]:
    """``ctx["gpu_placement"]``: ``{"role", "model", "profile"}`` for a turn that holds a GPU pool
    lease (orion.gpu_pool.placement.ServingPlacement, filled by the caller, e.g. orion-hub's
    unified turn from the durable run's GpuLeaseRefV1). None when absent or malformed."""
    raw = ctx.get("gpu_placement")
    if not isinstance(raw, dict):
        return None
    role = str(raw.get("role") or "").strip()
    if not role:
        return None
    model = str(raw.get("model") or "").strip() or None
    profile = str(raw.get("profile") or "").strip() or None
    status = str(raw.get("status") or "").strip() or None
    return {"role": role, "model": model, "profile": profile, "status": status}


def _harness_owns_runtime_line(ctx: dict[str, Any]) -> bool:
    """``ctx["runtime_line_owner"] == "harness"``: the caller's prompt (orion-hub's unified turn
    -> harness prefix) already states the default model of the route the motor really uses."""
    return ctx.get("runtime_line_owner") == "harness"


def _runtime_from_gpu_placement(
    ctx: dict[str, Any], cfg: SituationSettings, diagnostics: SituationDiagnosticsV1
) -> Optional[RuntimeContextV1]:
    """The model this turn runs on, from the lease it holds -- not the gateway's route table.

    Under the GPU pool a route's default worker is not necessarily where a call runs (an agent
    call can be served by agent-gpu2 or chat), so ``_fetch_runtime_context``'s route answer is
    only a default. When the caller knows the turn's granted role, that is the fact; no network
    read happens here (the caller resolved role -> discovered profile). Spec:
    docs/superpowers/specs/2026-09-24-gpu-pool-design.md, reader impacts item 5."""
    if not cfg.runtime_enabled:
        return None
    placement = _gpu_placement_from_ctx(ctx)
    if placement is None:
        if _harness_owns_runtime_line(ctx):
            diagnostics.provider_status["runtime"] = "harness"
            return RuntimeContextV1(available=False, route=cfg.runtime_route, placement="harness",
                                    source="harness_prompt")
        return None
    diagnostics.provider_status["runtime"] = "ok" if placement["model"] else "unavailable"
    from orion.llm.resource_lease import GPU_LEASE_ROUTE

    return RuntimeContextV1(
        available=bool(placement["model"]),
        route=GPU_LEASE_ROUTE,
        model_id=placement["model"],
        placement="lease",
        granted_role=placement["role"],
        profile_name=placement["profile"],
        role_status=placement["status"],
        source="gpu_pool_lease",
    )


async def _build_runtime_context(cfg: SituationSettings, diagnostics: SituationDiagnosticsV1) -> RuntimeContextV1:
    if not cfg.runtime_enabled:
        diagnostics.provider_status["runtime"] = "disabled"
        return RuntimeContextV1(available=False, route=cfg.runtime_route, source="disabled")
    cache_key = cfg.runtime_route
    with _LOCK:
        cached = _RUNTIME_CACHE.get(cache_key)
        if cached and (datetime.now(timezone.utc) - cached[0]).total_seconds() < cfg.runtime_ttl_seconds:
            return cached[1]
    try:
        # An async bus RPC (bounded by `runtime_probe_timeout_sec`), so a cache miss never blocks
        # the shared event loop orion-hub's `execute_unified_turn` runs every client's turn on.
        runtime_ctx = await _fetch_runtime_context(cfg)
        with _LOCK:
            _RUNTIME_CACHE[cache_key] = (datetime.now(timezone.utc), runtime_ctx)
        diagnostics.provider_status["runtime"] = "ok" if runtime_ctx.available else "unavailable"
        return runtime_ctx
    except Exception as exc:
        diagnostics.provider_status["runtime"] = "error"
        diagnostics.provider_errors["runtime"] = str(exc)
        return RuntimeContextV1(available=False, route=cfg.runtime_route, source="error")


@dataclass
class _PresenceReading:
    """Resolved presence for this turn, plus the identity-ask decision."""

    stream_id: Optional[str] = None
    presence: Optional[dict[str, Any]] = None
    identity_uncertain: bool = False
    identity_ask: Optional[str] = None
    # Whether the resolved row is recent enough to describe the present.
    # fetch_presence_resolved's tier-3 fallback returns the last known row at
    # ANY age, so this is the only thing standing between a frozen row and
    # prose asserting "someone has been in view for 27 minutes" as current.
    row_fresh: bool = False
    # The visit going on at that camera, with who and on what ground (orion/vision/room_visit.py).
    # Only set beside a fresh present/recent row.
    visit: Optional[RoomVisit] = None


async def _resolve_presence_and_identity_ask(
    cfg: SituationSettings,
    diagnostics: SituationDiagnosticsV1,
    *,
    allow_identity_ask: bool = True,
) -> _PresenceReading:
    """Which camera speaks for "where is Juniper", and should Orion ask who
    this is.

    Deliberately computed BEFORE, and independently of, the percept staleness
    gate below (2026-08-29). It used to live inside the `available=True`
    branch, which made the whole feature unreachable in exactly the case
    Juniper reported it failing: close the laptop lid and the camera stops
    producing percepts, so the gate returns `source="stale"` early and the
    identity block never runs. "I cannot see anything" is the single
    strongest reason to ask who is there, and it was the one path that
    structurally could not.

    The ask decision, first match wins:

    * the read itself failed          -> no ask at all
    * fresh row, identity confirmed   -> stay silent, this is Juniper
    * the visit's faces fit Juniper's labelled pictures (or an album match, or a name Juniper gave)
      -> stay silent: the brief already says "Juniper (from the face)". "(probably)" does not count, nor
      does a face that barely leads the next person (room_visit.CLEAR_LEAD),
      and only the visit's own faces outweigh a live "this face is unmatched"
    * fresh row, identity_uncertain   -> `"unmatched_face"`
    * fresh row, someone present      -> `"identity_unread"`
    * anything else                   -> `"no_visual_confirmation"`

    **`identity_unread` exists because the two-reason version told a lie**
    (review finding, 2026-08-29). `no_visual_confirmation` was the catch-all,
    and its prompt text said "your camera is closed, off, or showing an empty
    frame". But a live camera with a person in frame and no identity reading
    lands there routinely -- `identity_confidence_from_artifact` returns None
    when no face is detected in the sampled frame, and deliberately returns
    None when the gallery is unenrolled. The brief would then carry "Someone
    has been in view for 15 minutes" and "your camera is closed" at the same
    time. Orion must never be handed a description that contradicts the rest
    of its own situation brief.

    Nothing here asserts a physical camera state any more. Orion knows what
    it has READ, not why -- "no current visual read" is true whether the lid
    is shut, the writer stalled, or the vision stack is down. Confirmed
    necessary the same day: `substrate_embodied_presence` sat frozen for 11+
    minutes while the frame router was healthily dispatching 283 frames, with
    no error logged anywhere. A patch that concluded "the camera is off" from
    that would have been confidently wrong.

    `confirmed` also accepts a named `subject`, which the CURRENTLY DEPLOYED
    vision-window build already writes on a probable/possible match. Without
    that fallback this feature would be inert-and-wrong between deploying
    cortex-exec and deploying vision-window: `identity_confirmed` would be
    absent, every read would look unconfirmed, and Orion would open
    conversations doubting Juniper even while looking straight at her.

    Fail-open like every other provider here: any failure yields no ask.
    """
    stream_ids = cfg.perception_stream_ids or [cfg.perception_stream_id]
    try:
        resolution = await asyncio.to_thread(
            fetch_presence_resolved,
            stream_ids,
            max_age_seconds=cfg.identity_ask_max_presence_age_seconds,
        )
    except Exception as exc:  # noqa: BLE001 -- provider contract is fail-open
        diagnostics.provider_status["perception_presence"] = "error"
        diagnostics.provider_errors["perception_presence"] = str(exc)
        return _PresenceReading()

    stream_id, presence = resolution.stream_id, resolution.presence
    if not resolution.read_ok:
        # The read never happened (database error, or no DSN configured).
        # Absence of data is NOT evidence that Orion cannot see -- saying so
        # would launder an infrastructure fault into a claim about the room.
        diagnostics.provider_status["perception_presence"] = "unread"
        return _PresenceReading(stream_id=stream_id, presence=presence, row_fresh=False)

    age = presence_row_age_seconds(presence)
    fresh = age is not None and age <= cfg.identity_ask_max_presence_age_seconds

    identity_uncertain = bool(fresh and presence and presence.get("identity_uncertain"))
    subject = str((presence or {}).get("subject") or "").strip().lower()
    named_subject = bool(fresh and subject and subject not in ("unknown", "none"))
    confirmed = bool(fresh and presence and presence.get("identity_confirmed")) or named_subject
    someone_present = bool(fresh and presence and presence.get("state") == "present")
    visit = None
    if fresh and presence and presence.get("state") in ("present", "recent"):
        visits = await asyncio.to_thread(fetch_room_visits)
        visit = (visits or {}).get(str(stream_id))
        # "unread" (no grant, no table), "no_fresh_row" (the visit's first minutes) and "writer_silent" (somebody
        # has been there longer than a row may be old, so the writer stopped) all leave the line at "Someone".
        if visit is not None:
            who = visit.basis or "unknown_person"
            # Hub keeps each turn's brief (cockpit_turn_sighting): which row, of which minute, the words came from.
            diagnostics.provider_status["perception_who_row"] = visit.ref
            diagnostics.provider_status["perception_who_people"] = "several" if visit.several else "one"
            if visit.reading:   # and how near a tie it was: the row itself is rewritten a minute later
                diagnostics.provider_status["perception_who_face"] = visit.reading
            if visit.face_fit:
                diagnostics.provider_status["perception_face_fit"] = visit.face_fit
        elif visits is None:
            who = "unread"
        elif float(presence.get("since_sec") or 0.0) > VISIT_FRESH.total_seconds():
            who = "writer_silent"
            logger.warning("situation_room_visit_writer_silent stream=%s present_sec=%s", stream_id, presence.get("since_sec"))
        else:
            who = "no_fresh_row"
        diagnostics.provider_status["perception_who"] = who

    if confirmed or (someone_present and visit is not None and visit.seen and not visit.several and not visit.near_tie
                     and ((visit.basis == "face" and not visit.held) or not identity_uncertain)):
        reason = None
    elif identity_uncertain:
        reason = "unmatched_face"
    elif someone_present:
        reason = "identity_unread"
    else:
        reason = "no_visual_confirmation"

    identity_ask = None
    if reason is not None and allow_identity_ask:
        ttl = (
            cfg.identity_ask_cooldown_seconds
            if reason in ("unmatched_face", "identity_unread")
            else cfg.identity_ask_unconfirmed_cooldown_seconds
        )
        # `no_visual_confirmation` is keyed on a CONSTANT, not the resolved
        # stream (review finding, 2026-08-29). The other two reasons are
        # genuinely per-camera facts -- this face, at this camera, did not
        # match. "I have no confirmed read of anyone anywhere" is a single
        # global condition, and keying it per stream meant the resolved
        # stream flipping between carbon and cam0 handed out a fresh 6h slot
        # each time it moved. Two cameras bought two asks; a third would have
        # silently raised the ceiling again.
        key_scope = (
            "_global" if reason == "no_visual_confirmation" else (stream_id or stream_ids[0])
        )
        #
        # No try/except: try_claim_identity_ask is itself documented "never
        # raises" (fail-open internally, logging a warning instead) --
        # double-wrapping an already-fail-open callee is ceremony this file
        # doesn't otherwise carry, not extra safety. The claim is a SINGLE
        # atomic call (review finding, 2026-08-26: a separate check-then-set
        # let two concurrent cortex-exec replicas both read "not in cooldown"
        # and both ask).
        # Both per-camera reasons ask the same "is that you?" and a sitting flips between them from turn to turn (a
        # face that fits, then only "(probably)"; a live check that comes and goes). One slot, or it is asked twice.
        slot = reason if reason == "no_visual_confirmation" else "unmatched_face"
        if await try_claim_identity_ask(key_scope, reason=slot, ttl_seconds=ttl):
            identity_ask = reason

    # Kept with the turn (cockpit_turn_sighting), so which reason drove an ask can be counted afterwards.
    diagnostics.provider_status["perception_identity_ask"] = (
        "none" if reason is None else f"{reason}:{'asked' if identity_ask else 'held_back'}")

    return _PresenceReading(
        stream_id=stream_id,
        presence=presence,
        row_fresh=fresh,
        # Mirrors the pre-2026-08-29 meaning exactly: the unmatched-face
        # observation, gated by ITS cooldown. Kept so the existing structured
        # consumer of this boolean reads the same thing it always did.
        identity_uncertain=(identity_ask == "unmatched_face"),
        identity_ask=identity_ask,
        visit=visit,
    )


async def _build_street_fields(
    cfg: SituationSettings,
    diagnostics: SituationDiagnosticsV1,
    first_frames: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """`street_summary`/`street_stream_id` for PerceptionContextV1, or {}.

    Walkway spec ideas 5 and 9. Every configured stream that has anything to
    say gets its own framed part, in config order (2026-10-17: the doorbell
    joined the walkway; first-stream-wins hid a visitor at the door behind a
    busy street). The default order is `doorbell,walkway`: the doorbell
    speaks only right after a visit, and consumers cut the joined text at a
    fixed length (chat_stance `_compact`, 520), so the rarer line goes first.
    `street_stream_id` is the first stream that spoke. Fail-open: a failed
    read is a missing part, recorded in diagnostics, never an error, and
    never stops the other cameras' reads.

    Each part opens with what the camera IS (2026-10-15, live turn
    caa3eb4d): "Your outdoor camera (walkway, since 2026-10-14), looking over
    the community walkway, the street and our patio: ...". Without it Orion
    read the street line as one more sensor readout, not as their own eye
    outside. `first_frames` maps stream -> first frame time (camera_eyes).
    """
    parts: list[str] = []
    first_stream: str | None = None
    errored = False
    for stream_id in cfg.street_stream_ids:
        try:
            street = await asyncio.to_thread(
                fetch_street_summary, stream_id, tz_name=cfg.timezone
            )
        except Exception as exc:  # noqa: BLE001 -- provider contract is fail-open
            diagnostics.provider_status["perception_street"] = "error"
            diagnostics.provider_errors["perception_street"] = str(exc)
            errored = True
            continue
        if not street.read_ok:
            if not errored:
                diagnostics.provider_status["perception_street"] = "unread"
            continue
        if not street.lines:
            if not errored:
                diagnostics.provider_status["perception_street"] = "quiet"
            continue
        framing = street_framing(
            describe_camera(stream_id),
            (first_frames or {}).get(stream_id),
            _tz_or_utc(cfg.timezone),
        )
        parts.append(f"{framing}: " + " ".join(street.lines))
        first_stream = first_stream or stream_id
    if not parts:
        return {}
    if not errored:
        diagnostics.provider_status["perception_street"] = "ok"
    return {"street_summary": " ".join(parts), "street_stream_id": first_stream}


async def _build_perception_context(
    cfg: SituationSettings,
    diagnostics: SituationDiagnosticsV1,
    *,
    allow_identity_ask: bool = True,
    face_names: bool = True,
) -> PerceptionContextV1:
    """Room percept (below) plus the street summary, which is a different
    camera and so rides on every return path of the room read, stale or not."""
    room = await _build_room_perception_context(
        cfg, diagnostics, allow_identity_ask=allow_identity_ask
    )
    if not cfg.perception_enabled:
        return room
    cameras, first_frames = await _build_camera_senses(cfg, diagnostics)
    update: dict[str, Any] = {"cameras": cameras} if cameras else {}
    if cfg.street_stream_ids:
        update.update(await _build_street_fields(cfg, diagnostics, first_frames))
    named = await asyncio.to_thread(_read_face_names, cfg) if face_names else FaceNames(status="left out")
    diagnostics.provider_status["perception_face_names"] = named.status
    if named.lines:
        update["face_names"] = " ".join(named.lines)
        diagnostics.face_names_told = [FaceNameToldV1(**row) for row in named.told]
    return room.model_copy(update=update) if update else room


def _read_face_names(cfg: SituationSettings) -> FaceNames:
    from .perception_reader import _get_engine

    return fetch_face_names(_get_engine(), now=datetime.now(timezone.utc), tz=_tz_or_utc(cfg.timezone))


def _tz_or_utc(name: str):
    try:
        return ZoneInfo(name)
    except Exception:  # noqa: BLE001
        return timezone.utc


def clear_situation_cache() -> None:
    """The next turn builds a fresh brief. For a change Orion should not read minutes late (Hub's camera button)."""
    with _LOCK:
        _SITUATION_CACHE.clear()


async def _build_camera_senses(
    cfg: SituationSettings, diagnostics: SituationDiagnosticsV1
) -> tuple[list[CameraSenseV1], dict[str, Any]]:
    """Every configured camera (room, then street) as Orion's own sense.

    Live state per stream from `camera_eyes.fetch_camera_eyes`; "live" uses
    the same staleness gate as the room percept. Returns the senses and a
    stream -> first-frame map for the street line's "since" date. Fail-open:
    an unread database is no line (diagnostics say so), never "all dark".
    """
    streams = list(dict.fromkeys([*cfg.perception_stream_ids, *cfg.street_stream_ids]))
    if not streams:
        return [], {}
    now = datetime.now(timezone.utc)
    try:
        # One overall deadline: each statement has its own 1.5 s timeout and
        # there are up to ~8, so a connected-but-slow database could otherwise
        # hold an uncached chat turn ~12 s (review finding, 2026-10-15).
        eyes = await asyncio.wait_for(
            asyncio.to_thread(
                fetch_camera_eyes,
                streams,
                people_range_for=cfg.street_stream_ids,
                tz_name=cfg.timezone,
                now=now,
            ),
            timeout=CAMERA_EYES_DEADLINE_SEC,
        )
    except asyncio.TimeoutError:
        diagnostics.provider_status["perception_cameras"] = "timeout"
        return [], {}
    except Exception as exc:  # noqa: BLE001 -- provider contract is fail-open
        diagnostics.provider_status["perception_cameras"] = "error"
        diagnostics.provider_errors["perception_cameras"] = str(exc)
        return [], {}
    if eyes is None:
        diagnostics.provider_status["perception_cameras"] = "unread"
        return [], {}
    diagnostics.provider_status["perception_cameras"] = "ok"
    senses = build_senses(
        eyes,
        now=now,
        tz=_tz_or_utc(cfg.timezone),
        live_max_age_seconds=cfg.perception_max_age_seconds,
    )
    return senses, {e.stream_id: e.first_frame_at for e in eyes}


async def _build_room_perception_context(
    cfg: SituationSettings,
    diagnostics: SituationDiagnosticsV1,
    *,
    allow_identity_ask: bool = True,
) -> PerceptionContextV1:
    """Most recent camera percept, gated hard on age.

    The staleness gate is the point, not a safety rail bolted on: a percept from
    two hours ago rendered as a current observation is a confabulation with a
    real referent, which is worse than saying nothing. Past the threshold this
    returns `available=False` and the prompt line becomes an explicit "haven't
    seen anything recently".

    Fail-open like every other provider here -- a database problem yields no
    percept, never an exception into turn assembly.

    `async` since 2026-08-26: the identity-uncertain cooldown check below is
    a Redis round-trip (`identity_ask_cooldown.py`). Since 2026-10-07 the
    percept SQL read is awaited via `asyncio.to_thread` too, so no
    synchronous database call runs on the caller's event loop (Hub's).
    """
    if not cfg.perception_enabled:
        diagnostics.provider_status["perception"] = "disabled"
        return PerceptionContextV1(available=False, source="disabled")

    # Resolved first so every return path below carries it -- see
    # _resolve_presence_and_identity_ask's docstring for why this must not
    # live inside the available=True branch.
    reading = await _resolve_presence_and_identity_ask(
        cfg, diagnostics, allow_identity_ask=allow_identity_ask
    )

    try:
        # Off the event loop (2026-10-07): this is a synchronous SQLAlchemy
        # read, and Hub's chat event loop now runs it too. A slow or
        # unreachable database must stall a worker thread, not every Hub
        # websocket. The presence and street reads already do this.
        percept = await asyncio.to_thread(
            fetch_latest_percept,
            stream_ids=cfg.perception_stream_ids or [cfg.perception_stream_id],
            fresh_sec=cfg.perception_max_age_seconds,
        )
    except Exception as exc:  # noqa: BLE001 -- provider contract is fail-open
        diagnostics.provider_status["perception"] = "error"
        diagnostics.provider_errors["perception"] = str(exc)
        return PerceptionContextV1(
            available=False,
            source="error",
            presence_identity_uncertain=reading.identity_uncertain,
            presence_identity_ask=reading.identity_ask,
        )

    # Someone is there: what they are doing says more than "A person wearing clothing is observed". A named
    # scene (grounded, a room question of Orion's own) still goes first.
    state = (reading.presence or {}).get("state") if reading.row_fresh else None
    if state in ("present", "recent") and reading.stream_id and not (percept or {}).get("named_scene"):
        within = float(cfg.perception_max_age_seconds)
        if reading.visit is not None and reading.visit.started_at is not None:
            # From the same minutes as the name beside it, and never of whoever was there before this visit.
            within = min(within, LOOK.total_seconds(),
                         (datetime.now(timezone.utc) - reading.visit.started_at).total_seconds() + 60.0)
        percept = await asyncio.to_thread(
            fetch_newest_caption, reading.stream_id, fresh_sec=within
        ) or percept

    if not percept or not percept.get("scene_summary"):
        diagnostics.provider_status["perception"] = "empty"
        return PerceptionContextV1(
            available=False,
            source="unavailable",
            presence_identity_uncertain=reading.identity_uncertain,
            presence_identity_ask=reading.identity_ask,
        )

    age = percept_age_seconds(percept.get("observed_at"))
    if age is None or age > cfg.perception_max_age_seconds:
        diagnostics.provider_status["perception"] = "stale"
        # The read worked and the scene was too old. Without this line that looks
        # the same in the prompt as a failed read (Orion, PR #5160 round 2).
        logger.warning(
            "situation_room_percept_stale age_sec=%s max_age_sec=%s",
            None if age is None else int(age),
            cfg.perception_max_age_seconds,
        )
        # observed_at is carried even when stale so a debug surface can say how
        # old, but scene_summary is NOT -- a stale summary in the payload is a
        # stale summary one refactor away from reaching a prompt.
        return PerceptionContextV1(
            available=False,
            source="stale",
            observed_at=percept.get("observed_at"),
            observation_age_seconds=age,
            # Carried on the stale path too, 2026-08-29: a camera that has
            # gone dark is exactly when "who is this?" is worth asking, and
            # this early return used to be where that question died.
            presence_identity_uncertain=reading.identity_uncertain,
            presence_identity_ask=reading.identity_ask,
        )

    diagnostics.provider_status["perception"] = "ok"
    scene_summary = percept["scene_summary"]
    presence_state = presence_since_sec = presence_subject = None

    # Presence ENRICHES the narrative only on this already-valid path -- a
    # room that has not been seen recently must not have "someone was there
    # three hours ago" surface as if it were current. Note this is only the
    # PROSE fragment: the identity-ask decision above deliberately does not
    # share this gate, because "the camera went dark" is a reason to ask, not
    # a reason to say nothing.
    # `row_fresh`, not merely `presence` (review finding, 2026-08-29):
    # fetch_presence_resolved's tier-3 fallback returns the last known row at
    # ANY age so a caller can still see the last known state. Feeding that
    # straight into present-tense prose is a confabulation with a real
    # referent -- the exact failure the percept staleness gate above exists
    # to prevent, reintroduced one field over. Live proof the same day: both
    # presence rows sat frozen for 11+ minutes reading `state=present,
    # last_seen_sec=0.0` while nothing was updating them, which would have
    # rendered as "Someone has been in view for 27 minutes."
    presence = reading.presence if reading.row_fresh else None
    if presence:
        presence_state = presence.get("state")
        presence_since_sec = presence.get("since_sec")
        presence_subject = presence.get("subject")
        fragment = presence_fragment(presence_state, presence_since_sec, subject=presence_subject,
                                     visit=reading.visit)
        if fragment:
            scene_summary = f"{fragment} {scene_summary}"
            diagnostics.provider_status["perception_presence"] = presence_state or "unknown"


    return PerceptionContextV1(
        available=True,
        source="live",
        scene_summary=scene_summary,
        observed_at=percept.get("observed_at"),
        observation_age_seconds=age,
        # The camera that actually won resolution -- and None when nothing
        # was read, rather than falling back to a configured name Orion never
        # actually looked at. Reporting a stream_id Orion did not read from is
        # how the "narrating an empty room" bug stayed invisible; the fallback
        # this line originally carried reproduced that same dishonesty on the
        # nothing-readable path (review finding, 2026-08-29).
        stream_id=reading.stream_id,
        presence_state=presence_state,
        presence_since_sec=presence_since_sec,
        presence_subject=presence_subject,
        presence_identity_uncertain=reading.identity_uncertain,
        presence_identity_ask=reading.identity_ask,
    )


def _build_surface_context(ctx: dict[str, Any]) -> SurfaceContextV1:
    md = ctx.get("metadata") if isinstance(ctx.get("metadata"), dict) else {}
    surface = str((md.get("surface_context") or {}).get("surface") or "hub_desktop")
    if surface not in get_args(SurfaceContextV1.model_fields["surface"].annotation):
        # A page this build does not know (the game page sends "retro"). Refusing it would drop the whole brief.
        surface = "unknown"
    input_modality = str((md.get("surface_context") or {}).get("input_modality") or "typed")
    return SurfaceContextV1(surface=surface, input_modality=input_modality)  # type: ignore[arg-type]


def _build_affordances(
    ctx: dict[str, Any],
    presence: PresenceContextV1,
    phase: ConversationPhaseContextV1,
    env: EnvironmentContextV1,
    surface: SurfaceContextV1,
    time_ctx: TimeContextV1,
) -> list[SituationAffordanceV1]:
    text = str(ctx.get("raw_user_text") or ctx.get("user_message") or "").lower()
    out: list[SituationAffordanceV1] = []
    if any(k in text for k in ("heading out", "leaving", "going outside", "driving", "trip", "airport", "commute")):
        out.append(
            SituationAffordanceV1(
                kind="outdoor_departure",
                trigger_relevance="active",
                suggestion="User appears to be departing; weather practicality can be briefly used if asked.",
                confidence="high",
                source_fields=["environment.forecast_next_6h", "environment.practical_flags"],
            )
        )
    if phase.phase_change in {"long_gap", "next_day", "stale_thread"}:
        out.append(
            SituationAffordanceV1(
                kind="temporal_resume",
                trigger_relevance="active",
                suggestion="Thread resumed after temporal phase change; reorient or revalidate before volatile actions.",
                confidence="high",
                source_fields=["conversation_phase.phase_change"],
            )
        )
    if presence.audience_mode in {"kid_present", "family"} or any(c.age_band == "child" for c in presence.companions):
        out.append(
            SituationAffordanceV1(
                kind="kid_friendly_explanation",
                trigger_relevance="active",
                suggestion="Child listener/asker present; prefer clear age-appropriate explanation when relevant.",
                confidence="medium",
                source_fields=["presence.audience_mode", "presence.companions"],
            )
        )
    if env.available and env.practical_flags.severe_weather:
        out.append(
            SituationAffordanceV1(
                kind="weather_alert",
                trigger_relevance="active",
                suggestion="Severe weather active; mention only if it changes user safety/decision.",
                confidence="high",
                source_fields=["environment.weather_alerts", "environment.practical_flags"],
            )
        )
    if time_ctx.time_of_day_label in {"late_evening", "night"} and any(
        k in text for k in ("migration", "deploy", "delete", "prune", "partition", "sudo")
    ):
        out.append(
            SituationAffordanceV1(
                kind="late_night_risk",
                trigger_relevance="active",
                suggestion="Late-night risky operation; suggest preflight and rollback plan briefly.",
                confidence="medium",
                source_fields=["time.time_of_day_label", "user_message"],
            )
        )
    if not out:
        out.append(
            SituationAffordanceV1(
                kind="fatigue_or_sleep_boundary",
                trigger_relevance="background",
                suggestion="Use situation context only when materially relevant.",
                confidence="low",
                source_fields=["policy"],
            )
        )
    return out


async def _build_affect_context(
    cfg: SituationSettings, diagnostics: SituationDiagnosticsV1
) -> AffectContextV1:
    """Most recent facial+vocal affect read of Juniper, gated hard on age.

    Same staleness-gate reasoning `_build_perception_context` documents: an
    affect read from 20 minutes ago rendered as current is a confabulation
    with a real referent, worse than saying nothing. Past the threshold this
    returns `available=False` and the prompt line becomes an explicit "no
    recent affect read" -- never a stale mood presented as current.

    Fail-open like every other provider here -- a Redis problem yields no
    affect read, never an exception into turn assembly.
    """
    if not cfg.affect_enabled:
        diagnostics.provider_status["affect"] = "disabled"
        return AffectContextV1(available=False, source="disabled")

    try:
        state = await read_latest_juniper_affect()
    except Exception as exc:  # noqa: BLE001 -- provider contract is fail-open
        diagnostics.provider_status["affect"] = "error"
        diagnostics.provider_errors["affect"] = str(exc)
        return AffectContextV1(available=False, source="error")

    if not state.ok:
        diagnostics.provider_status["affect"] = "error"
        return AffectContextV1(available=False, source="error")

    if not state.summary or not state.observed_at:
        diagnostics.provider_status["affect"] = "empty"
        return AffectContextV1(available=False, source="unavailable")

    age = percept_age_seconds(state.observed_at)
    if age is None or age > cfg.affect_max_age_seconds:
        diagnostics.provider_status["affect"] = "stale"
        # observed_at is carried even when stale so a debug surface can say
        # how old, but summary is NOT -- a stale mood read in the payload is
        # a stale read one refactor away from reaching a prompt.
        return AffectContextV1(
            available=False,
            source="stale",
            observed_at=state.observed_at,
            observation_age_seconds=age,
        )

    diagnostics.provider_status["affect"] = "ok"
    return AffectContextV1(
        available=True,
        summary=state.summary,
        observed_at=state.observed_at,
        observation_age_seconds=age,
        trigger=state.trigger,
        subtitle_source=state.subtitle_source,
        confidence=state.confidence,
        backend=state.backend,
        source="live",
    )


def _summarize_prior(prior: "Prior") -> CuriosityPriorSummaryV1:
    claim = prior.claim.strip()
    if len(claim) > _CURIOSITY_CLAIM_MAX_CHARS:
        claim = claim[:_CURIOSITY_CLAIM_MAX_CHARS].rstrip() + "…"
    return CuriosityPriorSummaryV1(
        claim=claim,
        confidence=prior.confidence,
        status=prior.status or "open",
        times_tested=int(prior.times_tested or 0),
    )


def _fetch_curiosity_context(cfg: SituationSettings) -> CuriosityPriorContextV1:
    """Sync read of Orion's own world-priors. Called via `asyncio.to_thread`
    below -- `WorldviewReader`'s `redis-py` client is a plain blocking
    connection, same reasoning as `_fetch_runtime_context`/`_fetch_weather`.

    `read_snapshot` itself never raises (fail-open by its own contract,
    reporting `unavailable_reason` instead) -- this function still cannot
    raise in any path this module controls.
    """
    reader = WorldviewReader(
        host=cfg.curiosity_graph_host,
        port=cfg.curiosity_graph_port,
        graph_name=cfg.curiosity_graph_name,
    )
    snapshot = read_snapshot(
        reader,
        sample=_CURIOSITY_PRIOR_POOL_SAMPLE,
        # 0 disables select_priors()'s staleness split entirely
        # (`if stale_after > 0 and ...`) -- matches _build_curiosity_
        # context()'s own documented intent above ("no staleness gate
        # here"). This module used to pass a hardcoded 6 instead
        # (_CURIOSITY_PRIOR_STALE_AFTER, removed 2026-09-05, no rationale
        # ever recorded for that number), which silently contradicted that
        # intent: a well-tested, genuinely confident prior (real example,
        # this file's own test suite: times_tested=3 and =5) would cross
        # the threshold and vanish from this confidence-ranked display
        # entirely, via a code path this function never reads
        # (`snapshot.stale_priors`) -- confirmed live by code review,
        # reproduced by hand. Staleness is a real, meaningful gate for
        # curiosity_investigation.py's own "what should Orion test next"
        # queue (HUB_CURIOSITY_STALE_PRIOR_TESTS); it was never a real gate
        # for "what does Orion currently believe."
        stale_after=0,
        priors_cypher=LIVE_NON_SELF_PRIORS_CYPHER,
        # The situation never renders Orion's concept list; skip the read.
        read_concepts=False,
    )
    if snapshot.is_unavailable:
        return CuriosityPriorContextV1(available=False, source="error")
    if not snapshot.live_priors:
        return CuriosityPriorContextV1(
            available=False, source="unavailable", live_total=snapshot.live_total
        )
    # Most-CERTAIN first, by `Prior.uncertainty` -- NOT raw confidence
    # descending (review finding, 2026-08-30: raw-value sorting ranked a
    # prior Orion is 95% sure is FALSE, confidence=0.05, near the bottom,
    # tied with priors that have no confidence recorded at all, while a
    # near-coin-flip 0.55 outranked it). `Prior.uncertainty` is
    # `abs(confidence - 0.5)`: 0.0 at an unrated or 50/50 prior, growing
    # toward 0.5 the more decisively Orion leans either true OR false.
    # Sorting by `-uncertainty` puts a 0.05 and a 0.95 prior at the SAME
    # rank (both are things Orion currently holds with equal conviction,
    # just opposite polarity) and pushes unrated/near-toss-up priors to the
    # bottom, matching "here's what Orion currently believes" rather than
    # "here's what Orion rates highest." read_snapshot's own ordering
    # (ascending uncertainty, i.e. most-UNCERTAIN-first) exists for the
    # opposite purpose -- picking what Orion should TEST next -- so it is
    # not reused directly here.
    ranked = sorted(snapshot.live_priors, key=lambda p: -p.uncertainty)
    summaries = [_summarize_prior(p) for p in ranked[:_CURIOSITY_MAX_PRIORS]]
    return CuriosityPriorContextV1(
        available=True,
        summaries=summaries,
        live_total=snapshot.live_total,
        source="orion_worldview",
    )


async def _build_curiosity_context(
    cfg: SituationSettings, diagnostics: SituationDiagnosticsV1
) -> CuriosityPriorContextV1:
    """Orion's own open world-priors, gated the same "fail-open, real state,
    never a guess" way every other provider in this file is.

    Unlike perception/affect there is no staleness gate here -- a prior is
    graph state Orion itself maintains, not a decaying sensor read, so
    "current" just means "read within the TTL window" (the cache below),
    not "observed recently".
    """
    if not cfg.curiosity_enabled:
        diagnostics.provider_status["curiosity"] = "disabled"
        return CuriosityPriorContextV1(available=False, source="disabled")
    if not cfg.curiosity_graph_host:
        # A real, distinct state: e.g. cortex-exec has no established
        # connection to `orion_worldview` today, only Hub does (see
        # hub_settings_to_runtime_namespace). Not an error -- nothing has
        # gone wrong, this process simply cannot reach the graph.
        diagnostics.provider_status["curiosity"] = "unconfigured"
        return CuriosityPriorContextV1(available=False, source="unconfigured")

    cache_key = f"{cfg.curiosity_graph_host}:{cfg.curiosity_graph_port}:{cfg.curiosity_graph_name}"
    with _LOCK:
        cached = _CURIOSITY_CACHE.get(cache_key)
        if cached and (datetime.now(timezone.utc) - cached[0]).total_seconds() < cfg.curiosity_ttl_seconds:
            return cached[1]
    try:
        ctx = await asyncio.to_thread(_fetch_curiosity_context, cfg)
    except Exception as exc:  # noqa: BLE001 -- provider contract is fail-open
        diagnostics.provider_status["curiosity"] = "error"
        diagnostics.provider_errors["curiosity"] = str(exc)
        return CuriosityPriorContextV1(available=False, source="error")
    with _LOCK:
        _CURIOSITY_CACHE[cache_key] = (datetime.now(timezone.utc), ctx)
    diagnostics.provider_status["curiosity"] = "ok" if ctx.available else "unavailable"
    return ctx


def _fetch_reverie_context(cfg: SituationSettings) -> ReverieContextV1:
    rows = fetch_recent_reverie_snippets(_REVERIE_MAX_SNIPPETS)
    if not rows:
        return ReverieContextV1(available=False, source="unavailable")
    snippets: list[ReverieSnippetV1] = []
    for row in rows:
        snippet_text = row.text
        if len(snippet_text) > _REVERIE_SNIPPET_MAX_CHARS:
            snippet_text = snippet_text[:_REVERIE_SNIPPET_MAX_CHARS].rstrip() + "…"
        snippets.append(
            ReverieSnippetV1(text=snippet_text, observed_at=row.observed_at, salience=row.salience)
        )
    return ReverieContextV1(available=True, snippets=snippets, source="reverie_sql")


async def _build_reverie_context(
    cfg: SituationSettings, diagnostics: SituationDiagnosticsV1
) -> ReverieContextV1:
    """The newest questions Orion's quiet reveries left. SQL-only (see
    `ReverieContextV1`'s docstring for why the bus channels are not used),
    fail-open like every other provider here.
    """
    if not cfg.reverie_enabled:
        diagnostics.provider_status["reverie"] = "disabled"
        return ReverieContextV1(available=False, source="disabled")

    cache_key = "reverie"
    with _LOCK:
        cached = _REVERIE_CACHE.get(cache_key)
        if cached and (datetime.now(timezone.utc) - cached[0]).total_seconds() < cfg.reverie_ttl_seconds:
            return cached[1]
    try:
        ctx = await asyncio.to_thread(_fetch_reverie_context, cfg)
    except Exception as exc:  # noqa: BLE001 -- provider contract is fail-open
        diagnostics.provider_status["reverie"] = "error"
        diagnostics.provider_errors["reverie"] = str(exc)
        return ReverieContextV1(available=False, source="error")
    with _LOCK:
        _REVERIE_CACHE[cache_key] = (datetime.now(timezone.utc), ctx)
    diagnostics.provider_status["reverie"] = "ok" if ctx.available else "unavailable"
    return ctx


# A visual read older than this is described as a snapshot, never as live sight.
_STALE_VISUAL_READ_SECONDS = 60.0


def _runtime_line(runtime: RuntimeContextV1) -> Optional[str]:
    """What Orion may truthfully say about the model it runs on (GPU pool aware).

    A lease is a fact about this turn; the route table is only a default -- the pool places each
    unleased call itself, so "you are running on X" from the route view would be a false statement about
    Orion under spill (spec 2026-09-24-gpu-pool-design.md, reader impacts item 5)."""
    if runtime.placement == "lease" and runtime.granted_role:
        if runtime.available and runtime.model_id:
            profile = f", profile {runtime.profile_name}" if runtime.profile_name else ""
            return (f"You are running on model: {runtime.model_id} (GPU pool role "
                    f"{runtime.granted_role}{profile}, held for this turn).")
        if runtime.role_status and runtime.role_status not in ("confirmed", "static"):
            why = f"the pool reports that role as {runtime.role_status}, not a confirmed model"
        else:
            why = "the model loaded there could not be read"
        return (f"This turn holds the GPU pool's {runtime.granted_role} role; {why} -- "
                "do not infer or guess a name.")
    if runtime.placement == "harness":
        return None
    if runtime.available and runtime.model_id:
        return (f"Default model for route {runtime.route}: {runtime.model_id}. The GPU pool places each "
                "call itself, so this is the route's default, not a confirmation of this turn.")
    return "Current model: unavailable; do not infer or guess a name."


def _build_prompt_fragment(brief: SituationBriefV1, max_chars: int) -> SituationPromptFragmentV1:
    lines = [
        f"Local context: {brief.time.time_of_day_label.replace('_', ' ')} {brief.time.weekday}, {brief.time.timezone}.",
        f"Conversation phase: {brief.conversation_phase.phase_change}; continuity={brief.conversation_phase.continuity_mode}.",
        f"Presence: requestor={brief.requestor.display_name}, audience_mode={brief.presence.audience_mode}.",
    ]
    # Who is in the room, by name. audience_mode alone ("kid_present") never
    # told Orion WHICH person in the message was the child.
    if brief.presence.companions:
        lines.append(
            f"With {brief.requestor.display_name} right now: {companions_phrase(brief.presence.companions)}."
        )
    # Fixed home/body location, only when configured. Placed up front so the
    # budget cap never trims it. Without it, a travel city mentioned in recent
    # chat is the only place in context (see 2026-10-05, correlation 5063fb71).
    if brief.place.home_location or brief.place.physical_location:
        place_parts = []
        if brief.place.home_location:
            place_parts.append(f"home_location={brief.place.home_location}")
        if brief.place.physical_location:
            place_parts.append(f"Orion physical_location={brief.place.physical_location}")
        lines.insert(
            1,
            "Place: " + "; ".join(place_parts)
            + " (fixed; independent of where Juniper is right now).",
        )
    # Only rendered for a non-typed modality. SurfaceContextV1.input_modality
    # has existed since this brief was first built, but nothing ever put it
    # in the prompt -- a schema field with no consumer. It earns a line here
    # because the answer changes behaviour: a spoken turn was dictated, so
    # homophones and run-on phrasing are transcription artifacts rather than
    # things Juniper wrote, and Orion should not read into them. "typed"
    # stays silent rather than emitting a line on every single turn to say
    # nothing happened -- same only-when-it-means-something discipline the
    # relevance/affordance lines below already follow.
    if brief.surface.input_modality == "spoken":
        # Kept deliberately short. An earlier 246-char version of this line
        # pushed the fragment into the cap and cost a caution line; the
        # budget here is shared, so verbosity in one line is silence in
        # another.
        lines.append(
            "Input modality: Juniper SPOKE this turn aloud (Whisper "
            "transcript) -- odd wording and missing punctuation are "
            "transcription artifacts, not word choice."
        )
    elif brief.surface.input_modality not in ("typed", "unknown"):
        lines.append(f"Input modality: {brief.surface.input_modality}.")
    if brief.environment.available:
        now = brief.environment.current_weather
        if now.temperature_f is not None:
            feels = f" (feels like {now.feels_like_f:.0f}F)" if now.feels_like_f is not None else ""
            lines.append(f"Outside temperature now: {now.temperature_f:.0f}F{feels}.")
        rain = brief.environment.forecast_next_6h.precipitation_probability_pct
        lines.append(f"Weather next 6h: precip_prob={rain}%, summary={brief.environment.forecast_next_6h.summary}.")
    else:
        lines.append("Weather: unavailable or low-confidence; do not infer.")
    # Cabinet sensors are deliberately OMITTED rather than rendered as an
    # "unavailable; do not infer" placeholder when there is nothing to show
    # -- same reasoning curiosity/reverie below already document, and the
    # same regression class this file has already hit once (2026-08-26, see
    # test_situation_input_modality.py): unlike perception/affect, an
    # absent cabinet read carries no confabulation risk (nobody is asking
    # "can you see me" of a temperature sensor), so an always-on placeholder
    # here is pure budget overhead on the common disabled/unconfigured path
    # (every non-Hub process, by default) with nothing at stake if it's just
    # missing.
    if brief.cabinet.available:
        cab = brief.cabinet
        parts = []
        if cab.temp_c is not None:
            parts.append(f"temp={cab.temp_c:.1f}C")
        if cab.humidity_pct is not None:
            parts.append(f"humidity={cab.humidity_pct:.0f}%")
        if cab.pressure_hpa is not None:
            parts.append(f"pressure={cab.pressure_hpa:.0f}hPa")
        if cab.gas_resistance_ohm is not None:
            parts.append(f"air_quality_gas={cab.gas_resistance_ohm:.0f}ohm")
        if cab.uv_raw is not None:
            parts.append(f"uv={cab.uv_raw:.0f}")
        if cab.magnetic_ut is not None:
            parts.append(f"magnetic_field={cab.magnetic_ut:.1f}uT")
        if cab.pm25_ug_m3 is not None:
            parts.append(f"pm2.5={cab.pm25_ug_m3:.1f}ug/m3")
        if cab.vibration_g is not None:
            parts.append(f"vibration={cab.vibration_g:.3f}g")
        if cab.lidar_mm is not None:
            parts.append(f"nearest_object={cab.lidar_mm:.0f}mm")
        # Deliberately NOT narrating the `*_activity` (0-1 baseline-relative
        # EWMA volatility) fields as "elevated"/"notable" here (review
        # finding, 2026-08-31, CLAUDE.md 0A step 3/4): an earlier version of
        # this block called out any activity pressure above a borrowed 0.6
        # cutoff (copied from an unrelated affect-confidence split) with no
        # live cabinet-sensor history checked against any of the 5 domains
        # to confirm 0.6 is not degenerate for THAT specific channel. The
        # raw activity numbers stay on `CabinetContextV1` for debug/future
        # use; interpretive narration is deferred until a real threshold is
        # calibrated per-domain against real data, not shipped as a guess.
        #
        # `if parts` guard (review finding, 2026-08-31): a real frame can
        # report only channels not listed above (e.g. only PM1/PM10 without
        # PM2.5, or only IMU orientation) -- reproduced live, an earlier
        # version rendered the malformed "Your cabinet sensors (read just
        # now): ." in that case. Omit the whole line rather than emit an
        # empty claim; same "no assertion when there is nothing to assert"
        # rule the unavailable case above already follows.
        if parts:
            seen = _recency_phrase(cab.age_seconds)
            lines.append(f"Your cabinet sensors (read {seen}): " + ", ".join(parts) + ".")
    # Cabinet mic, independent of the Nano frame above. Only the comparison
    # against the cabinet's own last 24 h reaches the prompt -- no dBFS
    # numbers (2026-10-10). The mic is uncalibrated, so dBFS is "how close to
    # this mic's maximum", not decibels; leading with "-16 dBFS" made Orion
    # report it as how loud they hear the cabinet. The raw dBFS fields stay
    # on CabinetContextV1 for debugging. Omitted entirely when there is no
    # fresh reading or no 24 h history, since a bare level means nothing.
    cab = brief.cabinet
    if cab.sound_available and cab.sound_vs_usual is not None:
        heard = _recency_phrase(cab.sound_age_seconds)
        vs = {
            "usual": "about as loud as usual",
            "louder": "louder than usual",
            "quieter": "quieter than usual",
        }[cab.sound_vs_usual]
        lines.append(
            f"Your cabinet's sound (mic, heard {heard}): {vs} for your cabinet, compared with"
            " the last 24 hours. The mic isn't calibrated, so this tells you louder or quieter"
            " than usual, not how many decibels it is."
        )
    # Office sound meter (2026-11-07). A calibrated dBA meter, so the number
    # itself reaches the prompt, with a scale so Orion can say how loud the
    # office is. Named as the office so it is never read as the cabinet.
    office = brief.office_sound
    if office.available and office.dba is not None:
        heard = _recency_phrase(office.age_seconds)
        line = (
            f"Your office's sound (sound level meter in Juniper's office, not in your cabinet"
            f" or the closet; read {heard}): {office.dba:.0f} dBA"
        )
        if office.recent_dba is not None:
            line += f", {office.recent_dba:.0f} dBA typical over the last 10 minutes"
        if office.vs_usual is not None:
            vs = {
                "usual": "about as loud as usual",
                "louder": "louder than usual",
                "quieter": "quieter than usual",
            }[office.vs_usual]
            line += (
                f". That is {vs} for the office (usual range {office.usual_low_dba:.0f}-"
                f"{office.usual_high_dba:.0f} dBA over the last 24 hours)"
            )
        lines.append(
            line + ". Scale: about 30 dBA is a very quiet room, 40-50 a quiet office,"
            " 60 normal conversation, 70+ loud (music, TV, a raised voice)."
        )
    if brief.perception.available and brief.perception.scene_summary:
        seen = _recency_phrase(brief.perception.observation_age_seconds)
        lines.append(f"Room (seen {seen}): {brief.perception.scene_summary}")
    else:
        # Never phrase this as "the room is empty/quiet" -- not seeing and
        # seeing nothing are different claims, and only one of them is true.
        lines.append("Room: haven't seen anything recently; do not infer.")
    # Which eyes Orion has and whether each is seeing (2026-10-15). One line,
    # so "what can you see?" names the room AND the walkway, and says the
    # walkway is outside. Absent when nothing could be read.
    eyes_line = senses_line(brief.perception.cameras)
    if eyes_line:
        lines.append(eyes_line)
    # The street outside (walkway camera). No line at all when there is
    # nothing to say -- a quiet or unread street is not narrated. The summary
    # opens with what the camera is (_build_street_fields), so no prefix here.
    if brief.perception.street_summary:
        lines.append(brief.perception.street_summary)
    if brief.perception.face_names:
        lines.append(brief.perception.face_names)
    if brief.affect.available and brief.affect.summary:
        seen = _recency_phrase(brief.affect.observation_age_seconds)
        if brief.affect.backend == "vision" and brief.affect.subtitle_source != "caller":
            # The vision backend is handed NO audio at all. Saying "no speech
            # detected" here would claim we listened and heard silence, which
            # is a different and false claim -- exactly the not-seeing vs
            # seeing-nothing distinction the Room line above is careful about.
            #
            # subtitle_source == "caller" is excluded because a caller-supplied
            # transcript IS handed to the vision model as context, so "visual
            # only" would be inaccurate there too, in the other direction
            # (review finding, 2026-08-26). Hub's chat_turn_* callers always
            # pass "", so the common path is unaffected.
            modality = ", visual only"
        elif brief.affect.subtitle_source == "none":
            modality = ", no speech detected"
        else:
            modality = ""
        # Proportional hedging. Everything reaching here already cleared the
        # producer's confidence gate, so this is not a second gate -- it is the
        # difference between a read Orion may lean on and one it should hold
        # loosely, which a single boolean "available" cannot express.
        low = brief.affect.confidence is not None and brief.affect.confidence < 0.6
        hedge = ", low confidence -- hold loosely" if low else ""
        lines.append(
            f"Juniper's affect (read {seen}{modality}{hedge}): {brief.affect.summary}"
        )
    else:
        # Same honesty rule as Room above -- no recent capture and a
        # deliberately-not-captured mood are different claims.
        lines.append("Juniper's affect: no recent capture; do not infer.")
    runtime_line = _runtime_line(brief.runtime)
    if runtime_line:
        lines.append(runtime_line)
    # Curiosity/reverie are deliberately OMITTED rather than rendered as an
    # "unavailable; do not infer" placeholder when there is nothing to show
    # (unlike weather/perception/affect/runtime above, which always emit
    # a line). Two reasons: (1) both are genuinely optional color, not a
    # standing claim about the world Orion needs reminding it lacks every
    # single turn -- unlike "I cannot see you", "I don't have an open prior
    # to share" carries no operational weight. (2) an always-on placeholder
    # here is pure budget overhead on the common no-graph-host/no-rows-yet
    # path, and this fragment already has one real regression on record
    # (2026-08-26, see test_situation_input_modality.py's own
    # `test_nothing_is_truncated_at_the_live_cap_even_with_a_max_affect_
    # summary`) from exactly this kind of unconditional line eating into the
    # cautions' reserved room at the live 1200-char cap.
    if brief.curiosity.available and brief.curiosity.summaries:
        parts = []
        for s in brief.curiosity.summaries:
            conf = f"{s.confidence:.2f}" if s.confidence is not None else "unrated"
            parts.append(f"\"{s.claim}\" (confidence={conf}, {s.status})")
        lines.append(
            "Your own open world-priors (from your own graph, treat as tentative): "
            + "; ".join(parts)
            + "."
        )
    if brief.reverie.available and brief.reverie.snippets:
        seeds = "; ".join(f"\"{s.text}\"" for s in brief.reverie.snippets)
        lines.append(f"Questions my quiet reveries left (open questions, not findings or memory to assert): {seeds}")
    relevance = [f"{a.kind}: {a.suggestion}" for a in brief.affordances if a.trigger_relevance == "active"]
    # Ordered most-important-first: whatever the budget cannot fit is
    # dropped from the END (see the append loop below). The affect guard
    # leads because it is the only one of the three whose absence changes
    # how Orion may talk about a real reading of Juniper's face and voice;
    # the other two are style guidance.
    cautions = [
        "Juniper's affect read is a model's inference, not a diagnosis or a fixed label -- treat it as one signal, not a certainty, and don't announce it unprompted.",
        "Situation context is grounding, not a requirement to mention.",
        "Use only when relevant; avoid contrived time/weather/location commentary.",
    ]
    # A caution, not a body line: cautions are kept whole and in priority
    # order, while body lines are the first thing the char cap trims.
    kids = [c.display_name for c in brief.presence.companions if is_child(c.model_dump())]
    if kids:
        cautions.insert(
            0,
            f"A child is with you ({', '.join(kids[:3])}): use words a young child can follow;"
            " a story you tell gets a beginning, a middle and a real ending.",
        )
    if brief.perception.presence_identity_ask:
        # Inserted first: this is the one caution that's actionable THIS
        # turn and time-limited (already cooldown-gated server-side, so it
        # only ever appears once per sit-down -- see identity_ask_cooldown.py).
        # Losing it to truncation would silently drop the one thing Juniper
        # explicitly asked Orion to do here.
        #
        # Two reasons, two different sentences, 2026-08-29. The original text
        # said "the person currently in view", which is a lie on the
        # `no_visual_confirmation` path -- there is no one in view; the
        # camera is dark. Handing the model a description that does not match
        # what it is being asked to act on is how a warm clarifying question
        # turns into a confabulated one.
        ask = brief.perception.presence_identity_ask
        if ask != "no_visual_confirmation" and brief.diagnostics.provider_status.get("perception_who") == "face":
            # The Room line says "Juniper (from the face)". The two texts below would deny that same line.
            # Only what this turn measured is said, never a list of what it might be.
            seen = brief.diagnostics.provider_status
            why = [text for true, text in (
                (seen.get("perception_face_fit") == "near_tie", "somebody else you know fits about as well"),
                (seen.get("perception_face_fit") == "unmeasured", "there was no measure of how much better she fits than others you know"),
                (str(seen.get("perception_who_face") or "").endswith(" held"), "the good look was a few minutes ago"),
                (seen.get("perception_who_people") == "several", "more than one person was seen there"),
                (ask == "unmatched_face", "the separate live face check did not recognize Juniper"),
            ) if true]
            ask_caution = (
                "The face in view fits Juniper's pictures, but it does not settle who is there"
                + (": " + "; ".join(why) if why else "") + ". If it "
                "feels natural in this turn, ask ONE brief, warm clarifying question -- e.g. \"I think that's you, "
                "Juniper -- is it?\" This has not been asked recently, so it is safe to ask now; do not repeat it "
                "again this conversation once asked."
            )
        elif ask == "unmatched_face":
            ask_caution = (
                "You don't recognize the person currently in view with confidence "
                "(a camera identity check came back unsure, not a name match). If it "
                "feels natural in this turn, ask ONE brief, warm clarifying question -- "
                "e.g. \"Hi, I'm having a little trouble recognizing you -- is that you, "
                "Juniper?\" This has not been asked recently for this camera, so it is "
                "safe to ask now; do not repeat it again this conversation once asked."
            )
        elif ask == "identity_unread":
            # Someone IS in frame; only the identity read is missing. The
            # earlier catch-all wording claimed the camera was closed here,
            # which contradicted this same brief's own "Someone has been in
            # view for 15 minutes" line (review finding, 2026-08-29).
            ask_caution = (
                "Someone is in view right now, but you have no confirmed identity "
                "read for them -- you can see a person, you just haven't verified "
                "it's Juniper. If it feels natural in this turn, ask ONE brief, warm "
                "clarifying question -- e.g. \"I want to make sure -- is that you, "
                "Juniper?\" This has not been asked recently, so it is safe to ask "
                "now; do not repeat it again this conversation once asked."
            )
        else:
            # Says only what Orion actually knows -- that it has no current
            # read. NOT why. A closed lid, a stalled presence writer and a
            # down vision stack are indistinguishable from here, and the
            # earlier wording picked one and asserted it.
            ask_caution = (
                "You have no current visual read of who you are talking to -- you "
                "cannot confirm from what you can see that this is Juniper. Do not "
                "assert that you can see anyone, and do not guess at why (a closed "
                "lid, a camera that is off and a stalled sensor all look identical "
                "from here). If it feels natural in this turn, ask ONE brief, warm "
                "clarifying question -- e.g. \"I can't see you at the moment -- is "
                "that you, Juniper?\" This has not been asked recently, so it is "
                "safe to ask now; do not repeat it again this conversation once asked."
            )
        cautions.insert(0, ask_caution)
    # A scene description is a snapshot, not a live view. Without this, a turn
    # that asks "can you see me?" gets "Room (seen 7 min ago): ..." and answers
    # "Right here, right now" (2026-10-09).
    _age = brief.perception.observation_age_seconds
    if brief.perception.available and _age is not None and _age > _STALE_VISUAL_READ_SECONDS:
        cautions.append(
            f"Your last visual read of the room is {_recency_phrase(_age)}, not live. "
            "Do not say you see anyone or anything right now; say what you last saw and when."
        )
    # The cautions are appended AFTER truncation, never inside it.
    #
    # This used to be one flat join sliced from the tail, which meant the
    # cautions -- last in the list -- were the first thing the cap ate.
    # Confirmed live 2026-08-26: with a 300-char affect summary (the real
    # _AFFECT_SUMMARY_MAX_CHARS ceiling) plus the spoken-modality line, the
    # fragment hit exactly 1200 and cut
    # "...treat it as one signal, not a certainty, and don't announce it
    # unprompted." off mid-sentence -- i.e. the privacy guard was dropped
    # from precisely the turn on which a webcam capture had just been fired
    # at Juniper. Losing grounding detail to a cap is acceptable; losing the
    # instruction about how to handle that detail is not.
    #
    # So: body (facts, which are safe to shorten) is truncated to whatever
    # room is left once the cautions are reserved; cautions are then always
    # appended in full.
    body = "Situation:\n- " + "\n- ".join(lines + relevance)
    if len(body) > max_chars:
        body = body[: max_chars - 1] + "…"
    # Cautions are appended WHOLE or not at all -- never sliced.
    #
    # This used to be one flat join sliced from the tail, so the cautions
    # (last in the list) were the first thing the cap ate, mid-sentence.
    # Confirmed live 2026-08-26 at the production 1200 cap: a 300-char
    # affect summary plus the spoken-modality line cut
    # "...treat it as one signal, not a certainty, and don't announce it
    # unprompted." in half -- dropping the guard on how to handle Juniper's
    # affect read from exactly the turn on which a capture had been fired at
    # her. Losing grounding facts to a cap is acceptable; emitting a
    # half-sentence instruction is not, and silently losing the privacy
    # guard is worse.
    #
    # Priority order matters: cautions are emitted most-important-first, so
    # if the budget only fits some, the ones that survive are the ones whose
    # absence would actually change behaviour. Body keeps first claim on the
    # budget, which is why an artificially small cap (the 400 used in
    # test_situation_provider's fixture, vs 1200 in production) still
    # produces a usable brief rather than nothing but boilerplate.
    remaining = max_chars - len(body)
    kept: list[str] = []
    for caution in cautions:
        cost = len(caution) + len("\n- ")
        if cost <= remaining:
            kept.append(caution)
            remaining -= cost
    if len(kept) < len(cautions):  # never in silence: the last caution is the "not live" one
        logger.warning("situation_cautions_dropped n=%d of=%d body_chars=%d cap=%d", len(cautions) - len(kept), len(cautions),
                       len(body), max_chars)
    compact = body + ("".join("\n- " + c for c in kept) if kept else "")
    return SituationPromptFragmentV1(
        generated_at=brief.generated_at,
        summary_lines=lines,
        relevance_notes=relevance,
        caution_lines=cautions,
        should_mention=bool(relevance),
        mention_policy="only_if_relevant",
        compact_text=compact,
        max_chars_applied=max_chars,
    )
