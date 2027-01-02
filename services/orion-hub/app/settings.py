from __future__ import annotations

import os
from functools import lru_cache

from pydantic import Field, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

# Live-queried 2026-08-19 against this deployment's pinned hdbscan==0.8.41 /
# scikit-learn>=1.6,<1.7 (services/orion-topic-foundry/requirements.txt):
# sklearn.neighbors.KDTree.valid_metrics | BallTree.valid_metrics, the full
# set HDBSCAN's real clusterer (app/services/training.py::_build_clusterer,
# algorithm="best") could possibly dispatch to depending on the chosen
# metric/dimensionality. "cosine" is deliberately absent -- confirmed live
# it raises ValueError("Unrecognized metric 'cosine'") outright, the exact
# bug SUBSTRATE_TOPIC_FOUNDRY_HDBSCAN_METRIC's own default fixes. This does
# not claim every listed metric produces *good* clusters for text
# embeddings, only that it is a real distance metric hdbscan/sklearn
# recognize -- "euclidean" is this deployment's only
# live-verified-to-cluster-well value.
_VALID_HDBSCAN_METRICS = frozenset(
    {
        "braycurtis", "canberra", "chebyshev", "cityblock", "dice",
        "euclidean", "hamming", "haversine", "infinity", "jaccard",
        "l1", "l2", "mahalanobis", "manhattan", "minkowski", "p",
        "pyfunc", "rogerstanimoto", "russellrao", "seuclidean",
        "sokalmichener", "sokalsneath",
    }
)


class Settings(BaseSettings):
    HUB_RETRO_COGNITION_ENABLED: bool = Field(default=True, alias="HUB_RETRO_COGNITION_ENABLED")
    # Action bets (spec 2026-10-23 embodied experience; scripts/retro_experience.py): every planned
    # Zelda goal is quoted, placed and settled in orion-prediction. Off -> the #2870 planner exactly.
    HUB_ACTION_BETS_ENABLED: bool = Field(default=True, alias="HUB_ACTION_BETS_ENABLED")
    HUB_PREDICTION_URL: str = Field(default="http://127.0.0.1:8132", alias="HUB_PREDICTION_URL")
    # orion-mind, for Prime's work agenda (scripts/prime_agenda_routes.py, issue #5158). Empty: the panel says it has no address.
    HUB_MIND_URL: str = Field(default="http://127.0.0.1:6611", alias="HUB_MIND_URL")
    HUB_RETRO_ENABLED: bool = False
    HUB_RETRO_ORIGIN: str = ""
    HUB_RETRO_SOCKET: str = "/run/orion-retro/retro.sock"
    HUB_RETRO_AUTH_DIR: str = "/run/orion-retro-auth"
    # The sitting record (scripts/retro_sitting.py; game company design, patch 1): who plays on the
    # Retro service, in which game, since when. Ships on. Off -> nothing is tracked or written.
    # GAP: seconds without a button change that end a sitting. MIN: a shorter sitting leaves no play row.
    HUB_RETRO_SITTING_ENABLED: bool = Field(default=True, alias="HUB_RETRO_SITTING_ENABLED")
    HUB_RETRO_SITTING_GAP_SEC: float = Field(default=300.0, alias="HUB_RETRO_SITTING_GAP_SEC")
    HUB_RETRO_SITTING_MIN_SEC: float = Field(default=120.0, alias="HUB_RETRO_SITTING_MIN_SEC")
    # Patch 4: a finished sitting posts one shadow event want (hub.retro_sitting) so Prime can hold it. Ships on.
    HUB_RETRO_SITTING_EVENT_WANT_ENABLED: bool = Field(default=True, alias="HUB_RETRO_SITTING_EVENT_WANT_ENABLED")
    # Orion's look at the game screen (scripts/retro_watch.py; game company design, patch 2). Ships on; needs
    # the sitting record. Off -> no frame is kept, no bid, no model call, the page says the watch is off.
    # LOOK: at most one look in this many seconds (a ceiling; a look also needs screen change and a press).
    # SEAT_WAIT: how long a funded look waits for its GPU seat before it is given up (the frames are taken at
    # the grant, so a long wait still describes the screen of the grant, but the trigger saw an older one).
    # The frames go to PERCEPT_STORE_BASE_URL / PERCEPT_STORE_TOKEN (below): this process reads them too.
    HUB_RETRO_WATCH_ENABLED: bool = Field(default=True, alias="HUB_RETRO_WATCH_ENABLED")
    HUB_RETRO_LOOK_SEC: float = Field(default=60.0, alias="HUB_RETRO_LOOK_SEC")
    # A game with no calibrated floor looks on this timer while buttons are pressed (scripts/retro_watch.py); 0 = no look.
    HUB_RETRO_WATCH_NO_FLOOR_LOOK_SEC: float = Field(default=60.0, alias="HUB_RETRO_WATCH_NO_FLOOR_LOOK_SEC")
    HUB_RETRO_WATCH_SEAT_WAIT_SEC: float = Field(default=30.0, alias="HUB_RETRO_WATCH_SEAT_WAIT_SEC")
    # Orion's lines while a person plays (scripts/retro_commentary.py; game company design, patch 3). Ships on; needs
    # the watch (a line needs a stored note) and the watch mode "on" (watch and talk). A funded (or pool-queued) hub.retro_commentary
    # bid runs a real unified turn through the outreach door under a GPU pool hold of class chat at priority system,
    # with the game's newest frames. Off -> no line, no bid; the chat box on the game page still answers.
    # LINE_MIN_GAP_SEC: since the last line or chat-box exchange. LINE_TIMEOUT_SEC: one line turn's limit.
    # LINE_SEAT_WAIT_SEC: a funded line waits this long for its GPU hold, then is given up (outcome failed).
    # GATEWAY_PORT: the Retro gateway's loopback port (docker-compose.yml), where hub-app asks for the frames.
    HUB_RETRO_COMMENTARY_ENABLED: bool = Field(default=True, alias="HUB_RETRO_COMMENTARY_ENABLED")
    HUB_RETRO_LINE_MIN_GAP_SEC: float = Field(default=120.0, ge=0.0, alias="HUB_RETRO_LINE_MIN_GAP_SEC")
    HUB_RETRO_LINE_TIMEOUT_SEC: float = Field(default=240.0, gt=0.0, alias="HUB_RETRO_LINE_TIMEOUT_SEC")
    HUB_RETRO_LINE_SEAT_WAIT_SEC: float = Field(default=30.0, gt=0.0, alias="HUB_RETRO_LINE_SEAT_WAIT_SEC")
    HUB_RETRO_GATEWAY_PORT: int = Field(default=8092, alias="HUB_RETRO_GATEWAY_PORT")
    # Solo leisure play (scripts/retro_leisure.py). Ships on; Hub's leisure timer and the doer
    # gates decide when it actually runs.
    RETRO_LEISURE_ENABLED: bool = Field(default=True, alias="RETRO_LEISURE_ENABLED")
    RETRO_LEISURE_GAME_IDS: str = Field(default="the-legend-of-zelda", alias="RETRO_LEISURE_GAME_IDS")
    RETRO_LEISURE_SESSION_MAX_SEC: float = Field(default=1800.0, ge=60.0, le=1800.0, alias="RETRO_LEISURE_SESSION_MAX_SEC")
    RETRO_LEISURE_DAILY_MAX_SEC: float = Field(default=5400.0, ge=0.0, le=86400.0, alias="RETRO_LEISURE_DAILY_MAX_SEC")
    RETRO_LEISURE_MIN_GAP_SEC: float = Field(default=10800.0, ge=0.0, alias="RETRO_LEISURE_MIN_GAP_SEC")
    # Ladder retirement PR 1 (2026-11-05): Hub starts leisure on its own timer
    # (scripts/retro_leisure_self_start.py), the only trigger. Each tick bids, then asks the gate above.
    # 300 s = the retired dispatch route's effective cadence (its 300 s refusal hold).
    RETRO_LEISURE_SELF_START_ENABLED: bool = Field(default=True, alias="RETRO_LEISURE_SELF_START_ENABLED")
    RETRO_LEISURE_SELF_START_TICK_SEC: float = Field(default=300.0, ge=30.0, le=3600.0,
                                                     alias="RETRO_LEISURE_SELF_START_TICK_SEC")
    # The self-monitor act gate (E1, orion/self_monitor/gate.py) the timer holds for the play act, as
    # dispatch did: a faculty held broken/unreliable is refused, except one re-test probe per interval.
    SELF_MONITOR_ACT_GATE_ENABLED: bool = Field(default=True, alias="SELF_MONITOR_ACT_GATE_ENABLED")
    SELF_MONITOR_PROBE_INTERVAL_SEC: float = Field(default=21600.0, ge=0.0, alias="SELF_MONITOR_PROBE_INTERVAL_SEC")

    """Configuration for the Orion Hub service, loaded from environment variables."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # --- Core Service Identity ---
    PROJECT: str = Field(default="orion-janus", alias="PROJECT")
    SERVICE_NAME: str = Field(default="hub", alias="SERVICE_NAME")
    NODE_NAME: str = Field(default="athena", alias="ORION_NODE_NAME")
    SERVICE_VERSION: str = Field(default="0.4.0", alias="SERVICE_VERSION")
    HUB_PORT: int = Field(default=8080, alias="HUB_PORT")
    HUB_API_BASE_OVERRIDE: str = Field(default="", alias="HUB_API_BASE_OVERRIDE")
    HUB_WS_BASE_OVERRIDE: str = Field(default="", alias="HUB_WS_BASE_OVERRIDE")
    # --- Whisper Transcription Settings (LEGACY/UNUSED - Hub uses Bus RPC now) ---
    WHISPER_MODEL_SIZE: str = Field(default="distil-small.en", alias="WHISPER_MODEL_SIZE")
    WHISPER_DEVICE: str = Field(default="cuda", alias="WHISPER_DEVICE")
    WHISPER_COMPUTE_TYPE: str = Field(default="float32", alias="WHISPER_COMPUTE_TYPE")

    # --- Orion Bus Integration ---
    ORION_BUS_ENABLED: bool = Field(default=True, alias="ORION_BUS_ENABLED")
    ORION_BUS_ENFORCE_CATALOG: bool = Field(default=True, alias="ORION_BUS_ENFORCE_CATALOG")
    ORION_BUS_URL: str = Field(
        default="redis://100.92.216.81:6379/0",
        alias="ORION_BUS_URL",
    )
    # Bus-native SystemHealthV1 heartbeat cadence (orion:system:health). See
    # docs/superpowers/specs/2026-07-24-service-heartbeat-node-telemetry-design.md.
    HEARTBEAT_INTERVAL_SEC: float = Field(default=10.0, alias="HEARTBEAT_INTERVAL_SEC")

    # --- Topic Foundry Integration ---
    TOPIC_FOUNDRY_BASE_URL: str = Field(
        default="http://orion-topic-foundry:8615",
        alias="TOPIC_FOUNDRY_BASE_URL",
    )
    WORLD_PULSE_BASE_URL: str = Field(
        default="http://orion-world-pulse:8628",
        alias="WORLD_PULSE_BASE_URL",
    )
    WORLD_PULSE_PROXY_TIMEOUT_SEC: float = Field(
        default=10.0,
        alias="WORLD_PULSE_PROXY_TIMEOUT_SEC",
    )
    # --- Exo Exploration (KSL classifieds tech/compute finds) tab ---
    HUB_EXO_EXPLORATION_BASE_URL: str = Field(
        default="http://orion-exo-exploration:8622",
        alias="HUB_EXO_EXPLORATION_BASE_URL",
    )
    HUB_EXO_EXPLORATION_TIMEOUT_SEC: float = Field(
        default=10.0,
        alias="HUB_EXO_EXPLORATION_TIMEOUT_SEC",
    )
    # --- LLM gateway timeout (concept relation classifier) ---
    # HUB_LLM_GATEWAY_URL was removed in GPU pool stage 6.3: its only reader was the Compute
    # picker's GET /routes proxy, which now reads GPU pool state (scripts/llm_gateway_client.py).
    HUB_LLM_GATEWAY_TIMEOUT_SEC: float = Field(
        default=5.0,
        alias="HUB_LLM_GATEWAY_TIMEOUT_SEC",
    )

    # --- GPU pool operator panel (orion-gpu-pool; docs/superpowers/specs/2026-09-24-gpu-pool-design.md) ---
    HUB_GPU_POOL_ENABLED: bool = Field(default=True, alias="HUB_GPU_POOL_ENABLED")
    HUB_GPU_POOL_RPC_TIMEOUT_SEC: float = Field(default=5.0, alias="HUB_GPU_POOL_RPC_TIMEOUT_SEC")

    # Deleting saved pictures (scripts/saved_pictures_routes.py, issue #5753): how long to wait for
    # orion-sql-writer to confirm. A person with thousands of pictures takes minutes.
    HUB_SAVED_PICTURES_DELETE_TIMEOUT_SEC: float = Field(default=180.0, alias="HUB_SAVED_PICTURES_DELETE_TIMEOUT_SEC")

    # --- Runtime activity (header marquee + "what's running" modal) ---
    # Folds facts Hub already sees (curiosity durable-run transitions, harness
    # turn handoffs + steps) with the GPU pool's live state feed into
    # one snapshot served at /api/runtime-activity (+ SSE at .../stream).
    # See orion/hub/runtime_activity.py. Disabled = no gateway polling, no
    # startup backfill, routes answer 503; the in-process folds still run
    # (they are free) so re-enabling needs no restart.
    HUB_RUNTIME_ACTIVITY_ENABLED: bool = Field(default=True, alias="HUB_RUNTIME_ACTIVITY_ENABLED")
    # How often Hub polls the gateway's live lane gauges. 0 disables the poll
    # (the page then shows governor lanes + curiosity runs only).
    HUB_RUNTIME_ACTIVITY_GATEWAY_POLL_SEC: float = Field(
        default=5.0, alias="HUB_RUNTIME_ACTIVITY_GATEWAY_POLL_SEC"
    )

    # --- Chat attachments (images Juniper attaches to a turn) ---
    # Bytes live here; only a content-addressed ref travels on the wire.
    HUB_CHAT_ATTACHMENT_DIR: str = Field(
        default="/mnt/orion-chat-attachments",
        alias="HUB_CHAT_ATTACHMENT_DIR",
    )
    HUB_CHAT_ATTACHMENT_MAX_BYTES: int = Field(
        default=8_388_608,
        alias="HUB_CHAT_ATTACHMENT_MAX_BYTES",
    )
    # --- Reverie tab (read-only historical view of both reverie chains) ---
    # Same path orion-thought's visual chain writes to
    # (orion.reverie.visual_storage.DEFAULT_BASE_DIR) -- bind-mounted
    # read-only into this container (docker-compose.yml).
    REVERIE_VISUAL_STORAGE_DIR: str = Field(
        default="/mnt/storage-lukewarm/orion/reverie-visual",
        alias="REVERIE_VISUAL_STORAGE_DIR",
    )
    HUB_CHAT_ATTACHMENT_ALLOWED_MIMES: str = Field(
        default="image/png,image/jpeg,image/webp,image/gif",
        alias="HUB_CHAT_ATTACHMENT_ALLOWED_MIMES",
    )
    # Base the LLM gateway can reach, which is not necessarily the base the
    # browser used to upload. Baked into AttachmentRefV1.source_url.
    # Node IP, not localhost: the Hub is network_mode host but orion-llm-gateway
    # is on the bridge network, so the gateway's localhost is not the Hub.
    HUB_CHAT_ATTACHMENT_PUBLIC_BASE: str = Field(
        default="http://100.92.216.81:8080",
        alias="HUB_CHAT_ATTACHMENT_PUBLIC_BASE",
    )
    HUB_CHAT_ATTACHMENT_MAX_PER_TURN: int = Field(
        default=4,
        alias="HUB_CHAT_ATTACHMENT_MAX_PER_TURN",
    )
    # When an outreach tick speaks about a daydream, attach that painting so Orion looks at it
    # before writing. On. False sends the caption only. Re-posting a faded frame is code in the
    # resolver, not a second position of this flag.
    ORION_OUTREACH_DAYDREAM_IMAGE: bool = Field(
        default=True,
        alias="ORION_OUTREACH_DAYDREAM_IMAGE",
    )

    # ── Room companion (Claude as a third social-room participant) ────
    # Hub publishes an invite and relays the reply; it never spawns `claude`
    # and never holds the Claude credential -- that lives in
    # orion-room-companion. See services/orion-room-companion/README.md for
    # why the credential is deliberately NOT in this container.
    # On (2026-11-11): consults ride this relay, and live has run it on since 2026-09.
    HUB_ROOM_CLAUDE_ENABLED: bool = Field(default=True)
    HUB_ROOM_CLAUDE_ROOM_ID: str = Field(default="hub-direct")
    HUB_ROOM_CLAUDE_PARTICIPANT_NAME: str = Field(default="Claude")
    HUB_ROOM_CLAUDE_TRANSCRIPT_TURNS: int = Field(default=12)
    # What Claude gets on an invite (2026-11-12, Patch 1a of
    # docs/superpowers/specs/2026-11-12-claude-hub-tools-orion-consent-design.md).
    # "full": the whole Hub conversation, newest rows first, whole rows only, back
    # to HUB_ROOM_CLAUDE_CONTEXT_MAX_CHARS characters, with Orion's unprompted
    # messages and Claude's own side exchanges labelled, real times, turn refs,
    # and a names-and-counts index of what is open in Hub.
    # "recent": the old HUB_ROOM_CLAUDE_TRANSCRIPT_TURNS window (rollback).
    HUB_ROOM_CLAUDE_CONTEXT_MODE: str = Field(default="full")
    HUB_ROOM_CLAUDE_CONTEXT_MAX_CHARS: int = Field(default=160000)
    # Orion's light view of Juniper's side conversations with Claude (open
    # question 11): on reconnect rehydrate, the newest N side exchanges go into
    # Orion's context as ONE labelled block ("you were not asked to reply"),
    # each side trimmed. 0 turns the block off.
    HUB_HISTORY_SIDE_EXCHANGE_MAX: int = Field(default=3)
    HUB_HISTORY_SIDE_EXCHANGE_TRIM_CHARS: int = Field(default=300)
    CHANNEL_ROOM_CLAUDE_REQUEST: str = Field(default="orion:room:claude:request")
    CHANNEL_ROOM_CLAUDE_UTTERANCE: str = Field(default="orion:room:claude:utterance")

    # ── Consults (scripts/consult_loop.py) ────────────────────────────
    # Orion takes plumbing questions to Claude before Juniper; only proposals
    # and disagreements reach her, as one brief (chat + email). Needs
    # HUB_ROOM_CLAUDE_ENABLED: Claude's turns ride the room relay.
    # Design: docs/superpowers/specs/2026-11-11-consult-claude-before-juniper-design.md.
    HUB_CONSULT_ENABLED: bool = Field(default=True)
    # With-you asks: one red pin for something Orion wants to do with Juniper. Rollback switch, shipped on.
    ORION_WITH_YOU_ENABLED: bool = Field(default=True)
    HUB_CONSULT_TICK_SEC: float = Field(default=120.0)
    # 3 turns from Orion, 3 from Claude.
    HUB_CONSULT_MAX_TURNS: int = Field(default=6)
    HUB_CONSULT_WEEKLY_BRIEF_CAP: int = Field(default=3)
    # A sent Claude turn with no reply after this long ends the consult (failed).
    HUB_CONSULT_CLAUDE_TIMEOUT_SEC: float = Field(default=1200.0)
    # Orion's consult turn is a durable run (consult.orion_turn): this is its budget per attempt.
    # The GPU pool queue wait is not counted, and durable-runs retries a failed attempt -- and a
    # cut-short one, handing the cut attempt's findings to the retry (the last attempt keeps the
    # cut-short text). 3600 s
    # (Juniper 2026-11-12, the most the brief allows): Hub keeps 330 s for finalize, so Orion digs
    # ~54 min an attempt. 900 s left 540 s, and Orion's curiosity digs take a median 1052 s.
    HUB_CONSULT_ORION_TIMEOUT_SEC: float = Field(default=3600.0)
    # orion-durable-runs' HTTP API (submit + read back Orion's consult turn runs).
    HUB_CONSULT_DURABLE_URL: str = Field(default="http://127.0.0.1:8124")
    # A source not started within this window expires (never started).
    HUB_CONSULT_SOURCE_MAX_AGE_HOURS: float = Field(default=72.0)
    HUB_CONSULT_NOTIFY_TIMEOUT_SEC: float = Field(default=20.0)
    # ── Session threads (scripts/session_roundup_loop.py) ─────────────
    # Coding sessions write to Orion (POST /api/session-threads/message); Hub holds each message
    # and, once per interval, submits durable Orion turns (session_roundup.orion_turn) over the held
    # threads, up to MAX_CONCURRENT at once. Nothing held: nothing submitted. Needs the curiosity turn loop
    # (HUB_CURIOSITY_INVESTIGATION_ENABLED + HUB_CURIOSITY_KICKOFF_VIA_CORTEX), like consults.
    # Design: docs/superpowers/specs/2026-11-15-session-threads-design.md.
    HUB_SESSION_ROUNDUP_ENABLED: bool = Field(default=True)
    # One round-up per bucket of this many seconds (300: every 5 minutes, aligned to UTC; was 900 until 2026-12-08).
    HUB_SESSION_ROUNDUP_INTERVAL_SEC: float = Field(default=300.0)
    HUB_SESSION_ROUNDUP_TICK_SEC: float = Field(default=120.0)
    # The most round-ups in flight at once. Each holds one agent-class GPU lease (seats: circe gpu1 agent,
    # gpu2 agent-gpu2, hecate agent-deep when lent, circe gpu0 chat when lent; never gpu3). 3 = one per agent seat;
    # a round past the free seats waits in the GPU pool's queue. 1 = one round at a time (the old behavior).
    HUB_SESSION_ROUNDUP_MAX_CONCURRENT: int = Field(default=3, ge=1, le=8)
    # Orion's round-up turn budget per attempt (s). durable-runs retries a failed attempt. 7200 = a two-hour review
    # (2026-12-16, Juniper): ~108 min of tool-loop time + ~6 min warm-up + the 330 s finalize reserve + 30 s grace.
    # 7200 is also the most the brief accepts (orion/schemas/session_roundup_run.py).
    HUB_SESSION_ROUNDUP_ORION_TIMEOUT_SEC: float = Field(default=7200.0)
    # A round still waiting or retrying this long after its bucket started is failed by durable-runs
    # (the run's admission deadline); its threads are held for the next round-up. 27000 (7.5 h) fits three 2 h attempts.
    HUB_SESSION_ROUNDUP_RUN_DEADLINE_SEC: float = Field(default=27000.0)
    # The most characters one round-up prompt holds (the brief allows 120000). Threads that do not
    # fit stay held for the next hour, oldest first.
    HUB_SESSION_ROUNDUP_PROMPT_MAX_CHARS: int = Field(default=100000)
    # Orion's questions also go on the pull request as a GitHub comment (ORION_GITHUB_TOKEN).
    HUB_SESSION_ROUNDUP_PR_COMMENTS: bool = Field(default=True)
    # Chain a fresh sandboxed fix turn (orion_pr_fix.orion_turn) when Orion's review on an
    # Orion-authored PR raises questions. False: review still runs, no automatic fix turn.
    HUB_ORION_PR_FIX_ENABLED: bool = Field(default=True)
    # The only repo Hub comments on. A session's pr_url never picks the target.
    HUB_SESSION_ROUNDUP_GITHUB_REPO: str = Field(default="junebug-junie/Orion-Sapienform")
    HUB_SESSION_ROUNDUP_DURABLE_URL: str = Field(default="http://127.0.0.1:8124")
    # The receipt names the next round-up in UTC and in this zone.
    HUB_SESSION_ROUNDUP_TZ: str = Field(default="America/Denver")
    # After a parsed review of a code diff, Hub peels the body_change fence, stores a pending
    # body_change_review_event row, and submits pr.review_brief. false: reviews continue, no brief.
    # Default false until the migration is applied and one live round shows the preview log,
    # one written brief, and one dig line. On would write that table before it exists.
    BODY_CHANGE_REVIEW_BRIEF_ENABLED: bool = Field(default=True)
    # Backfill (scripts/session_pr_backfill.py, issue #4062): a pull request whose hook never reached Hub
    # still gets a thread. Each round-up tick, at most once per INTERVAL, Hub lists the repo's open PRs
    # (opened within OPEN_MAX_AGE_DAYS) and PRs merged within MERGED_HOURS on GitHub (ORION_GITHUB_TOKEN)
    # and opens a thread for any with none, at most MAX_PER_RUN per run (1: at most one late PR per
    # 15-min round-up, so a backlog never fills one round's prompt). Read-only on GitHub.
    HUB_SESSION_PR_BACKFILL_ENABLED: bool = Field(default=True)
    HUB_SESSION_PR_BACKFILL_INTERVAL_SEC: float = Field(default=900.0)
    HUB_SESSION_PR_BACKFILL_MAX_PER_RUN: int = Field(default=1)
    HUB_SESSION_PR_BACKFILL_MERGED_HOURS: float = Field(default=48.0)
    HUB_SESSION_PR_BACKFILL_OPEN_MAX_AGE_DAYS: float = Field(default=14.0)
    # The Claude usage meter (orion-cocreation-signals). The budget gate reads it.
    CHANNEL_CLAUDE_LIMIT: str = Field(default="orion:substrate:claude_limit")

    HUB_AITOWN_ENABLED: bool = Field(
        default=True,
        alias="HUB_AITOWN_ENABLED",
    )
    HUB_AITOWN_UI_URL: str = Field(
        default="http://127.0.0.1:5173",
        alias="HUB_AITOWN_UI_URL",
    )
    HUB_AITOWN_CONVEX_URL: str = Field(
        default="",
        alias="HUB_AITOWN_CONVEX_URL",
        description="Self-hosted Convex base URL for AI Town status + /aitown-convex proxy.",
    )
    HUB_AITOWN_ADMIN_KEY: str = Field(
        default="",
        alias="HUB_AITOWN_ADMIN_KEY",
        description="Optional Convex admin key for richer /api/aitown/status probes.",
    )
    HUB_AITOWN_WORLD_ID: str = Field(
        default="",
        alias="HUB_AITOWN_WORLD_ID",
        description="Optional AI Town world id (status display only; not a secret).",
    )
    HUB_DEV_UNIVERSE_URL: str = Field(
        default="http://100.92.216.81:8790",
        alias="HUB_DEV_UNIVERSE_URL",
        description=(
            "Claude universe map server (orion/dev_universe/serve.py on athena). The Sessions tab "
            "reads its /sessions.json server-side and opens its pages in a new tab. Empty hides the data."
        ),
    )
    # Daily work-in-play page (scripts/arcs_roundup_loop.py). Rollback flag, not a rollout flag.
    HUB_ARCS_ROUNDUP_ENABLED: bool = Field(default=True, alias="HUB_ARCS_ROUNDUP_ENABLED")
    HUB_ARCS_ROUNDUP_TZ: str = Field(default="America/Denver", alias="HUB_ARCS_ROUNDUP_TZ")
    HUB_ARCS_ROUNDUP_HOUR: int = Field(default=6, alias="HUB_ARCS_ROUNDUP_HOUR")

    # --- Self-observability (hub presence) ---
    HUB_PRESENCE_WRITER_ENABLED: bool = Field(
        default=True,
        alias="HUB_PRESENCE_WRITER_ENABLED",
    )
    # Per-minute "Juniper is looking at the Hub" heartbeats -> hub_attention_minute
    # (scripts/hub_attention_routes.py). Off = the route drops beats and tells the
    # browser to stop sending them.
    HUB_ATTENTION_TRACKER_ENABLED: bool = Field(
        default=True,
        alias="HUB_ATTENTION_TRACKER_ENABLED",
    )

    WORLD_PULSE_UI_FIXTURE_RUN_ENABLED: bool = Field(
        default=True,
        alias="WORLD_PULSE_UI_FIXTURE_RUN_ENABLED",
    )
    SOCIAL_MEMORY_BASE_URL: str = Field(
        default="http://orion-social-memory:8765",
        alias="SOCIAL_MEMORY_BASE_URL",
    )
    SELF_EXPERIMENTS_BASE_URL: str = Field(
        default="http://orion-self-experiments:7172",
        alias="SELF_EXPERIMENTS_BASE_URL",
    )
    SELF_EXPERIMENTS_TIMEOUT_SEC: float = Field(default=6.0, alias="SELF_EXPERIMENTS_TIMEOUT_SEC")

    # Embodied-presence enrichment for endogenous_outreach.py's prompt (2026-08-25,
    # docs/superpowers/specs/2026-08-21-seeing-juniper-identity-and-situated-
    # observation-design.md section 6.3). Same stream_id convention orion-cortex-
    # exec's own situation-perception context uses (orion.situational.context's
    # `orion_situation_perception_stream_id`, default "cam0") -- one camera today,
    # kept as its own setting rather than sharing a cross-service default so the
    # two can diverge later without coupling.
    ENDOGENOUS_OUTREACH_PERCEPTION_STREAM_ID: str = Field(
        default="cam0", alias="ENDOGENOUS_OUTREACH_PERCEPTION_STREAM_ID"
    )

    # orion-juniper-affective-state (circe) -- the "Affect check" toggle in
    # the Vision panel calls POST /v1/juniper/affect/capture_and_assess on
    # this base. Long timeout on purpose: that call is synchronous through a
    # live webcam+mic capture on carbon AND a GPU inference call on circe.
    # 240s, not the earlier 120s (review finding, 2026-08-22): the
    # backend's own worst-case SEQUENTIAL sum is retina's
    # RETINA_CLIP_RPC_TIMEOUT_S (60s) + PERCEPT_STORE_TIMEOUT_SEC (15s) +
    # AFFECTGPT_RPC_TIMEOUT_S (120s) = ~195s -- a 120s Hub-side timeout could
    # fire and show "failed" on a request that was actually still
    # succeeding underneath, with no way for the UI to tell the difference.
    JUNIPER_AFFECTIVE_STATE_BASE_URL: str = Field(
        default="", alias="JUNIPER_AFFECTIVE_STATE_BASE_URL"
    )
    JUNIPER_AFFECTIVE_STATE_TIMEOUT_SEC: float = Field(
        default=240.0, alias="JUNIPER_AFFECTIVE_STATE_TIMEOUT_SEC"
    )

    # Ambient (recurring) capture toggle -- see scripts/vision_affect_ambient.py
    # module docstring for the full design (2026-08-22 correction: this is
    # the real toggle Juniper actually asked for, not the one-shot button
    # this shipped as at first). Loop always runs once Hub starts (gated by
    # JUNIPER_AFFECTIVE_STATE_BASE_URL being configured); state.enabled is
    # what the toggle route actually flips.
    AFFECT_AMBIENT_ENABLED: bool = Field(
        default=True,
        alias="AFFECT_AMBIENT_ENABLED",
        description="Master switch for starting the loop task at all -- NOT the same as the runtime on/off toggle (state.enabled), which always starts False.",
    )
    # Juniper's explicit choice, 2026-08-22: densest of three offered
    # options, accepting the tight margin over a single capture's own
    # worst-case duration (~195s) on purpose.
    AFFECT_AMBIENT_INTERVAL_SEC: float = Field(default=300.0, alias="AFFECT_AMBIENT_INTERVAL_SEC")
    # How often the loop checks state.enabled/due -- decoupled from
    # INTERVAL_SEC so toggling off takes effect in ~this long, not up to a
    # full interval later.
    AFFECT_AMBIENT_POLL_SEC: float = Field(default=5.0, alias="AFFECT_AMBIENT_POLL_SEC")

    # Per-chat-turn affect bracket (scripts/chat_turn_affect.py): one capture
    # fired as an Orion-mode turn starts, one as it finishes, joined by the
    # turn's own correlation_id. Distinct from AFFECT_AMBIENT_* above, which
    # is a wall-clock loop untethered from any conversation -- both can be on
    # at once and share one exclusive capture slot.
    #
    #   off   -- never fire (fail-closed default for any unrecognized value)
    #   voice -- only turns Juniper actually spoke into the mic  [default]
    #   all   -- every Orion-mode turn, typed included
    #
    # "voice" is the default rather than "all" because the mic press is an
    # explicit, physical, per-turn consent action; typing into an
    # already-open tab is not. Widening is a deliberate operator decision.
    AFFECT_CHAT_TURN_SCOPE: str = Field(
        default="voice", alias="AFFECT_CHAT_TURN_SCOPE"
    )

    # Vision panel camera dropdown -- "Carbon (live)" / "Carbon (affect
    # snapshot)" (2026-08-22, Juniper's ask: "port that into hub's camera
    # drop down"). scripts/vision_frame_cache.py subscribes to the bus
    # (orion:vision:frames) to remember the latest frame pointer per stream
    # -- see that module's docstring for why (no persisted "latest frame"
    # lookup exists anywhere else in this repo). Scoped to an explicit
    # allowlist, not every stream in the mesh -- cam0 alone publishes far
    # more traffic than this panel has any use for.
    VISION_FRAME_CACHE_ENABLED: bool = Field(default=True, alias="VISION_FRAME_CACHE_ENABLED")
    VISION_FRAME_CACHE_STREAM_IDS: str = Field(
        # orion-body: the Hermes car C920 (body car Phase 3 spec §3.1).
        default="carbon,walkway,doorbell,cam0,orion-body",
        alias="VISION_FRAME_CACHE_STREAM_IDS",
        description="Comma-separated stream_ids to cache the latest frame pointer for.",
    )
    # Matches orion-vision-retina's own CHANNEL_RETINA_PUB default.
    VISION_FRAME_CHANNEL: str = Field(default="orion:vision:frames", alias="VISION_FRAME_CHANNEL")

    # Where /api/vision/carbon/latest-frame/image fetches the actual JPEG
    # bytes from, server-side -- the browser never talks to percept-store
    # directly. Same base-URL convention as orion-vision-retina's own
    # RETINA_PERCEPT_STORE_URL (includes the /percepts suffix already).
    PERCEPT_STORE_BASE_URL: str = Field(default="", alias="PERCEPT_STORE_BASE_URL")
    PERCEPT_STORE_TIMEOUT_SEC: float = Field(default=10.0, alias="PERCEPT_STORE_TIMEOUT_SEC")
    PERCEPT_STORE_TOKEN: str = Field(default="", alias="PERCEPT_STORE_TOKEN")

    # Vision panel "Walkway (live)" (2026-10-15). The walkway retina runs on
    # athena and its frame pointers carry only a local image_path in this
    # shared frames dir (no percept-store sha256); docker-compose mounts it
    # read-only at the same path. Frames are served only from directly
    # inside this dir (scripts/vision_live_frame.py), downscaled to at most
    # HUB_VISION_LIVE_MAX_WIDTH px (0 = no downscale), and the panel marks a
    # stream STALE once Hub has seen no new pointer for HUB_VISION_LIVE_STALE_SEC.
    HUB_VISION_FRAMES_DIR: str = Field(
        default="/mnt/telemetry/vision/frames", alias="HUB_VISION_FRAMES_DIR"
    )
    HUB_VISION_LIVE_MAX_WIDTH: int = Field(default=1280, alias="HUB_VISION_LIVE_MAX_WIDTH")
    HUB_VISION_LIVE_STALE_SEC: float = Field(default=10.0, alias="HUB_VISION_LIVE_STALE_SEC")

    # Walkway ask card pictures (scripts/ask_routes.py GET /api/vision/crop-
    # thumbs/{sha256}). orion-vision-host writes one small JPEG per EMBEDDED
    # crop here (never a no-embed-zone/patio box) and prunes them after 10
    # days; docker-compose mounts it read-only at the same path.
    HUB_VISION_CROP_THUMB_DIR: str = Field(
        default="/mnt/telemetry/orion-vision-host/crop_thumbs", alias="HUB_VISION_CROP_THUMB_DIR"
    )
    # Walkway story pictures of the moment (scripts/motion_story_routes.py GET
    # /api/vision/motion-stories/{story_id}/strip/{name}). orion-sql-writer
    # writes up to 4 crops + one boxed full frame per published story here;
    # docker-compose mounts it read-only at the same path.
    HUB_VISION_STORY_STRIP_DIR: str = Field(
        default="/mnt/telemetry/vision/story_strips", alias="HUB_VISION_STORY_STRIP_DIR"
    )
    # Memory confirmation loop (2026-10-06): Confirm / Revise / Reject on "Orion is asking" memory
    # cards (POST /api/asks/{id}/resolve -> attention_loop_outcome + orion:attention:loop_outcome).
    # Kill switch: false returns 404 from the resolve route; the cards stay open, unanswered.
    MEMORY_CONFIRMATION_LOOP_ENABLED: bool = Field(default=True, alias="MEMORY_CONFIRMATION_LOOP_ENABLED")

    # --- Biometrics Cache (Hub) ---
    BIOMETRICS_ENABLED: bool = Field(default=True, alias="BIOMETRICS_ENABLED")
    BIOMETRICS_STALE_AFTER_SEC: float = Field(default=60.0, alias="BIOMETRICS_STALE_AFTER_SEC")
    BIOMETRICS_NO_SIGNAL_AFTER_SEC: float = Field(default=600.0, alias="BIOMETRICS_NO_SIGNAL_AFTER_SEC")
    # circe inherited atlas's weight 2026-08-21: atlas is decommissioned
    # (config/biometrics/node_catalog.yaml), circe is now the fleet's
    # dominant GPU node. Exact-match lookup (biometrics_cache.py's
    # role_weights.get(node, 1.0)), not substring -- a node missing from
    # this dict silently gets the 1.0 fallback, not 0.0.
    BIOMETRICS_ROLE_WEIGHTS_JSON: str = Field(
        default='{"circe":0.6,"athena":0.4}',
        alias="BIOMETRICS_ROLE_WEIGHTS_JSON",
    )
    # --- Cabinet Nano sensors (Hub operator tab; host bind-mount) ---
    # Same host paths as orion-biometrics. Written by
    # scripts/orion_cabinet_sensor_reader.py → /run/orion-sensors/*.json.
    CABINET_SENSORS_PATH: str = Field(
        default="/run/orion-sensors/latest.json",
        alias="CABINET_SENSORS_PATH",
    )
    CABINET_BOOT_PATH: str = Field(
        default="/run/orion-sensors/boot.json",
        alias="CABINET_BOOT_PATH",
    )
    CABINET_SENSORS_B_PATH: str = Field(
        default="",
        alias="CABINET_SENSORS_B_PATH",
    )
    CABINET_BOOT_B_PATH: str = Field(
        default="",
        alias="CABINET_BOOT_B_PATH",
    )
    CABINET_SENSORS_STALE_AFTER_SEC: float = Field(
        default=10.0,
        alias="CABINET_SENSORS_STALE_AFTER_SEC",
    )
    # Local day boundary for the Hub Energy strip's daily kWh bars (Postgres AT TIME ZONE name).
    HUB_ENERGY_TIMEZONE: str = Field(default="America/Denver", alias="HUB_ENERGY_TIMEZONE")
    HUB_ENERGY_BILL_INBOX_DIR: str = Field(
        default="/var/lib/orion/energy-bill-inbox", alias="HUB_ENERGY_BILL_INBOX_DIR"
    )
    # Host ambient-audio snapshot plus biometrics-summary history for Cabinet.
    AMBIENT_AUDIO_PATH: str = Field(
        default="/run/orion-audio/latest.json",
        alias="AMBIENT_AUDIO_PATH",
    )
    AMBIENT_AUDIO_STALE_AFTER_SEC: float = Field(
        default=5.0,
        alias="AMBIENT_AUDIO_STALE_AFTER_SEC",
    )
    # Host reader's live PCM slot ring (tmpfs) for the Cabinet Audio listen button.
    AMBIENT_AUDIO_LIVE_DIR: str = Field(
        default="/run/orion-audio/live",
        alias="AMBIENT_AUDIO_LIVE_DIR",
    )
    CABINET_AMBIENT_HISTORY_NODE: str = Field(
        default="athena",
        alias="CABINET_AMBIENT_HISTORY_NODE",
    )
    # Office SHT40 (pan-1 Nano ESP32) -> orion-office-env -> Postgres office_env_sample.
    OFFICE_ENV_NODE: str = Field(default="pan-1", alias="OFFICE_ENV_NODE")
    OFFICE_ENV_HISTORY_MAX_POINTS: int = Field(default=800, ge=1, alias="OFFICE_ENV_HISTORY_MAX_POINTS")
    # Publisher cadence is 30 s; 3 missed publishes => the Office strip reads stale.
    OFFICE_ENV_STALE_AFTER_SEC: float = Field(default=90.0, alias="OFFICE_ENV_STALE_AFTER_SEC")
    CABINET_AMBIENT_HISTORY_MAX_POINTS: int = Field(
        default=800,
        ge=1,
        alias="CABINET_AMBIENT_HISTORY_MAX_POINTS",
    )

    # --- Biometrics preview/modal (Cognitive EKG toggle + deep-inspect modal) ---
    # Athena's own orion-biometrics is local (127.0.0.1:8100, hardcoded in
    # biometrics_node_client.py); circe's is cross-host over tailscale. This is
    # circe's real per-service IP (NOT the shared bus/Redis host
    # 100.92.216.81) -- confirmed against JUNIPER_AFFECTIVE_STATE_BASE_URL,
    # HUB_AITOWN_CONVEX_URL, and the diffusion-host circe endpoint, all on
    # 100.112.254.99.
    CIRCE_BIOMETRICS_BASE_URL: str = Field(
        default="http://100.112.254.99:8100",
        alias="CIRCE_BIOMETRICS_BASE_URL",
    )
    # hecate (Inspur NF5288M5, added 2026-10-03), tailscale 100.87.202.68. Its
    # orion-biometrics may not be deployed yet; until it is, the Hub shows hecate as
    # unreachable and still shows its PDU-proxied wattage from athena's cluster read.
    HECATE_BIOMETRICS_BASE_URL: str = Field(
        default="http://100.87.202.68:8100",
        alias="HECATE_BIOMETRICS_BASE_URL",
    )
    BIOMETRICS_NODE_CLIENT_TIMEOUT_SEC: float = Field(
        default=5.0,
        alias="BIOMETRICS_NODE_CLIENT_TIMEOUT_SEC",
    )
    # /induction runs a synchronous SQLAlchemy query (the shared
    # latest_biometrics_induction_by_node helper) off the event loop in a
    # worker thread. Two independent bounds, because they fail differently:
    # the statement_timeout stops a runaway query from holding a Postgres
    # backend (and its parallel workers) after the requester is gone, while
    # the asyncio timeout stops the *route* from hanging on a thread that is
    # blocked before the query even starts (pool checkout, TCP connect).
    # These bound a HANG; they do not detect a missing index, and the
    # earlier version of this comment wrongly claimed they did. Measured live
    # 2026-09-03 with every index path disabled, the read still completes in
    # 163ms (1 node) / 422ms (3 nodes) -- comfortably inside both bounds. A
    # dropped index produces no timeout and no log line here at all; it is
    # orion-sql-writer's boot check (app/main.py) that reports that, not
    # these. Sized instead for the failures they DO cover: a query that
    # outlives its usefulness, and a worker thread stuck before the query
    # starts.
    BIOMETRICS_INDUCTION_STATEMENT_TIMEOUT_MS: int = Field(
        default=2000,
        ge=1,
        alias="BIOMETRICS_INDUCTION_STATEMENT_TIMEOUT_MS",
    )
    BIOMETRICS_INDUCTION_FETCH_TIMEOUT_SEC: float = Field(
        default=3.0,
        gt=0,
        alias="BIOMETRICS_INDUCTION_FETCH_TIMEOUT_SEC",
    )
    # GPU lane labels: derived from the GPU pool's live state (stage 5.5), no env keys.

    # --- Organ signal gateway inspect (Phase 2b Hub) ---
    SIGNALS_INSPECT_ENABLED: bool = Field(default=True, alias="SIGNALS_INSPECT_ENABLED")
    SIGNALS_INSPECT_SUBSCRIBE_PATTERN: str = Field(
        default="orion:signals:*",
        alias="SIGNALS_INSPECT_SUBSCRIBE_PATTERN",
    )
    SIGNALS_INSPECT_WINDOW_SEC: float = Field(default=45.0, alias="SIGNALS_INSPECT_WINDOW_SEC")
    SIGNALS_TRACE_CACHE_ENABLED: bool = Field(default=True, alias="SIGNALS_TRACE_CACHE_ENABLED")
    TRACE_CACHE_MAX_TRACES: int = Field(default=200, alias="TRACE_CACHE_MAX_TRACES")
    TRACE_CACHE_TTL_SEC: float = Field(default=300.0, alias="TRACE_CACHE_TTL_SEC")
    TRACE_CACHE_MAX_SIGNALS_PER_TRACE: int = Field(default=64, alias="TRACE_CACHE_MAX_SIGNALS_PER_TRACE")

    # --- Cognition trace cache (Runtime Trace Nexus A4) ---
    COGNITION_TRACE_CACHE_ENABLED: bool = Field(default=True, alias="COGNITION_TRACE_CACHE_ENABLED")
    COGNITION_TRACE_CACHE_MAX: int = Field(default=200, alias="COGNITION_TRACE_CACHE_MAX")
    COGNITION_TRACE_CACHE_TTL_SEC: float = Field(default=300.0, alias="COGNITION_TRACE_CACHE_TTL_SEC")
    COGNITION_TRACE_SUBSCRIBE_CHANNEL: str = Field(
        default="orion:cognition:trace",
        alias="COGNITION_TRACE_SUBSCRIBE_CHANNEL",
    )
    COGNITION_TRACE_API_DEBUG: bool = Field(default=False, alias="COGNITION_TRACE_API_DEBUG")

    # --- Embodiment outcome trace (mind-to-sprite bridge; default-off, fail-open) ---
    EMBODIMENT_OUTCOME_TRACE_ENABLED: bool = Field(
        default=False, alias="EMBODIMENT_OUTCOME_TRACE_ENABLED"
    )
    EMBODIMENT_OUTCOME_CHANNEL: str = Field(
        default="orion:embodiment:outcome", alias="EMBODIMENT_CHANNEL_OUTCOME"
    )
    EMBODIMENT_OUTCOME_CACHE_MAX: int = Field(default=200, alias="EMBODIMENT_OUTCOME_CACHE_MAX")

    # --- OpenTelemetry / Grafana (operator deep links; spec Phase 1) ---
    HUB_OTEL_GRAFANA_BASE_URL: str = Field(
        default="http://100.92.216.81:3001",
        alias="HUB_OTEL_GRAFANA_BASE_URL",
        description="Grafana base URL (e.g. http://100.92.216.81:3001) for Tempo Explore links from Hub. Athena is headless, so this is the Tailscale address.",
    )
    HUB_OTEL_GRAFANA_DATASOURCE_UID: str = Field(
        default="tempo",
        alias="HUB_OTEL_GRAFANA_DATASOURCE_UID",
        description="Grafana Tempo datasource uid (must match Explore link target).",
    )
    HUB_OTEL_GRAFANA_ORG_ID: int = Field(
        default=1,
        ge=1,
        alias="HUB_OTEL_GRAFANA_ORG_ID",
        description="Grafana organization id for Explore URLs (default single-org).",
    )

    # --- In-app Notifications (Hub) ---
    NOTIFY_IN_APP_ENABLED: bool = Field(default=True, alias="NOTIFY_IN_APP_ENABLED")
    NOTIFY_IN_APP_CHANNEL: str = Field(default="orion:notify:in_app", alias="NOTIFY_IN_APP_CHANNEL")
    NOTIFY_IN_APP_MAX: int = Field(default=200, alias="NOTIFY_IN_APP_MAX")
    NOTIFY_TOAST_SECONDS: int = Field(default=8, alias="NOTIFY_TOAST_SECONDS")
    NOTIFY_BASE_URL: str = Field(default="http://orion-notify:7140", alias="NOTIFY_BASE_URL")
    NOTIFY_API_TOKEN: str = Field(default="", alias="NOTIFY_API_TOKEN")

    # Actions → Hub: when Juniper writes a Collapse Mirror, Hub injects it as a
    # You bubble in the live chat session and runs a chat-lane Orion reply.
    COLLAPSE_MIRROR_CHAT_REPLY_CHANNEL: str = Field(
        default="orion:hub:collapse_mirror:chat_reply",
        alias="COLLAPSE_MIRROR_CHAT_REPLY_CHANNEL",
    )
    # Wall-clock for Thought + harness on that reply. Live 2026-09-14: Thought
    # alone ~100s then harness ~6m; a 120s handler cancelled mid-turn. Default
    # 900s matches DEFAULT_TURN_TIMEOUT_SEC in collapse_mirror_chat_reply.py.
    HUB_COLLAPSE_MIRROR_CHAT_REPLY_TIMEOUT_SEC: float = Field(
        default=900.0,
        alias="HUB_COLLAPSE_MIRROR_CHAT_REPLY_TIMEOUT_SEC",
    )

    # --- Endogenous outreach (Orion speaks first; real deviation-tension trigger) ---
    # See scripts/endogenous_outreach.py. The only path by which Orion emits
    # chat text nobody asked for. Enabled in .env_example / the live .env; this
    # Field default stays False so an absent key fails closed rather than
    # silently enabling outreach.
    # --- Curiosity investigation (2026-08-26) -----------------------------
    # Orion spends a REAL unified turn looking at what it has been forming,
    # picks its own subject, researches it against its own stores, and records
    # what it worked out in its OWN FalkorDB graph so the next run is less
    # ignorant than this one. See scripts/curiosity_investigation.py for the
    # loop and the safety posture.
    # Default True, matching .env_example and production (aligned 2026-10-10:
    # feature flags ship ON, and scripts/check_settings_defaults.py
    # --example-drift fails CI if a code default drifts from .env_example).
    HUB_CURIOSITY_INVESTIGATION_ENABLED: bool = Field(
        default=True, alias="HUB_CURIOSITY_INVESTIGATION_ENABLED"
    )
    # How often the loop wakes to consider investigating. Cheap: the corpus is
    # only read once the cooldown/cap gates pass (that read is ~7.8s of
    # blocking IO over ~1.1 GB, so it must not happen per tick).
    HUB_CURIOSITY_INVESTIGATION_TICK_SEC: float = Field(
        default=300.0, alias="HUB_CURIOSITY_INVESTIGATION_TICK_SEC"
    )
    # Minimum gap between two investigations. Deliberately long: this is a real
    # turn on the same pipeline that serves Juniper, and an Orion that
    # investigates hourly is not curious, it is noisy.
    HUB_CURIOSITY_INVESTIGATION_MIN_COOLDOWN_SEC: float = Field(
        default=1800.0, alias="HUB_CURIOSITY_INVESTIGATION_MIN_COOLDOWN_SEC"
    )
    # Max investigations per day; -1 disables the cap.
    HUB_CURIOSITY_INVESTIGATION_DAILY_CAP: int = Field(
        default=7, alias="HUB_CURIOSITY_INVESTIGATION_DAILY_CAP"
    )
    # The hours, in HUB_ENDOGENOUS_OUTREACH_TZ, that the cap is spread across.
    # The cap alone was a budget and never a pace: it frees at local midnight,
    # so the loop spent all six of 2026-08-28's runs between 00:48 and 02:57 and
    # then sat blocked for twenty hours. Setting these makes the gap between
    # runs `window / cap`, with MIN_COOLDOWN_SEC as a floor.
    # START == END disables the window and restores the previous behaviour.
    # BOUNDED, because an out-of-range hour is a PERMANENT SILENT DEADLOCK
    # rather than a bad schedule: `START=24, END=25` puts zero of the 24 hours
    # inside the window, so every tick returns `outside_window` forever, logged
    # at INFO, indistinguishable from ordinary night blocking. Curiosity would
    # be dead with nothing saying so. `ge=-1` keeps -1 available as the disable
    # sentinel the sibling quiet-hours keys already use. A review finding.
    HUB_CURIOSITY_INVESTIGATION_WINDOW_START_HOUR: int = Field(
        default=-1, ge=-1, le=23,
        alias="HUB_CURIOSITY_INVESTIGATION_WINDOW_START_HOUR",
    )
    HUB_CURIOSITY_INVESTIGATION_WINDOW_END_HOUR: int = Field(
        default=-1, ge=-1, le=23,
        alias="HUB_CURIOSITY_INVESTIGATION_WINDOW_END_HOUR",
    )
    # Budgeted from the harness's OWN ceilings, not copied from outreach.
    # Measured live 2026-08-26: outreach's 300s is far too short for an
    # investigation, because an investigation actually uses tools. The first
    # real run spent 1.3s on pre-turn appraisal, 81s on the Thought stance, and
    # was still working at harness step 29 (Read, ToolSearch) when 300s cut it
    # off -- so Orion did the whole investigation and the answer was discarded.
    # A too-short ceiling here does not fail safe, it burns real compute and
    # throws the result away. This has to sit above the sum of the governor's
    # own budgets (HARNESS_FCC_TIMEOUT_SEC + VOICE_FINALIZE_TIMEOUT_SEC +
    # FINALIZE_REFLECT_TIMEOUT_SEC) plus the stance leg -- read them from
    # services/orion-harness-governor/.env_example rather than trusting a copy
    # here; the first of those has already drifted once from copies like this
    # one. Nobody is waiting on this turn; the loop's cooldown is 4h.
    HUB_CURIOSITY_INVESTIGATION_TIMEOUT_SEC: float = Field(
        default=8840.0, alias="HUB_CURIOSITY_INVESTIGATION_TIMEOUT_SEC"
    )
    HUB_CURIOSITY_INVESTIGATION_SESSION_ID: str = Field(
        default="orion_curiosity", alias="HUB_CURIOSITY_INVESTIGATION_SESSION_ID"
    )
    # WHICH GPU LANE ORION'S OWN TIME RUNS ON. Empty means "no override": the
    # unified turn keeps its default, which is the `harness` lane -- the SAME
    # worker (circe-worker-1, n_parallel 1) that serves Juniper's interactive
    # chat. Confirmed live 2026-09-03 via `GET /routes`: `chat` and `harness`
    # are both circe-worker-1, so every curiosity run -- up to
    # HUB_CURIOSITY_INVESTIGATION_DAILY_CAP of them a day -- held the one slot
    # Juniper types into.
    #
    # HOW LONG IT ACTUALLY HELD IT: measured 657-1176s of FCC time across the
    # six most recent completed runs. NOT the Hub-side
    # HUB_CURIOSITY_INVESTIGATION_TIMEOUT_SEC, which is only this loop's outer
    # wait -- the binding ceiling is HARNESS_FCC_TIMEOUT_SEC in the
    # harness-governor's env, and no literal for it belongs here (that key has
    # a single-source gate, and the comment on TIMEOUT_SEC above already
    # records that copies of it have drifted once).
    #
    # `agent` is circe-worker-agent-1 on :8015 (Qwen3.8-Flash-Next on Strata since 2026-10-31), a physically
    # separate worker, and as of 2026-09-03 it reports n_ctx=131072 -- the same
    # window as chat/harness, so moving here costs no context. That was NOT
    # true when the COMPUTE lane first started resolving (PR #2062 measured
    # 32768 there and a routed turn died on `Prompt is too long`); the value is
    # read live per-turn by `probe_route_runtime`, not assumed, so a worker
    # relaunched with a smaller window degrades loudly rather than silently.
    #
    # Route names come from `orion/llm/routes.py`, the vocabulary's single
    # owner. An unrecognised or system-only name resolves to None there and
    # this loop falls back to the default WITH a warning -- absent is not a
    # guess.
    HUB_CURIOSITY_INVESTIGATION_LLM_ROUTE: str = Field(
        default="agent", alias="HUB_CURIOSITY_INVESTIGATION_LLM_ROUTE"
    )
    # How much of Orion's own material to put in front of it. Enough to choose
    # between, few enough that the menu does not crowd out its self-model in
    # the turn's context. Sampled at RANDOM, not ranked -- any ordering would
    # be this code choosing for Orion by the back door.
    HUB_CURIOSITY_INVESTIGATION_CONCEPT_SAMPLE: int = Field(
        default=12, alias="HUB_CURIOSITY_INVESTIGATION_CONCEPT_SAMPLE"
    )
    HUB_CURIOSITY_INVESTIGATION_RELATION_SAMPLE: int = Field(
        default=6, alias="HUB_CURIOSITY_INVESTIGATION_RELATION_SAMPLE"
    )
    # Walkway (street) camera streams whose recent captions join curiosity's
    # study material, labelled as the street (2026-10-15). Newest 3 distinct
    # captions from the last 6 h. Empty string = off. Never a room camera.
    HUB_CURIOSITY_STREET_STREAM_IDS: str = Field(
        default="walkway,doorbell", alias="HUB_CURIOSITY_STREET_STREAM_IDS"
    )

    # --- World-pulse Stage 1 concept-read loop ----------------------------
    HUB_READING_DURABLE_URL: str = Field(
        default="http://127.0.0.1:8124", alias="HUB_READING_DURABLE_URL"
    )
    # Semantic search over verified readings (reading_results query=...). Empty
    # CHROMA or EMBED URL = search off; query calls then answer "unknown".
    HUB_READING_SEARCH_CHROMA_URL: str = Field(default="", alias="HUB_READING_SEARCH_CHROMA_URL")
    HUB_READING_SEARCH_EMBED_URL: str = Field(default="", alias="HUB_READING_SEARCH_EMBED_URL")
    HUB_READING_SEARCH_COLLECTION: str = Field(
        default="orion_reading_results", alias="HUB_READING_SEARCH_COLLECTION"
    )
    HUB_READING_SEARCH_MIN_SIMILARITY: float = Field(
        default=0.60, ge=0.0, le=1.0, alias="HUB_READING_SEARCH_MIN_SIMILARITY"
    )
    HUB_READING_SEARCH_INDEX_INTERVAL_SEC: float = Field(
        default=300.0, gt=0, alias="HUB_READING_SEARCH_INDEX_INTERVAL_SEC"
    )
    HUB_READING_SEARCH_INDEX_BATCH: int = Field(
        default=10, ge=1, le=50, alias="HUB_READING_SEARCH_INDEX_BATCH"
    )
    # Search by meaning over curiosity run write-ups (orion-introspect
    # `curiosity query=...`, scripts/curiosity_introspect_listener.py). Empty
    # CHROMA or EMBED URL = search off; query calls then answer "unknown".
    HUB_CURIOSITY_SEARCH_CHROMA_URL: str = Field(
        default="http://127.0.0.1:8500", alias="HUB_CURIOSITY_SEARCH_CHROMA_URL"
    )
    HUB_CURIOSITY_SEARCH_EMBED_URL: str = Field(
        default="http://127.0.0.1:8320/embedding", alias="HUB_CURIOSITY_SEARCH_EMBED_URL"
    )
    HUB_CURIOSITY_SEARCH_COLLECTION: str = Field(
        default="orion_curiosity", alias="HUB_CURIOSITY_SEARCH_COLLECTION"
    )
    HUB_CURIOSITY_SEARCH_MIN_SIMILARITY: float = Field(
        default=0.65, ge=0.0, le=1.0, alias="HUB_CURIOSITY_SEARCH_MIN_SIMILARITY"
    )
    HUB_CURIOSITY_SEARCH_INDEX_INTERVAL_SEC: float = Field(
        default=300.0, gt=0, alias="HUB_CURIOSITY_SEARCH_INDEX_INTERVAL_SEC"
    )
    HUB_CURIOSITY_SEARCH_INDEX_BATCH: int = Field(
        default=10, ge=1, le=50, alias="HUB_CURIOSITY_SEARCH_INDEX_BATCH"
    )
    # Internal documents by absolute path (orion/world_pulse_read/documents.py).
    # Comma-separated roots Hub may read under; empty disables document reading.
    HUB_READING_DOCUMENT_ROOTS: str = Field(
        default="/mnt/scripts/Orion-Sapienform,/mnt/orion-fcc/repo",
        alias="HUB_READING_DOCUMENT_ROOTS",
    )
    HUB_READING_DOCUMENT_EXTENSIONS: str = Field(
        default=".md,.markdown,.txt,.rst,.adoc", alias="HUB_READING_DOCUMENT_EXTENSIONS"
    )
    HUB_READING_DOCUMENT_MAX_BYTES: int = Field(
        default=49152, ge=1, alias="HUB_READING_DOCUMENT_MAX_BYTES"
    )

    def reading_document_policy(self):
        from orion.world_pulse_read.documents import DocumentPolicy

        return DocumentPolicy.from_values(
            roots=self.HUB_READING_DOCUMENT_ROOTS,
            extensions=self.HUB_READING_DOCUMENT_EXTENSIONS,
            max_bytes=self.HUB_READING_DOCUMENT_MAX_BYTES,
        )
    # Sibling of curiosity: same tick / Wallet / unified-turn lifecycle, a
    # different Redis prefix (Wallet A). Default True once the seed-queue
    # migration is applied (operator can still set false to pause).
    HUB_WORLD_PULSE_READ_ENABLED: bool = Field(
        default=True, alias="HUB_WORLD_PULSE_READ_ENABLED"
    )
    HUB_WORLD_PULSE_READ_TICK_SEC: float = Field(
        default=300.0, alias="HUB_WORLD_PULSE_READ_TICK_SEC"
    )
    # Hours in HUB_ENDOGENOUS_OUTREACH_TZ. START == END or -1 disables the
    # window. Bounded: an out-of-range hour is a permanent silent deadlock.
    HUB_WORLD_PULSE_READ_WINDOW_START_HOUR: int = Field(
        default=0, ge=-1, le=23,
        alias="HUB_WORLD_PULSE_READ_WINDOW_START_HOUR",
    )
    HUB_WORLD_PULSE_READ_WINDOW_END_HOUR: int = Field(
        default=0, ge=-1, le=23,
        alias="HUB_WORLD_PULSE_READ_WINDOW_END_HOUR",
    )
    HUB_WORLD_PULSE_READ_TIMEOUT_SEC: float = Field(
        default=3500.0, alias="HUB_WORLD_PULSE_READ_TIMEOUT_SEC"
    )
    HUB_WORLD_PULSE_READ_SESSION_ID: str = Field(
        default="orion_world_pulse_read", alias="HUB_WORLD_PULSE_READ_SESSION_ID"
    )
    HUB_WORLD_PULSE_READ_LLM_ROUTE: str = Field(
        default="agent", alias="HUB_WORLD_PULSE_READ_LLM_ROUTE"
    )
    # Bounded retry for transient turn failures, shared by Stage 1 and Stage 2.
    # 1 == terminal on first failure (pre-2026-09-19 behaviour).
    HUB_WORLD_PULSE_READ_MAX_ATTEMPTS: int = Field(
        default=3, ge=1, le=10, alias="HUB_WORLD_PULSE_READ_MAX_ATTEMPTS"
    )
    # Reads in flight at once, per stage (Stage 1 and Stage 2 each). Each tick polls
    # the in-flight turns first, then starts new ones while fewer than this are in
    # flight, so the GPU pool sees several agent holds and can spread them over
    # gpu1/gpu2/gpu0. 1 == one read at a time (pre-2026-10-14 behaviour).
    HUB_WORLD_PULSE_READ_MAX_IN_FLIGHT: int = Field(
        default=3, ge=1, le=8, alias="HUB_WORLD_PULSE_READ_MAX_IN_FLIGHT"
    )
    # Orion plays Zelda (2026-10-22, spec section F; scripts/retro_memory_export.py): one
    # deterministic summary per finished Retro session -> one memory_cards row (provenance
    # retro_play) + one retro_play_sessions row (Temporal Self source retro_play). Shipped ON;
    # false writes nothing (a leisure session's play act still closes, at 0).
    HUB_RETRO_MEMORY_EXPORT_ENABLED: bool = Field(
        default=True, alias="HUB_RETRO_MEMORY_EXPORT_ENABLED"
    )
    # Pending digest_item seeds older than this many days are marked
    # skipped/stale_digest_item on every Stage 1 tick. 0 disables.
    # See orion/world_pulse_read/queue.py skip_stale_digest_items.
    HUB_WORLD_PULSE_READ_DIGEST_ITEM_MAX_AGE_DAYS: float = Field(
        default=5.0, ge=0.0, alias="HUB_WORLD_PULSE_READ_DIGEST_ITEM_MAX_AGE_DAYS"
    )
    # --- World-pulse Stage 2 (Wallet B) -----------------------------------
    # Sibling of Stage 1. Isolated Redis prefix orion:wp_read:wallet_b:*.
    # Default True alongside Stage 1; operator can set false to pause.
    HUB_WORLD_PULSE_READ_STAGE2_ENABLED: bool = Field(
        default=True, alias="HUB_WORLD_PULSE_READ_STAGE2_ENABLED"
    )
    HUB_WORLD_PULSE_READ_STAGE2_TICK_SEC: float = Field(
        default=300.0, alias="HUB_WORLD_PULSE_READ_STAGE2_TICK_SEC"
    )
    HUB_WORLD_PULSE_READ_STAGE2_WINDOW_START_HOUR: int = Field(
        default=0, ge=-1, le=23,
        alias="HUB_WORLD_PULSE_READ_STAGE2_WINDOW_START_HOUR",
    )
    HUB_WORLD_PULSE_READ_STAGE2_WINDOW_END_HOUR: int = Field(
        default=0, ge=-1, le=23,
        alias="HUB_WORLD_PULSE_READ_STAGE2_WINDOW_END_HOUR",
    )
    HUB_WORLD_PULSE_READ_STAGE2_TIMEOUT_SEC: float = Field(
        default=3500.0, alias="HUB_WORLD_PULSE_READ_STAGE2_TIMEOUT_SEC"
    )
    HUB_WORLD_PULSE_READ_STAGE2_SESSION_ID: str = Field(
        default="orion_world_pulse_read_stage2",
        alias="HUB_WORLD_PULSE_READ_STAGE2_SESSION_ID",
    )
    HUB_WORLD_PULSE_READ_STAGE2_LLM_ROUTE: str = Field(
        default="agent", alias="HUB_WORLD_PULSE_READ_STAGE2_LLM_ROUTE"
    )
    HUB_WORLD_PULSE_READ_STAGE2_MAX_ROUND_TRIPS: int = Field(
        default=5, alias="HUB_WORLD_PULSE_READ_STAGE2_MAX_ROUND_TRIPS"
    )
    # Kill switch for reading relationship claims (orion/world_pulse_read/assertions.py):
    # the Stage 2 prompt block, journal writes, and Hub's reading assertion projector.
    HUB_WORLD_PULSE_READ_ASSERTIONS_ENABLED: bool = Field(
        default=True, alias="HUB_WORLD_PULSE_READ_ASSERTIONS_ENABLED"
    )
    # reading_meaning_target_v1 (Juniper 2026-10-14): a claim to an object offered by
    # meaning only may be accepted as associated_with when its quote names the subject.
    # false = those claims stay proposed again (the prompt says so too); links it already
    # made stay until withdrawn (scripts/reading_meaning_links.py withdraw).
    HUB_WORLD_PULSE_READ_MEANING_TARGET_LINKS_ENABLED: bool = Field(
        default=True, alias="HUB_WORLD_PULSE_READ_MEANING_TARGET_LINKS_ENABLED"
    )
    # Reading choice point (personality rev 4, Move 1): the Stage 2 prompt lists the links
    # Stage 1's read contained, and Orion's need_stage1_urls pick (or picking none) is published
    # as a PersonalityChoiceV1, lane reading. false = no list, no choice rows; hops unchanged.
    HUB_WORLD_PULSE_READ_CHOICE_ENABLED: bool = Field(
        default=True, alias="HUB_WORLD_PULSE_READ_CHOICE_ENABLED"
    )

    # The way round, part 6b (docs/superpowers/plans/2026-12-31-way-round-build.md): a reading is told Orion's live beliefs and wants, and
    # a chat turn of Juniper's the held wants that a stored link ties to its session (scripts/way_round_lists.py). false: both prompts
    # are the ones without it, and nothing is read for it.
    WAY_ROUND_SEATS_ENABLED: bool = Field(default=False, alias="WAY_ROUND_SEATS_ENABLED")

    # --- Orion's own graph ------------------------------------------------
    # `orion_worldview` is Orion's alone: it reads AND writes there, nothing in
    # it needs approval, and Hub only ever reads it back (every Hub query goes
    # out as GRAPH.RO_QUERY). `orion_substrate` is the shared, Juniper-curated
    # Concept Atlas, which Orion may read and must not corrupt -- enforced by a
    # FalkorDB ACL, not by convention. See orion/curiosity/worldview.py.
    #
    # HOST DEFAULTS TO THE LOOPBACK PORT MAPPING, NOT THE CONTAINER NAME, and
    # that is not a style choice: orion-athena-hub runs with
    # `network_mode: host`, so it cannot resolve `orion-athena-falkordb` at
    # all. Confirmed live 2026-08-26 -- name resolution fails, 127.0.0.1:6380
    # answers. The FCC sandbox reaches the same server as
    # `orion-athena-falkordb:6379` because IT is on app-net; the two halves of
    # this feature legitimately use different addresses for one server.
    HUB_CURIOSITY_GRAPH_HOST: str = Field(
        default="127.0.0.1", alias="HUB_CURIOSITY_GRAPH_HOST"
    )
    HUB_CURIOSITY_GRAPH_PORT: int = Field(default=6380, alias="HUB_CURIOSITY_GRAPH_PORT")
    HUB_CURIOSITY_GRAPH_OWN: str = Field(
        default="orion_worldview", alias="HUB_CURIOSITY_GRAPH_OWN"
    )
    HUB_CURIOSITY_GRAPH_ATLAS: str = Field(
        default="orion_substrate", alias="HUB_CURIOSITY_GRAPH_ATLAS"
    )
    # The ACL user Hub asserts on Orion's behalf. Hub itself connects as the
    # unrestricted `default` user (nopass on this deployment) -- these two are
    # the credential Hub GRANTS, never the one it uses.
    HUB_CURIOSITY_GRAPH_ORION_USER: str = Field(
        default="orion_curiosity", alias="HUB_CURIOSITY_GRAPH_ORION_USER"
    )
    HUB_CURIOSITY_GRAPH_ORION_PASSWORD: str = Field(
        default="", alias="HUB_CURIOSITY_GRAPH_ORION_PASSWORD"
    )
    # Hub serves the Atlas read-only over HTTP too; named in the prompt so
    # Orion has a second, credential-free way in.
    #
    # AS SEEN FROM ORION'S SANDBOX, which is why the name says so. This value
    # is only ever rendered INTO the prompt, and the prompt is executed by a
    # `claude -p` subprocess inside orion-athena-harness-governor on app-net --
    # not by Hub. Measured live 2026-08-26 from that container:
    # `host.docker.internal:8080` -> 200, `127.0.0.1:8080` -> connection
    # refused. Hub's own address for itself is the wrong answer here.
    HUB_CURIOSITY_SANDBOX_HUB_URL: str = Field(
        default="http://host.docker.internal:8080",
        alias="HUB_CURIOSITY_SANDBOX_HUB_URL",
    )
    # How many open priors to put in front of Orion, ordered by how uncertain
    # it said it was. Uncertainty orders the presentation; Orion still chooses.
    HUB_CURIOSITY_PRIOR_SAMPLE: int = Field(
        default=8, alias="HUB_CURIOSITY_PRIOR_SAMPLE"
    )
    # How many of those slots skip the uncertainty order and draw from the priors ranked past it
    # (per-run rotation). Without them a confident prior is never shown and never re-checked:
    # 72 of 119 live self-priors went unoffered across 140 runs (2026-10-16). 0 = off.
    HUB_CURIOSITY_PRIOR_COVERAGE_SLOTS: int = Field(
        default=2, alias="HUB_CURIOSITY_PRIOR_COVERAGE_SLOTS"
    )
    # A prior tested this many times with no status change stops competing for
    # the main list and is offered separately, with retiring it named as a real
    # outcome. 3 is a guess from the design doc and should be revisited against
    # real data -- it is not derived from anything measured.
    HUB_CURIOSITY_STALE_PRIOR_TESTS: int = Field(
        default=3, alias="HUB_CURIOSITY_STALE_PRIOR_TESTS"
    )
    # The curiosity spend log and value-ordered offer (P1 of
    # docs/superpowers/specs/2026-09-25-attention-with-stakes-design.md).
    # SPEND_LOG: record what each investigation run was offered and what it
    # moved, in nats (apply services/orion-sql-db/manual_migration_curiosity_spend_v1.sql
    # first; without it this is a logged no-op). VALUE_ORDER: offer priors by
    # expected belief change (entropy x measured learning yield) instead of raw
    # uncertainty, on a per-run random arm with P(value) = PROPENSITY. Off until
    # the replay (scripts/analysis/replay_curiosity_realized_nats.py) shows the
    # measurement is not degenerate. YIELD_WINDOW / YIELD_PSEUDO_TESTS: how many
    # recent tests a prior's yield is read over, and how many pool-average
    # tests pull a thinly-tested prior toward the pool. Hand-picked, disclosed.
    HUB_CURIOSITY_SPEND_LOG_ENABLED: bool = Field(
        default=True, alias="HUB_CURIOSITY_SPEND_LOG_ENABLED"
    )
    # Self-inquiry runs are measured like investigations: a decision row (arm self_inquiry, nothing
    # offered) at dispatch and a curiosity_run_outcomes row at turn end. Kept out of the value model's
    # history and the personality choice lanes. Needs the spend log on.
    # docs/superpowers/specs/2026-10-16-attention-world-candidates-design.md, "The self-inquiry gap".
    HUB_CURIOSITY_SELF_INQUIRY_OUTCOMES_ENABLED: bool = Field(
        default=True, alias="HUB_CURIOSITY_SELF_INQUIRY_OUTCOMES_ENABLED"
    )
    # Curiosity event wants step 2: after each finished curiosity turn, the curiosity lane judges the
    # finding (philosophical / operational / no_finding) and Hub scores how new it is to Orion, one row
    # in curiosity_finding_register. Embeds through HUB_CURIOSITY_SEARCH_EMBED_URL.
    HUB_CURIOSITY_FINDING_REGISTER_ENABLED: bool = Field(
        default=True, alias="HUB_CURIOSITY_FINDING_REGISTER_ENABLED"
    )
    # ON since 2026-11-04: the replay reported the measurement usable (see .env_example).
    HUB_CURIOSITY_VALUE_ORDER_ENABLED: bool = Field(
        default=True, alias="HUB_CURIOSITY_VALUE_ORDER_ENABLED"
    )
    # 1/3 since the replica arm went on (patch 3, 2026-11-04): value, replica and uncertainty each get
    # an equal share (uncertainty is the rest, 0.3334).
    HUB_CURIOSITY_VALUE_ORDER_PROPENSITY: float = Field(
        default=0.3333, ge=0.0, le=1.0, alias="HUB_CURIOSITY_VALUE_ORDER_PROPENSITY"
    )
    # The curiosity replica's arm (docs/superpowers/specs/2026-11-04-curiosity-replica-design.md):
    # on this share of investigate runs orion-mind's replica plans the top of the offer. Hub waits
    # at most PLAN_DEADLINE_SEC for the plan, then uses the uncertainty order and records why.
    # false: no run is drawn onto the arm (rule arms only, as before). Shipped ON.
    HUB_CURIOSITY_REPLICA_ARM_ENABLED: bool = Field(
        default=True, alias="HUB_CURIOSITY_REPLICA_ARM_ENABLED"
    )
    HUB_CURIOSITY_REPLICA_ARM_PROPENSITY: float = Field(
        default=0.3333, ge=0.0, le=1.0, alias="HUB_CURIOSITY_REPLICA_ARM_PROPENSITY"
    )
    HUB_CURIOSITY_REPLICA_PLAN_DEADLINE_SEC: float = Field(
        default=90.0, gt=0.0, le=300.0, alias="HUB_CURIOSITY_REPLICA_PLAN_DEADLINE_SEC"
    )
    HUB_CURIOSITY_YIELD_WINDOW: int = Field(
        default=3, ge=1, alias="HUB_CURIOSITY_YIELD_WINDOW"
    )
    HUB_CURIOSITY_YIELD_PSEUDO_TESTS: float = Field(
        default=2.0, ge=0.0, alias="HUB_CURIOSITY_YIELD_PSEUDO_TESTS"
    )
    # Let curiosity hold a scheduled investigation when orion-energy's stakes snapshot
    # says the house bill is at/over RMP's forecast. Off = curiosity unchanged.
    # A snapshot older than MAX_AGE_SEC never holds (scripts/energy_stakes_gate.py), and
    # the Energy strip shows its numbers as unknown/"stale since" (scripts/energy_routes.py).
    ORION_ENERGY_STAKES_ENABLED: bool = Field(default=False, alias="ORION_ENERGY_STAKES_ENABLED")
    ORION_ENERGY_STAKES_MAX_AGE_SEC: float = Field(
        default=1800.0, gt=0.0, alias="ORION_ENERGY_STAKES_MAX_AGE_SEC"
    )
    # Stopping points inside one turn: places Orion states what it just learned
    # and decides whether to keep pulling. Juniper's number. A cap exists so
    # the reasoning is inspectable rather than one long ramble; the real
    # ceiling is time (HARNESS_FCC_TIMEOUT_SEC), not steps. No literal here
    # on purpose -- that key is owned by the harness-governor's env and has
    # already drifted once from copies like this one.
    HUB_CURIOSITY_MAX_HOPS: int = Field(default=5, alias="HUB_CURIOSITY_MAX_HOPS")
    # The Postgres role the FCC sandbox's DSN authenticates as. Hub checks it
    # still EXISTS (through its own privileged pool) before spending a turn --
    # a dropped role would otherwise burn the whole budget discovering it
    # cannot authenticate and then journal an articulate paragraph about it.
    HUB_CURIOSITY_PG_READONLY_ROLE: str = Field(
        default="orion_readonly", alias="HUB_CURIOSITY_PG_READONLY_ROLE"
    )
    # May a finding turn into an unprompted message to Juniper? On by default,
    # matching .env_example and production (aligned 2026-10-10). This is the only part of the feature that reaches her, and it inherits
    # every endogenous-outreach gate (quiet hours, daily cap, cooldown) rather
    # than having its own.
    HUB_CURIOSITY_OUTREACH_ENABLED: bool = Field(
        default=True, alias="HUB_CURIOSITY_OUTREACH_ENABLED"
    )
    # Orion tells Juniper when a read changed them (scripts/reading_finding_outreach.py): a link a
    # read made (accepted + projected) or a belief a curiosity run moved while citing the read. One
    # message per read, through the endogenous outreach path; no daily cap / cooldown for this kind
    # (Juniper 2026-10-13), quiet hours / turn-in-flight / recent-chat still apply.
    HUB_READING_RESONANCE_ENABLED: bool = True
    HUB_READING_RESONANCE_SHARE_ENABLED: bool = False
    HUB_READING_RESONANCE_LANE: str = "agent"
    HUB_READING_RESONANCE_MAX_TOKENS: int = 900
    HUB_READING_RESONANCE_DAILY_MAX: int = 12

    HUB_READING_FINDING_OUTREACH_ENABLED: bool = Field(
        default=True, alias="HUB_READING_FINDING_OUTREACH_ENABLED"
    )
    HUB_READING_FINDING_OUTREACH_TICK_SEC: float = Field(
        default=300.0, alias="HUB_READING_FINDING_OUTREACH_TICK_SEC"
    )
    # Attention as the want competition, patch 2 (scripts/reading_event_wants.py): each finished read
    # posts an event want (family hub.world_pulse_read, event_ref world_pulse_read_seed:<id>, salience =
    # the links it made as a percentile of 30 days of reads) to the body economy. Shadow; Prime reads the
    # funded ones. Lookback = the family's 3 h window: an older read is no longer worth a want.
    HUB_READING_EVENT_WANTS_ENABLED: bool = Field(default=True, alias="HUB_READING_EVENT_WANTS_ENABLED")
    HUB_READING_EVENT_WANTS_TICK_SEC: float = Field(default=300.0, alias="HUB_READING_EVENT_WANTS_TICK_SEC")
    HUB_READING_EVENT_WANTS_LOOKBACK_SEC: float = Field(default=10800.0, alias="HUB_READING_EVENT_WANTS_LOOKBACK_SEC")
    # Curiosity event wants step 3 (scripts/curiosity_event_wants.py): a new philosophical finding
    # (curiosity_finding_register) whose novelty is in the top tenth of the last 30 days of philosophical
    # findings posts an event want (family hub.curiosity_finding, event_ref curiosity_run:<run_id>). Shadow;
    # Prime reads the funded ones. Lookback = the family's 12 h window.
    HUB_CURIOSITY_EVENT_WANTS_ENABLED: bool = Field(default=True, alias="HUB_CURIOSITY_EVENT_WANTS_ENABLED")
    HUB_CURIOSITY_EVENT_WANTS_TICK_SEC: float = Field(default=300.0, alias="HUB_CURIOSITY_EVENT_WANTS_TICK_SEC")
    HUB_CURIOSITY_EVENT_WANTS_LOOKBACK_SEC: float = Field(default=43200.0, alias="HUB_CURIOSITY_EVENT_WANTS_LOOKBACK_SEC")
    # Self-monitor E2 (scripts/self_monitor_questions.py): a faculty newly held broken/unreliable in
    # orion:self_monitor:latest mints ONE self-question (curiosity_self_questions, minted_by='orion'),
    # once per status episode; last-seen statuses persist in Redis. Unknown/stale state: nothing.
    SELF_MONITOR_QUESTIONS_ENABLED: bool = Field(default=True, alias="SELF_MONITOR_QUESTIONS_ENABLED")
    SELF_MONITOR_QUESTIONS_TICK_SEC: float = Field(default=900.0, alias="SELF_MONITOR_QUESTIONS_TICK_SEC")
    # The self-question door (scripts/self_question_door.py; spec 2026-11-25 self-reflection drift): every
    # Orion-written self-question is held until the finding-register judge (prompt v2, a passed model only)
    # labels it. philosophical -> admitted (pickable); operational -> routed (offered to the investigate
    # line as a self focus when the slot is free); a judge error stays held, unjudged after MAX_ATTEMPTS.
    # An operational finding demotes the admitted question it answered. false = every Orion question
    # pickable again, as before the door.
    CURIOSITY_SELF_QUESTION_DOOR_ENABLED: bool = Field(default=True, alias="CURIOSITY_SELF_QUESTION_DOOR_ENABLED")
    CURIOSITY_SELF_QUESTION_DOOR_TICK_SEC: float = Field(default=300.0, alias="CURIOSITY_SELF_QUESTION_DOOR_TICK_SEC")
    CURIOSITY_SELF_QUESTION_DOOR_MAX_ATTEMPTS: int = Field(default=3, alias="CURIOSITY_SELF_QUESTION_DOOR_MAX_ATTEMPTS")
    # A change recorded within this many hours is told (reads up to 7 days old are watched, so a
    # belief a run moves days after the read still counts). Older changes are never messaged.
    HUB_READING_FINDING_OUTREACH_LOOKBACK_HOURS: float = Field(
        default=48.0, alias="HUB_READING_FINDING_OUTREACH_LOOKBACK_HOURS"
    )
    # Composition failures (empty generation, ungrounded-signal refusal) before a finding is dropped.
    HUB_READING_FINDING_OUTREACH_MAX_ATTEMPTS: int = Field(
        default=3, alias="HUB_READING_FINDING_OUTREACH_MAX_ATTEMPTS"
    )
    # After a reading message reaches Juniper, the next waits this long (a PASS does not start
    # the wait; 0 = off). Stops the post-quiet-hours flood; derivation in .env_example.
    HUB_READING_FINDING_OUTREACH_MIN_SPACING_SEC: float = Field(
        default=6750.0, alias="HUB_READING_FINDING_OUTREACH_MIN_SPACING_SEC"
    )
    # Office camera design step C (scripts/office_reach_out.py): an office visit with a story
    # (vision_office_session: >= MIN_ENTRIES timeline entries over >= MIN_MINUTES) gets ONE Hub chat
    # message asking Juniper what she is up to, composed through the real unified turn, with the
    # camera's notes under it. No cooldown (Juniper 2026-11-05: every visit); the one daily cap, quiet hours,
    # turn-in-flight, recent-chat and arousal strained still hold it. Needs the reach-out columns
    # (manual_migration_vision_office_session_reach_out_v1.sql); without them nothing is sent.
    HUB_OFFICE_REACH_OUT_ENABLED: bool = Field(default=True, alias="HUB_OFFICE_REACH_OUT_ENABLED")
    # The same visit posts an event want (family perception.office, salience = activity novelty as a
    # percentile of 30 days of visits; nothing under 20 past visits). Shadow; Prime reads the funded ones.
    HUB_OFFICE_EVENT_WANTS_ENABLED: bool = Field(default=True, alias="HUB_OFFICE_EVENT_WANTS_ENABLED")
    HUB_OFFICE_REACH_OUT_TICK_SEC: float = Field(default=60.0, alias="HUB_OFFICE_REACH_OUT_TICK_SEC")
    # A visit that started longer ago than this is never messaged (a quiet-hours night holds at most this).
    HUB_OFFICE_REACH_OUT_LOOKBACK_HOURS: float = Field(default=12.0, alias="HUB_OFFICE_REACH_OUT_LOOKBACK_HOURS")
    HUB_OFFICE_REACH_OUT_MIN_ENTRIES: int = Field(default=4, alias="HUB_OFFICE_REACH_OUT_MIN_ENTRIES")
    HUB_OFFICE_REACH_OUT_MIN_MINUTES: float = Field(default=1.0, alias="HUB_OFFICE_REACH_OUT_MIN_MINUTES")
    # Composition failures (empty, PASS, no question, ungrounded name) before a visit is dropped.
    HUB_OFFICE_REACH_OUT_MAX_ATTEMPTS: int = Field(default=3, alias="HUB_OFFICE_REACH_OUT_MAX_ATTEMPTS")
    # Orion contractor peer (HelpRequest -> Cursor/Claude PeerBrief soft-nudge
    # on kickoff / self-inquiry). On by default (matches .env_example and
    # production, aligned 2026-10-10) — kill switch for the peer
    # hire path; when false, prompts never mention HelpRequest or load briefs.
    HUB_CURIOSITY_CONTRACTOR_PEER_ENABLED: bool = Field(
        default=True,
        alias="HUB_CURIOSITY_CONTRACTOR_PEER_ENABLED",
    )
    # Dream cycle v2 hypotheses on the world-curiosity kickoff. Each is shown
    # to Orion once (Hub stamps dream_hypothesis.offered_at), arm hidden; Orion
    # alone decides whether to form a :Prior from one. Needs
    # services/orion-sql-db/manual_migration_dream_cycle_v2.sql applied; a
    # missing table reads as "nothing to offer".
    HUB_DREAM_SERVICE_URL: str = Field(
        default="http://127.0.0.1:8620", alias="HUB_DREAM_SERVICE_URL"
    )

    HUB_CURIOSITY_DREAM_HYPOTHESES_ENABLED: bool = Field(
        default=True,
        alias="HUB_CURIOSITY_DREAM_HYPOTHESES_ENABLED",
    )
    HUB_CURIOSITY_DREAM_HYPOTHESES_PER_RUN: int = Field(
        default=3,
        alias="HUB_CURIOSITY_DREAM_HYPOTHESES_PER_RUN",
    )
    # Orion's Day corrections (orion/orion_day/corrections.py): the regular investigate
    # line, on a writable graph, claims up to 5 recorded letter corrections once, shows each
    # with its named priors' current confidence / times_tested, and stamps at turn end which
    # of those priors the run re-tested. Off = the section is never shown or claimed (the
    # record_correction tool still records). Needs
    # services/orion-sql-db/manual_migration_orion_day_correction_v1.sql.
    HUB_CURIOSITY_ORION_DAY_CORRECTIONS_ENABLED: bool = Field(
        default=True, alias="HUB_CURIOSITY_ORION_DAY_CORRECTIONS_ENABLED"
    )
    # Curiosity focus (orion/curiosity/focus.py): the queue_curiosity_focus introspect tool
    # (chat turns only) stores one pending question; the regular investigate line, on a
    # writable graph, takes it once after every gate and shows it first; turn end stamps the
    # disposition the run wrote (explored / set_aside:<reason>; none = unknown). Off = the tool
    # refuses and no run takes a focus (outcomes of already-taken ones are still stamped).
    # Needs services/orion-sql-db/manual_migration_curiosity_focus_request_v1.sql.
    HUB_CURIOSITY_FOCUS_ENABLED: bool = Field(
        default=True, alias="HUB_CURIOSITY_FOCUS_ENABLED"
    )
    # A curiosity run that began from a reverie question may end in one card for Juniper, at most one a day
    # (scripts/curiosity_ask_juniper.py). Off = no run is told it can ask and no card opens; answers to cards
    # already opened still come back.
    HUB_CURIOSITY_ASK_JUNIPER_ENABLED: bool = Field(
        default=True, alias="HUB_CURIOSITY_ASK_JUNIPER_ENABLED"
    )
    # Orion learns Juniper by guessing (docs/superpowers/specs/2026-12-29-orion-learns-juniper-by-guessing-design.md).
    # An answered question card becomes one episode_memory row with her exact words (orion/memory/episode/card_answer.py).
    # Off = answers stay on the card only; the pass after it is on again picks them up.
    HUB_ASK_ANSWER_MEMORY_ENABLED: bool = Field(default=True, alias="HUB_ASK_ANSWER_MEMORY_ENABLED")
    # A run that asks may write down what it thinks she will say; a second call to the same model, without Orion's
    # memories, guesses too; she taps the closer one after answering (scripts/juniper_guess.py). Off = no guess is asked
    # for, stored or shown, here or on the page of past questions, and no model is called. Rows stay, and so do the memory,
    # "Correct this" and "Forget this".
    HUB_JUNIPER_GUESS_ENABLED: bool = Field(default=True, alias="HUB_JUNIPER_GUESS_ENABLED")
    # "Forget this" keeps one-way marks of her words, so a copy of them is still kept off GitHub, and of the question, so it is not
    # asked again (scripts/taken_back.py). Off = Forget keeps no marks, and no check asks any that are there.
    HUB_TAKEN_BACK_MARKS_ENABLED: bool = Field(default=True, alias="HUB_TAKEN_BACK_MARKS_ENABLED")
    # Reveries that ask (2026-11-18 spec, Patch 1): orion-thought's reverie may queue its question
    # (invocation_context "reverie": origin forced self, never replaces a pending focus) at most this
    # many times in a rolling 24 h. 0 = refused. Same key and meaning as orion-thought's own cap (it
    # checks first; Hub holds it). While > 0 every investigate offer row records constants.reverie_focus
    # = "v1" (the three-arm test's switch moment, #3183); the arm draw and select_priors are untouched.
    ORION_REVERIE_FOCUS_MAX_PER_DAY: int = Field(
        default=3, ge=0, alias="ORION_REVERIE_FOCUS_MAX_PER_DAY"
    )

    # --- Orion's Day: the daily letter (living Prime Part 3) -----------------
    # Prime (orion-mind) decides when a letter is written and orders it over HTTP
    # (scripts/orion_day_order.py: GET /api/orion-day/letters/{date}, POST
    # /api/orion-day/letter-run). Hub gathers the day, submits the admitted
    # `orion_day.letter` durable run under Prime's run id, and emails the persisted
    # row (scripts/orion_day_mailer.py). Hub never submits a letter on its own.
    # Off = the order answers `refused` and no letter is emailed (the status endpoint
    # still answers). Needs services/orion-sql-db/manual_migration_orion_day_letter_v1.sql.
    HUB_ORION_DAY_ENABLED: bool = Field(default=True, alias="HUB_ORION_DAY_ENABLED")
    # Separate kill switch for the email only: runs still write the letter.
    HUB_ORION_DAY_EMAIL_ENABLED: bool = Field(default=True, alias="HUB_ORION_DAY_EMAIL_ENABLED")
    HUB_ORION_DAY_DURABLE_URL: str = Field(
        default="http://127.0.0.1:8124", alias="HUB_ORION_DAY_DURABLE_URL"
    )
    # How often the mailer sweeps the last few days for un-emailed letter rows (the durable
    # run-state hook emails sooner when curiosity's run-state listener is on).
    HUB_ORION_DAY_EMAIL_SWEEP_SEC: float = Field(default=900.0, gt=0, alias="HUB_ORION_DAY_EMAIL_SWEEP_SEC")
    # Wait between email attempts after notify did not answer email_status=sent.
    HUB_ORION_DAY_EMAIL_RETRY_SEC: float = Field(default=1800.0, gt=0, alias="HUB_ORION_DAY_EMAIL_RETRY_SEC")
    # Notify call timeout: the request carries inline images.
    HUB_ORION_DAY_NOTIFY_TIMEOUT_SEC: float = Field(default=60.0, gt=0, alias="HUB_ORION_DAY_NOTIFY_TIMEOUT_SEC")
    # The gate every act of Prime's passes (scripts/prime_gate.py): one record and one email to Juniper as Prime starts, waits, fails,
    # needs her or writes to her. Off = neither, and every act goes as before. Needs manual_migration_prime_gate_v1.sql.
    HUB_PRIME_GATE_ENABLED: bool = Field(default=True, alias="HUB_PRIME_GATE_ENABLED")
    # The emails only: the records are still written.
    HUB_PRIME_GATE_EMAIL_ENABLED: bool = Field(default=True, alias="HUB_PRIME_GATE_EMAIL_ENABLED")
    # Visual reveries attached inline (most salient chains first), read from
    # REVERIE_VISUAL_STORAGE_DIR and transcoded to JPEG <=1024px under this cap each.
    HUB_ORION_DAY_MAX_IMAGES: int = Field(default=6, ge=0, alias="HUB_ORION_DAY_MAX_IMAGES")
    HUB_ORION_DAY_IMAGE_MAX_BYTES: int = Field(default=450000, gt=0, alias="HUB_ORION_DAY_IMAGE_MAX_BYTES")
    # Temporal Self patch 4: the letter also reads the closed day from Orion's own chronology
    # (temporal_self_day, rendered with [arc:<id>] refs; orion/temporal_self/day_block.py), and
    # orion-durable-runs gates the note's arc citations. Kill switch: false = the letter as before.
    TEMPORAL_SELF_DAY_BLOCK_ENABLED: bool = Field(default=True, alias="TEMPORAL_SELF_DAY_BLOCK_ENABLED")
    # Integration patch 4: the letter reads the daily organ roundup (orion/dig/organs.py) and the email shows
    # it as "What each organ did". Kill switch: false = not read; the letter input keeps its old tail.
    ORION_DAY_ORGAN_ROUNDUP_ENABLED: bool = Field(default=True, alias="ORION_DAY_ORGAN_ROUNDUP_ENABLED")
    # Code-review body-change Patch 4: the letter cites body-touching review briefs from that Denver day.
    # Kill switch: false = not read. Briefs already written stay in the ledger and the SQL mirror.
    ORION_DAY_BODY_CHANGE_REVIEWS: bool = Field(default=True, alias="ORION_DAY_BODY_CHANGE_REVIEWS")
    # Soft Mind work-shape lines into the curiosity / self-inquiry role teach
    # (advisory only; Orion still authors :InvestigationRole / HelpRequest).
    # Default on; set false to leave motor kickoff prompts unchanged.
    HUB_CURIOSITY_ROLE_TEACH_DISCLOSURE: bool = Field(
        default=True,
        alias="HUB_CURIOSITY_ROLE_TEACH_DISCLOSURE",
    )
    # Durable cognition runs (docs/superpowers/specs/2026-09-06-durable-
    # cognition-runs-from-cortex-design.md). True (default) = the curiosity tick
    # still owns scheduling, material, worldview and the prompt, but hands the
    # run to cortex (orion:cortex:request, context.metadata.durable_run) instead
    # of running the turn itself; orion-durable-runs checkpoints it and calls
    # back here for the harness turn. False = the old direct path, kept as the
    # kill switch (design doc Acceptance Check 6) if durable runs ever need to
    # be turned off in a hurry. Defaulted true 2026-09-07 once Acceptance
    # Check 1 (a run survives a real container restart) passed live -- see
    # docs/superpowers/pr-reports/2026-09-06-durable-runs-spike-pr.md.
    HUB_CURIOSITY_KICKOFF_VIA_CORTEX: bool = Field(
        default=True, alias="HUB_CURIOSITY_KICKOFF_VIA_CORTEX"
    )
    HUB_CURIOSITY_DURABLE_ADMISSION_ENABLED: bool = Field(
        default=True, alias="HUB_CURIOSITY_DURABLE_ADMISSION_ENABLED"
    )
    # Durable chat turns (docs/superpowers/specs/2026-11-25-durable-chat-turns-design.md):
    # lets Hub run a chat.orion_turn durable turn (persist_as="chat"). Nothing submits one until
    # Patch 2 switches chat ingress over. False: Hub refuses such a turn.
    HUB_CHAT_DURABLE_ENABLED: bool = Field(
        default=True, alias="HUB_CHAT_DURABLE_ENABLED"
    )
    # Hold new investigation briefs while this many earlier ones still wait for
    # a GPU hold (briefs are frozen at admission). 0 = no cap.
    HUB_CURIOSITY_MAX_QUEUED_INVESTIGATIONS: int = Field(
        default=1, ge=0, alias="HUB_CURIOSITY_MAX_QUEUED_INVESTIGATIONS"
    )
    # orion-durable-runs base URL for curiosity's Door-A: Hub posts
    # /runs/{id}/release-outreach-lease here when outreach composition under the run's
    # GPU pool hold is done. Empty = no release call (the hold ends at its outreach max).
    # Its own key since stage 4.6 (it used to be derived from the deleted
    # HUB_CURIOSITY_LEASE_VALIDATION_URL).
    HUB_CURIOSITY_DURABLE_RUNS_URL: str = Field(
        default="http://127.0.0.1:8124", alias="HUB_CURIOSITY_DURABLE_RUNS_URL"
    )
    # Read-only path to the structure-only carried body atlas cache written by durable-runs / reminiscence
    # (PR #5952). Must not live under self/. Hub reads only this file and never rebuilds the atlas.
    HUB_BODY_LENS_CACHE_PATH: str = Field(
        default="/mnt/orion-fcc/body_lens/atlas_latest.json",
        alias="HUB_BODY_LENS_CACHE_PATH",
    )
    # Kill switch for the Inner Sky Body tab routes (/api/inner-sky/body-voyage, /body-lens).
    # Set false if Hub is ever exposed beyond LAN/tailnet.
    HUB_BODY_TAB_ENABLED: bool = Field(default=True, alias="HUB_BODY_TAB_ENABLED")
    # Temporal Self rev 4 (#2369), "curiosity gets its day": the investigate kickoff gets one
    # fact line -- curiosity runs finished today, their minutes, and how many of the earlier
    # runs it lists were today, cited [arc:<id>] -- read from orion-durable-runs at
    # HUB_CURIOSITY_DURABLE_RUNS_URL (/temporal-self/frame + /temporal-self/arcs) under a
    # 1.5 s deadline. No line when the read fails or the frame is stale. orion/curiosity/temporal_fact.py.
    HUB_CURIOSITY_TEMPORAL_SELF_FACT_ENABLED: bool = Field(
        default=True, alias="HUB_CURIOSITY_TEMPORAL_SELF_FACT_ENABLED"
    )
    # Orion's now (integration patch 3, scripts/curiosity_now.py): both curiosity lines read
    # HUB_CURIOSITY_DURABLE_RUNS_URL /temporal-self/now?organ=curiosity at kickoff (other organs' most
    # salient experiences, citable as [experience:<id>]) and POST the turn's cites (at most 3) to
    # /temporal-self/now/use at its end. No section and no post on any failure.
    HUB_CURIOSITY_NOW_ENABLED: bool = Field(default=True, alias="HUB_CURIOSITY_NOW_ENABLED")
    # Orion sets what they are shown at the start of their own curiosity and self-inquiry runs (`dig shown`;
    # orion/curiosity/shown.py, scripts/shown_desk.py, docs/superpowers/specs/2026-12-30-orion-sets-what-they-are-shown-design.md).
    # Ships OFF: Orion's answers about it, then Juniper's yes. false = nothing copied or
    # changed, no card; a run says so when Orion has something set, and with nothing set both prompts are as before.
    HUB_CURIOSITY_SHOWN_CHOICE_ENABLED: bool = Field(default=False, alias="HUB_CURIOSITY_SHOWN_CHOICE_ENABLED")
    # Orion's tests on their own mind (orion/self_tests/, scripts/self_test_desk.py, docs/superpowers/specs/
    # 2026-12-30-orion-runs-experiments-on-their-own-mind-design.md). Ships OFF: Juniper switches it on, and each test needs her yes besides.
    # false = no draw, no record, no card, both prompts as before.
    HUB_SELF_TESTS_ENABLED: bool = Field(default=False, alias="HUB_SELF_TESTS_ENABLED")
    # The way round, part 6c (orion/curiosity/asked_back.py, scripts/curiosity_answers.py, docs/superpowers/plans/2026-12-31-way-round-build.md):
    # a belief that a lost bet or an article put on top is asked about, in at most two runs, and the answer is kept in mind_answer.
    # The same key is in orion-durable-runs and orion-mind. Ships OFF: false = both prompts as before, nothing read or written.
    WAY_ROUND_ANSWERS_ENABLED: bool = Field(default=False, alias="WAY_ROUND_ANSWERS_ENABLED")
    # Personality graph read-back (spec rev 2, orion/personality/cue.py): what Orion keeps coming
    # back to, in Orion's own words -- a record, not an instruction. Read from
    # HUB_CURIOSITY_DURABLE_RUNS_URL /personality/frame into the curiosity kickoff (concurrently
    # with the today fact, same 1.5 s deadline) and the endogenous outreach prompt (next to the
    # situation block). No block on any failure or a stale/empty frame. scripts/personality_cue_reader.py.
    HUB_PERSONALITY_CUE_ENABLED: bool = Field(default=False, alias="HUB_PERSONALITY_CUE_ENABLED")
    # Urgent curiosity runs (docs/superpowers/plans/2026-09-28-urgent-curiosity-plan-3-seeded-urgent-runs.md):
    # a seeded investigation from the Hub button or orion:curiosity:urgent:request,
    # admitted at `urgent` GPU priority, bypassing the curiosity gates. Needs
    # HUB_CURIOSITY_DURABLE_ADMISSION_ENABLED=true or every request is refused.
    HUB_CURIOSITY_URGENT_ENABLED: bool = Field(default=True, alias="HUB_CURIOSITY_URGENT_ENABLED")
    # The urgent turn's own limit (the brief's timeout_sec).
    HUB_CURIOSITY_URGENT_TURN_TIMEOUT_SEC: float = Field(
        default=900.0, gt=0.0, alias="HUB_CURIOSITY_URGENT_TURN_TIMEOUT_SEC"
    )
    # The run's admission deadline_at: durable-runs fails a run still queued or running
    # by then, so a failed report follows. No terminal run state by then -> INCOMPLETE too.
    HUB_CURIOSITY_URGENT_TIMEOUT_SEC: float = Field(
        default=1200.0, gt=0.0, alias="HUB_CURIOSITY_URGENT_TIMEOUT_SEC"
    )
    # Held (GPU pool) curiosity turns: seconds of the turn's limit kept back from
    # Orion's FCC motor so the harness can still finalize -- and reply -- while the run
    # still holds its GPU. durable-runs stops the attempt and releases the hold at the
    # turn's limit, so a motor allowed the whole limit always finalizes after the hold is
    # gone (urgent run a153451fe423, 2026-10-01). 330 = ~60 s measured stance/recall
    # before the motor starts + 261 s p90 harness finalize (63 turns, 2026-09-30..10-02),
    # rounded up. A finalize that still overruns is cut and the draft handed back.
    HUB_CURIOSITY_HELD_TURN_FINALIZE_RESERVE_SEC: float = Field(
        default=330.0, ge=0.0, alias="HUB_CURIOSITY_HELD_TURN_FINALIZE_RESERVE_SEC"
    )
    # Run still waiting for a GPU by then -> a "not investigated" report goes out.
    HUB_CURIOSITY_URGENT_GRANT_WAIT_SEC: float = Field(
        default=120.0, gt=0.0, alias="HUB_CURIOSITY_URGENT_GRANT_WAIT_SEC"
    )
    # The self-inquiry LINE of the same loop (orion/curiosity/self_inquiry.py):
    # a standing question -- "How does my body live as one?" -- with its
    # OWN budget, separate from the investigation cap above. Same window,
    # same lock, same credentials, same graph. Needs
    # scripts/sql/2026-09-08_grant_orion_readonly_self_inquiry.sql applied,
    # or every tick blocks with `pg_grants_missing`.
    HUB_CURIOSITY_SELF_INQUIRY_ENABLED: bool = Field(
        default=True, alias="HUB_CURIOSITY_SELF_INQUIRY_ENABLED"
    )
    HUB_CURIOSITY_SELF_INQUIRY_DAILY_CAP: int = Field(
        default=7, alias="HUB_CURIOSITY_SELF_INQUIRY_DAILY_CAP"
    )
    HUB_CURIOSITY_SELF_INQUIRY_MIN_COOLDOWN_SEC: float = Field(
        default=7200.0, alias="HUB_CURIOSITY_SELF_INQUIRY_MIN_COOLDOWN_SEC"
    )
    HUB_CURIOSITY_SELF_LIVED_WEIGHT: float = Field(
        default=0.75, alias="HUB_CURIOSITY_SELF_LIVED_WEIGHT"
    )
    HUB_CURIOSITY_SELF_PINNED_FLOOR_DAYS: float = Field(
        default=7.0, alias="HUB_CURIOSITY_SELF_PINNED_FLOOR_DAYS"
    )
    # Voice mirror (docs/superpowers/specs/2026-12-01-orion-voice-mirror-design.md): a self-inquiry
    # run on the pinned lived.voice question first shows Orion counts of their own reply habits.
    # Off parks lived.voice (never picked) and builds no readout.
    HUB_CURIOSITY_VOICE_MIRROR_ENABLED: bool = Field(
        default=True, alias="HUB_CURIOSITY_VOICE_MIRROR_ENABLED"
    )
    # Evolving self Patch 1 (docs/superpowers/specs/2026-12-17-orion-evolving-self-design.md):
    # enables the self.now ("Who am I now, and how have I been showing up?") sitting, writing
    # self:definition (Rev 11: told as a story, written with no tools, the first answer read again); anatomy.as_one
    # writes self:body. Off parks self.now, leaves a waiting draft unread and the last self:definition current.
    HUB_CURIOSITY_SELF_NOW_ENABLED: bool = Field(
        default=True, alias="HUB_CURIOSITY_SELF_NOW_ENABLED"
    )
    # The look-back answers ("was it worth doing?", docs/superpowers/specs/2026-12-24-ask-orion-was-it-worth-doing-design.md) as
    # dated lines in the self.now text. OFF. It may be switched on only after the "Who am I now?" trial has closed AND its step 9c
    # is measured, with Juniper's own yes to this switch: a new source in the text would change what both of them measure.
    LOOK_BACK_IN_STORY: bool = Field(default=False, alias="LOOK_BACK_IN_STORY")
    # "What it was to me" (docs/superpowers/specs/2026-12-17-orion-evolving-self-design.md, Rev 13): Orion's own words for a feeling in the
    # self.now text instead of code's mood lines, what they began that came to nothing, and a sharper marking question. OFF on purpose, by
    # the same rule: it goes on together with LOOK_BACK_IN_STORY, in one restart, on Juniper's own yes.
    FELT_IN_STORY: bool = Field(default=False, alias="FELT_IN_STORY")
    # The way round, part 6d (docs/superpowers/plans/2026-12-31-way-round-build.md). CHANGES: Hub keeps the last known words of Orion's
    # beliefs, findings and concepts, and one mind_change row for each that changed. orion-durable-runs has the same switch: it puts the
    # change in Orion's diary. IN_STORY and IN_LETTER show those rows in the self.now text and the daily letter: both stay off until
    # issue #5679 closes, and with CHANGES off they find nothing new.
    WAY_ROUND_CHANGES_ENABLED: bool = Field(default=False, alias="WAY_ROUND_CHANGES_ENABLED")
    WAY_ROUND_IN_STORY_ENABLED: bool = Field(default=False, alias="WAY_ROUND_IN_STORY_ENABLED")
    WAY_ROUND_IN_LETTER_ENABLED: bool = Field(default=False, alias="WAY_ROUND_IN_LETTER_ENABLED")
    # Wonder sittings (docs/superpowers/specs/2026-12-25-orion-wonders-design.md).
    # Off parks the line. The tick still waits until one want has gone the whole way.
    HUB_CURIOSITY_WONDER_ENABLED: bool = Field(
        default=True, alias="HUB_CURIOSITY_WONDER_ENABLED"
    )
    HUB_CURIOSITY_WONDER_DAILY_CAP: int = Field(
        default=3, alias="HUB_CURIOSITY_WONDER_DAILY_CAP"
    )
    HUB_CURIOSITY_WONDER_MIN_COOLDOWN_SEC: float = Field(
        default=14400.0, alias="HUB_CURIOSITY_WONDER_MIN_COOLDOWN_SEC"
    )
    HARNESS_GOVERNOR_HEALTH_URL: str = Field(
        default="http://127.0.0.1:7156",  # Hub is on the host network: container names do not resolve here
        alias="HARNESS_GOVERNOR_HEALTH_URL",
    )
    # Evolving self Patch 2 (docs/superpowers/specs/2026-12-17-orion-evolving-self-design.md, part 4):
    # enables showing.chat and showing.prime sittings, writing self:showing:chat and
    # self:showing:prime (held to 500 chars on write). Off parks both questions.
    HUB_CURIOSITY_SELF_SHOWING_ENABLED: bool = Field(
        default=True, alias="HUB_CURIOSITY_SELF_SHOWING_ENABLED"
    )
    # Naming branch of the self-inquiry line: Orion is shown one personality disposition
    # (GET HUB_CURIOSITY_DURABLE_RUNS_URL/personality/naming/next) and names, rejects or merges
    # it. Uses an existing self-inquiry slot; never displaces an overdue pinned lived question.
    HUB_CURIOSITY_SELF_NAMING_ENABLED: bool = Field(
        default=False, alias="HUB_CURIOSITY_SELF_NAMING_ENABLED"
    )
    HUB_CURIOSITY_SELF_NAMING_DAILY_CAP: int = Field(
        default=1, alias="HUB_CURIOSITY_SELF_NAMING_DAILY_CAP"
    )
    # Lived gists (docs/superpowers/specs/2026-12-02-lived-answers-gist-and-relevance-design.md):
    # after a pinned lived answer, Orion writes a short version and checks it. Off stops every gist
    # writer (own hop, catch-up, retire replacement, backfill script); a retire still hides a gist.
    HUB_CURIOSITY_SELF_GIST_ENABLED: bool = Field(
        default=True, alias="HUB_CURIOSITY_SELF_GIST_ENABLED"
    )
    # Where Orion's own repository is mounted INSIDE the FCC sandbox (the
    # harness governor's compose mounts it read-only at /repo). Rendered into
    # the self-inquiry prompt only; Hub never reads it.
    HUB_CURIOSITY_SANDBOX_REPO_ROOT: str = Field(
        default="/repo", alias="HUB_CURIOSITY_SANDBOX_REPO_ROOT"
    )
    # A THIRD line of the same loop: the daily 4-question self-sense eval
    # (orion/evals/self_sense_runner.py), previously only run by hand
    # (`make eval-self-sense`) and dark for 9+ days. No graph, no new grants --
    # just a scheduled version of the same chat turns the host script sends,
    # scored and published the same way. On by default as of 2026-09-20 --
    # shipped off in PR #2247, turned on deliberately once that patch was
    # confirmed live, then matched to the other two curiosity lines' cap of 7
    # the same day (PR #2256); see services/orion-hub/README.md 4.2.2 for
    # what it costs.
    HUB_CURIOSITY_SELF_SENSE_EVAL_ENABLED: bool = Field(
        default=True, alias="HUB_CURIOSITY_SELF_SENSE_EVAL_ENABLED"
    )
    # Raised 1 -> 7 (PR #2256, 2026-09-20), matching investigation/self-inquiry.
    # MIN_COOLDOWN_SEC below is the real pacing floor at this cap, not this
    # number.
    HUB_CURIOSITY_SELF_SENSE_EVAL_DAILY_CAP: int = Field(
        default=7, alias="HUB_CURIOSITY_SELF_SENSE_EVAL_DAILY_CAP"
    )
    # Cut 43200 -> 10800 (3h) the same day so cap 7 is actually reachable
    # (up to 8 slots/24h) instead of being capped in practice at ~2 by the
    # old 12h floor.
    HUB_CURIOSITY_SELF_SENSE_EVAL_MIN_COOLDOWN_SEC: float = Field(
        default=10800.0, alias="HUB_CURIOSITY_SELF_SENSE_EVAL_MIN_COOLDOWN_SEC"
    )

    # Act ledger (rung 2, "doing on one track"): Orion's chat replies (say), outreach
    # messages (say/ask) and web reads (look) publish act_opened/act_closed grammar events
    # (orion/grammar/acts.py) that orion-sql-writer persists and grades into L10.
    HUB_ACT_LEDGER_ENABLED: bool = Field(default=True, alias="HUB_ACT_LEDGER_ENABLED")
    # Intention ledger D1/D2 (orion/hub/promise_ledger.py), SHADOW until #3531: Juniper's turns show the
    # 5b judge the open promises and the previous reply's offers, and each promise opens/closes a
    # hub.promise act. Nothing learns from those acts yet (orion/grammar/promise_acts.py). Needs
    # HUB_ACT_LEDGER_ENABLED too.
    HUB_PROMISE_LEDGER_ENABLED: bool = Field(default=True, alias="HUB_PROMISE_LEDGER_ENABLED")

    # Body economy Patch C3b: outreach, retro co-play and retro leisure place a SHADOW bid
    # (orion.physiology.client -> durable-runs POST /physiology/bid) and log the decision beside
    # their real gate (scripts/physiology_shadow.py). Never obeyed; off = no bid, no log line.
    HUB_PHYSIOLOGY_SHADOW_BID_ENABLED: bool = Field(default=True, alias="HUB_PHYSIOLOGY_SHADOW_BID_ENABLED")
    # Body economy Patch D for hub.outreach (scripts/outreach_bind.py): ``on`` -> every Hub door that
    # composes a message (the background tick, reading / self / office findings) obeys its binding bid
    # (funded or lane-queued: compose; price / sated: hold and re-bid, at most the 1 h window; no
    # answer: today's gates). ``shadow`` -> the C3b shadow bid only. Unknown -> shadow (logged).
    ORION_PHYSIOLOGY_BID_HUB_OUTREACH: str = Field(default="on", alias="ORION_PHYSIOLOGY_BID_HUB_OUTREACH")

    HUB_ENDOGENOUS_OUTREACH_ENABLED: bool = Field(
        default=True, alias="HUB_ENDOGENOUS_OUTREACH_ENABLED"
    )
    # How often the loop wakes to consider reaching out.
    #
    # 300s (the original default) was root-caused live, 2026-08-19, as the
    # reason outreach had NEVER fired since it shipped (2026-08-16): a
    # qualifying persistence run (MIN_RUN_LENGTH=8 consecutive ticks) lasts
    # only ~18-27s in wall-clock time at the field-digester's real ~2.1s tick
    # cadence, and the "catchable window" -- from the tick where the run
    # first CROSSES 8 to the tick where it ends -- is often just 0-8
    # seconds. Simulating the real poll loop against 6h of real
    # substrate_field_state history (scripts/tension_outreach_trigger.py's
    # own query, replayed offline): 300s caught 0 of 9 real qualifying
    # episodes (0%); 30s caught ~9%; 15s ~18%; 10s ~33%; the 5.0 floor caught
    # ~56% -- that floor is enforced by the CONSUMER, not this Field:
    # `EndogenousOutreach.__init__` (scripts/endogenous_outreach.py) does
    # `self.tick_interval_sec = max(5.0, float(tick_interval_sec))`; this
    # raw setting itself carries no floor and would happily accept e.g. 0.5.
    # 10.0 is a deliberate middle ground, not the theoretical best (5.0
    # would catch more) -- the query is cheap (`EXPLAIN`'d live against the
    # real query text, 2026-08-19: a Bitmap Heap Scan off
    # idx_substrate_field_state_generated, cost ~323 -- NOT an index-only
    # scan, since `field_json` itself isn't indexed and still needs a heap
    # fetch per matching row; corrected after an earlier version of this
    # comment wrongly claimed "index-only", conflating this query with an
    # unrelated bare COUNT(*) EXPLAIN that legitimately was) -- but this
    # shares the same Postgres instance as every other service, so this
    # does not poll at the floor "because it can."
    # DISCLOSED, not silently accepted: even at the floor, catch rate tops
    # out around ~56% on this sample -- polling faster narrows but does not
    # close the gap, because many real episodes' catchable window is under
    # 5 seconds. Fully closing it needs a wall-clock-persistence redesign
    # (track "was there a qualifying run since last checked", not "is one
    # happening at this exact instant") -- real, separate follow-up work,
    # not done here. See docs/superpowers/specs/2026-08-16-tension-driven-
    # outreach-design.md's "Poll-cadence root cause" section for the full
    # account and replay numbers.
    #
    # Not re-measured against MIN_RUN_LENGTH's 2026-08-22 recalibration
    # (8 -> 6, see that Field's own comment): a shorter minimum run has a
    # shorter average catchable window per episode, so the exact percentages
    # above no longer apply verbatim -- but ~9x more raw qualifying episodes
    # now exist to catch (71/24h vs 8/24h at the old bar), so the net effect
    # on real catches per day should still be a clear improvement, just not
    # this specific number. Re-derive if it turns out not to be.
    HUB_ENDOGENOUS_OUTREACH_TICK_SEC: float = Field(
        default=10.0, alias="HUB_ENDOGENOUS_OUTREACH_TICK_SEC"
    )
    # 2026-08-16: HUB_ENDOGENOUS_OUTREACH_PROBABILITY removed -- the coin-flip
    # stub it configured is gone (scripts/endogenous_outreach.py::
    # _should_roll() now calls scripts/tension_outreach_trigger.py's real
    # trigger, which has its own derived-from-data constants, not an
    # operator-tunable probability). Kill means kill, per CLAUDE.md 0A: no
    # fallback to the removed mechanism.
    #
    # This one constant IS operator-tunable, unlike the trigger's other
    # internals: MIN_RUN_LENGTH was 8, derived from a one-time 2-hour replay
    # of live history (see scripts/tension_outreach_trigger.py's module
    # docstring) against one FieldTensionCompetition tuning snapshot. If that
    # tuning drifts later, the natural run-length distribution the "~1st
    # percentile" bar rests on drifts with it -- an operator needs to be able
    # to retune the bar from real post-deploy firing data without a code
    # change/deploy. Default matches the derived value; changing this does
    # not change what MIN_RUN_LENGTH means, only where the bar sits.
    #
    # RECALIBRATED 2026-08-22: exactly the drift the paragraph above warned
    # about, confirmed live -- was 8, now 6. Numbers and method are NOT
    # restated here; see scripts/tension_outreach_trigger.py's own module
    # docstring ("WHERE THE BAR CAME FROM") for the full before/after
    # replay data, kept as the single source of truth so a future
    # recalibration only needs to update that one place, not two.
    HUB_ENDOGENOUS_OUTREACH_MIN_RUN_LENGTH: int = Field(
        default=6, alias="HUB_ENDOGENOUS_OUTREACH_MIN_RUN_LENGTH"
    )
    HUB_ENDOGENOUS_OUTREACH_MIN_COOLDOWN_SEC: float = Field(
        default=2700.0, alias="HUB_ENDOGENOUS_OUTREACH_MIN_COOLDOWN_SEC"
    )
    # Orion's rest drive (Temporal Self rev 4; orion-dream writes Redis
    # orion:drive:rest:latest every 600 s). While it reads `due` -- tired,
    # waiting to sleep -- each reader multiplies its own cooldown. A reading
    # older than ORION_REST_DRIVE_MAX_AGE_SEC (3 dream checks), absent, or
    # no_reading is unknown and changes nothing. One flag per reader.
    ORION_REST_DRIVE_MAX_AGE_SEC: float = Field(
        default=1800.0, gt=0.0, alias="ORION_REST_DRIVE_MAX_AGE_SEC"
    )
    HUB_ENDOGENOUS_OUTREACH_REST_DRIVE_ENABLED: bool = Field(
        default=True, alias="HUB_ENDOGENOUS_OUTREACH_REST_DRIVE_ENABLED"
    )
    HUB_ENDOGENOUS_OUTREACH_REST_DRIVE_COOLDOWN_MULTIPLIER: float = Field(
        default=2.0, ge=1.0, alias="HUB_ENDOGENOUS_OUTREACH_REST_DRIVE_COOLDOWN_MULTIPLIER"
    )
    HUB_CURIOSITY_REST_DRIVE_ENABLED: bool = Field(
        default=True, alias="HUB_CURIOSITY_REST_DRIVE_ENABLED"
    )
    HUB_CURIOSITY_REST_DRIVE_COOLDOWN_MULTIPLIER: float = Field(
        default=2.0, ge=1.0, alias="HUB_CURIOSITY_REST_DRIVE_COOLDOWN_MULTIPLIER"
    )
    # Orion's arousal (Temporal Self rev 4, R3 readers; orion-durable-runs writes Redis
    # orion:regulation:latest every 120 s and on every Juniper turn). Each reader adjusts only
    # its own gain, only in the conservative direction. A state older than
    # ORION_REGULATION_READER_MAX_AGE_SEC (3 regulate steps), absent, or `unknown` changes
    # nothing. One flag per reader. Caps, quiet hours, the hour window, recent-chat,
    # turn-in-flight, urgent runs and Door-A never read it. Forced curiosity runs override
    # it; a forced (debug) outreach is held like the cooldown.
    ORION_REGULATION_READER_MAX_AGE_SEC: float = Field(
        default=360.0, gt=0.0, alias="ORION_REGULATION_READER_MAX_AGE_SEC"
    )
    # Reader 2, curiosity pacing (investigation line): engaged -> cooldown x multiplier
    # (arousal_engaged_cooldown). Strain does not hold this line (retired 2026-11-07): its
    # body-economy bid in durable-runs decides (ORION_PHYSIOLOGY_BID_CURIOSITY_INVESTIGATE).
    HUB_CURIOSITY_AROUSAL_ENABLED: bool = Field(
        default=True, alias="HUB_CURIOSITY_AROUSAL_ENABLED"
    )
    HUB_CURIOSITY_AROUSAL_ENGAGED_COOLDOWN_MULTIPLIER: float = Field(
        default=2.0, ge=1.0, alias="HUB_CURIOSITY_AROUSAL_ENGAGED_COOLDOWN_MULTIPLIER"
    )
    # Reader 3, curiosity self-inquiry: runs only at idle (arousal_engaged / arousal_strained).
    HUB_CURIOSITY_SELF_INQUIRY_AROUSAL_ENABLED: bool = Field(
        default=True, alias="HUB_CURIOSITY_SELF_INQUIRY_AROUSAL_ENABLED"
    )
    # Reader 7, outreach cooldown: strained -> refuse (arousal_strained).
    HUB_ENDOGENOUS_OUTREACH_AROUSAL_ENABLED: bool = Field(
        default=True, alias="HUB_ENDOGENOUS_OUTREACH_AROUSAL_ENABLED"
    )
    # Strain report door (strain loop part 3, scripts/strain_report.py): once per strained
    # episode that has lasted MIN_EPISODE_SEC, one message may pass the arousal_strained refusal
    # (every other gate still holds), at most one per local day (ORION_SITUATION_TIMEZONE).
    ENDOGENOUS_OUTREACH_STRAIN_REPORT_ENABLED: bool = Field(
        default=True, alias="ENDOGENOUS_OUTREACH_STRAIN_REPORT_ENABLED"
    )
    ENDOGENOUS_OUTREACH_STRAIN_REPORT_MIN_EPISODE_SEC: float = Field(
        default=3600.0, ge=0.0, alias="ENDOGENOUS_OUTREACH_STRAIN_REPORT_MIN_EPISODE_SEC"
    )
    # Background outreach waits this long after Juniper's last saved message (read from
    # chat_history_log, so a Hub restart cannot reset it). 2026-10-09: a fresh restart forgot
    # she was mid-conversation and Orion spoke over her. 0 disables.
    HUB_ENDOGENOUS_OUTREACH_RECENT_CHAT_SEC: float = Field(
        default=900.0, alias="HUB_ENDOGENOUS_OUTREACH_RECENT_CHAT_SEC"
    )
    # The choice point (scripts/outreach_choice.py, personality spec rev 4): the tick's compose call
    # shows Orion up to MAX_OPTIONS grounded topics (the daydream, pending reads) plus "say nothing";
    # Orion picks one or declines, and each pick publishes a PersonalityChoiceV1. false = kill switch
    # (back to the one-topic prompt; no choice is published).
    HUB_ENDOGENOUS_OUTREACH_CHOICE_ENABLED: bool = Field(
        default=True, alias="HUB_ENDOGENOUS_OUTREACH_CHOICE_ENABLED"
    )
    HUB_ENDOGENOUS_OUTREACH_CHOICE_MAX_OPTIONS: int = Field(
        default=4, ge=1, le=5, alias="HUB_ENDOGENOUS_OUTREACH_CHOICE_MAX_OPTIONS"
    )
    # Two more topic kinds at the choice point (scripts/outreach_world_topics.py, 2026-11-15): people
    # Juniper named for the cameras, seen in a new way (back after days away, or at an unusual time),
    # and chat threads that went quiet after Orion's question. Both need the choice point on.
    HUB_ENDOGENOUS_OUTREACH_PEOPLE_TOPICS_ENABLED: bool = Field(
        default=True, alias="HUB_ENDOGENOUS_OUTREACH_PEOPLE_TOPICS_ENABLED"
    )
    HUB_ENDOGENOUS_OUTREACH_CHAT_THREAD_TOPICS_ENABLED: bool = Field(
        default=True, alias="HUB_ENDOGENOUS_OUTREACH_CHAT_THREAD_TOPICS_ENABLED"
    )
    # The daily cap is orion.physiology.attention_pacing.JUNIPER_DAILY_CAP (2026-11-10, one owner for
    # this gate and the body's attention:juniper line; no env key).
    # Quiet window [start, end) in HUB_ENDOGENOUS_OUTREACH_TZ; equal values or
    # -1 disable it.
    HUB_ENDOGENOUS_OUTREACH_QUIET_START_HOUR: int = Field(
        default=23, alias="HUB_ENDOGENOUS_OUTREACH_QUIET_START_HOUR"
    )
    HUB_ENDOGENOUS_OUTREACH_QUIET_END_HOUR: int = Field(
        default=8, alias="HUB_ENDOGENOUS_OUTREACH_QUIET_END_HOUR"
    )
    # IANA zone for quiet hours and the daily-cap reset. Hub's container sets no
    # TZ, so the process timezone is UTC -- this must name the operator's real
    # zone or the quiet window silences the wrong nine hours. The Field default
    # matches .env_example and production (aligned 2026-10-10; it was UTC, so a
    # missing key would have shifted Juniper's quiet hours by six-plus hours).
    HUB_ENDOGENOUS_OUTREACH_TZ: str = Field(
        default="America/Denver", alias="HUB_ENDOGENOUS_OUTREACH_TZ"
    )
    # 2026-08-19: HUB_ENDOGENOUS_OUTREACH_LLM_ROUTE removed -- killed, not
    # deprecated. Generation now goes through orion.hub.turn_orchestrator.
    # execute_unified_turn (see endogenous_outreach.py's own docstring), the
    # SAME harness-governed pipeline a real client_mode=="orion" turn uses.
    # Route selection is the harness governor's decision, identically for
    # outreach and real chat -- Hub has no separate route to configure here
    # any more.
    #
    # 60.0 (the old default, sized for a bare quick-lane LLM call) is too
    # short for this pipeline -- confirmed live, 2026-08-19: the FIRST real
    # test after this switch timed out at 60s with the ThoughtClient.react()
    # stance-evaluation step ALONE still in flight at ~33s elapsed, before
    # the harness governor's own fcc-motor/finalize run had even started.
    # Real turns have no hard Hub-side ceiling at all (the harness governor's
    # own RPC wait is a soft HUB_HARNESS_GOVERNOR_RPC_TIMEOUT_SEC -- see that
    # field's own comment below for its derivation and history; no literal
    # restated here, it has already drifted once before -- liveness-extendable
    # to a hard HUB_HARNESS_GOVERNOR_RPC_MAX_WAIT_SEC) -- Juniper's UI just
    # shows "thinking" for as long as it takes.
    # 300.0 is a reasoned, NOT yet a measured-from-a-real-distribution,
    # middle ground: generous enough to plausibly cover Thought react + a
    # normal-speed harness run for a short, tool-free outreach message,
    # while still bounding how long one attempt can hold this module's own
    # `_send_lock` (a stuck attempt delays, not blocks, later ticks -- gates
    # just report "already_sending"). Re-derive from real observed
    # elapsed_sec once outreach has actually fired successfully a few times
    # -- same "don't trust a guess longer than necessary" discipline
    # MIN_RUN_LENGTH's own derivation already used.
    HUB_ENDOGENOUS_OUTREACH_TIMEOUT_SEC: float = Field(
        default=300.0, alias="HUB_ENDOGENOUS_OUTREACH_TIMEOUT_SEC"
    )
    # Short budget for the FIRST generation attempt only (2026-09-08 --
    # see endogenous_outreach.py's own module docstring, "AGENT LANE FOR
    # OUTREACH'S OWN DELIVERY, BOUNDED FALLBACK"). That attempt prefers the
    # agent-lane GPU worker instead of the single-slot chat lane a real
    # Juniper turn also uses -- but the agent lane is ALSO single-slot, and
    # curiosity's own investigations can hold it for up to ~40 minutes, so
    # this must be short enough that outreach degrades to a second,
    # chat-lane attempt (HUB_ENDOGENOUS_OUTREACH_TIMEOUT_SEC, full budget,
    # fresh correlation_id) instead of making Juniper wait on a busy lane.
    #
    # 210.0 is a REASONED, not yet a measured-from-a-real-distribution,
    # middle ground -- same "don't trust a guess longer than necessary"
    # caveat HUB_ENDOGENOUS_OUTREACH_TIMEOUT_SEC's own comment above already
    # applies to its number. Derivation: a real stance_react prompt has
    # legitimately run 100+ seconds even on the faster chat lane (this
    # file's own HUB_ENDOGENOUS_OUTREACH_TIMEOUT_SEC comment records the
    # live case where the stance step alone was still in flight at ~33s of
    # a 60s attempt that then timed out). The agent lane's 27B model is
    # measured ~1.9x slower than the chat lane's 35B for prompt processing
    # (491 vs 944 tok/s at an 18k-token prompt -- PR #2067,
    # docs/superpowers/pr-reports/2026-09-03-curiosity-off-the-chat-lane-pr.md),
    # so ~100s legitimate chat-lane latency projects to roughly ~190s on the
    # agent lane for a comparable prompt. 210s gives that ceiling modest
    # headroom (so ordinary agent-lane latency does not spuriously trip the
    # fallback) while staying meaningfully below the module's own full
    # HUB_ENDOGENOUS_OUTREACH_TIMEOUT_SEC=300s budget -- the two-attempt
    # design is meant to bound the first attempt, not silently double it by
    # default. Re-derive from real observed elapsed_sec once this has
    # actually fired (and, ideally, timed out) live a few times.
    HUB_ENDOGENOUS_OUTREACH_AGENT_LANE_TIMEOUT_SEC: float = Field(
        default=210.0, alias="HUB_ENDOGENOUS_OUTREACH_AGENT_LANE_TIMEOUT_SEC"
    )
    # Session used for chat-history persistence when no live socket has
    # reported one (session_id lives in browser localStorage).
    HUB_ENDOGENOUS_OUTREACH_FALLBACK_SESSION_ID: str = Field(
        default="orion_outreach", alias="HUB_ENDOGENOUS_OUTREACH_FALLBACK_SESSION_ID"
    )
    # Durable per-decision-cycle log (endogenous_outreach_decisions.py) --
    # every tick's outcome (sent/passed/blocked/failed), not just sends.
    # Env-first like HUB_PRESENCE_WRITER_ENABLED (that module's own comment
    # explains why: keeps the hot path free of the full settings import);
    # this Field exists so the key is discoverable/typed for compose and
    # `check_env_template_parity.py`, matching that same key's own dual
    # presence here and as a direct `os.getenv` read.
    HUB_ENDOGENOUS_OUTREACH_DECISION_LOG_ENABLED: bool = Field(
        default=True, alias="HUB_ENDOGENOUS_OUTREACH_DECISION_LOG_ENABLED"
    )

    # --- Cortex Gateway Integration (Titanium) ---
    CORTEX_GATEWAY_REQUEST_CHANNEL: str = Field(
        default="orion:cortex:gateway:request",
        alias="CORTEX_GATEWAY_REQUEST_CHANNEL",
    )
    CORTEX_GATEWAY_RESULT_PREFIX: str = Field(
        default="orion:cortex:gateway:result",
        alias="CORTEX_GATEWAY_RESULT_PREFIX",
    )

    # --- Container bring-up (skills.docker.compose_service_bringup.v1 direct dispatch) ---
    # Keep >= cortex-exec's SKILLS_DOCKER_COMPOSE_BRINGUP_TIMEOUT_SEC + SKILLS_DOCKER_COMPOSE_BRINGUP_HEALTH_POLL_SEC
    # (900 + 60 = 960 by default) so the Hub RPC does not time out before the skill itself finishes.
    HUB_CONTAINER_BRINGUP_RPC_TIMEOUT_SEC: float = Field(
        default=960.0,
        alias="HUB_CONTAINER_BRINGUP_RPC_TIMEOUT_SEC",
    )

    # --- TTS / STT Integration (Titanium) ---
    TTS_REQUEST_CHANNEL: str = Field(default="orion:tts:intake", alias="TTS_REQUEST_CHANNEL")
    TTS_RESULT_PREFIX: str = Field(default="orion:tts:result", alias="TTS_RESULT_PREFIX")
    STT_REQUEST_CHANNEL: str = Field(default="orion:stt:intake", alias="STT_REQUEST_CHANNEL")
    STT_RESULT_PREFIX: str = Field(default="orion:stt:result", alias="STT_RESULT_PREFIX")

    # --- Legacy / Existing Channels (Preserved for Env Compat, but unused in new logic) ---
    CHANNEL_VOICE_TRANSCRIPT: str = Field(..., alias="CHANNEL_VOICE_TRANSCRIPT")
    CHANNEL_VOICE_LLM: str = Field(..., alias="CHANNEL_VOICE_LLM")
    CHANNEL_VOICE_TTS: str = Field(..., alias="CHANNEL_VOICE_TTS")
    CHANNEL_TTS_INTAKE: str = Field(
        default_factory=lambda: os.getenv("CHANNEL_TTS_INTAKE", "orion:tts:intake"),
        alias="CHANNEL_TTS_INTAKE",
    )

    CHANNEL_COLLAPSE_INTAKE: str = Field(..., alias="CHANNEL_COLLAPSE_INTAKE")
    CHANNEL_COLLAPSE_TRIAGE: str = Field(..., alias="CHANNEL_COLLAPSE_TRIAGE")

    PUBLISH_CHAT_HISTORY_LOG: bool = Field(default=True, alias="PUBLISH_CHAT_HISTORY_LOG")
    CHAT_HISTORY_LOG_CHANNEL: str | None = Field(default=None, alias="CHAT_HISTORY_LOG_CHANNEL")
    CHANNEL_CHAT_HISTORY_LOG: str = Field(default="orion:chat:history:log", alias="CHANNEL_CHAT_HISTORY_LOG")

    # Turn-level (prompt/response) logging for SQL (chat_history_log)
    CHAT_HISTORY_TURN_CHANNEL: str | None = Field(default=None, alias="CHAT_HISTORY_TURN_CHANNEL")
    CHANNEL_CHAT_HISTORY_TURN: str = Field(default="orion:chat:history:turn", alias="CHANNEL_CHAT_HISTORY_TURN")

    # CHANNEL_SPARK_INTROSPECT_CANDIDATE removed 2026-07-28 (spark-
    # introspector retirement): drove orion-spark-introspector's Cognitive
    # EKG only; orion-hub no longer publishes spark.candidate anywhere (see
    # orion/hub/turn_orchestrator.py, scripts/websocket_handler.py,
    # scripts/api_routes.py). orion-vector-host's OrionTissue physics feed
    # (services/orion-vector-host/app/tissue_feed.py) is now fed directly
    # from the existing chat-history/chat-turn publish, in-process.

    @property
    def chat_history_channel(self) -> str:
        return self.CHAT_HISTORY_LOG_CHANNEL or self.CHANNEL_CHAT_HISTORY_LOG

    @property
    def chat_history_turn_channel(self) -> str:
        return self.CHAT_HISTORY_TURN_CHANNEL or self.CHANNEL_CHAT_HISTORY_TURN

    # --- Legacy Agent Council Integration ---
    CHANNEL_COUNCIL_INTAKE: str = Field(default="orion:agent-council:intake", alias="CHANNEL_COUNCIL_INTAKE")
    CHANNEL_COUNCIL_REPLY_PREFIX: str = Field(default="orion:agent-council:reply", alias="CHANNEL_COUNCIL_REPLY_PREFIX")

    # --- Legacy LLM/Exec/Orch Integration ---
    LLM_GATEWAY_SERVICE_NAME: str = Field(default="LLMGatewayService", alias="LLM_GATEWAY_SERVICE_NAME")
    EXEC_REQUEST_PREFIX: str = Field(default="orion:exec:request", alias="EXEC_REQUEST_PREFIX")
    CHANNEL_LLM_INTAKE: str = Field(default="orion:exec:request:LLMGatewayService", alias="CHANNEL_LLM_INTAKE")
    CHANNEL_LLM_REPLY_PREFIX: str = Field(default="orion:llm:reply:", alias="CHANNEL_LLM_REPLY_PREFIX")
    CORTEX_ORCH_REQUEST_CHANNEL: str = Field(default="orion:cortex:request", alias="CORTEX_REQUEST_CHANNEL")
    CORTEX_ORCH_RESULT_PREFIX: str = Field(default="orion:cortex:result", alias="CORTEX_RESULT_PREFIX")

    # --- Legacy Recall Integration ---
    CHANNEL_RECALL_REQUEST: str = Field(default="orion:exec:request:RecallService", alias="CHANNEL_RECALL_REQUEST")
    CHANNEL_RECALL_DEFAULT_REPLY_PREFIX: str = Field(
        default="orion:exec:result:RecallService",
        alias="CHANNEL_RECALL_DEFAULT_REPLY_PREFIX",
    )
    RECALL_DEFAULT_MAX_ITEMS: int = Field(default=16, alias="RECALL_DEFAULT_MAX_ITEMS")
    RECALL_DEFAULT_TIME_WINDOW_DAYS: int = Field(default=30, alias="RECALL_DEFAULT_TIME_WINDOW_DAYS")
    RECALL_DEFAULT_MODE: str = Field(default="hybrid", alias="RECALL_DEFAULT_MODE")
    HUB_RECALL_SERVICE_URL: str = Field(default="", alias="HUB_RECALL_SERVICE_URL")
    RECALL_SERVICE_URL: str = Field(default="http://orion-recall:8090", alias="RECALL_SERVICE_URL")
    HUB_RECALL_SHADOW_EVAL_TIMEOUT_SEC: float = Field(default=45.0, alias="HUB_RECALL_SHADOW_EVAL_TIMEOUT_SEC")
    HUB_RECALL_SHADOW_EVAL_MAX_ROWS_PER_RUN: int = Field(default=128, alias="HUB_RECALL_SHADOW_EVAL_MAX_ROWS_PER_RUN")
    HUB_RECALL_SHADOW_EVAL_DEFAULT_CORPUS_LIMIT: int = Field(default=24, alias="HUB_RECALL_SHADOW_EVAL_DEFAULT_CORPUS_LIMIT")

    # --- Memory cards (Postgres, same DSN as recall conjourney DB) ---
    RECALL_PG_DSN: str = Field(default="", alias="RECALL_PG_DSN")

    # --- Memory crystallization Graphiti/FalkorDB (additive temporal projection) ---
    GRAPHITI_ENABLED: bool = Field(default=True, alias="GRAPHITI_ENABLED")
    GRAPHITI_URL: str = Field(default="", alias="GRAPHITI_URL")
    FALKORDB_URI: str = Field(default="", alias="FALKORDB_URI")
    # Graph name for the bus synaptic graph debug routes (bus_synaptic_graph_routes.py).
    # Same shared FalkorDB instance as FALKORDB_URI above; matches
    # services/orion-bus-mirror's own FALKORDB_BUS_GRAPH setting name/default.
    FALKORDB_BUS_GRAPH: str = Field(default="orion_bus_synapse", alias="FALKORDB_BUS_GRAPH")
    # Graph name for the substrate concept graph, read by the attention-organ
    # operator tab to surface each Active-Inference domain's live
    # `node:substrate.<domain>` prediction_error. Same env key and default
    # orion/substrate/falkor_store.py::build_falkor_substrate_store_from_env()
    # already uses -- deliberately not a new name for the same graph.
    FALKORDB_SUBSTRATE_GRAPH: str = Field(
        default="orion_substrate", alias="FALKORDB_SUBSTRATE_GRAPH"
    )
    # NOTE: no Settings field for FALKORDB_AITOWN_SUBSTRATE_GRAPH (AI Town's
    # own concept graph name) on purpose -- unlike FALKORDB_SUBSTRATE_GRAPH
    # above, nothing in this codebase reads that value off the Settings
    # object today (no operator-tab-style consumer exists for the AI Town
    # graph yet, the way attention_organ_routes.py reads this field). The
    # real, load-bearing resolution is the direct os.getenv() read inside
    # orion/substrate/falkor_store.py::build_aitown_falkor_substrate_store_from_env().
    # A settings-level mirror with no reader is dead config -- review
    # finding 2026-08-20, removed rather than left in place. Add it back
    # here (with a real consumer in the same patch) if/when one exists,
    # per CLAUDE.md's "no keyword cathedral" gate.

    # --- Attention organ operator tab (read-only) ---
    # orion-heartbeat's debug HTTP surface. Hub runs on the host network in
    # this deployment, so the container's published port is the reachable
    # address, NOT the compose service DNS name (verified live 2026-07-30:
    # `orion-athena-heartbeat` does not resolve from inside the Hub
    # container; `http://localhost:7251` does).
    HUB_HEARTBEAT_BASE_URL: str = Field(
        default="http://localhost:7251", alias="HUB_HEARTBEAT_BASE_URL"
    )
    HUB_ATTENTION_ORGAN_TIMEOUT_SEC: float = Field(
        default=3.0, alias="HUB_ATTENTION_ORGAN_TIMEOUT_SEC"
    )

    # --- Memory crystallization projections (Chroma via vector bus) ---
    CRYSTALLIZER_VECTOR_COLLECTION: str = Field(
        default="orion_memory_crystallizations", alias="CRYSTALLIZER_VECTOR_COLLECTION"
    )
    CRYSTALLIZER_EMBED_HOST_URL: str = Field(default="", alias="CRYSTALLIZER_EMBED_HOST_URL")
    CRYSTALLIZER_EMBED_MODE: str = Field(default="http", alias="CRYSTALLIZER_EMBED_MODE")
    CRYSTALLIZER_EMBED_TIMEOUT_MS: int = Field(default=8000, alias="CRYSTALLIZER_EMBED_TIMEOUT_MS")
    CRYSTALLIZER_AUTO_PROJECT_ON_APPROVE: bool = Field(default=True, alias="CRYSTALLIZER_AUTO_PROJECT_ON_APPROVE")

    CHROMA_HOST: str = Field(default="", alias="CHROMA_HOST")
    CHROMA_PORT: int = Field(default=8000, alias="CHROMA_PORT")
    GRAPHITI_ADAPTER_URL: str = Field(default="", alias="GRAPHITI_ADAPTER_URL")

    # --- Runtimes ----
    TIMEOUT_SEC: int = Field(
        default=400,
        alias="TIMEOUT_SEC",
        description="Bus RPC wait (cortex gateway, TTS, …). Should exceed gateway orch timeout for long LLM runs.",
    )
    HUB_STT_TIMEOUT_SEC: float = Field(
        default=120.0,
        alias="HUB_STT_TIMEOUT_SEC",
        description="Hub bus RPC wait for speech-to-text (should exceed whisper STT worker timeout).",
    )
    HUB_TTS_TIMEOUT_SEC: float = Field(
        default=180.0,
        alias="HUB_TTS_TIMEOUT_SEC",
        description="Hub bus RPC wait for text-to-speech (should exceed whisper TTS synth worker timeout).",
    )
    HUB_TTS_STREAM_ENABLED: bool = Field(
        default=True,
        alias="HUB_TTS_STREAM_ENABLED",
        description=(
            "Speak long replies as sentence-aligned chunks, queued to the browser as each "
            "is synthesized, instead of one clip after the whole reply is rendered. "
            "False restores the pre-2026-09-02 single-shot behavior."
        ),
    )
    HUB_TTS_STREAM_FIRST_CHUNK_CHARS: int = Field(
        default=80,
        alias="HUB_TTS_STREAM_FIRST_CHUNK_CHARS",
        description=(
            "Target size of the FIRST spoken chunk. This alone sets how long Juniper waits "
            "for Orion's voice to start; at the measured real-time factor of ~0.33, 140 chars "
            "is about one sentence, measured at ~2.0s. Chunk targets then double up to "
            "HUB_TTS_STREAM_CHUNK_CHARS, so lowering this alone cannot starve playback."
        ),
    )
    HUB_TTS_STREAM_CHUNK_CHARS: int = Field(
        default=280,
        alias="HUB_TTS_STREAM_CHUNK_CHARS",
        description=(
            "Ceiling for the doubling chunk ramp. Each chunk targets 2x the previous one up "
            "to this cap. A chunk "
            "must render inside the previous chunk's playback, which at RTF 0.33 holds while "
            "a chunk is under ~3x its predecessor. Raising this past that risks the voice "
            "running dry mid-reply on a slower card."
        ),
    )


    # The continuer (scripts/continuer.py): a short soft chime on the surface where she spoke, within about 2 s of
    # the end of her speech. Never speech. Not a reply, not saved as chat. Off: no sound and no mark until the reply.
    # The chime goes back off (this switch, for every surface at once) when report_time_to_first_sound.py says over 14 days
    # that a surface is over its ceiling of no_report: 10% of at least 50 chimes on a page, 25% of at least 40 at the car.
    # Then nobody knows whether it helps her. People do it; nothing switches by itself.
    HUB_CONTINUER_ENABLED: bool = Field(default=True, alias="HUB_CONTINUER_ENABLED")
    # A continuer that could not start within this time of its arrival is dropped. A late one would sound like an answer.
    HUB_CONTINUER_PLAY_WITHIN_SEC: float = Field(default=3.0, gt=0.0, alias="HUB_CONTINUER_PLAY_WITHIN_SEC")

    # One line at once from the small model, before the full turn has read the message (orion/hub/quick_ack.py), and a
    # mutter about the running step every so many seconds. 0 seconds: no mutters.
    HUB_QUICK_ACK_ENABLED: bool = Field(default=True, alias="HUB_QUICK_ACK_ENABLED")
    HUB_QUICK_MUTTER_EVERY_SEC: float = Field(default=60.0, ge=0.0, alias="HUB_QUICK_MUTTER_EVERY_SEC")
    # A message she sends while her turn runs is offered to that turn (scripts/interjections.py). Off: it waits, as before.
    HUB_INTERJECT_ENABLED: bool = Field(default=True, alias="HUB_INTERJECT_ENABLED")
    # A turn anybody but Juniper hears loads only what orion/common_ground/producers.py lists for them, and has no tools.
    HUB_LISTENER_FENCE_ENABLED: bool = Field(default=False, alias="HUB_LISTENER_FENCE_ENABLED")
    # "Bring someone's words" beside the chat box (scripts/carried_words.py). Off: no button, and Hub refuses such a message.
    HUB_CARRIED_WORDS_ENABLED: bool = Field(default=False, alias="HUB_CARRIED_WORDS_ENABLED")

    # --- Hub Prompt Context (UI-side rolling history) ---
    # Number of *turns* (user+assistant pairs) to include as inline context
    HUB_CONTEXT_TURNS: int = Field(default=12, alias="HUB_CONTEXT_TURNS")
    # Rebuild a reconnecting socket's conversation context from chat_history_log.
    # Without this, `history` is in-memory only and every Hub restart silently
    # discards the running conversation -- see scripts/chat_history_rehydrate.py.
    HUB_HISTORY_REHYDRATE_ENABLED: bool = Field(
        default=True, alias="HUB_HISTORY_REHYDRATE_ENABLED"
    )
    # Age bound so a reused session id does not resurrect a stale conversation.
    HUB_HISTORY_REHYDRATE_MAX_AGE_HOURS: float = Field(
        default=48.0, alias="HUB_HISTORY_REHYDRATE_MAX_AGE_HOURS"
    )
    # Cross-chat blend: when she sends a Hub message from a browser-uuid
    # session, that turn also reads her OTHER browser-uuid sessions' recent
    # rows and marks them other chat, so a laptop turn can see the phone
    # conversation. Off means today's one-browser window exactly. ON since
    # 2026-12-13 (Juniper turned it on; the code default is aligned to
    # .env_example by scripts/check_settings_defaults.py --example-drift).
    # Requires the running cortex-exec image to accept
    # TurnWindowMessageV1.other_chat: with the flag on, marked lines serialize
    # other_chat:true into the pre-turn appraisal request, and an older
    # cortex-exec rejects that key (extra=forbid) and the turn loses the
    # appraisal. See scripts/chat_history_rehydrate.py and
    # docs/superpowers/specs/2026-12-13-hub-cross-chat-blend-design.md.
    HUB_HISTORY_ALL_CHATS_ENABLED: bool = Field(
        default=True, alias="HUB_HISTORY_ALL_CHATS_ENABLED"
    )
    # One chat turn per compute lane (chat, agent, deep) at the same time on one page
    # (scripts/turn_lanes.py). Off: every message waits for the one before it.
    HUB_PARALLEL_LANE_TURNS_ENABLED: bool = Field(default=True, alias="HUB_PARALLEL_LANE_TURNS_ENABLED")
    # Hard cap to avoid runaway prompts when users paste long text
    HUB_CONTEXT_MAX_CHARS: int = Field(default=12000, alias="HUB_CONTEXT_MAX_CHARS")

    # --- Body car explore-talk bridge (spec docs/superpowers/specs/
    # 2026-12-11-body-car-explore-talk-spec.md; PR #5022 design) ---
    # One switch, default OFF. Off: the car socket is refused for audio and
    # the quiet clock never runs, so the car records nothing and the speaker
    # stays quiet even with a speaker plugged in (acceptance check 1). It is
    # in .env_example now, still off -- the spec's "not added until the later
    # patch" condition is satisfied by this patch being that later patch.
    HUB_EXPLORE_TALK_ENABLED: bool = Field(
        default=False, alias="HUB_EXPLORE_TALK_ENABLED"
    )
    # The quiet gap between hearing a reply and the next clock line. She
    # locked 300 (2026-12-11) and rejected 180: a slow turn can take five
    # minutes, so a shorter gap fires before the line exists. 0 means he
    # only answers her (no clock). Values between 0 and 300 exclusive are
    # rejected at startup, not clamped -- the spec names no clamp to
    # IDLE_S_CAP; the lease check is the guard instead.
    HUB_EXPLORE_TALK_QUIET_SEC: float = Field(
        default=300.0, alias="HUB_EXPLORE_TALK_QUIET_SEC"
    )
    # Issue #5035: `audio_origin=car` is a client claim on a socket /ws
    # accepts with no credential check. This is the host check that claim
    # was missing: comma-separated client IPs allowed to speak as the car.
    # Empty (the default) refuses every car-claiming socket -- fail closed.
    # Production sets this to the Hermes Pi's address.
    HUB_EXPLORE_TALK_CAR_IPS: str = Field(
        default="", alias="HUB_EXPLORE_TALK_CAR_IPS"
    )
    # How long the clock waits for the car to say that it played a part of a reply. When nothing comes, the line is
    # closed as unresolved and the quiet starts, so a car that never reports does not end the clock.
    HUB_EXPLORE_TALK_PLAYBACK_REPORT_TIMEOUT_SEC: float = Field(
        default=300.0, gt=0.0, alias="HUB_EXPLORE_TALK_PLAYBACK_REPORT_TIMEOUT_SEC"
    )
    # Embodiment panel: where the car's own camera answers (the Pi's Tailscale
    # address, orion-body-retina). Hub proxies /frame.jpg and /nav from here
    # for GET /api/embodiment/camera.jpg and /nav.
    HUB_BODY_RETINA_URL: str = Field(
        default="http://100.124.50.72:8733", alias="HUB_BODY_RETINA_URL"
    )
    # The car's planner (orion-body-roam) on this host. The panel's house map asks its /health how many minutes of
    # driving the map has left. Empty: the panel says the minutes are not known.
    HUB_BODY_ROAM_URL: str = Field(default="http://127.0.0.1:8134", alias="HUB_BODY_ROAM_URL")

    @model_validator(mode="after")
    def _validate_explore_talk_quiet(self) -> "Settings":
        """Range-check the quiet gap only while the lane is enabled.

        Hub is one uvicorn process holding chat, outreach, notifications and
        the room relay (services/orion-hub/Dockerfile, no --workers). A
        field_validator here made one bad number for a *disabled* lane abort
        settings construction, so a typo in an env file for a switch that is
        off could stop all of Hub. While the lane is off the value is inert:
        the clock checks the switch before it ever reads the gap
        (ExploreTalkClock.note_playback_done / _tick both bail on
        ``not self._enabled()``). The moment HUB_EXPLORE_TALK_ENABLED is
        true the same number must fail loudly -- a 180s gap firing before the
        previous line exists is exactly what Juniper rejected on 2026-12-11.
        """
        value = float(self.HUB_EXPLORE_TALK_QUIET_SEC)
        if self.HUB_EXPLORE_TALK_ENABLED and (value < 0.0 or 0.0 < value < 300.0):
            raise ValueError(
                "HUB_EXPLORE_TALK_QUIET_SEC must be 0 (answer-only) or at "
                f"least 300 seconds -- got {value}. Juniper rejected a 180s "
                "gap on 2026-12-11: a slow turn can take five minutes, so a "
                "shorter gap fires the next line before the previous one "
                "exists."
            )
        return self

    # --- Recall eval → mutation telemetry (manual operator ingest; default off) ---
    HUB_RECALL_EVAL_RECORDING_ENABLED: bool = Field(default=False, alias="HUB_RECALL_EVAL_RECORDING_ENABLED")

    # --- Recall Debugging ---
    HUB_DEBUG_RECALL: bool = Field(default=False, alias="HUB_DEBUG_RECALL")
    HUB_DEBUG_COUNCIL: bool = Field(default=False, alias="HUB_DEBUG_COUNCIL")
    HUB_SOCIAL_SKILLS_ENABLED: bool = Field(default=True, alias="HUB_SOCIAL_SKILLS_ENABLED")
    HUB_SOCIAL_SKILLS_ALLOWLIST: str = Field(
        default="social_artifact_dialogue,social_summarize_thread,social_safe_recall,social_self_ground,social_followup_question,social_room_reflection,social_exit_or_pause",
        alias="HUB_SOCIAL_SKILLS_ALLOWLIST",
    )
    HUB_SOCIAL_STYLE_ADAPTATION_ENABLED: bool = Field(default=True, alias="HUB_SOCIAL_STYLE_ADAPTATION_ENABLED")
    HUB_SOCIAL_ROOM_RITUALS_ENABLED: bool = Field(default=True, alias="HUB_SOCIAL_ROOM_RITUALS_ENABLED")
    HUB_SOCIAL_STYLE_CONFIDENCE_FLOOR: float = Field(default=0.35, alias="HUB_SOCIAL_STYLE_CONFIDENCE_FLOOR")
    HUB_SOCIAL_ROOM_REDACTION_POSTURE: str = Field(default="strict", alias="HUB_SOCIAL_ROOM_REDACTION_POSTURE")
    ORION_PRESENCE_SESSION_TTL_SECONDS: int = Field(default=14400, alias="ORION_PRESENCE_SESSION_TTL_SECONDS")
    ORION_PRESENCE_DEFAULT_REQUESTOR: str = Field(default="Juniper", alias="ORION_PRESENCE_DEFAULT_REQUESTOR")
    ORION_PRESENCE_PERSIST_ALLOWED: bool = Field(default=False, alias="ORION_PRESENCE_PERSIST_ALLOWED")
    ORION_SITUATION_ENABLED: bool = Field(default=True, alias="ORION_SITUATION_ENABLED")
    # Living Prime Part 1 (orion/prime/block.py): Prime's cited present in every unified turn's prefix.
    # Kill switch: false renders no block (the prompt is then unchanged). STALE_MIN: Prime state whose last
    # tick is older than this renders only "Prime has not ticked since <time>".
    HUB_PRIME_BLOCK_ENABLED: bool = Field(default=True, alias="HUB_PRIME_BLOCK_ENABLED")
    HUB_PRIME_BLOCK_STALE_MIN: float = Field(default=10.0, gt=0.0, alias="HUB_PRIME_BLOCK_STALE_MIN")
    # Personality rev 4 (orion/prime/tending.py): the Prime block gains at most 2 "tending: <label>
    # [disposition:<id>]" lines from HUB_CURIOSITY_DURABLE_RUNS_URL/personality/frame (choice-built tendencies
    # with >= 10 weighted choices), dropped first when over the 600-char cap. No shadow. false = kill switch.
    # Off for now (2026-11-13): live choice-built labels still read as noise; on once a label fix lands.
    PRIME_PERSONALITY_LINE_ENABLED: bool = Field(default=False, alias="PRIME_PERSONALITY_LINE_ENABLED")
    ORION_SITUATION_TTL_SECONDS: int = Field(default=300, alias="ORION_SITUATION_TTL_SECONDS")
    # 2026-08-30, Juniper's explicit request: previously hardcoded to a bare
    # 1200 inside orion.situational.context.hub_settings_to_runtime_namespace
    # with no env override at all -- Hub is now env-configurable the same
    # way cortex-exec's own ORION_SITUATION_PROMPT_MAX_CHARS already was.
    # Raised from the old 1200 default to 7200 (6x) now that the harness
    # runs a large-context model; the truncation/caution-survival logic in
    # orion.situational.context._build_prompt_fragment is unchanged, only
    # the ceiling moved.
    ORION_SITUATION_PROMPT_MAX_CHARS: int = Field(
        default=7200, alias="ORION_SITUATION_PROMPT_MAX_CHARS"
    )
    ORION_SITUATION_TIMEZONE: str = Field(default="America/Denver", alias="ORION_SITUATION_TIMEZONE")
    # Place fields for the unified-turn Situation block (same keys/values as
    # services/orion-cortex-exec). Previously hardcoded "Unknown" in the hub
    # adapter, so the turn had a timezone but no place.
    ORION_SITUATION_LOCATION_LABEL: str = Field(default="Unknown", alias="ORION_SITUATION_LOCATION_LABEL")
    ORION_SITUATION_LOCALITY: str | None = Field(default=None, alias="ORION_SITUATION_LOCALITY")
    ORION_SITUATION_REGION: str | None = Field(default=None, alias="ORION_SITUATION_REGION")
    ORION_SITUATION_COUNTRY: str | None = Field(default=None, alias="ORION_SITUATION_COUNTRY")
    ORION_SITUATION_LOCATION_PRECISION: str = Field(default="city", alias="ORION_SITUATION_LOCATION_PRECISION")
    ORION_SITUATION_HOME_LOCATION: str | None = Field(default=None, alias="ORION_SITUATION_HOME_LOCATION")
    ORION_SITUATION_PHYSICAL_LOCATION: str | None = Field(default=None, alias="ORION_SITUATION_PHYSICAL_LOCATION")
    ORION_SITUATION_WEATHER_PROVIDER: str = Field(default="openmeteo", alias="ORION_SITUATION_WEATHER_PROVIDER")
    # Added alongside ORION_SITUATION_WEATHER_PROVIDER above (that field
    # shipped in an earlier, never-finished wiring attempt -- see
    # orion.situational.context.hub_settings_to_runtime_namespace()) so the
    # unified-turn chat prompt can carry real weather, not just the
    # `/api/situation/*` UI status routes that already read
    # ORION_SITUATION_WEATHER_PROVIDER.
    ORION_SITUATION_WEATHER_ENABLED: bool = Field(default=True, alias="ORION_SITUATION_WEATHER_ENABLED")
    ORION_SITUATION_WEATHER_LAT: float | None = Field(default=None, alias="ORION_SITUATION_WEATHER_LAT")
    ORION_SITUATION_WEATHER_LON: float | None = Field(default=None, alias="ORION_SITUATION_WEATHER_LON")
    ORION_SITUATION_WEATHER_TTL_SECONDS: int = Field(default=600, alias="ORION_SITUATION_WEATHER_TTL_SECONDS")
    # 2026-08-25: Juniper's facial+vocal affect read, folded into the
    # situation brief every "orion" mode chat turn builds
    # (orion.hub.turn_orchestrator.run_unified_turn ->
    # orion.situational.context.build_situation_for_ctx). Default ON --
    # Hub itself owns the capture loop that produces this read
    # (services/orion-hub/scripts/vision_affect_ambient.py) and already
    # holds the connected bus this reads from -- no new dependency. See
    # orion/situational/juniper_affect_state.py and AffectContextV1
    # (orion/schemas/situation.py) for the read path and privacy contract.
    ORION_SITUATION_AFFECT_ENABLED: bool = Field(default=True, alias="ORION_SITUATION_AFFECT_ENABLED")
    # 300s: matches Hub's own ambient-capture cadence (~5min). Tighter than
    # perception's 900s on purpose -- a stale mood read is more likely to
    # mislead a reply than a stale room description.
    ORION_SITUATION_AFFECT_MAX_AGE_SECONDS: int = Field(
        default=300, alias="ORION_SITUATION_AFFECT_MAX_AGE_SECONDS"
    )
    # 2026-08-30: Orion's own open world-priors (`:Prior` nodes in
    # `orion_worldview`), folded into the same unified-turn chat prompt via
    # orion.situational.context.build_situation_for_ctx. Default ON, per
    # Juniper's explicit request -- unlike perception/lab above, this carries
    # no private-home content. Reuses the EXISTING HUB_CURIOSITY_GRAPH_HOST/
    # PORT/OWN connection config below (already asserted against
    # `orion_worldview` by curiosity_investigation.py) rather than a second,
    # parallel set of graph keys -- see
    # orion.situational.context.hub_settings_to_runtime_namespace().
    ORION_SITUATION_CURIOSITY_ENABLED: bool = Field(
        default=True, alias="ORION_SITUATION_CURIOSITY_ENABLED"
    )
    # 180s: priors change slowly (Orion tests one at a time, at most a few
    # per day per curiosity_investigation.py's own cadence), so this is
    # looser than affect/perception on purpose.
    ORION_SITUATION_CURIOSITY_TTL_SECONDS: int = Field(
        default=180, alias="ORION_SITUATION_CURIOSITY_TTL_SECONDS"
    )
    # Orion's most recent reverie questions (`reverie_question`, since 2026-11-24: reveries that ask; the
    # retired narration table is no longer read) -- see orion/situational/reverie_reader.py and Hub's reverie
    # tab (scripts/reverie_routes.py). SQL-only. Default ON, per Juniper's explicit request.
    ORION_SITUATION_REVERIE_ENABLED: bool = Field(
        default=True, alias="ORION_SITUATION_REVERIE_ENABLED"
    )
    ORION_SITUATION_REVERIE_TTL_SECONDS: int = Field(
        default=180, alias="ORION_SITUATION_REVERIE_TTL_SECONDS"
    )
    # 2026-08-31: Orion's own physical cabinet sensors (Athena Nano ESP32
    # node -- BME680 climate, LTR390 UV, magnetometer, PMSA003I particulate,
    # VL53L1X lidar, BNO085 IMU/vibration), folded into the same unified-turn
    # chat prompt via orion.situational.context.build_situation_for_ctx. The
    # real thing the old lab stub (removed 2026-10-27) stood in for. Default ON, same "no private-home content" call as
    # curiosity/reverie above. Reuses the EXISTING CABINET_SENSORS_PATH/
    # CABINET_SENSORS_B_PATH/CABINET_SENSORS_STALE_AFTER_SEC config further
    # up this file (already wired for cabinet_sensors_routes.py's own
    # /api/cabinet/sensors/* routes) rather than a second, parallel set of
    # sensor-path keys -- see
    # orion.situational.context.hub_settings_to_runtime_namespace().
    ORION_SITUATION_CABINET_ENABLED: bool = Field(
        default=True, alias="ORION_SITUATION_CABINET_ENABLED"
    )
    # 30s: local file read, cheap to poll often, but throttled well below
    # the Nano's own write cadence so this doesn't over-drive the situation
    # module's private EWMA baseline (_CABINET_TRACKER) on every chat turn.
    ORION_SITUATION_CABINET_TTL_SECONDS: int = Field(
        default=30, alias="ORION_SITUATION_CABINET_TTL_SECONDS"
    )
    # 2026-10-07: camera perception in the unified-turn Situation block.
    # PRIVACY: ON puts camera-derived text about the home into every Hub
    # chat prompt -- the room camera's narrative ("Three chairs, two desks
    # ... One person is visible."), a presence fragment ("Someone has been in
    # view for N minutes."), the walkway/street summary, and the once-per-
    # cooldown "is that you, Juniper?" identity-ask caution. Never faces or
    # embeddings (perception_reader.py reads only the narrative column).
    # Same shared builder and same defaults as cortex-exec's own
    # ORION_SITUATION_PERCEPTION_* keys. Default ON per Juniper's standing
    # flag rule; kill switch is this key = false + recreate hub.
    ORION_SITUATION_PERCEPTION_ENABLED: bool = Field(
        default=True, alias="ORION_SITUATION_PERCEPTION_ENABLED"
    )
    # 900s: past this the Room line says "haven't seen anything recently;
    # do not infer" instead of narrating an old scene as current.
    ORION_SITUATION_PERCEPTION_MAX_AGE_SECONDS: int = Field(
        default=900, alias="ORION_SITUATION_PERCEPTION_MAX_AGE_SECONDS"
    )
    # Room cameras, comma-separated -- matches cortex-exec's default.
    ORION_SITUATION_PERCEPTION_STREAM_IDS: str = Field(
        default="carbon,cam0", alias="ORION_SITUATION_PERCEPTION_STREAM_IDS"
    )
    # Walkway cameras for the Street line. Empty string disables that line.
    ORION_SITUATION_STREET_STREAM_IDS: str = Field(
        default="doorbell,walkway,cam0,carbon", alias="ORION_SITUATION_STREET_STREAM_IDS"
    )

    @field_validator("ORION_SITUATION_WEATHER_LAT", "ORION_SITUATION_WEATHER_LON", mode="before")
    @classmethod
    def _blank_weather_coord_to_none(cls, value: object) -> object:
        # Mirrors services/orion-cortex-exec/app/settings.py's identical
        # validator: an empty-string env value (unset/blank .env line) must
        # resolve to None, not fail float() coercion.
        if value is None or value == "":
            return None
        return value

    # --- No-Write Debug Mode (skip publishing chat history) ---
    HUB_DEFAULT_NO_WRITE: bool = Field(default=False, alias="HUB_DEFAULT_NO_WRITE")
    HUB_AUTO_DEFAULT_ENABLED: bool = Field(default=False, alias="HUB_AUTO_DEFAULT_ENABLED")
    ENABLE_REPAIR_PRESSURE_SPEECH_WIRING: bool = Field(
        default=True,
        alias="ENABLE_REPAIR_PRESSURE_SPEECH_WIRING",
    )
    # --- Unified Orion turn (orion-thought + harness governor) ---
    ORION_UNIFIED_TURN_ENABLED: bool = Field(default=True, alias="ORION_UNIFIED_TURN_ENABLED")
    # Draft-first display (spec L8, 2026-10-06): on interactive unified chat
    # turns, show the reply writer's draft as soon as it exists, then let the
    # finalize judge replace it in place (marked "revised") if it repairs it.
    # Sensitive turns stay judge-first in the governor regardless.
    # False restores judge-before-display for every turn.
    HUB_UNIFIED_DRAFT_FIRST_ENABLED: bool = Field(default=True, alias="HUB_UNIFIED_DRAFT_FIRST_ENABLED")
    ORION_HARNESS_GOVERNOR_ENABLED: bool = Field(default=True, alias="ORION_HARNESS_GOVERNOR_ENABLED")
    # 8300, raised from 2960 on 2026-09-19 alongside the motor's own
    # HARNESS_FCC_TIMEOUT_SEC 2400 -> 7200. Finalize is now substrate 5 +
    # reflect 480 + repair 540 = 1025 (reflect/repair raised 2026-09-15).
    # Worst case 7200 + 1025 = 8225; 8300 leaves 75s of margin, same style
    # as 2960 left over 2885. Sized to cover the worst case WITHOUT leaning
    # on the liveness extension below, because the finalize chain emits no
    # harness steps -- liveness reads False for exactly the stretch this
    # most needs to cover.
    # RPC-health snapshot publish (orion/core/bus/rpc_health_publish.py): drains the Hub's
    # forked RPC bus (rpc_request() outcomes + hub->harness-governor `governor:<mode>`
    # hops) onto orion:rpc_health:snapshot every interval. On since 2026-09-24: the fixed
    # 5 s pooled-p95 gate is gone and equilibrium's legacy timeout branch skips Hub, so
    # these snapshots only feed the log-only per-hop EWMA gate.
    RPC_HEALTH_PUBLISH_ENABLED: bool = Field(default=True, alias="RPC_HEALTH_PUBLISH_ENABLED")
    RPC_HEALTH_PUBLISH_INTERVAL_SEC: float = Field(default=30.0, alias="RPC_HEALTH_PUBLISH_INTERVAL_SEC")
    # Per-hop `channel_latency` in each snapshot (consumers shipped first, 2026-09-24).
    RPC_HEALTH_CHANNEL_LATENCY_ENABLED: bool = Field(default=True, alias="RPC_HEALTH_CHANNEL_LATENCY_ENABLED")
    # Governor wait timeouts also emit the mesh-wide rpc_transport_timeout grammar atom,
    # which fires a transport metacog row directly (cooldown only). Off: it would also
    # fire on a failed liveness check and duplicate the chat_turn exec_turn_timeout path.
    HUB_GOVERNOR_TIMEOUT_GRAMMAR_ENABLED: bool = Field(
        default=False, alias="HUB_GOVERNOR_TIMEOUT_GRAMMAR_ENABLED"
    )

    HUB_HARNESS_GOVERNOR_RPC_TIMEOUT_SEC: float = Field(
        default=8300.0,
        alias="HUB_HARNESS_GOVERNOR_RPC_TIMEOUT_SEC",
        description="Hub bus RPC wait for unified-turn harness governor (FCC motor + finalize chain).",
    )
    HUB_HARNESS_GOVERNOR_RPC_MAX_WAIT_SEC: float = Field(
        default=8940.0,
        alias="HUB_HARNESS_GOVERNOR_RPC_MAX_WAIT_SEC",
        description=(
            "Hard ceiling for the harness governor RPC wait. Beyond "
            "HUB_HARNESS_GOVERNOR_RPC_TIMEOUT_SEC, the wait is extended in that same-size "
            "increment as long as harness_step_relay observed a step within the last "
            "HUB_HARNESS_GOVERNOR_LIVENESS_WINDOW_SEC (liveness), up to this ceiling."
        ),
    )
    HUB_HARNESS_GOVERNOR_LIVENESS_WINDOW_SEC: float = Field(
        default=600.0,
        alias="HUB_HARNESS_GOVERNOR_LIVENESS_WINDOW_SEC",
        description=(
            "Fixed 'still active' recency window for the liveness check, independent of the "
            "RPC poll interval. A step must have been observed within this many seconds of "
            "now for the governor to be considered alive. Kept generous (well above typical "
            "step cadence) because a single slow tool call (e.g. a long Bash/Agent step) can "
            "legitimately go several minutes without emitting an intermediate step — too tight "
            "a window would kill exactly the long tool-heavy turns this feature exists for."
        ),
    )
    HUB_HARNESS_STEP_RELAY_LIVENESS_TTL_SEC: float = Field(
        default=7200.0,
        alias="HUB_HARNESS_STEP_RELAY_LIVENESS_TTL_SEC",
        description=(
            "Safety-net TTL for harness_step_relay's liveness bookkeeping (_last_seen). "
            "Entries older than this are opportunistically evicted so correlation_ids never "
            "explicitly forgotten (e.g. observed by a hub replica that isn't the one awaiting "
            "that turn) cannot grow the map unbounded."
        ),
    )
    HUB_HARNESS_STEP_RELAY_LIVENESS_MAX_ENTRIES: int = Field(
        default=2000,
        alias="HUB_HARNESS_STEP_RELAY_LIVENESS_MAX_ENTRIES",
        description=(
            "Hard cap on harness_step_relay's liveness bookkeeping (_last_seen), evicting the "
            "least-recently-touched correlation_id first. The TTL sweep above only runs at "
            "most every few minutes, so a burst of unique correlation_ids within one sweep "
            "interval needs this size cap too — same cap+TTL pattern as CognitionTraceCache "
            "and SignalsInspectCache in this service."
        ),
    )
    CHANNEL_THOUGHT_REQUEST: str = Field(
        default="orion:thought:request",
        alias="CHANNEL_THOUGHT_REQUEST",
    )
    CHANNEL_THOUGHT_RESULT_PREFIX: str = Field(
        default="orion:thought:result:",
        alias="CHANNEL_THOUGHT_RESULT_PREFIX",
    )
    CHANNEL_HARNESS_RUN_REQUEST: str = Field(
        default="orion:harness:run:request",
        alias="CHANNEL_HARNESS_RUN_REQUEST",
    )
    # Second dispatcher for the harness governor's agent compute lane (circe
    # GPU1, the 27B curiosity/Mode=Agent+Compute=Agent model) -- same governor
    # code, same request/reply schema, independent request channel so a long
    # agent-lane turn (curiosity investigations, up to
    # HUB_CURIOSITY_INVESTIGATION_TIMEOUT_SEC) never makes a chat-lane turn
    # wait behind it in the same single-flight queue. Confirmed live
    # 2026-09-07: both lanes shared this one channel and one governor worker
    # loop, so a 40-minute curiosity run silently blocked a real chat turn for
    # its whole duration. HarnessGovernorClient.run() derives which queue to
    # use from request.fcc_model_label via orion.llm.routes.is_agent_route_model_label.
    CHANNEL_HARNESS_RUN_REQUEST_AGENT: str = Field(
        default="orion:harness:run:request:agent",
        alias="CHANNEL_HARNESS_RUN_REQUEST_AGENT",
    )
    CHANNEL_HARNESS_RESULT_PREFIX: str = Field(
        default="orion:harness:run:result:",
        alias="CHANNEL_HARNESS_RESULT_PREFIX",
    )
    CHANNEL_HARNESS_RUN_STEP: str = Field(
        default="orion:harness:run:step",
        alias="CHANNEL_HARNESS_RUN_STEP",
    )
    CHANNEL_HARNESS_RUN_CANCEL: str = Field(
        default="orion:harness:run:cancel",
        alias="CHANNEL_HARNESS_RUN_CANCEL",
    )
    CHANNEL_HARNESS_RUN_INTERJECT: str = Field(
        default="orion:harness:run:interject",
        alias="CHANNEL_HARNESS_RUN_INTERJECT",
    )
    CHANNEL_HARNESS_RUN_DRAFT_PREVIEW: str = Field(
        default="orion:harness:run:draft_preview",
        alias="CHANNEL_HARNESS_RUN_DRAFT_PREVIEW",
    )

    ENABLE_PRE_TURN_APPRAISAL: bool = Field(default=True, alias="ENABLE_PRE_TURN_APPRAISAL")
    PRE_TURN_APPRAISAL_PARADIGMS: str = Field(default="repair_pressure", alias="PRE_TURN_APPRAISAL_PARADIGMS")
    # 60s -> 180s (2026-09-10). This one value is reused as the timeout at
    # every nested layer of the appraisal call -- Hub's own RPC wait
    # (turn_orchestrator.py), cortex-exec's asyncio.wait_for around the whole
    # paradigm run, AND the paradigm's own LLM-gateway probe call
    # (pre_turn_appraisal.py:_llm_probe_call) -- with no slack between them
    # for bus/envelope overhead. Live-confirmed same day: repair_pressure's
    # probe runs on the `quick` route (REPAIR_PRESSURE_PROBE_ROUTE), which is
    # an 8B model at n_ctx=4096 on only 4 slots (same starved-lane shape as
    # the curiosity-supervisor JSON-truncation bug fixed in PR #2186) --
    # under real slot contention a 60s shared budget loses the race by
    # design, which is why Hub observed this RPC time out 5/5 times on a
    # live-triggered curiosity turn even though cortex-exec's reply
    # eventually arrived. Raising the one shared value gives the LLM call
    # real headroom without touching repair_pressure's own scoring logic.
    PRE_TURN_APPRAISAL_TIMEOUT_MS: int = Field(default=180000, alias="PRE_TURN_APPRAISAL_TIMEOUT_MS")
    CHANNEL_PRE_TURN_APPRAISAL_REQUEST: str = Field(
        default="orion:cortex:pre_turn_appraisal:request",
        alias="CHANNEL_PRE_TURN_APPRAISAL_REQUEST",
    )
    CHANNEL_PRE_TURN_APPRAISAL_RESULT_PREFIX: str = Field(
        default="orion:cortex:pre_turn_appraisal:result",
        alias="CHANNEL_PRE_TURN_APPRAISAL_RESULT_PREFIX",
    )
    CHANNEL_REPAIR_PRESSURE_APPRAISAL: str = Field(
        default="orion:repair_pressure:appraisal",
        alias="CHANNEL_REPAIR_PRESSURE_APPRAISAL",
        description=(
            "Fired by run_pre_turn_appraisal_wiring() whenever the repair_pressure "
            "paradigm actually ran, carrying the typed level/confidence/evidence breakdown "
            "for orion-equilibrium-service's repair_pressure_metacog_gate to consume."
        ),
    )
    HUB_AUTONOMY_SUBJECT_DISPLAY: str = Field(default="two", alias="HUB_AUTONOMY_SUBJECT_DISPLAY")
    # Seeds the 4 golden concepts (Orion, Juniper, Claude, Orion-Juniper relationship) into
    # SUBSTRATE_SEMANTIC_STORE at startup -- see orion/substrate/seed.py. Idempotent
    # (same node_ids every call), safe to leave enabled. Runs in a background thread
    # (see main.py's startup_event) since SUBSTRATE_STORE_BACKEND=sparql (this
    # service's own default) makes the underlying writes blocking HTTP calls to Fuseki.
    SUBSTRATE_CONCEPT_SEED_ENABLED: bool = Field(default=True, alias="SUBSTRATE_CONCEPT_SEED_ENABLED")
    # Drives the graph-review loop unattended: seed substrate_review_queue_item
    # from the frontier when it is empty, then drain one due item per tick (see
    # api_routes.py::execute_substrate_review_scheduled_cycle). Before this
    # existed, both halves were operator-endpoint-only and the queue had never
    # held a row, which starved the downstream SUBSTRATE_AUTONOMY mutation
    # scheduler that consumes the review runtime's telemetry. Interval is far
    # slower than SUBSTRATE_AUTONOMY_INTERVAL_SEC (30s) because each tick can
    # run semantic graph queries against the substrate store.
    SUBSTRATE_REVIEW_SCHEDULER_ENABLED: bool = Field(default=True, alias="SUBSTRATE_REVIEW_SCHEDULER_ENABLED")
    SUBSTRATE_REVIEW_SCHEDULER_INTERVAL_SEC: float = Field(default=420.0, alias="SUBSTRATE_REVIEW_SCHEDULER_INTERVAL_SEC")
    SUBSTRATE_REVIEW_SCHEDULER_BOOTSTRAP_LIMIT: int = Field(default=12, alias="SUBSTRATE_REVIEW_SCHEDULER_BOOTSTRAP_LIMIT")
    # How long a suppressed/terminated queue item rests before prune_finished
    # drops it and the bootstrapper may reconsider that region. Nothing else
    # removes an item, and upsert() copies suppression forward on a region-key
    # match, so without pruning the queue reaches a permanently un-drainable
    # state after ~6 executed cycles. Default matches the policy's own
    # slow_revisit_seconds (6h) -- the slowest rest the schema already defines.
    SUBSTRATE_REVIEW_SCHEDULER_PRUNE_AFTER_SEC: float = Field(default=21600.0, alias="SUBSTRATE_REVIEW_SCHEDULER_PRUNE_AFTER_SEC")
    # Autonomous topic-foundry training + concept ingestion (Gap 5 of the
    # concept-graph-pipeline design). Each tick: (1) ensure a well-known
    # dataset+model exist on topic-foundry (idempotent get-or-create by name,
    # see concept_atlas_routes.py::_ensure_topic_foundry_dataset_and_model),
    # (2) trigger a training run for a rolling window, floored to a UTC day
    # boundary (NOT datetime.now() verbatim) so every tick within the same
    # day computes an identical (start_at, end_at) pair -- this is what lets
    # topic-foundry's own spec_hash dedup (services/orion-topic-foundry/app/
    # routers/runs.py::train_run_endpoint) return the existing run as a cheap
    # no-op instead of retraining; without the day-flooring, spec_hash would
    # differ on literally every tick and this would train a brand-new HDBSCAN
    # model every single tick regardless of interval, (3) ingest whatever the
    # latest COMPLETED run currently is via the existing
    # concept_atlas_ingest_topic_foundry() route logic -- this may lag the
    # run just triggered by one or more ticks/days since training is
    # genuinely async on topic-foundry's side; that is expected, not a bug.
    # Shipped disabled by default (real-compute-cost, autonomy-touching
    # background job -- training a clustering model, not a cheap idempotent
    # decay pass); flipped on live 2026-07-17 per operator decision. Known
    # limitation (not fixed here): nothing checks whether a previously-
    # triggered run is still queued/running before a later tick fires again
    # -- day-flooring covers the default 24h interval exactly (one tick per
    # day -> one unique window per day), but a shorter custom interval
    # combined with training slower than that interval could still pile up
    # concurrent runs on topic-foundry's side.
    SUBSTRATE_TOPIC_FOUNDRY_SCHEDULER_ENABLED: bool = Field(
        default=True, alias="SUBSTRATE_TOPIC_FOUNDRY_SCHEDULER_ENABLED"
    )
    # Own kill switch for AI Town's own concept-graph step-group, separate
    # from the flag above -- review finding 2026-08-20: without this, an
    # operator who wants to pause the experimental, interpretability-only
    # AI Town pipeline (bad clustering, unwanted LLM enrichment spend,
    # hammering topic-foundry) could not do so without also disabling
    # Orion's own production concept-graph pipeline. Rides on the same tick
    # interval/timing as the flag above (still ships inside the same
    # SUBSTRATE_TOPIC_FOUNDRY_SCHEDULER_ENABLED loop, just skips the AI Town
    # step-group when this is false) -- independent CADENCE was raised as a
    # real open question by the design spec's own "Missing questions" and
    # deliberately deferred (no real AI-Town cluster-quality data yet to
    # tune a second interval against); independent ENABLE is a simpler,
    # already-justified need (a kill switch) and is not deferred.
    SUBSTRATE_TOPIC_FOUNDRY_AITOWN_SCHEDULER_ENABLED: bool = Field(
        default=True, alias="SUBSTRATE_TOPIC_FOUNDRY_AITOWN_SCHEDULER_ENABLED"
    )
    SUBSTRATE_TOPIC_FOUNDRY_SCHEDULER_INTERVAL_SEC: float = Field(
        default=86400.0, alias="SUBSTRATE_TOPIC_FOUNDRY_SCHEDULER_INTERVAL_SEC"
    )
    # Run one scheduler tick shortly after startup instead of waiting a full
    # interval. Default on: at the 86400s interval the loop's old sleep-first
    # shape required 24 unbroken hours of Hub uptime to fire even once, and it
    # had never fired in production. Leave on -- turning this off to cut
    # restart watts recreates that trap. Parallel Orion+AI Town trains are
    # gated by active Orion status instead (see
    # topic_foundry_scheduler_policy.should_trigger_aitown_train); do not
    # blanket-skip AI Town on the startup tick for the same trap reason.
    SUBSTRATE_TOPIC_FOUNDRY_SCHEDULER_RUN_AT_STARTUP: bool = Field(
        default=True, alias="SUBSTRATE_TOPIC_FOUNDRY_SCHEDULER_RUN_AT_STARTUP"
    )
    SUBSTRATE_TOPIC_FOUNDRY_WINDOW_DAYS: int = Field(
        default=30, alias="SUBSTRATE_TOPIC_FOUNDRY_WINDOW_DAYS"
    )
    SUBSTRATE_TOPIC_FOUNDRY_EMBEDDING_URL: str = Field(
        default="http://orion-athena-vector-host:8320/embedding",
        alias="SUBSTRATE_TOPIC_FOUNDRY_EMBEDDING_URL",
    )
    # HDBSCAN model_spec fields for the scheduler's own model (get-or-create,
    # see concept_atlas_routes.py::_ensure_topic_foundry_dataset_and_model).
    # min_cluster_size=15 (this module's hardcoded literal until 2026-08-19)
    # is flagged by topic-foundry's own 2026-07-21 incident note
    # (app/models.py::ModelSpec) as producing 1-2 degenerate clusters on a
    # 676-document corpus, and produced 0 clusters on the real, much smaller
    # ~60-160 document AI-Town-filtered corpus (live-verified 2026-08-18/19).
    # min_cluster_size=8 is that incident's own confirmed-live fix.
    #
    # metric: NOT "cosine" despite ModelSpec's own field default and this
    # deployment's TOPIC_FOUNDRY_HDBSCAN_METRIC=euclidean env value already
    # disagreeing with each other -- confirmed live 2026-08-19 that the
    # installed `hdbscan` library's real clusterer (used by the actual
    # /runs/train path, app/services/training.py::_build_clusterer) does not
    # support "cosine" at all: `HDBSCAN(metric="cosine").fit(...)` raises
    # `ValueError("Unrecognized metric 'cosine'")` outright, so a training
    # run with this file's initial fix (min_cluster_size=8, metric="cosine",
    # model "orion-hub-autonomous-v3") failed immediately with that exact
    # error instead of clustering anything. "cosine" is also topic-foundry's
    # own UMAP-stage metric (topic_foundry_umap_metric), a different,
    # unrelated setting -- easy to conflate but not interchangeable.
    # "euclidean" is what topic-foundry's TOPIC_FOUNDRY_HDBSCAN_METRIC has
    # actually defaulted to the whole time and is what a live retrain
    # confirmed actually clusters (cluster_count=3 on 62 real documents).
    #
    # Exposed as env (not just fixed inline) because topic-foundry's
    # model-create API is create-only -- retuning requires a fresh model
    # name either way, which concept_atlas_routes.py now derives
    # automatically from a fingerprint of these settings (see
    # _TOPIC_FOUNDRY_MODEL_NAME there) instead of depending on a human
    # remembering to hand-bump a version suffix -- exactly the mistake
    # code review already caught once for the dataset's where_sql field
    # (see the drift-warning branch in that file), and a mistake with no
    # equivalent warning possible on the model side (topic-foundry's
    # GET /models returns ModelSummary, not model_spec, so there is
    # nothing to compare against after creation).
    SUBSTRATE_TOPIC_FOUNDRY_HDBSCAN_MIN_CLUSTER_SIZE: int = Field(
        default=8, alias="SUBSTRATE_TOPIC_FOUNDRY_HDBSCAN_MIN_CLUSTER_SIZE"
    )
    SUBSTRATE_TOPIC_FOUNDRY_HDBSCAN_METRIC: str = Field(
        default="euclidean", alias="SUBSTRATE_TOPIC_FOUNDRY_HDBSCAN_METRIC"
    )

    # Fail fast at Hub startup, not deep inside a background training task
    # that only surfaces the mistake after topic-foundry has already
    # accepted the model creation (POST /models has no metric validation of
    # its own -- ModelSpec.metric in app/models.py is an unconstrained str).
    @field_validator("SUBSTRATE_TOPIC_FOUNDRY_HDBSCAN_METRIC")
    @classmethod
    def _validate_topic_foundry_hdbscan_metric(cls, value: str) -> str:
        if value not in _VALID_HDBSCAN_METRICS:
            raise ValueError(
                f"SUBSTRATE_TOPIC_FOUNDRY_HDBSCAN_METRIC={value!r} is not a metric "
                f"sklearn's KDTree/BallTree recognize (checked against hdbscan==0.8.41's "
                f"real dependency) -- it would create a topic-foundry model successfully "
                f"and only fail later, deep in a background training task. Valid: "
                f"{sorted(_VALID_HDBSCAN_METRICS)}"
            )
        return value
    # Own gate, separate from SUBSTRATE_TOPIC_FOUNDRY_SCHEDULER_ENABLED above --
    # code default now ON to match .env_example and production (aligned
    # 2026-10-10). Originally shipped disabled, following this repo's then convention
    # for a new dispatch path with a real side effect (LLM enrichment calls
    # cost real compute, unlike the pure clustering the training step already
    # does) -- same pattern as EQUILIBRIUM_METACOG_TRANSPORT_BUS_SYNAPTIC_POLL_ENABLE
    # (PR #1385/#1387): riding on "the scheduler is already on" is not the same
    # judgment as "this specific new side effect is worth its own go-ahead."
    # Added 2026-07-28 because topic_foundry_segments had 0/22 rows enriched
    # in production -- nothing has ever called POST /runs/{run_id}/enrich.
    SUBSTRATE_TOPIC_FOUNDRY_ENRICH_ENABLE: bool = Field(
        default=True, alias="SUBSTRATE_TOPIC_FOUNDRY_ENRICH_ENABLE"
    )
    # Bounds worst-case LLM calls per scheduler tick -- _run_enrichment only
    # processes segments with enriched_at IS NULL (force=False), and since
    # 2026-10-30 a segment whose text was already enriched in an earlier run
    # reuses that result without an LLM call and without counting toward this
    # limit. So the limit caps fresh LLM calls only.
    SUBSTRATE_TOPIC_FOUNDRY_ENRICH_LIMIT: int = Field(
        default=200, alias="SUBSTRATE_TOPIC_FOUNDRY_ENRICH_LIMIT"
    )
    SUBSTRATE_AUTONOMY_ENABLED: bool = Field(default=True, alias="SUBSTRATE_AUTONOMY_ENABLED")
    # Temporal Self rev 4, R3 reader 6: the scheduled self-modification cycle makes no new
    # proposal while Orion's arousal reads `strained` (the pressure is kept, not cooled, and
    # proposed the first cycle after strain clears). Read once per cycle, only when a pressure
    # is otherwise ready. Unknown / stale / Redis down / false = today. The operator-triggered
    # manual cycle never reads it. Declared here for env parity; the cycle reads it with
    # _env_flag() like its SUBSTRATE_AUTONOMY_* neighbours (same key, same default).
    SUBSTRATE_AUTONOMY_AROUSAL_ENABLED: bool = Field(
        default=True, alias="SUBSTRATE_AUTONOMY_AROUSAL_ENABLED"
    )
    SUBSTRATE_AUTONOMY_PROPOSALS_ENABLED: bool = Field(default=True, alias="SUBSTRATE_AUTONOMY_PROPOSALS_ENABLED")
    SUBSTRATE_AUTONOMY_APPLY_ENABLED: bool = Field(default=True, alias="SUBSTRATE_AUTONOMY_APPLY_ENABLED")
    SUBSTRATE_AUTONOMY_MONITOR_ENABLED: bool = Field(default=True, alias="SUBSTRATE_AUTONOMY_MONITOR_ENABLED")
    SUBSTRATE_AUTONOMY_ROUTING_PROPOSALS_ENABLED: bool = Field(
        default=True,
        alias="SUBSTRATE_AUTONOMY_ROUTING_PROPOSALS_ENABLED",
    )
    SUBSTRATE_AUTONOMY_COGNITIVE_PROPOSALS_ENABLED: bool = Field(
        default=True,
        alias="SUBSTRATE_AUTONOMY_COGNITIVE_PROPOSALS_ENABLED",
    )
    SUBSTRATE_AUTONOMY_ROUTING_APPLY_ENABLED: bool = Field(
        default=True,
        alias="SUBSTRATE_AUTONOMY_ROUTING_APPLY_ENABLED",
    )
    SUBSTRATE_AUTONOMY_ROUTING_ROLLBACK_DELTA_THRESHOLD: float = Field(
        default=-0.05,
        alias="SUBSTRATE_AUTONOMY_ROUTING_ROLLBACK_DELTA_THRESHOLD",
    )
    SUBSTRATE_AUTONOMY_INTERVAL_SEC: float = Field(default=30.0, alias="SUBSTRATE_AUTONOMY_INTERVAL_SEC")

    # --- Global graph / RDF + substrate semantic store (see docs/architecture/rdf_store_v1_cutover.md) ---
    GRAPH_BACKEND: str = Field(default="fuseki", alias="GRAPH_BACKEND")
    RDF_STORE_BACKEND: str = Field(default="fuseki", alias="RDF_STORE_BACKEND")
    RDF_STORE_BASE_URL: str = Field(default="", alias="RDF_STORE_BASE_URL")
    RDF_STORE_DATASET: str = Field(default="orion", alias="RDF_STORE_DATASET")
    RDF_STORE_QUERY_URL: str = Field(default="", alias="RDF_STORE_QUERY_URL")
    SUBSTRATE_STORE_BACKEND: str = Field(default="falkor", alias="SUBSTRATE_STORE_BACKEND")
    # SUBSTRATE_GRAPH_*/SUBSTRATE_GRAPHDB_* (SPARQL/GraphDB substrate backend
    # config) removed 2026-07-23: confirmed zero real consumers in Hub's own
    # code, and Hub's live SUBSTRATE_STORE_BACKEND=falkor means
    # orion/substrate/graphdb_store.py's sparql/graphdb backend construction
    # paths are provably unreachable for Hub's real running config -- the
    # same shared module's Falkor path is what's actually live. The
    # one-shot demo script that required these (seed_substrate_graphdb.py,
    # itself requiring SUBSTRATE_STORE_BACKEND=graphdb) is deleted alongside
    # this. Not touching orion/substrate/graphdb_store.py itself (shared
    # module, other services/backends may still use it) or
    # SUBSTRATE_STORE_BACKEND (the real, live Falkor selector).

    # --- Chat Grammar Substrate Lane ---
    PUBLISH_HUB_CHAT_GRAMMAR: bool = Field(default=True, alias="PUBLISH_HUB_CHAT_GRAMMAR")
    GRAMMAR_EVENT_CHANNEL: str = Field(default="orion:grammar:event", alias="GRAMMAR_EVENT_CHANNEL")

    # --- Grammar Atlas (substrate trace/graph read API) ---
    GRAMMAR_ATLAS_ENABLED: bool = Field(default=True, alias="GRAMMAR_ATLAS_ENABLED")
    GRAMMAR_ATLAS_POLL_INTERVAL_MS: int = Field(
        default=3000,
        ge=500,
        le=60000,
        alias="GRAMMAR_ATLAS_POLL_INTERVAL_MS",
    )
    GRAMMAR_ATLAS_POSTGRES_URI: str = Field(
        default="",
        alias="GRAMMAR_ATLAS_POSTGRES_URI",
        description="Optional Postgres DSN for grammar_* tables; falls back to DATABASE_URL.",
    )

    # --- Substrate Lattice tuning console ---
    SUBSTRATE_LATTICE_FRESHNESS_THRESHOLD_SEC: int = Field(
        default=60,
        alias="SUBSTRATE_LATTICE_FRESHNESS_THRESHOLD_SEC",
        description="Age in seconds before a substrate layer reading is marked stale (default 60s).",
    )

    # RDF/GraphDB graph-store write for memory-graph-approval removed 2026-07-22
    # (see orion/memory_graph/approve.py docstring): MEMORY_GRAPH_APPROVAL_BACKEND,
    # RDF_STORE_GRAPH_STORE_URL/UPDATE_URL/USER/PASS, FUSEKI_USER/PASS,
    # GRAPHDB_URL/REPO/USER/PASS all removed, no longer referenced anywhere.
    # MEMORY_GRAPH_DEFAULT_NAMED_GRAPH stays -- still used for card evidence/id
    # namespacing in project_graph_to_cards, even with no external RDF write.
    MEMORY_GRAPH_DEFAULT_NAMED_GRAPH: str = Field(default="", alias="MEMORY_GRAPH_DEFAULT_NAMED_GRAPH")

    # POST /api/memory/graph/suggest — grounded Quick primary, Brain escalation on hard failures
    MEMORY_GRAPH_SUGGEST_PRIMARY_ROUTE: str = Field(default="quick", alias="MEMORY_GRAPH_SUGGEST_PRIMARY_ROUTE")
    MEMORY_GRAPH_SUGGEST_ESCALATION_ROUTE: str = Field(default="brain", alias="MEMORY_GRAPH_SUGGEST_ESCALATION_ROUTE")
    MEMORY_GRAPH_SUGGEST_ENABLE_ESCALATION: bool = Field(default=True, alias="MEMORY_GRAPH_SUGGEST_ENABLE_ESCALATION")
    MEMORY_GRAPH_SUGGEST_INCLUDE_GROUNDING: bool = Field(default=True, alias="MEMORY_GRAPH_SUGGEST_INCLUDE_GROUNDING")
    MEMORY_GRAPH_SUGGEST_VERB_TIMEOUT_MS: int = Field(
        default=180_000,
        alias="MEMORY_GRAPH_SUGGEST_VERB_TIMEOUT_MS",
        description="Verb budget; defaults match orion/cognition/verbs/memory_graph_suggest.yaml timeout_ms.",
    )
    MEMORY_GRAPH_SUGGEST_BRAIN_TIMEOUT_SEC: float = Field(
        default=0.0,
        alias="MEMORY_GRAPH_SUGGEST_BRAIN_TIMEOUT_SEC",
        description="Per Brain-route hub wait; 0 = use full verb timeout (180s default).",
    )
    MEMORY_GRAPH_SUGGEST_QUICK_TIMEOUT_SEC: float = Field(
        default=0.0,
        alias="MEMORY_GRAPH_SUGGEST_QUICK_TIMEOUT_SEC",
        description=(
            "Per Quick-route hub wait; 0 = ~35% of verb budget when escalation is on "
            "(Quick+Brain share one verb budget), else ~40% of verb."
        ),
    )
    MEMORY_GRAPH_SUGGEST_CLIENT_FETCH_TIMEOUT_MS: int = Field(
        default=0,
        alias="MEMORY_GRAPH_SUGGEST_CLIENT_FETCH_TIMEOUT_MS",
        description=(
            "Hub UI fetch AbortController for POST /api/memory/graph/suggest; "
            "0 = auto (server budget + buffer, typically ~205s when verb=180s and escalation on)."
        ),
    )
    MEMORY_GRAPH_SUGGEST_CLIENT_FETCH_BUFFER_SEC: float = Field(
        default=25.0,
        alias="MEMORY_GRAPH_SUGGEST_CLIENT_FETCH_BUFFER_SEC",
        description="Added to computed server budget for browser fetch timeout when client ms is 0.",
    )
    MEMORY_GRAPH_SUGGEST_STRUCTURED_OUTPUT_METHOD: str = Field(
        default="json_object_schema",
        alias="MEMORY_GRAPH_SUGGEST_STRUCTURED_OUTPUT_METHOD",
        description=(
            "llama.cpp response_format method (probe-selected): json_object_schema, "
            "json_schema_schema, json_object_only, none, or auto. "
            "none is mapped to json_object_schema at runtime so suggest drafts stay JSON."
        ),
    )
    MEMORY_GRAPH_SUGGEST_MAX_TOKENS: int = Field(
        default=4096,
        alias="MEMORY_GRAPH_SUGGEST_MAX_TOKENS",
        description=(
            "Completion ceiling for suggest draft JSON (gateway max_tokens). "
            "Actual budget is min(this, ctx - prompt - overhead); see MEMORY_GRAPH_SUGGEST_CTX_TOKENS."
        ),
    )
    MEMORY_GRAPH_SUGGEST_CTX_TOKENS: int = Field(
        default=4096,
        alias="MEMORY_GRAPH_SUGGEST_CTX_TOKENS",
        description=(
            "Assumed llama.cpp ctx_size for the suggest route (align with config/llm_profiles.yaml "
            "atlas-fast / quick lane)."
        ),
    )
    MEMORY_GRAPH_SUGGEST_PROMPT_OVERHEAD_TOKENS: int = Field(
        default=1800,
        alias="MEMORY_GRAPH_SUGGEST_PROMPT_OVERHEAD_TOKENS",
        description="Reserved tokens for system prompt, schema, and template outside the user transcript.",
    )
    MEMORY_GRAPH_SUGGEST_MIN_COMPLETION_TOKENS: int = Field(
        default=768,
        alias="MEMORY_GRAPH_SUGGEST_MIN_COMPLETION_TOKENS",
        description="Floor for memory_graph_suggest completion budget after ctx subtraction.",
    )
    MEMORY_GRAPH_SUGGEST_CHARS_PER_TOKEN: int = Field(
        default=3,
        alias="MEMORY_GRAPH_SUGGEST_CHARS_PER_TOKEN",
        description="Rough chars-per-token estimate for transcript length when budgeting suggest output.",
    )
    MEMORY_GRAPH_SUGGEST_MIN_PROMPT_TOKENS_ESTIMATE: int = Field(
        default=400,
        alias="MEMORY_GRAPH_SUGGEST_MIN_PROMPT_TOKENS_ESTIMATE",
        description="Minimum assumed prompt tokens before transcript length is applied.",
    )
    MEMORY_GRAPH_SUGGEST_CONTEXT_TURNS: int = Field(
        default=3,
        alias="MEMORY_GRAPH_SUGGEST_CONTEXT_TURNS",
        description=(
            "History turns passed to memory_graph_suggest LLM call. "
            "Kept low (default 3) to avoid context-window overflow on grammar-constrained generation."
        ),
    )
    # Deprecated aliases (read by legacy env only)
    MEMORY_GRAPH_SUGGEST_FALLBACK_ROUTE: str = Field(default="brain", alias="MEMORY_GRAPH_SUGGEST_FALLBACK_ROUTE")
    MEMORY_GRAPH_SUGGEST_ENABLE_FALLBACK: bool = Field(default=True, alias="MEMORY_GRAPH_SUGGEST_ENABLE_FALLBACK")

    # Emergence locked door (Swing 2, docs/superpowers/specs/2026-12-28-emergence-graph-and-locked-door-design.md).
    # Kill switch: false refuses knocks, approvals, and invitations cleanly (503).
    ORION_EMERGENCE_DOOR_ENABLED: bool = Field(default=True, alias="ORION_EMERGENCE_DOOR_ENABLED")
    ORION_EMERGENCE_UNLOCK_TTL_HOURS: int = Field(default=72, ge=1, le=720, alias="ORION_EMERGENCE_UNLOCK_TTL_HOURS")

    @property
    def recall_service_url(self) -> str:
        return str(self.HUB_RECALL_SERVICE_URL or self.RECALL_SERVICE_URL or "http://orion-recall:8090").strip().rstrip("/")



@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()


settings = get_settings()
