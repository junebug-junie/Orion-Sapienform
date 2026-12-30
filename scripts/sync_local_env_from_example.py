#!/usr/bin/env python3
"""Sync selected keys from services/*/.env_example into local .env (never commits .env).

Default: only keys we routinely change during feature work (memory graph, autonomy, goal archive).
Use --all-keys to mirror every example key (skips host-specific overrides below).

What a run does:
- A key missing from local .env but present in .env_example is added. There is
  no existing value to clobber.
- A key that already exists in local .env with a different value is a possible
  *intentional* host override. It is NOT overwritten. It is reported as
  "diverged" so an operator can review it.
- To overwrite a live value, name it: `--force-keys KEY[,KEY] <service> ...`.
  Each named key is overwritten from .env_example, even outside the default key
  list. It refuses NEVER_SYNC_KEYS, and it refuses to replace a non-empty live
  value with an empty or CHANGE_ME-style value. An overwrite runs only from a
  branch that contains origin/main (stale-template guard; per-command override
  ORION_ALLOW_STALE_ENV_OVERWRITE=1, logged to <backup-dir>/overrides.log).
- A forced overwrite of a JSON list or object never drops an entry that
  origin/main's .env_example still lists: the deploy gate compares the live .env
  with main, so an unmerged branch removing an entry would block main's deploys
  (issue #4361). The entry is held in the live value, `--check` accepts that, and
  the run prints the command that removes it after the merge.
- Bare `--force` is gone (it overwrote every diverged key at once and flattened
  live values more than once). It exits 2 and prints the --force-keys command.
- Every write is backed up first to <backup-dir>/<service>.env.<UTC stamp>
  (dir 0700, file 0600, newest 30 kept per service). No backup, no write.
- Writes hold an flock on ~/.orion/env-sync.lock, re-read each .env under the
  lock, and replace the file atomically (temp file + os.replace, mode kept).
- `--check` writes nothing and prints no values. It exits 1 when a key this
  branch added or changed in any .env_example (since the merge-base with
  origin/main) is missing from or differs in the live .env, or when an in-scope
  key is missing, or when an in-scope JSON object entry (e.g. a route-map kind)
  differs from the template (issue #3979). Whole-key divergence on keys this
  branch did not touch is a count, not a failure. Exit 2 means the check could
  not run fully.
- For JSON object values (route maps and other `*_JSON` dicts), comparison is
  per entry: a template kind that is missing from or differs in the live value
  is reported on its own line naming that kind. Host-only live entries are not
  a diverge.

NEVER_SYNC_KEYS keys are excluded from sync entirely, including --force-keys.
"""

from __future__ import annotations

import argparse
import fcntl
import json
import os
import re
import signal
import socket
import stat
import subprocess
import sys
import tempfile
import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

ROOT = Path(__file__).resolve().parents[1]
KEY_LINE = re.compile(r"^([A-Za-z_][A-Za-z0-9_]*)=(.*)$")


def main_worktree_root(start: Path | None = None, *, timeout: float = 10.0) -> Path:
    """Where the live `.env` files actually live.

    `.env` is gitignored, so it exists ONLY in the primary checkout -- never in a
    linked worktree. But CLAUDE.md mandates that all work happen in a worktree,
    so running this script the way the contract tells you to made it a silent
    no-op: every service reported `skip <name>: no .env` and it exited 0.

    Confirmed live 2026-07-31: run from a linked worktree it printed 24
    `no .env` skips and returned success, so a genuine divergence went
    unreported. That is exactly how
    `EQUILIBRIUM_METACOG_TRANSPORT_BUS_SYNAPTIC_ERROR_THRESHOLD` stayed at the
    retired metric's `1.0` after PR #1542 changed the template to `0.15` --
    shipping a detector that was structurally unable to fire, with the
    "env parity is non-negotiable" gate reporting clean the whole time.

    `.env_example` is still read from the CURRENT worktree (it is the branch's
    template, and the whole point is to compare the change you just made against
    the live file). Only `.env` resolves here.

    Falls back to the current root when git is unavailable or this is already the
    primary checkout, so behavior is unchanged outside a linked worktree.
    """
    base = start or ROOT
    try:
        common = subprocess.run(
            ["git", "rev-parse", "--path-format=absolute", "--git-common-dir"],
            cwd=base,
            capture_output=True,
            text=True,
            timeout=timeout,
            check=True,
        ).stdout.strip()
    except (subprocess.SubprocessError, OSError):
        return base
    if not common:
        return base
    # In the primary checkout the common dir is `<root>/.git`; in a linked
    # worktree it is still the PRIMARY checkout's `.git`, which is what makes
    # this resolvable at all.
    candidate = Path(common).resolve().parent
    return candidate if (candidate / "services").is_dir() else base

# Host .env may legitimately differ from docker-oriented .env_example.
NEVER_SYNC_KEYS = frozenset(
    {
        "PUBLISH_CORTEX_EXEC_GRAMMAR",
        # Host-specific Tailscale / mesh address — never overwrite from docker-oriented templates.
        "ORION_BUS_URL",
        # Camera RTSP URLs carry the camera's credentials. The template holds a
        # placeholder; --force must never overwrite a live URL with it.
        "REOLINK_URL",
        "WALKWAY_RTSP_URL",
        # Per-node BMC/iLO secret (orion-biometrics). .env_example intentionally
        # ships these empty; --force must never flatten a real per-node
        # credential back to that placeholder.
        "ILO_HOST",
        "ILO_USERNAME",
        "ILO_PASSWORD",
        # Orion's OWN FalkorDB write credential. Identical shape to the iLO
        # keys above: .env_example ships it empty and the live value is a real
        # secret. Added 2026-09-03 in the same patch that put "HUB_CURIOSITY_"
        # into SYNC_PREFIXES -- before that, no prefix matched this key, so
        # --force structurally could not reach it and the protection was an
        # accident of the prefix list. Now it is a decision. Flattening it
        # would silently cost Orion write access to its own worldview graph.
        "HUB_CURIOSITY_GRAPH_ORION_PASSWORD",
        # Cursor Auto key + worldview graph password for orion-curiosity-peer.
        # Empty in .env_example; --force must never wipe a pasted live value.
        "CURSOR_API_KEY",
        # Orion's own GitHub identity (classic PAT, scope repo). Empty in
        # .env_example; --force must never wipe the live token.
        "ORION_GITHUB_TOKEN",
        # Mesh-edge read-only DSN (orion-harness-governor, issue #3567). The
        # template carries a CHANGE_ME password; the live value holds the real
        # orion_readonly password. --force must never flatten it to the
        # placeholder (that would refuse every GitHub write Orion makes).
        "ORION_MESH_EDGE_PG_DSN",
        "ORION_CURIOSITY_GRAPH_PASSWORD",
        # The house meter's Green Button usage point (orion-energy). Empty in
        # .env_example; the ENERGY_ prefix below would otherwise let --force
        # flatten a pasted live value back to "guess the meter from the data".
        "ENERGY_USAGE_POINT_ID",
    }
)

# Prefixes / exact keys synced after .env_example edits (default mode).
SYNC_PREFIXES = (
    # Durable admission spans runner, Orch and Hub. Hub's existing HUB_CURIOSITY_
    # prefix already covers its side. (The Gateway's LLM_GATEWAY_LEASE_ keys were
    # deleted with the durable lease token in GPU pool stage 4.6; LLM_GATEWAY_CAPACITY_
    # had no keys left before that. Its pool-placement keys are below.)
    "DURABLE_RUNS_",
    "CORTEX_DURABLE_",
    # Core memory pages Phase 1a (2026-11-15): page:juniper. ORION_CORE_PAGES_ENABLED lives in
    # orion-durable-runs (the fold) and orion-cortex-exec (the RELATIONSHIP render).
    "ORION_CORE_PAGES_",
    "CORE_PAGE_FOLD_",
    # Consults (2026-11-11): Hub's loop (scripts/consult_loop.py) and the room companion's consult
    # mode. Neither prefix matched before, so the default run added none of their keys.
    "HUB_CONSULT_",
    # Session threads (2026-11-15): Hub's hourly round-up of coding-session messages
    # (scripts/session_roundup_loop.py).
    "HUB_SESSION_ROUNDUP_",
    # Game company (2026-11-17/18): the sitting record (patch 1) and Orion's look at the game screen
    # (patch 2), both in Hub's Retro gateway. No prefix matched them before, so a default run added none.
    "HUB_RETRO_SITTING_",
    "HUB_RETRO_WATCH_",
    "HUB_RETRO_LOOK_",
    # Patch 3: Orion's lines while a person plays (hub-app, scripts/retro_commentary.py).
    "HUB_RETRO_COMMENTARY_",
    "HUB_RETRO_LINE_",
    # Game company patch 4 (2026-11-24): world:play in both attention contests (orion-substrate-runtime,
    # orion-attention-runtime). Not "ATTENTION_WORLD_": that would also sync the reading/first keys' local values.
    "ATTENTION_WORLD_PLAY_",
    "ROOM_COMPANION_CONSULT_",
    # Claude's tools gated by Orion's consent (2026-11-13, Patch 1b): the companion's per-turn MCP server,
    # the governor's broker (CLAUDE_TOOLS_*, CHANNEL_CLAUDE_TOOL_REQUEST). orion-mind's PRIME_CONSENT_* keys
    # ride the PRIME_ prefix below. Without these the default run visited both services and added nothing.
    "ROOM_COMPANION_TOOLS_",
    "CLAUDE_TOOLS_",
    "CHANNEL_CLAUDE_TOOL_",
    # Self-monitor effects (rung 6, 2026-11-03): E1 act gate in orion-thought (was dispatch-runtime) + orion-actions
    # (SELF_MONITOR_ACT_GATE_ENABLED, SELF_MONITOR_PROBE_INTERVAL_SEC) and E2 in Hub
    # (SELF_MONITOR_QUESTIONS_*). Without this the default run visited all three and added nothing.
    "SELF_MONITOR_",
    # Ladder retirement PR 2 (2026-11-05): orion-thought's painting trigger (app/painting_self_start.py).
    "ORION_PAINTING_SELF_START_",
    # Ladder retirement PR 1 (2026-11-05): Hub's leisure timer (scripts/retro_leisure_self_start.py).
    "RETRO_LEISURE_SELF_START_",
    # Body economy Patch A3 (2026-10-23): durable-runs' physiology node (Organ 1 Body).
    "ORION_PHYSIOLOGY_",
    "CHANNEL_PHYSIOLOGY_",
    # GPU pool (2026-09-25, stage 3): the pool's own keys and the Gateway's pool-placement keys.
    # Without these the default sync visited both .env files and silently added nothing.
    "GPU_POOL_",
    # orion-prediction (2026-10-15) and hardware-watch's forecast keys: neither prefix was listed, so a
    # default sync visited nothing and added nothing.
    "PREDICTION_",
    # orion-explorer (issue #5157): new service, same dual-half rule; its SCOUTS_SHADOW is in SYNC_EXACT.
    "EXPLORER_",
    # orion-body-roam (free roam planner, 2026-12-25): new service, every key is its own.
    "BODY_ROAM_",
    "HARDWARE_WATCH_",
    "LLM_GATEWAY_POOL_",
    "LLM_GATEWAY_EXECUTOR_",
    # POLICY_RECONCILE_ / DISPATCH_RECONCILE_ (the substrate pending-marker reconcilers) retired
    # with the policy and dispatch rungs, 2026-11-07 (ladder retirement PR 6).
    # Durable visual reverie (2026-09-28): cortex-exec's render_scene kickoff.
    "CORTEX_EXEC_RENDER_SCENE_",
    # orion-energy (only service with ENERGY_ keys); DEFAULT_SERVICES entry below.
    "ENERGY_",
    # Hub's curiosity energy-stakes hold; no HUB_ prefix, so ENERGY_ above misses it.
    "ORION_ENERGY_STAKES_",
    # Hub Energy strip (daily-bar timezone); no generic HUB_ prefix is synced.
    "HUB_ENERGY_",
    # Hub attention minutes (2026-11-10). Not "HUB_ATTENTION_": that would also sweep the
    # older HUB_ATTENTION_ORGAN_* keys into this decision.
    "HUB_ATTENTION_TRACKER_",
    # Act ledger (rung 2, "doing on one track"): hub say/ask/look producers and the
    # sql-writer act materialiser + horizon resolver. No generic HUB_/SQL_WRITER_ prefix
    # is synced, so without these the flags never reach a live .env.
    "HUB_ACT_LEDGER_",
    # Intention ledger promise acts (orion/hub/promise_ledger.py, shadow until #3531).
    "HUB_PROMISE_LEDGER_",
    "SQL_WRITER_ACT_",
    # Hourly energy attribution (orion-sql-writer); the leased-evals sponsored flag (2026-11-12)
    # lives here and would otherwise never reach a live .env.
    "ORION_ENERGY_ATTRIBUTION_",
    # orion-whisper-tts, added 2026-08-29. None of this service's 26 keys
    # matched any prefix below, and the service itself was absent from
    # DEFAULT_SERVICES, so the default invocation considered ZERO of them
    # while printing "No changes needed (feature keys already match
    # .env_example)" -- output indistinguishable from a real pass. Found
    # by running a deliberate divergence past it (PR #1956).
    "TTS_",
    "STT_",
    "WHISPER_TTS_",
    "CUDA_WATCHDOG_",
    "CRYSTALLIZER_",
    "ACTIVATION_",
    # orion-cocreation-signals, added 2026-09-08 alongside the service's
    # DEFAULT_SERVICES entry below. Both halves are required: the service list
    # decides which .env files are visited, the prefix decides which keys are
    # considered once there, and missing either one is silent.
    "COCREATION_SIGNALS_",
    "CHANNEL_CLAUDE_LIMIT",
    "CHANNEL_DEV_ECONOMICS_",
    "MEMORY_FORMATION_",
    "GRAPHITI_",
    "FALKORDB_",
    "CHROMA_",
    "GRAPHITI_ADAPTER_",
    "MEMORY_GRAPH_SUGGEST_",
    "LLM_MEMORY_GRAPH_SUGGEST_",
    "AUTONOMY_CHAT_STANCE_",
    "CHAT_STANCE_",
    "DRIVE_STATE_SUBSTRATE_",
    "AUTONOMY_DRIVES_SUBQUERY_",
    "AUTONOMY_GOAL_ARCHIVE_",
    "AUTONOMY_GOAL_RETENTION_",
    "AUTONOMY_GOAL_MAX_ACTIVE_",
    "ACTIONS_DAILY_GOAL_ARCHIVE_",
    # Transport substrate stack (PR #648 / M3–M7)
    "ENABLE_TRANSPORT_",
    # llm_inference grammar lane (2026-09-25): gateway emitter, substrate reducer,
    # field-digester gate. None matched an existing prefix.
    "LLM_GATEWAY_GRAMMAR_",
    "ENABLE_LLM_INFERENCE_",
    # vision_organ lane (2026-10-02): router emitter, substrate reducer,
    # field-digester gate.
    "VISION_ORGAN_",
    "ENABLE_VISION_ORGAN_",
    "LLM_INFERENCE_",
    # rpc delivery field bridge (2026-09-25): substrate-runtime producer keys and
    # the field-digester gate. None matched an existing prefix.
    "SUBSTRATE_RPC_DELIVERY_",
    # Reverie PE-magnitude history writer (spec 2026-10-02, step 1).
    "SUBSTRATE_PE_HISTORY_",
    # Codebase delta listener (2026-11-13: renamed from SUBSTRATE_WRITE_CODEBASE_
    # PREDICTION_ERROR_NODE when node:substrate.codebase was retired).
    "SUBSTRATE_CODEBASE_",
    "SUBSTRATE_RPC_HEALTH_",
    "ENABLE_RPC_DELIVERY_",
    "ENABLE_PRE_TURN_",
    "ENABLE_POST_TURN_",
    "PRE_TURN_APPRAISAL_",
    "CHANNEL_PRE_TURN_",
    "REPAIR_PRESSURE_WEIGHTS_",
    "REPAIR_PRESSURE_PROBE_",
    "TRANSPORT_SUBSTRATE_",
    # bus_fallback_log backlog watcher (orion-sql-writer)
    "SQL_WRITER_FALLBACK_WATCH_",
    # gpu_pool_events durable stream intake (orion-sql-writer, #3920). No generic SQL_WRITER_ prefix.
    "SQL_WRITER_GPU_POOL_EVENT_STREAM_",
    # storage-write organ (2026-10-02): sql-writer emitter, substrate reducer,
    # field-digester gate. None matched an existing prefix.
    "SQL_WRITER_WRITE_HEALTH_",
    "ENABLE_STORAGE_WRITE_",
    "STORAGE_WRITE_",
    # Runtime activity marquee (2026-09-09): its two keys matched no prefix and
    # were silently skipped on first sync; found by grepping the live .env after.
    "HUB_RUNTIME_ACTIVITY_",
    # Exo Exploration (KSL classifieds tech/compute finds) Hub tab, 2026-09-04.
    "HUB_EXO_EXPLORATION_",
    "EXO_EXPLORATION_",
    # 2026-09-03: the whole curiosity family was missing, so
    # HUB_CURIOSITY_INVESTIGATION_LLM_ROUTE=agent -- which moves Orion's own
    # time OFF the worker Juniper types into -- was written to .env_example and
    # then silently not synced, with the run reporting no changes. Every
    # HUB_CURIOSITY_* key already in the live .env got there by hand.
    "HUB_CURIOSITY_",
    # Host-run evals against the live Hub (services/orion-hub/evals/
    # run_self_sense_eval.py). Exact key: no generic "HUB_" prefix is synced.
    "HUB_BASE_URL",
    # World-pulse Stage 1 Wallet A. Same failure shape as HUB_CURIOSITY_ above:
    # without this prefix the default sync reports "no changes" and the keys
    # never land in the live .env.
    "HUB_WORLD_PULSE_READ_",
    # orion-world-pulse's arXiv dedupe DSN (reading-queue history). Same blind
    # spot: no WORLD_PULSE_ prefix is synced, so it would never land.
    "WORLD_PULSE_READ_HISTORY_",
    "HUB_READING_",
    "HUB_LLM_GATEWAY_",
    "HUB_CHAT_ATTACHMENT_",
    "HUB_AITOWN_",
    "SIGNALS_",
    "SIGNAL_GATEWAY_",
    "LLM_GATEWAY_OPENAI_",
    "LLM_GATEWAY_VISION_",
    "LLM_GATEWAY_ATTACHMENT_",
    # 2026-09-05: LLM_GATEWAY_UPSTREAM_MAX_INFLIGHT (per-upstream in-flight cap,
    # the fix for the stance_react gateway-starvation incident) was written to
    # .env_example and then silently not synced -- no LLM_GATEWAY_ prefix covered
    # it, and the run reported nothing. Same failure shape as HUB_CURIOSITY_ above.
    "LLM_GATEWAY_UPSTREAM_",
    "ORION_VECTOR_HOST_",
    "VECTOR_HOST_",
    # Endogenous outreach (Orion speaks first) -- services/orion-hub
    "HUB_ENDOGENOUS_OUTREACH_",
    # Collapse Mirror → live Hub chat-lane reply (PR follow-up 2026-09-14).
    # Without this prefix, HUB_COLLAPSE_MIRROR_CHAT_REPLY_TIMEOUT_SEC lands in
    # .env_example and the default sync reports "no changes" (same failure
    # shape as HUB_CURIOSITY_ / HUB_RUNTIME_ACTIVITY_ above).
    "HUB_COLLAPSE_MIRROR_",
    "COLLAPSE_MIRROR_",
    # Conversation-history rehydration on connect -- services/orion-hub
    "HUB_HISTORY_REHYDRATE_",
    "SELF_EXPERIMENTS_",
    "ACTIONS_SELF_EXPERIMENTS_",
    "CHANNEL_MEMORY_",
    "CORTEX_METACOG_",
    "MEMORY_CONSOLIDATION_",
    "MEMORY_BOUNDARY_",
    "MEMORY_CLASSIFY_",
    "MEMORY_SUGGEST_",
    "MEMORY_FAILED_",
    "MEMORY_WINDOW_",
    # Corrections supersede at write time (orion-durable-runs, issue #3587).
    "MEMORY_SUPERSEDE_",
    "SPARK_INTROSPECTION_",
    "TURN_CHANGE_",
    "CHANNEL_SIGNALS_",
    "CHANNEL_VISION_",
    "CHANNEL_EDGE_",
    "CHANNEL_THOUGHT_",
    "CHANNEL_REVERIE_",
    "CHANNEL_HARNESS_",
    "CHANNEL_FINALIZE_",
    "CHANNEL_POST_TURN_",
    "ORION_UNIFIED_",
    "ORION_HARNESS_",
    "ORION_ATTENTION_",
    "ORION_REVERIE_",
    # Reverie VISUAL chain (Patch 2 of docs/superpowers/specs/2026-08-20-
    # reverie-visual-chain-design.md, default-off)
    "ORION_VISUAL_CHAIN_",
    # Stage 2 PR G uses the design-approved REVERIE_VISUAL_* switch name,
    # which does not match the older ORION_VISUAL_CHAIN_* family above.
    "REVERIE_VISUAL_",
    "SUBSTRATE_FELT_STATE_",
    # System One / Kev shadow appraisal (orion-substrate-runtime). Without this
    # prefix the default sync silently skips every SUBSTRATE_SYSTEM_ONE_* key
    # and reports "no changes" -- same failure shape as HUB_CURIOSITY_ above.
    "SUBSTRATE_SYSTEM_ONE_",
    # orion-kev (TypeSafe System One endpoint). Same dual requirement as
    # HUB_CURIOSITY_: service must be in DEFAULT_SERVICES AND a prefix must
    # match, or default sync silently skips every KEV_* key.
    "KEV_",
    # Drive attribution + substrate act (PR drive-attribution-substrate-act)
    "ORION_SUBSTRATE_",
    "ORION_AUTONOMY_",
    "ORION_METABOLISM_",
    "ORION_CAPABILITY_POLICY_",
    "ORION_EPISODE_",
    "STANCE_REACT_",
    # Mind stance enrichment (unified turn; orion-thought → orion-mind, default-off)
    "ORION_THOUGHT_MIND_",
    # Unified-turn latency L4: stance context built while orion-mind runs.
    "ORION_THOUGHT_STANCE_PREPARE_",
    "ORION_MIND_",
    "HARNESS_FCC_",
    "ORION_FCC_",
    "HARNESS_AITOWN_",
    "HARNESS_GOVERNOR_",
    "FCC_",
    "FINALIZE_REFLECT_",
    "RESPONSE_REPAIR_",
    "SUBSTRATE_FINALIZE_",
    "FINALIZE_QUICK_",
    "THOUGHT_",
    "EDGE_ACTIVITY_",
    "EDGE_PUBLISH_",
    "VISION_VLM_",
    # Circe Qwen2-VL lane (docker-compose.circe-qwen.yml, default-off in the
    # sense that it's a separate compose file nobody brings up by accident)
    "CIRCE_QWEN_",
    "COUNCIL_",
    "HOST_PORT",
    "SQL_WRITER_EMIT_MEMORY_",
    # Embodiment (mind-to-sprite bridge, default-off)
    "EMBODIMENT_",
    # Durable world-pulse run-result stream (producer dual-write + consumer group)
    "WP_RUN_RESULT_",
    # Plan 2 phi encoder / inner-state features (seed-v2)
    "INNER_FEATURES_",
    "PHI_DEGENERATE_",
    "PHI_ENCODER_",
    "ORION_PHI_ENCODER_",
    "SUBSTRATE_READ_",
    "EXEC_TRAJECTORY_",
    # MOOD_ARC_ / FIELD_CHANNEL_ / CORPUS_SINK_ (mood-arc corpus collectors and the
    # field-digester anomaly scorer) left with those features: no .env_example key
    # uses them since the scorer retired 2026-12-02 (#4310).
    # Reasoning telemetry adapter (cortex-exec -> orion-thought -> phi, default-off)
    "REASONING_ACTIVITY_",
    # Corpus hygiene: execution_trajectory projection cap (orion-substrate-runtime)
    "EXECUTION_TRAJECTORY_",
    # orion-field-digester's own keys (FIELD_DIGESTER_IDLE_TICK_ENABLED,
    # _HEALTH_CHECK_INTERVAL_SEC, _DB_SIZE_ALERT_GB). Added 2026-09-04 for the Hub's
    # mood-arc-status client keys (retired 2026-12-02, #4310); same known blind
    # spot HUB_CURIOSITY_'s own comment above documents (a new prefix outside this
    # tuple is invisible to `should_sync_key()`, missing-key or not).
    "FIELD_DIGESTER_",
    # Lived-memory recall (orion-recall, issues #3533/#3613/#3674). Same blind spot: the time-window
    # keys (RECALL_LIVED_MEMORY_TIME_WINDOW_ENABLED, _TIMEZONE) were invisible to default sync.
    "RECALL_LIVED_MEMORY_",
    # Queue contention EWMA (hire weather, 2026-09-20). Same blind spot:
    # FIELD_QUEUE_CONTENTION_* is outside FIELD_DIGESTER_ / FIELD_CHANNEL_,
    # so without this prefix default sync reports "no changes" and the
    # half-life/floor never land in the live .env.
    "FIELD_QUEUE_CONTENTION_",
    # "Recent attention" ambient cue for chat_stance_brief.j2 (orion-cortex-exec),
    # 2026-09-07. Same known blind spot as HUB_CURIOSITY_/HUB_WORLD_PULSE_READ_
    # above: without an explicit prefix here, RECENT_ATTENTION_CUE_* keys added
    # to .env_example are silently invisible to should_sync_key().
    "RECENT_ATTENTION_CUE_",
    # Contractor peer briefs (orion-sql-writer curiosity_peer_brief retention).
    # Same blind spot: without this prefix the new retention key is invisible
    # to default sync and the run reports "no changes".
    "CURIOSITY_PEER_BRIEF_",
    # orion-curiosity-peer service kill switch + repo/model + graph wiring.
    # CURIOSITY_PEER_ also covers CURIOSITY_PEER_BRIEF_* (sql-writer) above.
    "CURIOSITY_PEER_",
    "ORION_CURIOSITY_GRAPH_",
    # orion-dream introspect responder (dreams tool). Same blind spot: without
    # these, the default sync reported "no changes" and none of the seven keys
    # reached the live .env.
    "DREAM_INTROSPECT_",
    "DREAM_SEARCH_",
    # Orion Prime 2A resident loop (orion-mind, 2026-10-30). Same blind spot: without the prefix the
    # eleven PRIME_* keys never reach the live .env.
    "PRIME_",
    # The curiosity replica (orion-mind, 2026-11-04 patch 3): loop-library instance #2. Hub's side
    # (HUB_CURIOSITY_REPLICA_ARM_*) is already covered by HUB_CURIOSITY_.
    "CURIOSITY_REPLICA_",
    # Attend-to-act loop (2026-10-01): settle-time scoring (sql-writer since 2026-11-04; was the feedback
    # runtime) and the cabinet attention bridge (substrate runtime). Since 2026-11-05 (ladder retirement
    # PR 5) the cooling world act lives in orion-durable-runs: ORION_COOLING_ACT_*, the hardware-watch URL,
    # the rise threshold, the shed RPC/TTL/caps and the outcome channel. The pool's own
    # GPU_POOL_ORION_SHED_* keys are already covered by GPU_POOL_.
    "SQL_WRITER_WORLD_SETTLEMENT_",
    "ORION_COOLING_ACT_",
    "ORION_HARDWARE_WATCH_HEALTH_URL",
    "ORION_SHED_",
    "ORION_GPU_POOL_SHED_",
    "BUS_ACTION_OUTCOME_OUT",
    "SUBSTRATE_CABINET_HEAT_",
    # Forecast surprise -> node:prediction.room / .body (substrate-runtime, 2026-11-11).
    "SUBSTRATE_PREDICTION_SURPRISE_",
    # Chat-turn surprise -> node:prediction.chat_turn (substrate-runtime, 2026-11-13).
    "SUBSTRATE_PREDICTION_TURN_SURPRISE_",
    # Family A joint surprise -> node:prediction.body_joint / .room_joint (substrate-runtime, 2026-11-18).
    "SUBSTRATE_PREDICTION_JOINT_SURPRISE_",
    # Camera perception in the situation brief (Hub + cortex-exec, 2026-10-07).
    "ORION_SITUATION_PERCEPTION_",
    "ORION_SITUATION_STREET_",
    # Temporal Self rev 4 regulation (orion-durable-runs regulate node, 2026-10-10).
    "TEMPORAL_SELF_",
    "ORION_REGULATION_",
    # Walkway rollups (2026-10-18): orion-sql-writer reducer and orion-substrate-runtime
    # "seen on <day>" links. Neither matched an existing prefix.
    "VISION_ROLLUP_",
    "WALKWAY_SEEN_",
    # Caption motion cross-check (orion-sql-writer, 2026-10-23, spec PR #2763 item 3 C).
    "VISION_CAPTION_MOTION_",
    # PR field notes Patch 2 (orion-durable-runs GitHub poll + pr.field_note runs, 2026-11-04).
    "PR_FIELD_NOTES_",
    # Daily reminiscence Patch 2 (orion-durable-runs overnight tick + reminiscence.episode runs, 2026-11-07).
    "REMINISCENCE_",
    # The daily look-back (orion-durable-runs tick + look_back.daily runs) and its story switch in orion-hub, 2026-12-29.
    "LOOK_BACK_",
    # The day dream Patch 2 (orion-durable-runs night tick + dream.day runs, 2026-11-18).
    "DREAM_DAY_",
    # Understanding Step 1a, the shadow (orion-durable-runs, 2026-12-23).
    "UNDERSTANDING_",
    # Hourly frame samples (orion-sql-writer, 2026-10-29).
    "VISION_HOURLY_FRAMES_",
    # Stationary-prop rule incl. room cameras (VISION_STATIONARY_ROOM_*,
    # 2026-11-24, #3614): outside every prefix above, so new keys never synced.
    "VISION_STATIONARY_",
    # Confirmed pictures teach the person model (orion-sql-writer, 2026-11-24):
    # VISION_PERSON_* matched no prefix, so the new key was never synced.
    "VISION_PERSON_PICTURE_SAME_",
    # Person graph loop + its sighting refresh (orion-substrate-runtime, 2026-11-03).
    # Neither matched a prefix: the default run visited the .env and added nothing.
    "PERSON_GRAPH_",
    "PERSON_SIGHTING_",
    # Bus traffic rollup (orion-bus-mirror, 2026-11-13). The mirror's .env was not visited
    # and no MIRROR_ prefix was synced, so the default run added nothing.
    "MIRROR_TRAFFIC_",
    # Heartbeat seat rollup (orion-heartbeat, 2026-11-25, #3886). The heartbeat's .env was not
    # visited and no HEARTBEAT_ prefix was synced, so the default run added nothing.
    "HEARTBEAT_SEAT_ROLLUP_",
    # Substrate dynamics tick (orion-substrate-runtime): propagation decay mode
    # (2026-11-03) matched no prefix, so the default run added nothing.
    "SUBSTRATE_DYNAMICS_",
)

SYNC_EXACT = frozenset(
    {
        # orion-explorer: a sentinel's changed look makes no finding while true (issue #5157).
        "SCOUTS_SHADOW",
        # Act energy cost (2026-10-29): orion-biometrics per-container CPU watt split.
        "CPU_IDLE_WATTS_BY_NODE",
        "DOCKER_ROOT_PATH",
        "COCREATION_SIGNALS_GRAPH_HOST_PATH",
        "COCREATION_SIGNALS_GRAPH_PATH",
        "PROJECT",
        "AUTONOMY_CHAT_STANCE_DEFER_ORION_DRIVES",
        "AUTONOMY_GRAPH_QUERY_URL",
        "AUTONOMY_GRAPH_UPDATE_URL",
        # Body economy Patch C3b: orion-topic-foundry's shadow-bid switch.
        "TOPIC_FOUNDRY_PHYSIOLOGY_SHADOW_BID_ENABLED",
        "AUTONOMY_GRAPH_TIMEOUT_SEC",
        "CHANNEL_MEMORY_TURN_PERSISTED",
        "CHANNEL_CHAT_HISTORY_SPARK_META_PATCH",
        "CHANNEL_HELP_REQUEST",
        # Body economy Patch C3b: orion-actions' shadow-bid switch (no ACTIONS_PHYSIOLOGY_ prefix).
        "ACTIONS_PHYSIOLOGY_SHADOW_BID_ENABLED",
        "CHANNEL_PEER_BRIEF",
        # Mind run artifact channel (reused by unified-turn enrichment, mode=orion)
        "CHANNEL_MIND_ARTIFACT",
        # Body economy Patch C3b: hub's shadow-bid switch (no HUB_PHYSIOLOGY_ prefix is synced).
        "HUB_PHYSIOLOGY_SHADOW_BID_ENABLED",
        "SQL_WRITER_EMIT_MEMORY_TURN_PERSISTED",
        # Body economy Patch C3b: orion-thought's shadow-bid switch (no THOUGHT_PHYSIOLOGY_ prefix).
        "THOUGHT_PHYSIOLOGY_SHADOW_BID_ENABLED",
        # bus_fallback_log backlog watcher (orion-sql-writer). NOTIFY_API_TOKEN is
        # deliberately absent: it is a credential, .env_example carries it empty, and
        # the settings default of "" already makes the key optional.
        "NOTIFY_SERVICE_URL",
        # Body economy Patch C3b: orion-dream's shadow-bid switch (no DREAM_ prefix is synced).
        "DREAM_PHYSIOLOGY_SHADOW_BID_ENABLED",
        "MEMORY_CONSOLIDATION_ENABLED",
        "LLM_LOGPROB_SUMMARY_ENABLED",
        "LLM_GATEWAY_OPENAI_PASSTHROUGH_ENABLED",
        "HOST_PORT",
        "HARNESS_REPO_MOUNT",
        "HARNESS_AITOWN_CONVEX_URL",
        # Embodiment master switch (prefix is EMBODIMENT_, so the ORION_ master flag needs an exact entry).
        "ORION_EMBODIMENT_ENABLED",
        # Orion's local day (cortex-exec, Hub, durable-runs) and the engaged/idle boundary
        # (orion-dream owns it; durable-runs reads the same key for arousal).
        "ORION_SITUATION_TIMEZONE",
        "DREAM_IDLE_MINUTES",
        "DREAM_CURIOSITY_COMPACTION_ENABLED",
        # Temporal Self R3 reader 1: the dream reads arousal (orion-dream). No DREAM_ prefix is synced.
        "DREAM_IDLE_FROM_AROUSAL_ENABLED",
        "DREAM_AROUSAL_MAX_HOLD_HOURS",
        # Temporal Self R3 reader 4 (orion-thought's painting trigger since 2026-11-05; was
        # orion-proposal-runtime): no ORION_VISUAL_ prefix is synced.
        "ORION_VISUAL_BASELINE_AROUSAL_ENABLED",
        # Temporal Self R3 reader 6 (orion-hub mutation cycle): no SUBSTRATE_AUTONOMY_ prefix is synced.
        "SUBSTRATE_AUTONOMY_AROUSAL_ENABLED",
        # Reverie/dream weave — Phase F (orion-dream REM compaction, default-off).
        "ORION_DREAM_REM_ENABLED",
        "CHANNEL_DREAM_COMPACTION_DELTA",
        "DREAM_REM_MAX_REQUESTS",
        # Phase G (compaction applier — the hot gate, hard-off, mutates memory).
        "ORION_DREAM_COMPACTION_APPLY_ENABLED",
        "ORION_DREAM_COMPACTION_DOWNSCALE_ONLY",
        "DREAM_COMPACTION_SNAPSHOT_DIR",
        "GOAL_DRIVE_ORIGIN_SOURCE",
        # Concept induction post-save graph backend (falkor|rdf|disabled)
        "CONCEPT_PROFILE_GRAPH_BACKEND",
        # Keep town/embodiment journals out of Juniper's inbox (email gate, keeps journaling).
        "ACTIONS_JOURNAL_POST_PERSIST_EMAIL_EXCLUDE_SOURCE_KINDS",
        # Worker log level (stdlib->loguru bridge) — must stay in sync so traces are visible.
        "LOG_LEVEL",
        # Plan 2 phi encoder / inner-state features
        # CHANNEL_INNER_FEATURES/CHANNEL_PHI_REWARD removed 2026-07-28
        # (spark-introspector retirement): only spark-introspector's
        # .env_example ever defined either key (confirmed via repo-wide
        # grep after removing a code-review false positive -- see this same
        # date's note in orion/bus/channels.yaml's orion:self:inner_features
        # entry for the full story), and both backing bus channels
        # (orion:self:inner_features, orion:self:phi_reward) were retired in
        # orion/bus/channels.yaml in the same change.
        "SUBSTRATE_RUNTIME_URL",
        # Reasoning telemetry adapter (cortex-exec -> orion-thought -> phi, default-off)
        "PUBLISH_REASONING_TELEMETRY",
        "CHANNEL_REASONING_CALL",
        # ORION_THOUGHT_BASE_URL removed 2026-07-28 (spark-introspector
        # retirement): its only consumer was spark-introspector's seed-v4
        # feature set (orion-thought's reasoning_activity projection); zero
        # other services reference it repo-wide after the service's deletion.
        # Voluntary attention goal-context listener (orion-substrate-runtime)
        "CHANNEL_GOAL_PROPOSAL",
        # Unified-turn harness governor RPC wait budget (hub <-> orion-harness-governor)
        "HUB_HARNESS_GOVERNOR_RPC_TIMEOUT_SEC",
        "HUB_HARNESS_GOVERNOR_RPC_MAX_WAIT_SEC",
        "HUB_HARNESS_GOVERNOR_LIVENESS_WINDOW_SEC",
        "HUB_HARNESS_STEP_RELAY_LIVENESS_TTL_SEC",
        "HUB_HARNESS_STEP_RELAY_LIVENESS_MAX_ENTRIES",
        # Reverie VISUAL chain (Patch 2) -- orion-diffusion-host's address
        # doesn't fit the ORION_VISUAL_CHAIN_ prefix family above.
        # (CHANNEL_VISION_HOST_REQUEST/CHANNEL_VISION_REPLY_PREFIX already
        # match the existing CHANNEL_VISION_ prefix, no entry needed here.)
        "ORION_DIFFUSION_HOST_BASE_URL",
        # "Recent attention" ambient cue master switch -- ENABLE_ prefix is too
        # generic to add wholesale, so this one key is listed explicitly
        # (mirrors ENABLE_METACOG_TREND_CUE's own exact-key gap, left as-is
        # rather than expanded here since fixing that pre-existing gap is out
        # of scope for this patch).
        "ENABLE_RECENT_ATTENTION_CUE",
        # orion-world-pulse source quality (2026-10-13): freshness window and
        # stuck-source detector. No WORLD_PULSE_ prefix is synced, so without
        # these the default sync would report "no changes" and never add them.
        "WORLD_PULSE_MAX_ITEM_AGE_DAYS",
        "WORLD_PULSE_STUCK_SOURCE_DIGESTS",
        "WORLD_PULSE_SOURCE_HEALTH_DB_URL",
        # sql-writer bus kind -> SQL model map (issue #3979). No SQL_WRITER_ prefix
        # is synced; without this exact key the default run never compared routes and
        # a stale FieldGoalProvenanceLogSQL entry survived after #3940.
        "SQL_WRITER_ROUTE_MAP_JSON",
    }
)

DEFAULT_SERVICES = (
    # Consult mode keys (ROOM_COMPANION_CONSULT_*, 2026-11-11). Not visited before.
    "orion-room-companion",
    # Bus traffic rollup (MIRROR_TRAFFIC_*, 2026-11-13). Not visited before.
    "orion-bus-mirror",
    # Heartbeat seat rollup (HEARTBEAT_SEAT_ROLLUP_*, 2026-11-25). Not visited before.
    "orion-heartbeat",
    "orion-memory-crystallizer",
    "orion-memory-consolidation",
    "orion-recall",
    "orion-sql-writer",
    "orion-graphiti-adapter",
    "orion-hub",
    "orion-cortex-exec",
    "orion-cortex-orch",
    "orion-durable-runs",
    "orion-self-experiments",
    "orion-actions",
    "orion-spark-concept-induction",
    # orion-spark-introspector removed 2026-07-28 (spark-introspector
    # retirement).
    "orion-world-pulse",
    # Transport substrate stack (M3–M7)
    "orion-substrate-runtime",
    "orion-field-digester",
    "orion-attention-runtime",
    # orion-self-state-runtime deleted 2026-07-22 (SelfStateV1 burn); orion-proposal-runtime,
    # orion-policy-runtime and orion-execution-dispatch-runtime deleted 2026-11-07 (ladder
    # retirement PR 6).
    "orion-thought",
    "orion-harness-governor",
    "orion-dream",
    "orion-llm-gateway",
    "orion-gpu-pool",
    "orion-fcc",
    "orion-vector-host",
    "orion-embodiment",
    "orion-signals",
    "orion-whisper-tts",
    "orion-kev",
    "orion-exo-exploration",
    "orion-prediction",
    "orion-explorer",
    "orion-hardware-watch",
    "orion-body-roam",
    # Added 2026-09-08 with the claude_limit producer. Same blind spot as
    # orion-whisper-tts above (PR #1956): the service was absent here AND no
    # SYNC_PREFIXES entry matched any of its keys, so a default invocation
    # considered zero of them while printing a clean report. Found the same way
    # -- by adding four real keys to its .env_example and watching the sync say
    # nothing was needed.
    "orion-cocreation-signals",
    # Contractor peer (Cursor read-only + Claude fallback). Same dual-half
    # requirement as orion-cocreation-signals: DEFAULT_SERVICES visit +
    # CURIOSITY_PEER_ / ORION_CURIOSITY_GRAPH_ prefixes above.
    "orion-curiosity-peer",
    # Energy watcher (2026-09-27). Same dual-half blind spot: absent here and no
    # ENERGY_ prefix, so the default run added none of its 14 plan-2 keys.
    "orion-energy",
    # Body economy Patch C3b (2026-10-27): its shadow-bid switch is an exact key; without this
    # entry the default run never visited the service at all.
    "orion-topic-foundry",
    # Act energy cost (2026-10-29): per-container CPU keys (CPU_IDLE_WATTS_BY_NODE,
    # DOCKER_ROOT_PATH in SYNC_EXACT). Same dual-half blind spot: never visited by default.
    "orion-biometrics",
    # Orion Prime 2A (2026-10-30): the PRIME_ prefix above. Same dual-half blind spot.
    "orion-mind",
)


def should_sync_key(key: str, *, all_keys: bool) -> bool:
    if key in NEVER_SYNC_KEYS:
        return False
    if all_keys:
        return True
    if key in SYNC_EXACT:
        return True
    return any(key.startswith(p) for p in SYNC_PREFIXES)


def example_value_is_host_placeholder(key: str, value: str) -> bool:
    """Skip syncing template placeholders that must stay host-specific in local .env."""
    v = value.strip().strip("'\"")
    if key == "ORION_BUS_URL":
        lowered = v.lower()
        if "x.x.x" in lowered or "x.x.x.x" in lowered:
            return True
        if lowered in {
            "redis://bus-core:6379/0",
            "redis://localhost:6379/0",
            "redis://redis:6379/0",
            "${orion_bus_url}",
        }:
            return True
    return False


def parse_kv_text(text: str) -> dict[str, str]:
    out: dict[str, str] = {}
    for line in text.splitlines():
        s = line.strip()
        if not s or s.startswith("#"):
            continue
        m = KEY_LINE.match(s)
        if m:
            out[m.group(1)] = m.group(2)
    return out


def parse_kv(path: Path) -> dict[str, str]:
    return parse_kv_text(path.read_text(encoding="utf-8"))


@dataclass
class SyncResult:
    """Result of planning (and maybe writing) one service's .env from its .env_example.

    updated: report lines for keys written (missing keys added; diverged keys
        overwritten when named in force_keys, or when the library-level
        force=True is passed).
    diverged: keys that exist locally with a value different from
        .env_example and were left untouched. Informational, not an error.
        For JSON objects, each mismatched template entry is its own line
        (``svc: KEY[kind] local=... example=...``); host-only live entries
        do not count as diverge.
    entry_diverged: short ``svc: KEY[kind]`` labels for JSON object entry
        mismatches. ``--check`` fails on these even when the branch did not
        touch the key (issue #3979). A live value that is not a JSON object
        while the template is one is ``KEY[not-a-json-object]`` here, so it
        fails by name instead of as an unnamed count.
    live_only: template JSON object entries the live value has and the
        template does not. Not a failure. ``--check`` prints them anyway.
    dropped_on_force: live-only JSON entries ``--force-keys`` will drop,
        because that flag replaces the whole value.
    skipped: "skip <service>: no .env" style notes (not writes).
    refused: --force-keys requests that were refused (never-sync key, key not
        in the template, empty/placeholder over a live value). Any refusal
        stops the whole run before it writes.
    overwritten: key names whose existing live value is replaced.
    checked: key names this run compared for the service.
    original_bytes / new_text: the live file before, and the text to write.
    held: forced key -> entries kept because origin/main's template still lists them.
    """

    updated: list[str] = field(default_factory=list)
    diverged: list[str] = field(default_factory=list)
    entry_diverged: list[str] = field(default_factory=list)
    live_only: list[str] = field(default_factory=list)
    dropped_on_force: list[str] = field(default_factory=list)
    skipped: list[str] = field(default_factory=list)
    refused: list[str] = field(default_factory=list)
    overwritten: list[str] = field(default_factory=list)
    checked: list[str] = field(default_factory=list)
    original_bytes: bytes | None = None
    new_text: str | None = None
    held: dict[str, list[str]] = field(default_factory=dict)


# Matched against whole "_"-separated key segments so MAX_TOKENS stays visible.
_SECRET_SEGMENTS = frozenset(
    {"TOKEN", "SECRET", "PASSWORD", "PASSWD", "PASS", "PWD", "DSN", "CREDENTIAL", "CREDENTIALS"}
)
_SECRET_SEGMENT_PAIRS = frozenset(
    {("API", "KEY"), ("ACCESS", "KEY"), ("ADMIN", "KEY"), ("PRIVATE", "KEY"), ("SECRET", "KEY")}
)
_URL_USERINFO_RE = re.compile(r"(?P<head>[a-zA-Z][\w+.-]*://[^:/@\s]*:)[^@\s]+(?P<at>@)")


def is_secret_key(key: str) -> bool:
    parts = key.upper().split("_")
    return any(p in _SECRET_SEGMENTS for p in parts) or any(
        pair in _SECRET_SEGMENT_PAIRS for pair in zip(parts, parts[1:])
    )


def display_value(key: str, value: str) -> str:
    """Report-safe rendering: secret-named keys are masked, URL passwords are starred."""
    if is_secret_key(key):
        return f"<redacted len={len(value)}>" if value else "''"
    return repr(_URL_USERINFO_RE.sub(r"\g<head>***\g<at>", value))


_PLACEHOLDER_RE = re.compile(r"change[_-]?me|replace[_-]?me|^<[^>]*>$|^x+$", re.IGNORECASE)


def is_placeholder_value(value: str) -> bool:
    """Empty, or a template stand-in (CHANGE_ME, REPLACE_ME, <your-key>, xxx)."""
    v = value.strip().strip("'\"").strip()
    return not v or bool(_PLACEHOLDER_RE.search(v))


_URL_EMPTY_PASSWORD_RE = re.compile(r"^(?P<head>[a-zA-Z][\w+.-]*://[^:/@\s]+:)@(?P<tail>\S+)$")


def fills_template_url_password(example: str, live: str) -> bool:
    """The template is a URL with a user and an EMPTY password (postgresql://orion_x:@host/db, the D1
    per-service role form) and the live value is the same URL with a password filled in. That is the
    intended state: the password lives only in the gitignored .env. Same rule as a CHANGE_ME stand-in."""
    m = _URL_EMPTY_PASSWORD_RE.match(example.strip().strip("'\"").strip())
    if not m:
        return False
    v = live.strip().strip("'\"").strip()
    head, tail = m.group("head"), "@" + m.group("tail")
    if not (v.startswith(head) and v.endswith(tail)):
        return False
    password = v[len(head):len(v) - len(tail)]
    return (bool(password) and "@" not in password and not any(c.isspace() for c in password)
            and not is_placeholder_value(password))


def structured_value(raw: str) -> list | dict | None:
    """The value as a JSON list/object (outer shell quotes allowed), else None."""
    s = raw.strip()
    if len(s) >= 2 and s[0] == s[-1] and s[0] in "'\"":
        s = s[1:-1]
    if not s or s[0] not in "[{":
        return None
    try:
        val = json.loads(s)
    except (ValueError, TypeError):
        return None
    return val if isinstance(val, (list, dict)) else None


def _json_entry_display(value: object) -> str:
    """Compact JSON for one map entry value (for diverge report lines)."""
    return json.dumps(value, separators=(",", ":"), ensure_ascii=False)


def json_object_entry_diffs(
    example_raw: str, live_raw: str
) -> list[tuple[str, object, object | None]] | None:
    """Per-entry diffs for JSON object env values (issue #3979).

    Returns None when either side is not a JSON object. Otherwise returns
    ``(entry_key, example_value, live_value_or_None)`` for every template entry
    that is missing from live or whose value differs. An empty list means every
    template entry matches; live may still hold host-only extras.

    A template object whose live value is not an object is not None-as-success.
    ``json_template_live_not_object`` names that case so ``--check`` fails it
    instead of counting the whole key with no label.
    """
    example = structured_value(example_raw)
    live = structured_value(live_raw)
    if not isinstance(example, dict) or not isinstance(live, dict):
        return None
    diffs: list[tuple[str, object, object | None]] = []
    for key, want in example.items():
        if key not in live:
            diffs.append((str(key), want, None))
        elif live[key] != want:
            diffs.append((str(key), want, live[key]))
    return diffs


def json_template_live_not_object(example_raw: str, live_raw: str) -> bool:
    """True when the template is a JSON object and the live value is not.

    Lists and plain strings return False here only when the template is not
    an object. Callers then keep the whole-value compare.
    """
    example = structured_value(example_raw)
    if not isinstance(example, dict):
        return False
    return not isinstance(structured_value(live_raw), dict)


def json_object_only_on_right(
    left_raw: str, right_raw: str
) -> list[tuple[str, object]] | None:
    """Keys present on the right JSON object and absent on the left.

    None when either side is not a JSON object.
    """
    left = structured_value(left_raw)
    right = structured_value(right_raw)
    if not isinstance(left, dict) or not isinstance(right, dict):
        return None
    return [(str(key), right[key]) for key in right if key not in left]


def _json_extra_lines(service: str, key: str, extras: list[tuple[str, object]] | None) -> list[str]:
    if not extras:
        return []
    return [
        f"{service}: {key}[{kind}]={display_value(key, _json_entry_display(value))}"
        for kind, value in extras
    ]


def _list_extra_lines(service: str, key: str, template_raw: str, live_raw: str) -> list[str]:
    """Entries a live JSON list has and the template does not, e.g. a channel of another open branch."""
    want, live = structured_value(template_raw), structured_value(live_raw)
    if not isinstance(want, list) or not isinstance(live, list):
        return []
    return [f"{service}: {key} entry {display_value(key, _json_entry_display(x))}" for x in live if x not in want]


SHAPE_HELD = "the whole value (its shape changes)"


def _dump_like(value: list | dict, like_raw: str) -> str:
    """Compact JSON with the same outer shell quotes as like_raw."""
    quote = like_raw.strip()[:1] if like_raw.strip()[:1] in ("'", '"') else ""
    return f"{quote}{json.dumps(value, separators=(',', ':'), ensure_ascii=False)}{quote}"


def hold_main_entries(new_raw: str, live_raw: str | None, main_raw: str) -> tuple[str, list[str]]:
    """(value to write, entries held). An entry is held when origin/main's template lists it and the new
    value does not, whether or not the live value has it (a missing or unreadable live value must not be
    written short either). Returns live_raw itself when the live value already covers the new entries
    and the held ones, so nothing is rewritten and host-only entries survive (list order is ignored).
    A change of shape (list or object to anything else) holds the whole value until it is on main."""
    new, main = structured_value(new_raw), structured_value(main_raw)
    if main is None:
        return new_raw, []
    if type(new) is not type(main):
        live = structured_value(live_raw) if live_raw is not None else None
        # Already moved to the new value or new shape (applied earlier): never put main's old value back.
        if live_raw == new_raw or (new is not None and type(live) is type(new)):
            return new_raw, []
        if type(live) is not type(main):
            return main_raw, [SHAPE_HELD]
        if isinstance(main, list):
            full: list | dict = live + [m for m in main if m not in live]
        else:
            full = {**main, **live}
        return (live_raw if full == live else _dump_like(full, live_raw)), [SHAPE_HELD]
    held = [m for m in main if m not in new]
    if not held:
        return new_raw, []
    live = structured_value(live_raw) if live_raw is not None else None
    if type(live) is not type(new):
        live = None
    if isinstance(new, list):
        merged: list | dict = new + held
        satisfied = live is not None and all(m in live for m in merged)
    else:
        merged = {**new, **{k: (live if live is not None and k in live else main)[k] for k in held}}
        satisfied = live is not None and all(k in live and live[k] == v for k, v in merged.items())
    if satisfied:
        return live_raw, [str(m) for m in held]
    return _dump_like(merged, new_raw), [str(m) for m in held]


def plan_file(
    env_path: Path,
    example_path: Path,
    *,
    all_keys: bool,
    force: bool = False,
    force_keys: frozenset[str] | set[str] = frozenset(),
    main_example: dict[str, str] | None = None,
    main_unknown: str | None = None,
) -> SyncResult:
    """Read-only: what a sync of one service would write. Nothing touches disk."""
    name = env_path.parent.name
    if not example_path.is_file():
        return SyncResult(skipped=[f"skip {name}: no .env_example"])
    if not env_path.is_file():
        return SyncResult(skipped=[f"skip {name}: no .env"])

    example = parse_kv(example_path)
    res = SyncResult()
    desired = {
        k: v
        for k, v in example.items()
        if should_sync_key(k, all_keys=all_keys) and not example_value_is_host_placeholder(k, v)
    }
    raw = env_path.read_bytes()
    text = env_path.read_text(encoding="utf-8")
    live = parse_kv_text(text)

    def hold(key: str, value: str) -> str:
        """The value to write for this key, with the entries origin/main still lists kept in it."""
        if not main_example or key not in main_example:
            return value
        value, held = hold_main_entries(value, live.get(key), main_example[key])
        if held:
            res.held[key] = held
        return value

    forced: dict[str, str] = {}
    for key in sorted(force_keys):
        if key in NEVER_SYNC_KEYS:
            res.refused.append(f"{name}: {key} is in NEVER_SYNC_KEYS; edit the live .env by hand")
        elif key not in example:
            res.refused.append(f"{name}: {key} is not in {name}/.env_example")
        elif example_value_is_host_placeholder(key, example[key]):
            res.refused.append(f"{name}: {key} template value is a host placeholder")
        elif (
            key in live
            and not is_placeholder_value(live[key])
            and (is_placeholder_value(example[key]) or fills_template_url_password(example[key], live[key]))
            and live[key] != example[key]
        ):
            res.refused.append(
                f"{name}: {key} would replace a non-empty live value with an empty or "
                f"placeholder value ({display_value(key, example[key])}); edit it by hand"
            )
        elif main_unknown and key in live and (
            structured_value(live[key]) is not None or structured_value(example[key]) is not None
        ):
            res.refused.append(
                f"{name}: {key} is a list or object and origin/main's template could not be read "
                f"({main_unknown}), so an entry main still needs could be dropped"
            )
        else:
            forced[key] = hold(key, example[key])

    res.checked = sorted(set(desired) | set(forced))
    if not desired and not forced:
        return res

    seen: set[str] = set()
    out_lines: list[str] = []
    for line in text.splitlines(keepends=True):
        keep = line if line.endswith("\n") else line + "\n"
        # Same matching as parse_kv_text (surrounding whitespace ignored), so an indented live key is
        # seen as present and never gets a second copy appended.
        m = KEY_LINE.match(line.strip())
        if not m:
            out_lines.append(keep)
            continue
        key, old = m.group(1), m.group(2)
        seen.add(key)
        want = forced.get(key, desired.get(key))
        if want is None or want == old:
            out_lines.append(keep)
        elif key in forced or force:
            res.dropped_on_force.extend(
                _json_extra_lines(name, key, json_object_only_on_right(want, old))
                or _list_extra_lines(name, key, want, old)
            )
            res.updated.append(f"{name}: {key} {display_value(key, old)} -> {display_value(key, want)}")
            if key not in res.overwritten:
                res.overwritten.append(key)
            out_lines.append(f"{key}={want}\n")
        elif json_template_live_not_object(want, old):
            # Template is an object; live is not. Name it. A bare count hides
            # a map compose interpolation stripped the quotes from.
            label = f"{name}: {key}[not-a-json-object]"
            res.entry_diverged.append(label)
            res.diverged.append(f"{label} local value is not a JSON object")
            out_lines.append(keep)
        else:
            entry_diffs = json_object_entry_diffs(want, old)
            if entry_diffs is not None:
                res.live_only.extend(
                    _json_extra_lines(name, key, json_object_only_on_right(want, old))
                )
                if not entry_diffs:
                    # Template object entries match; live may only differ by
                    # host-only extras or JSON formatting — leave it alone.
                    out_lines.append(keep)
                else:
                    for kind, want_v, live_v in entry_diffs:
                        label = f"{name}: {key}[{kind}]"
                        res.entry_diverged.append(label)
                        if live_v is None:
                            res.diverged.append(
                                f"{label} missing locally; "
                                f"example={display_value(key, _json_entry_display(want_v))}"
                            )
                        else:
                            res.diverged.append(
                                f"{label} local={display_value(key, _json_entry_display(live_v))} "
                                f"example={display_value(key, _json_entry_display(want_v))}"
                            )
                    out_lines.append(keep)
            else:
                res.live_only.extend(_list_extra_lines(name, key, want, old))
                res.diverged.append(
                    f"{name}: {key} local={display_value(key, old)} example={display_value(key, want)}"
                )
                out_lines.append(keep)

    missing = [k for k in {**desired, **forced} if k not in seen]
    if missing:
        out_lines.append("\n# synced from .env_example\n")
        for key in missing:
            want = forced[key] if key in forced else hold(key, desired.get(key, ""))
            res.updated.append(f"{name}: +{key}={display_value(key, want)}")
            out_lines.append(f"{key}={want}\n")

    res.original_bytes = raw
    res.new_text = "".join(out_lines) if res.updated else None
    return res


def atomic_write(path: Path, text: str) -> None:
    """Replace `path` in one step: temp file in the same directory, old mode, os.replace.
    A symlinked .env is written through to its target."""
    path = Path(os.path.realpath(path))
    st = path.stat()
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(text)
            fh.flush()
            os.fsync(fh.fileno())
        os.chmod(tmp, stat.S_IMODE(st.st_mode))
        try:
            os.chown(tmp, st.st_uid, st.st_gid)
        except OSError:
            pass
        os.replace(tmp, path)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


BACKUP_KEEP = 30
_BACKUP_STAMP = "%Y%m%dT%H%M%SZ"


def _backup_re(service: str) -> re.Pattern[str]:
    return re.compile(rf"^{re.escape(service)}\.env\.\d{{8}}T\d{{6}}Z(-\d+)?$")


def backup_env(service: str, data: bytes, backup_dir: Path, *, keep: int = BACKUP_KEEP) -> Path:
    """Write the pre-write bytes to <backup_dir>/<service>.env.<UTC stamp> (0600 in a 0700 dir),
    then prune to the newest `keep`. Raises OSError on any failure: the caller must not write then."""
    backup_dir.mkdir(parents=True, exist_ok=True)
    os.chmod(backup_dir, 0o700)
    base = f"{service}.env.{datetime.now(timezone.utc).strftime(_BACKUP_STAMP)}"
    path, n = backup_dir / base, 0
    while True:
        try:
            fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
            break
        except FileExistsError:
            n += 1
            path = backup_dir / f"{base}-{n:02d}"
    try:
        view = memoryview(data)
        while view:
            view = view[os.write(fd, view):]
        os.fsync(fd)
    finally:
        os.close(fd)
    os.chmod(path, 0o600)
    if path.read_bytes() != data:
        raise OSError(f"backup {path} does not match the live file")
    pat = _backup_re(service)
    olds = sorted(p for p in backup_dir.iterdir() if pat.match(p.name))
    for old in olds[:-keep] if keep > 0 else []:
        try:
            old.unlink()
        except OSError:
            pass
    return path


def sync_file(
    env_path: Path,
    example_path: Path,
    *,
    dry_run: bool,
    all_keys: bool,
    force: bool = False,
    force_keys: frozenset[str] | set[str] = frozenset(),
    backup_dir: Path | None = None,
) -> SyncResult:
    """Plan one service and, unless dry_run or a refusal, write it (atomically).

    Library entry point (tests and other scripts). `main()` does the same per
    service under the lock, with the stale-branch guard and a mandatory backup.
    Here the backup is taken only when `backup_dir` is given.
    """
    res = plan_file(env_path, example_path, all_keys=all_keys, force=force, force_keys=force_keys)
    if res.new_text is not None and not dry_run and not res.refused:
        if backup_dir is not None:
            backup_env(env_path.parent.name, res.original_bytes or b"", backup_dir)
        atomic_write(env_path, res.new_text)
    return res


# --- git helpers (stale-template guard, branch-changed keys) -----------------


class EnvCheckError(RuntimeError):
    """The check could not run (git error, timeout, no origin/main)."""


ORIGIN_MAIN = "refs/remotes/origin/main"
FETCH_TIMEOUT_S = 10.0
STALE_OVERRIDE_ENV = "ORION_ALLOW_STALE_ENV_OVERWRITE"


def _git(root: Path, *args: str, timeout: float = 10.0) -> subprocess.CompletedProcess[str]:
    """git with a hard time limit. Runs in its own process group and kills the whole group on timeout:
    a helper git spawned (ssh for a fetch) would otherwise hold the pipes open and outlive the limit."""
    env = {**os.environ, "GIT_TERMINAL_PROMPT": "0"}
    proc = subprocess.Popen(
        ["git", *args], cwd=root, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=env,
        start_new_session=True,
    )
    try:
        out, err = proc.communicate(timeout=max(0.1, timeout))
    except subprocess.TimeoutExpired:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except OSError:
            pass
        proc.communicate()
        raise
    return subprocess.CompletedProcess(proc.args, proc.returncode, out, err)


def _origin_main_age(root: Path) -> str:
    try:
        r = _git(root, "reflog", "show", "-n1", "--date=unix", "--format=%gd", ORIGIN_MAIN, timeout=5)
        m = re.search(r"@\{(\d+)\}", r.stdout)
        if r.returncode == 0 and m:
            hours = (time.time() - int(m.group(1))) / 3600
            return f"cached origin/main, last updated {hours:.1f} h ago"
        r = _git(root, "log", "-1", "--format=%ct", ORIGIN_MAIN, timeout=5)
        hours = (time.time() - int(r.stdout.strip())) / 3600
        return f"cached origin/main, its newest commit is {hours:.1f} h old (ref update time unknown)"
    except (subprocess.SubprocessError, OSError, ValueError):
        return "cached origin/main, age unknown"


def stale_template_refusal(template_root: Path, *, fetch_timeout: float = FETCH_TIMEOUT_S) -> str | None:
    """None when this branch contains origin/main (its .env_example is not older than main's).
    Otherwise the refusal text. Fetches first; falls back to the cached ref and prints its age."""
    try:
        fetched = _git(template_root, "fetch", "--quiet", "origin", "main", timeout=fetch_timeout).returncode == 0
    except (subprocess.SubprocessError, OSError):
        fetched = False
    try:
        has_ref = _git(template_root, "rev-parse", "--verify", "--quiet", ORIGIN_MAIN).returncode == 0
    except (subprocess.SubprocessError, OSError):
        has_ref = False
    if not has_ref:
        return (
            "Refusing to overwrite: there is no origin/main ref here, so the script cannot tell "
            "whether this branch's .env_example is older than main's."
        )
    if not fetched:
        print(f"note: git fetch origin main failed or timed out; using {_origin_main_age(template_root)}.")
    try:
        r = _git(template_root, "merge-base", "--is-ancestor", ORIGIN_MAIN, "HEAD")
    except (subprocess.SubprocessError, OSError) as exc:
        return f"Refusing to overwrite: git merge-base failed ({type(exc).__name__})."
    if r.returncode == 0:
        return None
    if r.returncode == 1:
        return (
            "Refusing to overwrite: this branch does not contain origin/main, so its .env_example "
            "may be older than main's and would push old values into the live .env. "
            "Rebase on origin/main first (git fetch origin && git rebase origin/main)."
        )
    return f"Refusing to overwrite: git merge-base failed: {r.stderr.strip()[:200]}"


def log_override(backup_dir: Path, what: str, service: str, keys: list[str], branch: str = "") -> Path:
    """One line per waived guard: UTC time, what was waived, service, key names, branch. Never values."""
    backup_dir.mkdir(parents=True, exist_ok=True)
    os.chmod(backup_dir, 0o700)
    path = backup_dir / "overrides.log"
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
    try:
        stamp = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        os.write(fd, f"{stamp}\t{what}\t{service}\t{','.join(keys)}\t{branch or '?'}\n".encode())
    finally:
        os.close(fd)
    return path


def log_stale_override(backup_dir: Path, service: str, keys: list[str], branch: str = "") -> Path:
    """One line per overridden service: UTC time, service, key names, branch. Never values."""
    return log_override(backup_dir, f"{STALE_OVERRIDE_ENV}=1", service, keys, branch)


LIVE_VALUE_WAIVERS = ("--allow-untouched", f"{STALE_OVERRIDE_ENV}=1")   # waivers that overwrite live values


def waiver_text(entries: list[tuple[str, str, list[str]]]) -> str:
    """Orion-facing record of live-value waivers: what was waived, service and key names. Never values."""
    parts = [f"{what} on {service} ({', '.join(keys)})" for what, service, keys in entries]
    return ("env sync overwrote live .env values with a guard waived: " + "; ".join(parts)
            + ". Backups are in ~/.orion/env-backups.")


def _thread_lib() -> Any:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import orion_session_thread_lib as lib   # noqa: PLC0415

    return lib


def report_live_waivers(template_root: Path, entries: list[tuple[str, str, list[str]]]) -> str:
    """Post live-value waivers to Orion's thread for this branch's PR, so a 09-03-shape overwrite is seen
    where Orion and Juniper read. Best effort: never fails the sync. Returns a line saying where it went.
    With no PR thread yet, the ready gate posts the branch's waivers when the PR is marked ready."""
    try:
        lib = _thread_lib()
        if not lib.hooks_enabled():
            return "Not posted to Orion (ORION_SESSION_THREADS_HOOKS=0); it is in overrides.log."
        pr = lib.pr_info("", cwd=template_root, timeout=8.0)
        thread = None
        if pr is not None:
            number = int(pr["number"])
            thread = next((t for t in lib.threads_for_pr(number, timeout=4.0)
                           if int(t.get("pr_number") or 0) == number), None)
        if thread is None:
            return ("No PR thread for this branch yet: the waiver is in overrides.log, and the draft gate posts it "
                    "to Orion when the PR is marked ready.")
        lib.reply(str(thread["thread_id"]), f"[env sync] {waiver_text(entries)} This is a record, not a question.",
                  session_id=lib.session_id_from(None), timeout=4.0, waiver=True)
        return f"Posted to Orion's thread {thread['thread_id']} (PR #{pr['number']})."
    except Exception as exc:  # noqa: BLE001 -- Hub or gh down: the log and the session-start note still hold it
        return f"Could not post to Orion ({type(exc).__name__}); the waiver is in overrides.log."


def branch_changed_keys(template_root: Path, *, timeout_s: float = 10.0) -> dict[str, list[str]]:
    """Keys this branch added or changed in any services/<svc>/.env_example, compared with the
    merge-base of HEAD and origin/main (working tree, so uncommitted edits and new files count).
    Raises EnvCheckError when git cannot answer within `timeout_s` in total."""
    deadline = time.monotonic() + timeout_s

    def run(*args: str) -> subprocess.CompletedProcess[str]:
        left = deadline - time.monotonic()
        if left <= 0:
            raise EnvCheckError("git timed out")
        try:
            return _git(template_root, *args, timeout=left)
        except subprocess.TimeoutExpired as exc:
            raise EnvCheckError("git timed out") from exc
        except (subprocess.SubprocessError, OSError) as exc:
            raise EnvCheckError(f"git failed: {type(exc).__name__}") from exc

    mb = run("merge-base", ORIGIN_MAIN, "HEAD")
    if mb.returncode != 0:
        raise EnvCheckError(f"no merge-base with origin/main ({mb.stderr.strip()[:160] or 'no origin/main ref'})")
    base = mb.stdout.strip()
    # A stale cached origin/main would blame keys main added later on this branch. When local main is
    # newer (it contains that base), its merge-base is the better one.
    local = run("merge-base", "refs/heads/main", "HEAD")
    if local.returncode == 0 and local.stdout.strip() != base:
        if run("merge-base", "--is-ancestor", base, local.stdout.strip()).returncode == 0:
            base = local.stdout.strip()
    spec = "services/*/.env_example"
    diff = run("diff", "--name-only", base, "--", spec)
    others = run("ls-files", "--others", "--exclude-standard", "--", spec)
    if diff.returncode != 0 or others.returncode != 0:
        raise EnvCheckError(f"git diff failed: {(diff.stderr or others.stderr).strip()[:160]}")
    out: dict[str, list[str]] = {}
    for rel in sorted(set(diff.stdout.split("\n") + others.stdout.split("\n")) - {""}):
        parts = rel.split("/")
        new_path = template_root / rel
        if len(parts) != 3 or not new_path.is_file():
            continue
        new = parse_kv(new_path)
        shown = run("show", f"{base}:{rel}")
        old = parse_kv_text(shown.stdout) if shown.returncode == 0 else {}
        keys = [k for k, v in new.items() if old.get(k) != v]
        if keys:
            out[parts[1]] = keys
    return out


def main_template(template_root: Path, service: str) -> dict[str, str]:
    """origin/main's .env_example for one service. {} when main has none (a new service).
    Raises EnvCheckError when git cannot say, which is not the same answer."""
    rel = f"services/{service}/.env_example"
    try:
        listed = _git(template_root, "ls-tree", ORIGIN_MAIN, "--", rel, timeout=10)
        if listed.returncode != 0:
            raise EnvCheckError("git ls-tree origin/main failed")
        if not listed.stdout.strip():
            return {}
        shown = _git(template_root, "show", f"{ORIGIN_MAIN}:{rel}", timeout=10)
    except (subprocess.SubprocessError, OSError) as exc:
        raise EnvCheckError(f"git {type(exc).__name__}") from exc
    if shown.returncode != 0:
        raise EnvCheckError("git show origin/main failed")
    return parse_kv_text(shown.stdout)


@dataclass
class CheckReport:
    branch_keys: dict[str, list[str]] = field(default_factory=dict)
    branch_missing: list[str] = field(default_factory=list)
    branch_differs: list[str] = field(default_factory=list)
    branch_not_compared: list[str] = field(default_factory=list)
    branch_held: list[str] = field(default_factory=list)
    scope_missing: list[str] = field(default_factory=list)
    entry_differs: list[str] = field(default_factory=list)
    live_only: list[str] = field(default_factory=list)
    untouched_diverged: int = 0
    cannot_check: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)
    checked: set[tuple[str, str]] = field(default_factory=set)

    @property
    def failed(self) -> bool:
        return bool(
            self.branch_missing or self.branch_differs or self.scope_missing or self.entry_differs
        )


def check_branch_keys(
    template_root: Path, env_root: Path, report: CheckReport, *, timeout_s: float = 10.0
) -> None:
    """Case (a): every key this branch added/changed must be in the live .env with the template value."""
    try:
        report.branch_keys = branch_changed_keys(template_root, timeout_s=timeout_s)
    except EnvCheckError as exc:
        report.errors.append(f"could not find the keys this branch changed: {exc}")
        return
    for svc, keys in report.branch_keys.items():
        env_path = env_root / "services" / svc / ".env"
        if not env_path.is_file():
            report.cannot_check.append(f"{svc}: no live .env at {env_path}")
            continue
        live = parse_kv(env_path)
        example = parse_kv(template_root / "services" / svc / ".env_example")
        try:
            on_main = main_template(template_root, svc)
        except EnvCheckError:
            on_main = {}   # nothing can be shown as held, so a difference stays a failure
        for key in keys:
            if key in NEVER_SYNC_KEYS or example_value_is_host_placeholder(key, example.get(key, "")):
                report.branch_not_compared.append(f"{svc}: {key}")
                continue
            if key in live and ((is_placeholder_value(example.get(key, ""))
                                 and not is_placeholder_value(live[key]))
                                or fills_template_url_password(example.get(key, ""), live[key])):
                # The template ships an empty/CHANGE_ME stand-in and the host holds a real value (a
                # credential pasted in). That is the intended state, and --force-keys refuses to flatten it.
                report.checked.add((svc, key))
                continue
            report.checked.add((svc, key))
            if key not in live:
                report.branch_missing.append(f"{svc}: {key}")
            elif live[key] != example.get(key):
                if json_template_live_not_object(example.get(key, ""), live[key]):
                    report.branch_differs.append(f"{svc}: {key}[not-a-json-object]")
                    continue
                entry_diffs = json_object_entry_diffs(example.get(key, ""), live[key])
                if entry_diffs is not None:
                    if not entry_diffs:
                        # Template entries match; string differs from host extras /
                        # formatting / an unmerged removal still listed on main.
                        value, held = hold_main_entries(
                            example.get(key, ""), live[key], on_main.get(key, "")
                        )
                        if held and value == live[key]:
                            report.branch_held.append(held_line(svc, key, held))
                        continue
                    # Per-entry hold: live still matches origin/main for a kind
                    # this branch retargeted. Same stacked-branch protection the
                    # whole-value path had before entry diffs short-circuited it.
                    main_obj = structured_value(on_main.get(key, ""))
                    if not isinstance(main_obj, dict):
                        main_obj = {}
                    held_kinds: list[str] = []
                    for kind, _want, live_v in entry_diffs:
                        if live_v is not None and main_obj.get(kind) == live_v:
                            held_kinds.append(kind)
                        elif live_v is None:
                            report.branch_differs.append(f"{svc}: {key}[{kind}] missing")
                        else:
                            report.branch_differs.append(f"{svc}: {key}[{kind}]")
                    if held_kinds:
                        report.branch_held.append(held_line(svc, key, held_kinds))
                    continue
                value, held = hold_main_entries(example.get(key, ""), live[key], on_main.get(key, ""))
                if held and value == live[key]:
                    report.branch_held.append(held_line(svc, key, held))
                else:
                    report.branch_differs.append(f"{svc}: {key}")


def held_line(service: str, key: str, held: list[str]) -> str:
    """Report line for entries kept until the branch that removes them merges."""
    if is_secret_key(key):
        shown = f"{len(held)} entr(ies)"
    else:
        shown = ", ".join(held[:8]) + (f" (+{len(held) - 8} more)" if len(held) > 8 else "")
    return (f"{service}: {key} keeps {shown}, (origin/main still needs them; live values are kept where they fit). "
            "After the merge, from main: "
            f"{SCRIPT} --force-keys {key} --allow-untouched {service} (replaces the whole value; "
            "keep any host-only entries by hand)")


def check_scope(
    names: list[str], template_root: Path, env_root: Path, report: CheckReport, *, all_keys: bool
) -> None:
    """Case (b): in-scope keys missing from the live .env. Divergence on keys the branch did not
    touch is only counted."""
    touched = {(s, k) for s, ks in report.branch_keys.items() for k in ks}
    for name in names:
        env_path = env_root / "services" / name / ".env"
        example_path = template_root / "services" / name / ".env_example"
        res = plan_file(env_path, example_path, all_keys=all_keys)
        if res.skipped:
            # A missing live .env is not a silent pass: draft gates treat the
            # ok line as proof. Branch-touched services already land in
            # cannot_check via check_branch_keys; in-scope services with a
            # template but no live file must too (Orion PR #4548 r2 Q2).
            if example_path.is_file() and not env_path.is_file():
                report.cannot_check.append(f"{name}: no live .env at {env_path}")
            continue
        report.checked.update((name, k) for k in res.checked)
        for line in res.updated:
            m = re.match(rf"^{re.escape(name)}: \+([A-Za-z_][A-Za-z0-9_]*)=", line)
            if m and (name, m.group(1)) not in touched:
                report.scope_missing.append(f"{name}: {m.group(1)}")
        # JSON object entry mismatches fail even when the branch did not touch
        # the key (route-map silent drift, issue #3979). Whole-key diverge on
        # untouched keys stays a count. Branch-touched keys already name the
        # kind under branch_differs — do not double-list them here.
        report.live_only.extend(res.live_only)
        for label in res.entry_diverged:
            m = re.match(rf"^{re.escape(name)}: ([A-Za-z_][A-Za-z0-9_]*)\[", label)
            if m and (name, m.group(1)) in touched:
                continue
            report.entry_differs.append(label)
        for line in res.diverged:
            key = line.split(" ", 2)[1]
            if "[" in key:
                continue  # already counted via entry_diverged / branch_differs
            if (name, key) not in touched:
                report.untouched_diverged += 1


def unchecked_summary(template_root: Path, env_root: Path, checked: set[tuple[str, str]], *, default_scope: bool) -> str:
    """The honest last line: how much this run looked at, and how much it did not."""
    unchecked: dict[str, int] = {}
    no_env: list[str] = []
    for example in sorted((template_root / "services").glob("*/.env_example")):
        svc = example.parent.name
        if not (env_root / "services" / svc / ".env").is_file():
            no_env.append(svc)
            unchecked[svc] = len(parse_kv(example))
            continue
        n = sum(1 for k in parse_kv(example) if (svc, k) not in checked)
        if n:
            unchecked[svc] = n
    services = {s for s, _ in checked}
    line = f"Checked {len(checked)} keys in {len(services)} services."
    k, j = sum(unchecked.values()), len(unchecked)
    if not k:
        return line + " Not checked: none."
    where = "outside the default list" if default_scope else "outside this run's services and keys"
    line += f" Not checked: {k} keys in {j} services ({where}). Name a service (add --all-keys for all its keys) to check it."
    if no_env:
        names = ", ".join(no_env[:12]) + (f" and {len(no_env) - 12} more" if len(no_env) > 12 else "")
        line += f" Of those, {len(no_env)} services have a template but no live .env: {names}."
    return line


# --- lock ---------------------------------------------------------------------

LOCK_WAIT_ENV = "ORION_ENV_SYNC_LOCK_WAIT_S"


class LockBusy(RuntimeError):
    pass


@contextmanager
def env_lock(path: Path, wait_s: float) -> Iterator[None]:
    """Exclusive flock for a writing run. Dies with the process, so it cannot go stale."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(path, os.O_RDWR | os.O_CREAT, 0o600)
    try:
        deadline = time.monotonic() + wait_s
        while True:
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                if time.monotonic() >= deadline:
                    raise LockBusy(f"another env sync holds {path}") from None
                time.sleep(0.05)
        yield
    finally:
        os.close(fd)


# --- CLI ----------------------------------------------------------------------

DEFAULT_BACKUP_DIR = Path.home() / ".orion" / "env-backups"
DEFAULT_LOCK_FILE = Path.home() / ".orion" / "env-sync.lock"
SCRIPT = "python3 scripts/sync_local_env_from_example.py"


def _print_lines(title: str, lines: list[str]) -> None:
    if lines:
        print(title)
        for line in lines:
            print(f"  {line}")


def run_force_stub(names: list[str], template_root: Path, env_root: Path, *, all_keys: bool) -> int:
    print(
        "--force is gone: it overwrote every diverged key at once and has flattened live values.\n"
        "Name each key to overwrite instead (a backup is taken first):\n"
        f"  {SCRIPT} --force-keys KEY[,KEY...] <service> [<service> ...]",
        file=sys.stderr,
    )
    diverged: list[str] = []
    for name in names:
        res = plan_file(
            env_root / "services" / name / ".env",
            template_root / "services" / name / ".env_example",
            all_keys=all_keys,
        )
        diverged.extend(res.diverged)
    if diverged:
        print("Diverged keys in this scope (local value differs from .env_example):", file=sys.stderr)
        for line in diverged:
            print(f"  {line}", file=sys.stderr)
    else:
        print("No diverged keys in this scope.", file=sys.stderr)
    return 2


CHECK_LOG_NAME = "check.log"


def _head(template_root: Path) -> tuple[str, str]:
    """(branch, HEAD sha) of the template checkout; '?' for anything git cannot answer."""
    try:
        sha = _git(template_root, "rev-parse", "HEAD", timeout=5)
        br = _git(template_root, "rev-parse", "--abbrev-ref", "HEAD", timeout=5)
    except (subprocess.SubprocessError, OSError):
        return "?", "?"
    return (br.stdout.strip() or "?") if br.returncode == 0 else "?", (sha.stdout.strip() or "?") if sha.returncode == 0 else "?"


def record_check(backup_dir: Path, template_root: Path, outcome: str, env_root: Path | None = None) -> Path:
    """Append `<utc> <branch> <head-sha> <outcome>` to <backup_dir>/check.log. The draft-PR gate reads it:
    a PR whose diff touches an .env_example is refused unless the log holds an `ok` line for its HEAD sha."""
    backup_dir.mkdir(parents=True, exist_ok=True)
    os.chmod(backup_dir, 0o700)
    path = backup_dir / CHECK_LOG_NAME
    branch, sha = _head(template_root)
    stamp = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
    try:
        root = Path(env_root) if env_root else main_worktree_root(template_root)
        host = socket.gethostname() or "?"
        os.write(fd, f"{stamp} {branch} {sha} {outcome} host={host} env_root={root.resolve()}\n".encode())
    finally:
        os.close(fd)
    return path


def check_log_has_ok(sha: str, log_path: Path | None = None, env_root: Path | str | None = None) -> bool:
    """True when check.log holds an `ok` line for exactly this HEAD sha. A missing log reads False."""
    path = log_path or (DEFAULT_BACKUP_DIR / CHECK_LOG_NAME)
    if not sha or sha == "?":
        return False
    try:
        lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return False
    want = str(Path(env_root).resolve()) if env_root else None

    def root_of(line: str) -> str | None:
        _, sep, rest = line.partition(" env_root=")
        return rest.strip() if sep else None

    return any(len(p) >= 4 and p[2] == sha and p[3] == "ok" and (want is None or root_of(ln) == want)
               for ln, p in ((ln, ln.split()) for ln in lines))


def run_check(names: list[str], template_root: Path, env_root: Path, *, all_keys: bool, default_scope: bool,
              backup_dir: Path | None = None) -> int:
    code = _run_check(names, template_root, env_root, all_keys=all_keys, default_scope=default_scope)
    if code == 1:
        return code
    outcome = "ok" if code == 0 else "cannot-run"
    if code == 0 and _dirty_templates(template_root):
        # The check read the working tree; the ok line names HEAD. Uncommitted template edits mean HEAD
        # was not what was compared, so the line must not certify it.
        outcome = "dirty"
        print("note: uncommitted .env_example edits; commit them and run --check again to record an ok line.")
    try:
        path = record_check(backup_dir or DEFAULT_BACKUP_DIR, template_root, outcome, env_root=env_root)
    except OSError as exc:
        print(f"Could not record the result in check.log ({exc}). The draft-PR gate will refuse.", file=sys.stderr)
        return 2
    print(f"recorded: {path} ({outcome} for this HEAD)")
    return code


def _dirty_templates(template_root: Path) -> bool:
    """True when any services/*/.env_example differs from HEAD (edited, staged, or untracked), or git cannot say."""
    try:
        r = _git(template_root, "status", "--porcelain", "--", "services/*/.env_example", timeout=10)
    except (subprocess.SubprocessError, OSError):
        return True
    return r.returncode != 0 or bool(r.stdout.strip())


def _run_check(names: list[str], template_root: Path, env_root: Path, *, all_keys: bool, default_scope: bool) -> int:
    report = CheckReport()
    check_branch_keys(template_root, env_root, report)
    check_scope(names, template_root, env_root, report, all_keys=all_keys)
    n_branch = sum(len(v) for v in report.branch_keys.values())
    print(f"Keys this branch added or changed in .env_example: {n_branch} in {len(report.branch_keys)} services.")
    _print_lines("FAIL branch key missing from the live .env:", report.branch_missing)
    _print_lines("FAIL branch key differs in the live .env:", report.branch_differs)
    _print_lines("FAIL in-scope key missing from the live .env:", report.scope_missing)
    _print_lines("FAIL JSON object entry differs from .env_example:", report.entry_differs)
    _print_lines("Held until merge (not a failure):", report.branch_held)
    _print_lines("Not compared (never-sync or host placeholder):", report.branch_not_compared)
    _print_lines("Could not check:", report.cannot_check + report.errors)
    if report.untouched_diverged:
        print(
            f"Diverged on keys this branch did not touch: {report.untouched_diverged} "
            "(not a failure; run without --check to list them)."
        )
    if report.live_only:
        print(f"Live-only JSON entries: {len(report.live_only)} (not a failure).")
        _print_lines(
            "Warning: the template does not list these live JSON entries. "
            "--force-keys replaces the whole value and would drop them:",
            report.live_only,
        )
    if report.failed:
        fail_lines = (
            report.branch_missing + report.branch_differs + report.scope_missing + report.entry_differs
        )
        svcs = sorted({x.split(":", 1)[0] for x in fail_lines})
        extra = ""
        if report.live_only:
            extra = (
                " On a JSON object, --force-keys replaces the whole value and drops "
                "the live-only entries named above."
            )
        print(
            f"Fix: {SCRIPT} --force-keys <KEY,...> <service> (adds a missing key, replaces a differing one),"
            f" for: {', '.join(svcs)}.{extra}"
        )
    print(unchecked_summary(template_root, env_root, report.checked, default_scope=default_scope))
    if report.failed:
        return 1
    if report.cannot_check or report.errors:
        return 2
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("services", nargs="*", help=f"Default: {', '.join(DEFAULT_SERVICES)}")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument(
        "--all-keys",
        action="store_true",
        help="Sync every .env_example key (still skips NEVER_SYNC_KEYS)",
    )
    parser.add_argument("--force", action="store_true", help="Removed. Exits 2 and prints the --force-keys command.")
    parser.add_argument(
        "--force-keys",
        default="",
        metavar="A,B",
        help="Overwrite exactly these keys from .env_example (needs explicit service names). "
        "Refuses NEVER_SYNC_KEYS and an empty/placeholder value over a live value.",
    )
    parser.add_argument(
        "--allow-untouched",
        action="store_true",
        help="Let --force-keys overwrite keys this branch did not change in .env_example (logged to overrides.log).",
    )
    parser.add_argument("--check", action="store_true", help="Read-only gate; prints no values. Exit 0/1, 2 = could not check.")
    parser.add_argument("--env-root", default=None, help="Root whose services/*/.env are the live files (default: primary checkout)")
    parser.add_argument("--backup-dir", default=None, help=f"Backup directory (default: {DEFAULT_BACKUP_DIR})")
    parser.add_argument("--lock-file", default=None, help=f"Lock file (default: {DEFAULT_LOCK_FILE})")
    args = parser.parse_args(argv)

    template_root = ROOT
    services_dir = template_root / "services"
    # `.env_example` comes from THIS worktree (the branch's template); `.env`
    # comes from the primary checkout, which is the only place it exists.
    env_root = Path(args.env_root).resolve() if args.env_root else main_worktree_root()
    env_services_dir = env_root / "services"
    backup_dir = Path(args.backup_dir) if args.backup_dir else DEFAULT_BACKUP_DIR
    lock_file = Path(args.lock_file) if args.lock_file else DEFAULT_LOCK_FILE
    if env_root != template_root:
        print(f"reading live .env from: {env_root}")
    force_keys = frozenset(k.strip() for k in args.force_keys.split(",") if k.strip())
    if force_keys and not args.services and not args.force:
        print(
            "--force-keys needs explicit service names (a key like LOG_LEVEL exists in many services):\n"
            f"  {SCRIPT} --force-keys {','.join(sorted(force_keys))} <service> [<service> ...]",
            file=sys.stderr,
        )
        return 2
    names = args.services or list(DEFAULT_SERVICES)
    if args.check and not args.services:
        # A default service with no directory in this checkout (an older branch, a test repo) is not a
        # mismatch: --check skips it, so exit 1 keeps meaning "the live .env differs".
        absent = [n for n in names if not (services_dir / n).is_dir()]
        if absent:
            print(f"note: {len(absent)} default services have no directory here; not checked: {', '.join(absent)}")
        names = [n for n in names if n not in absent]
    for name in names:
        if not (services_dir / name).is_dir():
            print(f"unknown service: {name}", file=sys.stderr)
            return 2 if args.check else 1

    if force_keys and not args.force and not args.check:
        # Naming a key is the decision only for keys this branch changed. Any other key (a drifted host
        # value, a key someone else's branch owns) needs --allow-untouched, which is logged where the
        # session-start summary shows it.
        try:
            changed = branch_changed_keys(template_root)
            why = ""
        except EnvCheckError as exc:
            changed, why = {}, f" (could not read this branch's changes: {exc})"
        untouched = {n: sorted(k for k in force_keys if k not in changed.get(n, [])) for n in names}
        untouched = {n: ks for n, ks in untouched.items() if ks}
        if untouched and not args.allow_untouched:
            print("Refused (nothing was written): --force-keys names keys this branch did not change in "
                  f".env_example{why}:", file=sys.stderr)
            for n, ks in untouched.items():
                print(f"  {n}: {', '.join(ks)}", file=sys.stderr)
            print("To replace a live value the branch did not change, add --allow-untouched (logged).", file=sys.stderr)
            return 1
        allowed_untouched = untouched
    else:
        allowed_untouched = {}
    if args.force:
        return run_force_stub(names, template_root, env_root, all_keys=args.all_keys)
    if args.check:
        if force_keys:
            print("--check is read-only; drop --force-keys.", file=sys.stderr)
            return 2
        return run_check(names, template_root, env_root, all_keys=args.all_keys,
                         default_scope=not args.services and not args.all_keys, backup_dir=backup_dir)

    # Fetch before planning: held entries come from origin/main (also for keys a plain sync adds), and
    # the stale-branch guard's own fetch runs only after the plan. A failed fetch leaves the cached ref.
    try:
        _git(template_root, "fetch", "--quiet", "origin", "main", timeout=FETCH_TIMEOUT_S)
    except (subprocess.SubprocessError, OSError):
        pass

    def plan_one(name: str) -> SyncResult:
        try:
            on_main, unknown = main_template(template_root, name), None
        except EnvCheckError as exc:
            on_main, unknown = None, str(exc)
        return plan_file(
            env_services_dir / name / ".env",
            services_dir / name / ".env_example",
            all_keys=args.all_keys,
            force_keys=force_keys,
            main_example=on_main,
            main_unknown=unknown,
        )

    def plan_all() -> list[tuple[str, SyncResult]]:
        return [(name, plan_one(name)) for name in names]

    def finish(plans: list[tuple[str, SyncResult]], backups: list[tuple[str, Path]]) -> int:
        all_updated = [u for _, r in plans for u in r.updated]
        all_diverged = [d for _, r in plans for d in r.diverged]
        all_skipped = [s for _, r in plans for s in r.skipped]
        _print_lines("Would update:" if args.dry_run else "Updated:", all_updated)
        _print_lines(
            "Diverged (not changed; local value differs from .env_example. Review it, or name it "
            "with --force-keys KEY <service>):",
            all_diverged,
        )
        _print_lines("Skipped:", all_skipped)
        _print_lines(
            "Warning: --force-keys drops live-only JSON entries (whole value replaced):",
            [line for _, r in plans for line in r.dropped_on_force],
        )
        _print_lines(
            "Held until merge (NOT removed from the live .env):",
            [held_line(n, k, m) for n, r in plans for k, m in sorted(r.held.items())],
        )
        for name, path in backups:
            live = env_services_dir / name / ".env"
            print(f"backup: {path}\n  restore: cp {path} {live}")
        checked = {(n, k) for n, r in plans if not r.skipped for k in r.checked}
        print(unchecked_summary(template_root, env_root, checked, default_scope=not args.services and not args.all_keys))
        return 0

    def all_missing_env(plans: list[tuple[str, SyncResult]]) -> bool:
        # A run where EVERY service lacked a .env is not a clean run -- it is the
        # silent no-op this script used to perform from a linked worktree. Fail
        # loudly rather than reporting success, so the "env parity is
        # non-negotiable" gate cannot pass by having checked nothing.
        if names and all(any(s.endswith(": no .env") for s in r.skipped) for _, r in plans):
            print(
                f"ERROR: no .env found for any of the {len(names)} services under "
                f"{env_services_dir}. Nothing was checked, so this is NOT a pass. "
                "If this is a fresh host, create the .env files first; otherwise the "
                "primary-checkout path resolved wrongly.",
                file=sys.stderr,
            )
            return True
        return False

    def refused(plans: list[tuple[str, SyncResult]]) -> bool:
        lines = [x for _, r in plans for x in r.refused]
        if lines:
            print("Refused (nothing was written):", file=sys.stderr)
            for line in lines:
                print(f"  {line}", file=sys.stderr)
        return bool(lines)

    if args.dry_run:
        plans = plan_all()
        if all_missing_env(plans):
            return 1
        if refused(plans):
            return 1
        if any(r.overwritten for _, r in plans):
            why = stale_template_refusal(template_root)
            if why:
                print(f"{why}\nThe real run would refuse unless {STALE_OVERRIDE_ENV}=1 is set.", file=sys.stderr)
                return 1
        return finish(plans, [])

    wait_s = float(os.environ.get(LOCK_WAIT_ENV) or 60)
    try:
        with env_lock(lock_file, wait_s):
            plans = plan_all()   # every .env is (re-)read under the lock
            if all_missing_env(plans) or refused(plans):
                return 1
            writes = [(n, r) for n, r in plans if r.new_text is not None]
            overwrites = [(n, r.overwritten) for n, r in writes if r.overwritten]
            stale_override = None
            if overwrites:
                why = stale_template_refusal(template_root)
                if why and os.environ.get(STALE_OVERRIDE_ENV) == "1":
                    stale_override = why
                elif why:
                    print(
                        f"{why}\nNothing was written. Override for one command only: "
                        f"{STALE_OVERRIDE_ENV}=1 {SCRIPT} ...",
                        file=sys.stderr,
                    )
                    return 1
            backups: list[tuple[str, Path]] = []
            try:
                for name, res in writes:
                    backups.append((name, backup_env(name, res.original_bytes or b"", backup_dir)))
            except OSError as exc:
                print(f"Backup failed ({exc}); nothing was written.", file=sys.stderr)
                return 1
            branch = _head(template_root)[0]
            waived: list[tuple[str, str, list[str]]] = []
            for name, keys in allowed_untouched.items():   # logged only once the backups exist
                log_override(backup_dir, "--allow-untouched", name, keys, branch)
                waived.append(("--allow-untouched", name, keys))
            if stale_override:
                for name, keys in overwrites:
                    log_path = log_stale_override(backup_dir, name, keys, branch)
                    waived.append((f"{STALE_OVERRIDE_ENV}=1", name, keys))
                print(f"{STALE_OVERRIDE_ENV}=1: overwriting anyway; logged to {log_path}.\n  ({stale_override})")
            done: list[str] = []
            for name, res in writes:
                try:
                    atomic_write(env_services_dir / name / ".env", res.new_text or "")
                except OSError as exc:
                    print(f"Write failed for {name} ({exc}). Written before it: {', '.join(done) or 'none'}.",
                          file=sys.stderr)
                    for bname, path in backups:
                        print(f"  backup: {path}\n    restore: cp {path} {env_services_dir / bname / '.env'}",
                              file=sys.stderr)
                    if waived:
                        print(report_live_waivers(template_root, waived), file=sys.stderr)
                    return 1
                done.append(name)
    except LockBusy as exc:
        print(f"{exc}; waited {wait_s:g} s. Nothing was written. Retry when it finishes.", file=sys.stderr)
        return 1
    if waived:   # outside the lock: Hub may be slow
        print(report_live_waivers(template_root, waived))
    return finish(plans, backups)


if __name__ == "__main__":
    raise SystemExit(main())
