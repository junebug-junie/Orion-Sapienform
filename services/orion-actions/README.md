# orion-actions

## Executive overview

`orion-actions` is Orion's **operational workflow bridge**. It is not the cognition runtime. It provides bounded operational support around workflows, especially:

- durable schedule persistence,
- due-run claiming / wakeup,
- dispatching scheduled workflow runs back into the normal Orch workflow lane,
- schedule lifecycle management operations,
- operational notifications (including recurring-schedule attention notifications),
- bounded operational side effects (daily pulse/metacog, journaling triggers, collapse-response dispatch).

**Juniper Collapse Mirror chat reply:** when Juniper writes a Collapse Mirror, Actions publishes `collapse.mirror.chat_reply.request.v1` on `orion:hub:collapse_mirror:chat_reply` (`ACTIONS_COLLAPSE_MIRROR_CHAT_REPLY_CHANNEL`). Hub owns generation and the live chat You-bubble. Actions keeps the Juniper observer gate and `event_id` dedupe only.

**Not used for that reply path:** `ACTIONS_SESSION_ID` and `ACTIONS_RECALL_PROFILE` remain for journal/skills/other Cortex dispatches — they are **not** used for Juniper collapse chat reply.

**Recall profile for other Cortex dispatch:** `ACTIONS_RECALL_PROFILE` (default `collapse_mirror.v1`) is passed into Cortex `recall.profile` and metadata `recall_profile` for journaling and other paths that use `settings.actions_recall_profile`. See `services/orion-actions/.env_example`.

**Env/settings/compose contract (2026-07 single-source-of-truth pilot):** `docker-compose.yml` uses `env_file: [.env]` to pass every key in `.env` through to the container -- it does **not** also hand-duplicate `.env_example`'s ~90 keys in an `environment:` list the way it used to. That duplicate list was deleted because it was a second, competing place a default could drift from `app/settings.py`'s `Field(...)` default (several entries carried their own `${KEY:-default}` compose-level fallback). `docker-compose.yml`'s `environment:` block now only carries genuinely non-app config (Python interpreter flags), not anything modeled in `app/settings.py` or `.env_example`. Two gates protect this:

- `scripts/check_settings_defaults.py orion-actions` -- fails if any `Settings` field has no default (the property that makes it safe to rely on `env_file:` alone: a host with an incomplete `.env` still boots instead of crashing on a missing required key).
- `scripts/check_service_env_compose_parity.py orion-actions` -- reports N/A for this service specifically because `env_file:` is present (no key-by-key `environment:` scan needed).

Both run automatically as a pre-commit hook (see `scripts/git_hooks/pre-commit`, `orion-env-settings-gate` block) whenever a commit touches `app/settings.py`, `.env_example`, or `docker-compose.yml` for this service. This is a scoped pilot for `orion-actions` only, not yet generalized to other services.

This service sits between chat/operator intent and execution infrastructure:

- **Hub** collects operator intent (chat or UI) and shows schedule state.
- **Orch** owns workflow execution.
- **Actions** owns schedule operations and dispatch bridging.
- **Notify** handles notification fan-out, dedupe, and delivery channels.

---

## Core framing (must stay true)

- **Workflow execution is cognition-owned** (Orch / workflow runtime).
- **Schedule entries are durable operational pointers** to workflow runs.
- **`orion-actions` is an operational substrate**, not a second cognition engine.
- **`orion-actions` does not own workflow identity**.
- **Hub is an operator window onto backend truth**, not a second scheduler.
- **Analytics/health summarize durable backend truth**, they do not invent a parallel monitoring system.

Important clarification:

- `dream_cycle`, `journal_pass`, `self_review`, `concept_induction_pass`, `github_compactor_pass`, and `chat_history_compactor_pass` are **named cognition workflows**, not “Actions skills”.
- Scheduled runs are re-dispatched through the same Orch workflow lane as immediate runs.
- Actions does not execute a shadow copy of those workflows.

---

## What Actions owns vs does not own

### What Actions owns

- Durable schedule persistence (`ACTIONS_WORKFLOW_SCHEDULE_STORE_PATH`).
- **World-pulse journal as a durable run** (2026-09-30): on `orion:world_pulse:run:result` this service no longer composes the world-news journal in-process. It submits an admitted `journal.compose` durable run through cortex-orch's durable ingress (run_id `world-pulse-journal:<world-pulse run_id>`, route `ACTIONS_JOURNAL_LLM_ROUTE` as the pool hold's route, priority background, `deadline_at` = next local midnight in `ACTIONS_DAILY_TIMEZONE`). orion-durable-runs holds a GPU pool hold, composes, and publishes the journal write with a fixed entry_id; the post-persist email path and daily cap below are unchanged. Before this, a busy fast lane at 06:00 (`gpu_pool_unavailable:deadline`) failed the compose with no retry and the daily world-news email stopped after 2026-09-24. A redelivered run result resubmits the identical request (durable-runs answers with the existing run). Submission is one receipt RPC, tried 5 times over ~6.5 minutes; the run result is pub/sub and never redelivered, so if every try fails that day's journal is lost -- audited (`status=failed`, `reason=durable_submit_failed:...`) and logged at ERROR. Requires orion-durable-runs, orion-cortex-orch and orion-sql-writer deployed first.
- Durable **built-in daily scheduler cursors** (`ACTIONS_SCHEDULER_CURSOR_STORE_PATH`): last completed local calendar date per daily job so process restart alone does not re-eligible the same day after a successful run.
- Schedule lifecycle state (`scheduled`, `paused`, `cancelled`, `completed`, etc.).
- Due claiming and scheduler wakeup loop.
- Bounded management operations (`list`, `cancel`, `pause`, `resume`, `update`, `history`).
- Schedule run/event history capture (bounded windows).
- Derived schedule analytics/health from stored schedule + run history.
- Attention notifications for degraded/failing/overdue recurring schedules.
- Operational bridging for scheduled workflow dispatch.
- Periodic **threshold** path: when `ACTIONS_SKILLS_NOTIFY_ENABLED` is true, each `ACTIONS_SKILLS_INTERVAL_SECONDS` tick waits for biometrics and GPU snapshots via Cortex and merges threshold findings into one notify. If `ACTIONS_SKILLS_DOCKER_HEALTH_ENABLED` is also true, the same tick runs `skills.docker.ps_status.v1` and appends findings for running containers whose Docker `status` includes `(unhealthy)`. When notify is off, the Docker snapshot is not requested. Docker requires the same `orion-cortex-exec` Docker engine access as manual runs of that skill.

### Daily scheduler and restarts

Daily Pulse and Daily Metacog generation is **paused** as of 2026-09-30: `ACTIONS_DAILY_PULSE_ENABLED` and `ACTIONS_DAILY_METACOG_ENABLED` default to `false` until they have a real consumer (the only live one was orion-self-experiments' `skill_probe` experiments from `focus_skill_id` — 6 created in 8 days, none observed concluding). Set either back to `true` to resume; when enabled they land in-app (Hub notification + async chat message). Their raw-JSON **emails are retired** as of 2026-09-30: `ACTIONS_DAILY_EMAIL_ENABLED` defaults to `false` and gates only those two emails (not Journal Pass, `world_pulse_digest`, workflow schedule alerts, or error/critical notifies). Note: the daily journal trigger reuses `ACTIONS_DAILY_PULSE_HOUR_LOCAL`/`_MINUTE_LOCAL` rather than its own window.

Built-in daily triggers (daily pulse, world pulse, daily metacog, daily journal) compare local wall time in `ACTIONS_DAILY_TIMEZONE` to configured hour/minute windows. **Before durable cursors**, in-memory `last_*` maps reset on restart; if local time is already past the cutoff, the same calendar day can be **eligible again**, which can queue duplicate downstream work and notify/email bursts. **With cursors** (default path next to the workflow schedule JSON under the mounted `/data/orion-actions/` volume), a successful completion is persisted per job; restart hydrates from disk before the first scheduler tick. `ACTIONS_DAILY_RUN_ON_STARTUP` still allows an initial run when no completion is recorded for the process session, but **does not** bypass a cursor that already marks today complete. Tune `ACTIONS_DAILY_TIMEZONE`, per-job hours, and `ACTIONS_DAILY_RUN_ONCE_DATE` for operator overrides.

### State persistence volume (fixes restart-driven re-fires)

Scheduler cursors (`ACTIONS_SCHEDULER_CURSOR_STORE_PATH`) and workflow schedules (`ACTIONS_WORKFLOW_SCHEDULE_STORE_PATH`) now persist under a host bind mount (`${ORION_DATA_ROOT:-/mnt/graphdb}/orion-actions/state` on the host, `/data/orion-actions` in the container) instead of ephemeral `/tmp`. `docker-compose.yml` previously had no `volumes:` entry at all, so every container recreate wiped both files; `SchedulerCursorStore._load()` treats a missing file as "nothing ran today" with no error, so the 3 built-in daily jobs (`daily_journal`, `daily_pulse_v1`, `world_pulse`) re-fired on every restart within the same calendar day. Confirmed live 2026-07-13 via cursor-file mtime matching a duplicate journal fire and `journal_entry_index` fire counts climbing from 1/day to 6-17/day as restarts became more frequent.

Cursor JSON keys match the scheduler store: `daily_pulse_v1`, `world_pulse`, `daily_metacog_v1`, `daily_journal`, `autonomy_goal_archive`. **Single writer:** assume one `orion-actions` replica (same as the workflow schedule store); multiple replicas would race on the same cursor file unless you add coordination or split paths in a follow-up.

**Bounded nightly retries for Daily Pulse / Daily Metacog** (2026-10-01): before this, a failed scheduled run re-ran on every 45s tick until local midnight (230-280 runs a night for metacog, 2026-09-03 to 09-30). Retries now depend on the kind of failure (`app/daily_retry_gate.py`, `classify_daily_failure`, built from real error strings):

- deterministic (prompt over limit, JSON parse/validation errors, truncated output): at most 3 tries per scheduled local date, 10 then 30 minutes apart, then give up for that date;
- transient (timeouts, `gpu_pool_unavailable`, `gateway_capacity_rejected`, notify down): one retry an hour until the local date ends, so an outage at 20:15 does not cost the night;
- unknown: hourly, capped at 6 tries.

Giving up writes one audit row (`status=gave_up`, `reason` = the real error, `failure_class`) and sends one `severity=warning` notification (`event_kind=orion.daily.failed`, durable in `notify_requests`). A date that ends in transient failures is recorded the same way on the next date's first tick. The done-today cursor is still set only on success. The attempt state (counts per class, last failure time, gave_up) is persisted in `daily_attempts.json` next to the scheduler cursors, so a restart neither resets the counts nor reopens a date that gave up. Note: with `ACTIONS_DAILY_RUN_ON_STARTUP=true` and no completion recorded, a run is due immediately at startup, so those startup tries spend the same per-date budget before the scheduled hour. When a cortex-exec step fails, the error now names the step (`cortex_exec_missing_final_text step=... error=...`) instead of only `cortex_exec_missing_final_text`.

**Walkway journal night: retry cap, open past midnight, landed record** (2026-11-15, #3384 #3385): before this, a failed walkway compose (day, grade, forecast, week, month) was retried on every 45s tick, each try a new graded act (59 failed `walkway_day` acts in 81 minutes on 2026-11-13), and a night still open at local midnight was dropped with nothing recorded (2026-11-12: no day or grade entry). Now (`app/walkway_forecast.py`):

- each walkway job gets at most 4 tries a night, with waits of 1, 5 and 15 minutes after failures 1, 2 and 3 (`WALKWAY_ATTEMPT_POLICY`; the listed 30 minute wait only applies if the cap is raised). The count is kept in the same `daily_attempts.json` as the daily jobs (keys `walkway:<kind>`), so a restart does not reset it. A dispatch that did no work (self-monitor refusal, cooldown) opens no act and spends no try;
- a night is named by the local date of its scheduled time and stays open up to 6 hours after it (`WALKWAY_NIGHT_MAX_OPEN`), so a night still running at local midnight finishes under its own date and reads its own day;
- when a night closes (every job has an entry or gave up, or the 6 hours ran out) one record per job says whether its entry landed: an audit event on `orion:actions:audit` (`action_name=journal.walkway_night`, `status=landed|not_landed`, `night`, `trigger_kind`, `landed`, `reason`, `failed_attempts`, `event_id=walkway_night:<kind>:<stream>:<night>:<node>`). That channel has no durable reader, so the same record is also a `walkway_night_record` log line and a line in `walkway_night_records.jsonl` beside the cursors. `reason` is `landed`, `gave_up_after_N_attempts:<error>`, `no_job:<skip reasons>` (nothing honest to write) or `night_expired`.

A failed read is still retried 3 ticks in a row and then given up, but not while a job that already failed has tries left (a database blip during a wait cannot drop it). With no `walkway_journal` cursor at all (first boot, lost file) a night already past its 6 hours is closed with no records; only the most recent missed night is ever closed this way.

The `walkway_journal` cursor now means "this night is closed", not "this night fully succeeded"; the per-kind cursors (`walkway_day`, ...) still mean an entry was written. No env key changed. Read the last nights: `docker exec <orion-actions container> tail -n 20 /data/orion-actions/walkway_night_records.jsonl`.

**Daily Metacog skills catalog** (2026-10-01): daily_metacog_v1 gets one line per read-only skill (`skill_id: purpose`, purpose <= 60 chars), sized from the prompt template and the recall profile's max digest (`orion/cognition/daily_metacog_budget.py`), because cortex-exec refuses that prompt over `CORTEX_DAILY_METACOG_PROMPT_MAX_CHARS`. Daily Pulse still gets the JSON catalog.

**Code-level fallback defaults intentionally stay `/tmp`, not `/data/orion-actions`.** `settings.py`'s `actions_workflow_schedule_store_path` Field default, `workflow_schedule_store.py`'s `_resolve_path` blank-path fallback, and `scheduler_cursor_store.py`'s degenerate-path fallback all still resolve to `/tmp/orion-actions/...` when the env var is genuinely unset. This was tried the other way (defaulting the code-level fallback to `/data/orion-actions/...` to match `.env_example`) and reverted after it produced a real `FileNotFoundError` in a bare test run: `/data` only exists inside this container's bind mount, and a non-root process can't create a new top-level `/data` directory on a host that doesn't already have it. `/tmp` always exists and is always writable, so it's the correct last-resort default — it just means a genuinely-unset env var silently loses cursor durability again rather than crashing. The actual fix for the container-bounce bug is `.env_example` + the `docker-compose.yml` volume mount above; don't "fix" the code-level fallback to match it again without reading this note.

**Startup catch-up jobs and bus consumer concurrency.** On every restart, eligible daily triggers (per the cursor logic above) fire immediately, each making an RPC-bound call (`orion:cortex:exec:request:background` / `orion:cortex:request`) with up to a 420s timeout. `ACTIONS_CONCURRENT_HANDLERS` (default `true`) controls whether the bus `Hunter` consumer runs these handlers concurrently or sequentially. With it `false` (or omitted at the `Hunter(...)` call site — the class default), the consumer directly awaits each handler to completion before reading the *next* message off **any** subscribed channel, including `orion:actions:manage:workflow.v1` — meaning a single long-running startup catch-up job can block a live user request (e.g. a chat-triggered workflow-schedule operation) for its entire duration. Confirmed live 2026-07-13: a chat message queued behind two startup catch-up jobs for ~4 minutes before being processed at all. Matches the `concurrent_handlers=True` pattern already established in `orion-recall`, `orion-llm-gateway`, `orion-cortex-exec`, `orion-spark-introspector`, and `orion-cortex-orch`.

### Autonomy goal archive (built-in — no host cron)

Goal-graph hygiene runs **inside** this container. You do **not** need `scripts/autonomy/archive_stale_goal_proposals.py` on the host.

| Trigger | Env | Behavior |
|---------|-----|----------|
| Startup / first tick | `ACTIONS_DAILY_GOAL_ARCHIVE_RUN_ON_STARTUP=true` (default) | `archive_subjects_drain`: up to `AUTONOMY_GOAL_ARCHIVE_BOOTSTRAP_MAX_ROUNDS` × `AUTONOMY_GOAL_ARCHIVE_MAX_UPDATES` per subject |
| Nightly | `ACTIONS_DAILY_GOAL_ARCHIVE_HOUR_LOCAL` / `MINUTE_LOCAL` (default 03:15) | Single maintenance pass (200 updates/subject cap) |

Requires `AUTONOMY_GRAPH_QUERY_URL`, `AUTONOMY_GRAPH_UPDATE_URL`, and `RDF_STORE_USER` / `RDF_STORE_PASS` in `services/orion-actions/.env` (Docker network hostnames, e.g. `orion-athena-fuseki`).

Incremental trim after concept-induction publishes goals: enable `AUTONOMY_GOAL_ARCHIVE_ENABLED=true` on **orion-spark-concept-induction** (default on in compose).

Verify in logs: `autonomy_goal_archive_scheduler_result` or `autonomy_goal_archive_drain`.

### Body economy shadow bid (Patch C3b, 2026-10-27)

Each in-process journal compose asks the body economy "would you fund this?", then ignores the
answer. The answer is only logged, next to what the compose really did. Nothing changes what the
compose does.

- Where: `_dispatch_journal`, after the journaling switch and the dedupe cooldown let the trigger
  through (the point it would compose). A cooldown skip is not a want and does not bid.
- Family `actions.journal`, Tier 1 (Tier 1 still bids; only Tier 0 never bids), verb `make`.
  `want_id` = `act_emit.compose_correlation_id(dedupe_key, trigger correlation id)`, the journal
  act's correlation id.
- Real outcome: `ran` once the semaphore is acquired and the act opens. `ran` means the real
  gates let it run, not that it produced: a compose that then fails still ran, and its act closes
  at 0. `blocked:raised:<Exception>` if it was cancelled or raised before that (a funded shadow
  decision is then released).
- Log line: `physiology_shadow_bid family=actions.journal want_id=... shadow=... real=...`.
  durable-runs writes the decision into `want_ledger`.
- Durable `journal.compose` runs (world_pulse_digest) do not bid here; durable-runs admission
  covers them. Daily metacog (`actions.daily_metacog`) is off live and has no shadow bid.
- Switch: `ACTIONS_PHYSIOLOGY_SHADOW_BID_ENABLED` (default on). The bid is a background task; the
  compose never waits on it. Code: `app/physiology_shadow.py`.

### Self-monitor journal gate (2026-11-03, rung 6 E1)

Every in-process journal compose passes `_dispatch_journal`. When the self-monitor (Redis
`orion:self_monitor:latest`) holds its faculty `act.actions.journal.make.<trigger_kind>` (e.g.
`walkway_grade`) `broken` or `unreliable`, the compose is skipped and audited `skipped` /
`track_record_failing`; no act opens. One re-test probe per faculty per
`SELF_MONITOR_PROBE_INTERVAL_SEC` (21600) runs, marked `self_monitor_probe` in its audit row. Probes
are counted from `grammar_acts`, so keep `ACTIONS_ACT_EMIT_ENABLED` on. Unknown or stale state changes
nothing. Kill switch: `SELF_MONITOR_ACT_GATE_ENABLED=false`. Retries of the same job are never refused
(option A, 2026-11-03): a journal whose dedupe key (the act's `test_before = journal:<dedupe_key>`: one
walkway night, one daily window, one trigger's content) already opened an act inside the probe window is
admitted as `same_job_retry`, marked `self_monitor_same_job_retry` in its audit row, and spends no probe. So a
held-broken walkway_grade still gets its whole night of retries once the night's first try (the probe) ran;
only a new job's first try is refused.

### Act ledger producers (2026-10-23, body economy A5)

Two activities publish one act per attempt on `orion:grammar:event`, persisted to `grammar_acts`
by orion-sql-writer (`app/act_emit.py`, flag `ACTIONS_ACT_EMIT_ENABLED`, default on):

- `actions.daily_metacog` / `infer`: one `daily_metacog_v1` attempt. 1 when the report is
  delivered, 0 on notify failure, exception or cancellation. The job itself is off live
  (`ACTIONS_DAILY_METACOG_ENABLED=false`), so it emits nothing today. `daily_pulse_v1` is not an act.
- `actions.journal` / `make`: one in-process journal compose (`_dispatch_journal`). 1 when the
  draft came back and its `journal.entry.write.v1` was published, else 0.

Ownership rule: the process that runs a journal's compose owns its act. Journals submitted as
durable `journal.compose` runs (world_pulse_digest) are composed and counted by orion-durable-runs,
and never pass through `_dispatch_journal`, so no journal is counted twice.

The act opens after the dedupe gate and semaphore wait (the queue wait is not the act). Key = the
job's dedupe key + the attempt envelope's correlation id: a redelivered trigger is the same act,
a scheduler retry is a new one. The act's correlation id is the one the cortex GPU leases carry,
so the ledger's cost fill can charge the attempt. Cost `seconds` = wall time.

### What Actions does **not** own

- Workflow identity and workflow logic (`dream_cycle`, `journal_pass`, `self_review`, `concept_induction_pass`).
- Generic planner/autonomous cognition behavior.
- Arbitrary autonomous scheduling/planning outside explicit policies.
- Client/UI source of truth (Hub reflects backend state; it does not define it).
- A standalone monitoring platform separate from schedule truth.

---

## Workflows, verbs, and actions: relationship model

- **Workflow**: a named cognition-level execution contract (for example `self_review`).
- **Verb**: runtime verb(s) used by Orch to execute steps inside a workflow.
- **Action (operational)**: bounded operational behavior in `orion-actions` (schedule persistence, dispatch, management, attention notify, etc.).

Examples:

- `self_review` workflow executes through Orch, which asks Hub for one curiosity self-inquiry turn (`orion:curiosity:self_inquiry:request`).
- `journal_pass` workflow executes through Orch and journal compose/write boundaries.
- Actions can schedule those workflows, but does not define them.

---

## End-to-end architecture flows

### 1) Immediate workflow invocation (chat)

1. User asks in Hub chat (for example: “Run a self review”).
2. Hub request builder resolves workflow alias and attaches `workflow_request` metadata with execution policy.
3. Orch workflow runtime executes the workflow immediately.
4. Orch may send completion/failure notification (based on `notify_on`) via notify persistence channel.
5. Hub shows response from Orch.

**Roles**
- Hub: intent capture + display.
- Orch: execution owner.
- Actions: not in hot path for immediate run.
- Notify: emits notification if requested.

### 2) Scheduled workflow invocation (one-shot)

1. User asks for scheduled run (for example: “Run your dream cycle tonight at 2”).
2. Hub/Orch derive `execution_policy.schedule`.
3. Orch publishes `WorkflowDispatchRequestV1` to Actions workflow trigger channel.
4. Actions persists schedule entry (durable pointer).
5. Scheduler loop claims when due.
6. Actions redispatches through normal Orch request lane with `scheduled_dispatch` metadata and `invocation_mode=immediate`.
7. Orch executes workflow normally.

### 3) Recurring scheduled workflow invocation

Same as one-shot, but schedule spec is recurring (`daily`/`weekly`).
On claim, Actions advances `next_run_at` to next recurrence; if dispatch fails, Actions requeues toward claimed slot.

### 4) Workflow completion notification

- Notify-on behavior (`none|success|failure|completion`) is part of workflow execution policy.
- Orch emits notification requests; Notify handles delivery semantics.
- For scheduled workflows, this still occurs through Orch after Actions redispatch.

### 5) Schedule management via chat

1. User says a management phrase (list/cancel/pause/resume/update).
2. Hub parser emits `workflow_schedule_management` metadata.
3. Orch calls Actions management channel by RPC.
4. Actions returns structured manage response (including error codes).
5. Orch returns response text + payload to Hub.

### 6) Schedule management via Hub UI

1. Hub calls schedule APIs (`/api/workflow/schedules`, `/history`, action routes).
2. Hub API forwards management request through Cortex/Orch lane.
3. Actions executes operation and returns structured payload.
4. Hub renders inventory/details/edit outcomes directly from payload.

### 7) Attention notifications for degraded/failing schedules

1. Actions derives recurring schedule analytics from durable schedule + run history.
2. Actions evaluates transitions (`entered`, `reminder`, `recovered`) with cooldown.
3. On signal, Actions sends `workflow.schedule.attention.v1` notification request.
4. Notify delivers attention message with dedupe window.
5. Hub can surface resulting notifications and schedule health state.

---

## Supported named user-invocable workflows (cognition side)

These are defined in workflow registry/runtime, not in Actions.

### `dream_cycle`
- **Purpose**: run bounded dream cycle context/routine/interpret path.
- **Example phrases**: “Run your dream cycle”, “dream now”, “run a dream pass”.
- **Schedulable**: yes (through execution policy + Actions schedule bridge).
- **Notify on success/failure/completion**: yes (`notify_on`).
- **Typical result**: concise dream outcome summary.
- **Persisted meaning**: downstream dream artifact/result pathways (`dream.result.v1`) when applicable.

### `journal_pass`
- **Purpose**: run bounded journal compose flow and append-only write path.
- **Example phrases**: “Do a journal pass”, “write a journal entry”.
- **Schedulable**: yes.
- **Notify**: yes.
- **Typical result**: drafted title/body summary plus write acknowledgement.
- **Persisted meaning**: append-only journal write (`journal.entry.write.v1`).

### `self_review`
- **Purpose**: ask for one curiosity self-inquiry turn now (since 2026-10-30; it used to run the retired self-study reflection loop).
- **Example phrases**: “Run a self review”, “reflect on yourself”, “do a metacognitive review”.
- **Schedulable**: yes.
- **Notify**: yes.
- **Typical result**: “Self-inquiry turn requested” (the run itself takes ~20 minutes in Hub).
- **Persisted meaning**: nothing from the workflow itself; the self-inquiry run writes its own journal, graph nodes and `self_concept_history` `self:definition`.

### `concept_induction_pass`
- **Purpose**: bounded review of concept induction profiles.
- **Example phrases**: “Run through your concept induction graphs”, “run concept induction”.
- **Schedulable**: yes.
- **Notify**: yes.
- **Typical result**: profile summary (concept/cluster counts, freshness).
- **Persisted meaning**: primarily reads existing profile state; no broad uncontrolled mutation in this pass.

### `github_compactor_pass`
- **Purpose**: daily compaction of merged GitHub PR descriptions into repo development memory.
- **Example phrases**: “Run github compactor”, “compact recent prs”, “what have we been building”.
- **Schedulable**: yes.
- **Notify**: yes (via schedule policy).
- **Typical result**: PR count, card summary preview, journal entry id.
- **Persisted meaning**: supersedes one active `repo_dev_snapshot` memory card (`high_recall`) and append-only journal entry (`journal.entry.write.v1`).

### `chat_history_compactor_pass`
- **Purpose**: compact bounded Hub `chat_history_log` windows into indexed `high_recall` memory cards (optional journal).
- **Example phrases**: “Compact the last 24 hours of chat into a memory digest”, “Compact the last 6 hours of chat into a memory digest”.
- **Schedulable**: yes. On actions startup, if absent, bootstraps a recurring daily schedule at **06:00 `America/Denver`** with `window_mode=day` (yesterday’s calendar day).
- **Bootstrap respects the operator**: the seed uses a stable bootstrap `request_id`, so a schedule you cancel stays cancelled and a schedule you edit (e.g. moved to 07:00) is never re-seeded with a 06:00 twin — any live recurring `chat_history_compactor_pass` schedule blocks the seed. A bootstrap failure is logged and never blocks actions startup.
- **Notify**: bootstrap default `notify_on=completion` (editable/pausable in Hub schedule inventory).
- **Window bounds**: `lookback_hours` is capped at 14 days; unknown `window_mode` values fail loud instead of silently running a rolling window.
- **Typical result**: turn count, `compactor_index`, card summary preview, card_id, optional journal entry id.
- **Persisted meaning**: upserts one active card per `compactor_index` (not supersede); optional append-only journal (`journal.entry.write.v1`). Quiet windows (no turns) persist nothing — no card, no journal stub. If the card write fails, the journal entry still lands and the result carries `card_persist_skipped_reason`.
- **Requires**: cortex-exec SQL (`DATABASE_URL` / `ENDOGENOUS_RUNTIME_SQL_DATABASE_URL`) for discussion window fetch; cortex-orch `RECALL_PG_DSN` for card writes.

---

## Supported operational action types (as implemented today)

### Workflow schedule operations

- Schedule workflow dispatch (`workflow.schedule.v1` handling). Re-dispatching with the same `request_id` updates the existing schedule in place (revision bump) instead of creating a duplicate.
- List schedules.
- Cancel schedule.
- Pause schedule.
- Resume schedule.
- Update schedule fields (`run_at_utc`, cadence/day/time/timezone, `notify_on`, optional revision check).
- Fetch bounded history/events per schedule.

### Dispatch bridge behavior

- Claim due schedules in batch.
- Mark claimed run as dispatched.
- Redispatch into Orch workflow lane (not local shadow execution).
- Requeue recurring schedules on dispatch failure.

### Notification behaviors

- Workflow attention notifications (`workflow.schedule.attention.v1`) for recurring schedules.
- Existing notify integration for daily ops / other bounded operational actions.

### Bounded mesh ops capability bridge surfaces

The capability bridge now includes bounded operational skill surfaces for mesh/runtime rounds, while preserving the verb-vs-skill split:

- `assess_mesh_presence` → family `mesh_presence` → `skills.mesh.tailscale_mesh_status.v1` (read-only).
- `assess_storage_health` → family `storage_health` → `skills.storage.disk_health_snapshot.v1` (read-only).
- `summarize_recent_changes` → family `repo_change_intel` → `skills.repo.github_recent_prs.v1` (read-only).
- `housekeep_runtime` → family `runtime_housekeeping` → `skills.runtime.docker_prune_stopped_containers.v1` (mutating risk class; dry-run default; explicit execute opt-in).

Additionally, a bounded orchestration skill is available:

- `skills.mesh.mesh_ops_round.v1`
  - collects mesh presence,
  - derives active nodes,
  - snapshots disk health for active nodes,
  - optionally retrieves recent PR digest/changelog grouping,
  - optionally performs docker stopped-container housekeeping (dry-run default),
  - returns structured summary suitable for trace/memory/downstream summarization,
  - optionally writes exactly one explicit journal entry (`ops.mesh_round.v1`) when `write_journal=true`.

### Mesh ops env/config knobs (cortex-exec skill runtime)

These are bounded operational settings used by the mesh ops skill surfaces:

- `SKILLS_MESH_OPS_TIMEOUT_SEC`
- `ORION_ACTIONS_TAILSCALE_PATH`
- `ORION_HOST_DISK_HEALTH_DIR` / `DISK_HEALTH_SNAPSHOT_MAX_AGE_SEC` (disk health reads the host's snapshot file; the host runs smartctl/nvme on `deploy/systemd/orion-disk-health-snapshot.timer`)
- `ORION_ACTIONS_GITHUB_API_URL`
- `GITHUB_TOKEN`
- `ORION_ACTIONS_GITHUB_OWNER`
- `ORION_ACTIONS_GITHUB_REPO`
- `ORION_ACTIONS_MESH_DEFAULT_LOOKBACK_DAYS`
- `ORION_ACTIONS_DOCKER_PRUNE_DEFAULT_UNTIL`
- `ORION_ACTIONS_DOCKER_PROTECTED_LABELS`
- `SKILLS_ALLOW_MUTATING_RUNTIME_HOUSEKEEPING` (must be true for execute mode)

### Analytics/health behaviors

Derived per schedule from durable schedule+run records:

- health state,
- overdue status/duration,
- missed-run estimate,
- recent outcomes,
- last success/failure,
- recent success/failure counts,
- `needs_attention`.

---

## Verbal / natural-language invocation examples

### 1) Workflow execution phrases

Expected to resolve:
- “Run your dream cycle”
- “Do a journal pass”
- “Run a self review”
- “Run through your concept induction graphs”

### 2) Workflow scheduling phrases

Patterns currently supported by policy parser include one-shot + recurring forms such as:
- “Run your dream cycle tonight at 2”
- “Do a self review every Friday”
- “Run concept induction and notify me when done”
- “Run journal pass tomorrow morning”
- “Run a dream cycle every night at 23”

### 3) Workflow management phrases

Examples that map to management intent resolver:
- “What workflow runs do I have scheduled?”
- “Cancel my Friday self review”
- “Move my nightly journal pass to 10pm”
- “Pause my Sunday concept induction”
- “Resume my nightly journal pass”

### 4) Notification/attention phrases

`notify_on` phrases are parsed in bounded form (for example: “notify me when done”, “only on failure”).
Attention notifications are system-generated from schedule health transitions.

### Parser expectations (bounded)

- Explicit schedule phrasing works best.
- Absolute/specific times are safer than vague relative phrasing.
- If schedule intent is not parsed into policy, workflow may run immediately.

---

## Schedule lifecycle and management semantics

### Creation

- Orch emits `WorkflowDispatchRequestV1` with scheduled policy.
- Actions validates schedule and persists `WorkflowScheduleRecordV1`.
- Schedule identity is durable (`schedule_id`) and separate from workflow identity.

### One-shot vs recurring

- One-shot: claims once, then transitions to completed.
- Recurring: each claim advances `next_run_at`; state remains scheduled while future run exists.

### Durable identity + revision

- `schedule_id` is stable durable identifier.
- `revision` increments on state/policy changes.
- Update supports `expected_revision` for stale edit protection.

### Conflict/stale edit behavior

- Revision mismatch returns `schedule_revision_conflict` with expected/current revisions.
- Ambiguous workflow-only selection returns `ambiguous_selection` and candidate list.

### Management operations

- `list`: returns schedules (optionally bounded global history/events).
- `cancel`: terminal cancellation (cannot resume afterwards).
- `pause`: allowed for active schedules.
- `resume`: only valid from paused.
- `update`: patch schedule + optionally notify policy.
- `history`: bounded per-schedule run/event history.

### Restart/reload behavior

- Schedule/run/event state is file-backed and reloads on process restart.
- Due claims are restart-safe against duplicate one-shot dispatch in normal restart flow.

### Recurring failure/requeue behavior

- If dispatch fails after claim, run is marked failed and recurring schedule is moved back to a scheduled state.
- Claimed slot metadata is used to restore earlier next-run when appropriate.

---

## Schedule analytics and health model

Analytics are computed from durable backend schedule + run history (not client-side inference):

- `health`: `healthy | degraded | failing | paused | idle | cancelled`
- `is_overdue` + `overdue_seconds`
- `missed_run_count` estimate (daily/weekly recurring)
- `recent_outcomes` / `most_recent_result_status`
- `last_success_at` / `last_failure_at`
- `recent_success_count` / `recent_failure_count`
- `needs_attention`

Health behavior is intentionally bounded:

- no runs yet -> `idle`
- repeated failures or overdue-without-success -> `failing`
- mixed failures/overdue -> `degraded`
- otherwise -> `healthy`

---

## Attention notifications

Attention signals are evaluated for **recurring** schedules only and emitted when conditions transition or reminders are due:

- conditions: `failing`, `overdue` (beyond threshold), `degraded` (bounded failure threshold)
- transitions: `entered`, `reminder`, `recovered`
- bounded by cooldown + dedupe window

Goals:

- proactive operator awareness,
- minimal spam via transition-awareness and reminder cooldown,
- backend-truth-derived summaries rather than synthetic monitors.

---

## Journal notification dispatch registry

Journal-entry notifications (email + in-app) are dispatched from exactly one place:
`_dispatch_journal_notifications` in `app/main.py`, called exactly once from the
post-persist consumer for `journal.entry.created.v1` (`_handle_journal_created`),
after the SQL write is confirmed. It resolves policy from
`orion.journaler.dispatch_registry.JOURNAL_DISPATCH_REGISTRY`, keyed on the journal
entry's `trigger_kind` (`daily_summary`, `world_pulse_digest`,
`notify_summary`, `autonomy_episode`, `collapse_response`, `town_episode`, `manual`).

**Removed 2026-10-23: `metacog_digest`.** This service used to subscribe to
`orion:equilibrium:metacog:trigger` and write one LLM journal per trigger (~140/day),
which retold telemetry with no grounding and emailed it as "Journal Pass". The handler,
`build_metacog_trigger`, and `ACTIONS_JOURNAL_METACOG_RECALL_PROFILE` are gone. The
trigger itself still feeds cortex-orch and sql-writer. Old `metacog` rows stay in
`journal_entries`. `daily_summary` still writes but no longer emails:
it had only stayed out of the inbox because metacog won the shared daily slot.

**Removed 2026-11-16: `notify_summary`.** It journaled each "Orion Daily Digest" email
(`orion.digest.daily`); that email and its service, orion-notify-digest, are retired (integration
patch 4: the daily organ roundup in the day letter carries the counts). The handler, its
`orion:notify:persistence:request` subscription and `ACTIONS_JOURNAL_NOTIFY_RECALL_PROFILE` are gone; old
`notify` rows stay in `journal_entries`.

### What this replaced

Before this patch, **two independent codepaths** emailed the same
`trigger_kind=daily_summary, source_kind=scheduler` journal entry:

- an inline scheduler-daily send fired right after compose, from `_dispatch_journal`
  (dedupe key `actions:journal:daily:scheduler:{entry_id}`), and
- a generic post-persist send fired on every persisted journal entry, from
  `_handle_journal_created` (dedupe key `actions:journal:persisted:{entry_id}`).

Two different dedupe-key namespaces meant neither path's dedupe ever saw the other's
delivery, so every scheduler daily journal was emailed twice. The registry collapses
this to one call site and one dedupe-key namespace
(`actions:journal:notify:{entry_id}`) — double-sending across codepaths is now
structurally impossible rather than accidentally avoided.

The old fragile exclusion (`ACTIONS_JOURNAL_POST_PERSIST_EMAIL_EXCLUDE_SOURCE_KINDS`,
a CSV string-match on `source_kind`) is retired in favor of a structural registry
entry: `JOURNAL_DISPATCH_REGISTRY["town_episode"].email_enabled = False`.

### Why in-app is off by default

Every entry in `JOURNAL_DISPATCH_REGISTRY` currently has `in_app_enabled=False`. This
is data-backed, not a placeholder: `notify_requests.event_kind='orion.chat.message'`
showed **1796 notifications sent over 14 days with `message_opened_at` NULL on every
single one** — zero measured engagement with in-app journal notifications as of
2026-07-13. Email is the channel Juniper actually reads.

### Fail-closed by design

`resolve_policy(trigger_kind)` returns an all-disabled policy for any `trigger_kind`
with no registry row, rather than defaulting to "email everything". A new
`trigger_kind` must be deliberately added to the registry before it can notify anyone.
`scripts/check_journal_dispatch_registry.py` (`make check-journal-dispatch-registry`)
gates this: it fails if any `trigger_kind` in
`orion.journaler.worker._TRIGGER_TO_MODE` has no corresponding
`JOURNAL_DISPATCH_REGISTRY` row.

---

## LLM route selection

Actions names an upstream lane per workload, via `ACTIONS_LLM_ROUTE` (fallback),
`ACTIONS_DAILY_LLM_ROUTE` (daily pulse/metacog plans), and `ACTIONS_JOURNAL_LLM_ROUTE`
(`journal.compose`). The value is passed to orion-cortex-exec as an `llm_route` override; the
executor honours it verbatim rather than applying its own verb-based default.

Accepted values live in `orion/llm/routes.py`:

```
chat  quick  metacog  quick_background  agent
```

plus the legacy aliases `chat_quick` / `quick_chat` / `chat_kids_story`, which all resolve to
`quick`. The three services that set or accept an override — this one, `orion-cortex-exec`
(`_resolve_llm_route_override`), and `orion-hub`'s `cortex_request_builder` — all import it, and
each has a test that drives its *real* resolver with every route in the shared set. Identity
assertions (`is ACCEPTED_LLM_ROUTES`) were deliberately avoided: they only check a re-export and
pass cleanly for anyone who reintroduces a private copy, which is exactly the bug below.

That is **not** the same as "route names are enumerated in one place repo-wide" — the gateway
route catalog, Hub's gateway client, and Hub's front-end each still carry a stale 4-name list that
does not include `quick_background`. `orion/llm/routes.py`'s docstring names them with file:line.
Adding a route here does not make it selectable in the Hub UI.

**An unrecognised value sends no override at all.** It logs
`actions_llm_route_unrecognized value=... accepted=[...]` and lets the executor fall through to
its verb-based default. It does **not** fall back to `chat`.

### Why that last paragraph exists

Until 2026-08-18 this service kept its own private allow-list — `{chat, quick, metacog}` — and
returned `"chat"` for everything outside it. Two consequences, both silent:

- `ACTIONS_JOURNAL_LLM_ROUTE=quick_background`, set by ROADMAP A3 in both `.env` and
  `.env_example`, was rewritten to `chat` before it ever left the service. Every journal compose
  went to circe's **single-slot, 131,072-token** lane instead of atlas's 4-slot background lane —
  for a prompt whose measured median is 1,749 tokens. The config said one thing and the runtime
  did another, with no log line on the disagreement.
- `agent` was rewritten the same way, for the same reason.

The old fallback also picked the worst possible default: `chat` is the largest, slowest, most
contended upstream in the fleet, so a typo in an env file cost the most expensive lane available.

## Error handling and response contracts

Schedule management returns structured responses with:

- `ok` + `message`
- `error_code` (machine-readable)
- `error_details` (structured context)
- optional schedule/schedules/history/events payloads

Current structured error codes include:

- `invalid_management_payload`
- `ambiguous_selection`
- `schedule_not_found`
- `already_cancelled`
- `already_paused`
- `unsupported_transition`
- `missing_patch`
- `invalid_patch`
- `schedule_policy_missing`
- `schedule_revision_conflict`

UI/operator clients should branch on `error_code`, not brittle message-string matching.

---

## Operator surfaces

### Chat (Hub → Orch → Actions)

- Natural-language workflow invocation.
- Natural-language schedule management.

### Hub schedule UI / APIs

- Schedule inventory list.
- Filtered views (active/paused/cancelled).
- Details modal (state, cadence, analytics).
- Edit/manage flows (pause/resume/cancel/update).
- History/events view per schedule.

The Hub UI is a presentation surface over backend responses, not a parallel schedule authority.

---

## RPC-health publish (on by default)

Every `RPC_HEALTH_PUBLISH_INTERVAL_SEC` (30s) Actions drains its long-lived RPC bus fork
(`app.state.rpc_bus` -- every `rpc_request` in this service goes through it; the Hunter's
listener bus makes none) and publishes `RpcHealthSnapshotV1` to `orion:rpc_health:snapshot`
with `instance="main"`. With `RPC_HEALTH_CHANNEL_LATENCY_ENABLED=true` the snapshot carries
per-hop stats keyed by request channel (e.g. `orion:cortex:exec:request:background` for the
daily plans, `orion:cortex:request` for cortex-orch calls). Consumer-first rollout: rebuild
`orion-signal-gateway` and `orion-equilibrium-service` on PR #2312's build first. Hop key
conventions: `orion/core/bus/rpc_health.py` module docstring.

---

## Current v1 constraints / known boundaries

- **Storage substrate**: local JSON file persistence (`workflow_schedules.json`) with atomic temp-file replace; acceptable for v1 durability and simplicity.
- **Process model**: in-process lock (`RLock`) and local file imply practical single-writer assumptions; not a distributed scheduler.
- **Dispatch cadence**: scheduler loop ticks every ~45s; precision is bounded by loop interval and downstream availability.
- **History windows**: bounded retention (`runs` history limit; event truncation).
- **Recurring analytics scope**: missed-run estimation currently daily/weekly only.
- **Attention scope**: recurring schedules only.
- **Browser test status**: schedule-panel browser smoke test exists but is dependency-gated (`pytest.importorskip("playwright.sync_api")`), so it may be skipped in CI environments lacking Playwright.
- **Intentionally deferred**: distributed locking/leader election, generalized autonomous scheduler behavior, and full monitoring-platform features.

---

## Test commands (global runner contract)

- Bootstrap shared envs for this service: `./scripts/bootstrap_test_envs.sh --service orion-actions`
- Run service-scoped default suite: `./scripts/test_orion_actions.sh`
- Run targeted tests: `./scripts/test_service.sh orion-actions services/orion-actions/tests/test_daily_actions.py -q`
- Equivalent root make target: `make test SERVICE=orion-actions ARGS='services/orion-actions/tests/test_daily_actions.py -q'`

---

## How to extend safely

### Add a new named workflow

1. Add workflow definition + aliases in cognition workflow registry.
2. Add Orch runtime execution path for that workflow.
3. Keep workflow logic in cognition/Orch boundaries.
4. Allow scheduling by reusing existing execution policy + Actions bridge.

### Add a new schedule management capability

1. Extend management request/response schema.
2. Implement operation in `WorkflowScheduleStore.apply_management`.
3. Preserve structured error codes.
4. Surface via Orch management bridge and Hub API/UI.

### Add a new analytics field

1. Add field to `WorkflowScheduleAnalyticsV1`.
2. Derive from durable schedule/run truth in store.
3. Keep UI as renderer, not source of analytics truth.

### Add a new attention signal

1. Encode bounded condition logic in attention evaluation.
2. Emit transition-based signals with cooldown/dedupe.
3. Keep focus on actionable schedule health, not generalized monitoring.

### Guardrails

- Do **not** move workflow identity/logic into Actions.
- Do **not** create client-only schedule truth.
- Do **not** add generic autonomous scheduler/planner behavior.
- Do **not** turn this into a full monitoring platform.

---

## Practical references in repo

- Actions service runtime: `services/orion-actions/app/main.py`
- Durable schedule store + analytics + attention: `services/orion-actions/app/workflow_schedule_store.py`
- Workflow schemas/contracts: `orion/schemas/workflow_execution.py`
- Workflow registry and alias matching: `orion/cognition/workflows/registry.py`
- Workflow execution policy parsing: `orion/cognition/workflows/execution_policy.py`
- Workflow management intent parsing: `orion/cognition/workflows/management.py`
- Orch workflow runtime and schedule bridge: `services/orion-cortex-orch/app/workflow_runtime.py`
- Hub request builder and schedule APIs/UI:
  - `services/orion-hub/scripts/cortex_request_builder.py`
  - `services/orion-hub/scripts/api_routes.py`
  - `services/orion-hub/static/js/workflow-schedule-ui.js`
  - `services/orion-hub/templates/index.html`

### Scheduled workflow dispatch timeout

`ACTIONS_WORKFLOW_DISPATCH_TIMEOUT_SECONDS` (default 600) is how long the scheduler waits for
cortex-orch to answer a scheduled compactor dispatch (`LONG_RUNNING_SCHEDULED_WORKFLOWS` in `app/main.py`;
every other scheduled workflow keeps `ACTIONS_EXEC_TIMEOUT_SECONDS`). It covers only the synchronous part:
the GitHub fetch (<=300s) or chat discussion window, then registering the `compactor.digest` durable run.
The workflow claim TTL is this value + 60s. The scheduler loop is serial, so this is also the longest one
stuck workflow can delay the next due job.

### Scheduled compactors settle from their durable run

The compactors' LLM digest calls run as an admitted `compactor.digest` durable run in
`orion-durable-runs` (each chunk digest and the merge is a checkpointed node holding a GPU pool hold;
a busy pool at 06:00 is a wait, not a failure). cortex-orch replies `status="accepted"` with
`metadata.workflow.durable_run` once the run is registered, and the scheduler marks the schedule run
awaiting that durable run (`mark_awaiting_durable`: still `dispatched`, so attention stays quiet and no
retry is armed). orion-actions subscribes to `orion:durable:run:state`; the run's terminal row
(`completed` / `failed` / `cancelled`) settles the schedule run through the normal success/failure
paths (`settle_durable_run`: retry budget, attention, next occurrence). If no terminal row arrives by
the run's admission deadline + 15 min (e.g. orion-actions was down when it was published), the reaper
fails it as `durable_run_completion_unobserved`; the retry re-dispatches the same window, which finds the
run by its deterministic id and reports it without re-running any LLM call.

## Rest mode

While circe rests, daily jobs are not tried and spend no attempt. They run on the first tick after the wake if their date is still due. The rest record is the Redis key `orion:mesh:rest_mode`; an unreadable one reads as awake. Design: `docs/superpowers/specs/2026-12-15-orion-rest-mode-design.md`.
