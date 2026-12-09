# Body car Phase 4 — Orion feels and remembers the body

- Date: 2026-12-08
- Status: design, for Juniper and Orion review. Changes memory and the act grammar, so it needs approval before implementation (CLAUDE.md "Proposal mode").
- Parent: `docs/superpowers/specs/2026-12-05-orion-physical-embodiment-architecture-v2.md` §11.2, §15, §16, §21 Phase 4. That spec's locked decisions stand. This doc turns them into one build.
- Depends on: Phase 2 (PR #4683, merged and live on Hermes 2026-12-08). Phase 3 camera witness (sibling spec `2026-12-08-body-car-phase3-perception-spec.md`) for the motion witness in §4.4.
- Tickets: issue #4694 (Orion read path), issue #4511 (drive attribution), issue #4695 (bus unset reads as offline).

## Arsonist summary

Today the car talks only to the Hub chip. Orion has no record that the car exists, moved, or failed. A drive is a line in a Hermes log file and a few messages on Redis pub/sub, and both vanish.

Phase 4 makes the body part of Orion's experience, in this order:

1. **Stored.** sql-writer stores every body outcome and every meaningful body event in Postgres. It answers the Pi with a durable ack. Only then does the Pi's outbox mark the row delivered. Redis loss can no longer erase a drive.
2. **Felt.** Temporal Self gets two source kinds, `embodied_action` and `embodied_body_event`, owned by a new organ entry `physical_body`. A drive or a takeover can now appear in Orion's now, in the day record and in arcs.
3. **Graded honestly.** The act grammar gets a motion verb (`traverse`) and a resolver-graded signal (`motor_applied`). Posterior learning on motion stays in SHADOW until an independent witness exists. The car has no wheel encoders, so "the Uno applied the output" is not "the car moved".

What we cut from the parent's Phase 4 list:
- **`embodied_episode` and `embodied_observation`.** There are no episodes or observations yet; they arrive with Phase 7 missions and Phase 3 frames that change belief. Shipping them now would be a keyword cathedral.
- **The exit's "one bounded Orion action".** Orion cannot request a drive until Phase 6 (Cortex command mode). Phase 4 proves the full record on an attended nudge and an RC drive, and proves the Orion-act path in tests only. The Orion-action half of the exit moves to the Phase 6 exit. This is decision D1 below.

## Current architecture

Facts from code, 2026-12-08 (main after PR #4683).

- **Producer.** `services/orion-body-runtime` on Hermes. It publishes `PhysicalBodyStateV1` on `orion:physical_body:state` and `PhysicalBodyOutcomeV1` on `orion:physical_body:outcome` from a SQLite outbox (`app/store.py`). A row is marked sent when Redis PUBLISH returns; there is no durable ack. Heartbeats can be dropped; outcomes and change events cannot.
- **Consumer.** Only `services/orion-hub/scripts/physical_body_presence.py` (in-memory cache, Body chip).
- **SQL.** No sql-writer route, model or table for `orion:physical_body:*`. Route registration is `SQL_WRITER_SUBSCRIBE_CHANNELS` + `DEFAULT_ROUTE_MAP` (`services/orion-sql-writer/app/settings.py:12,179`) + `MODEL_MAP` in `app/worker.py`. Precedent with a producer reply: town sim (commit c0da467cab, `orion:town:sim:stored`).
- **Migrations.** Flat `services/orion-sql-db/manual_migration_<name>_v<N>.sql` with `-- ORION-MIGRATION-REQUIRED-BY:` header. Post-pull auto-apply allows additive DDL only (`orion/sql_migration_drift.py:632`).
- **Temporal Self.** `TemporalSourceKind` literal at `orion/schemas/temporal_self.py:73`; adapters in `orion/temporal_self/sources.py` (`ADAPTERS` at :1530); SQL readers in `services/orion-durable-runs/app/temporal_self_sources.py`; labels in `orion/temporal_self/now.py:252`. Template to copy: `room_arrival` (PR #4627). New kinds are additive on a forbid model: deploy readers (orion-thought, orion-hub, orion-mind, orion-prediction) before durable-runs writes the first event (`temporal_self.py:135-138`).
- **Organ entry.** `config/integration/organs.yaml:308-319`: `physical_body` with `temporal_sources: []`, `reads_now: null`, both exempt "until Phase 4".
- **Grammar.** `ActVerb` (`orion/schemas/grammar.py:37`) has no motion verb. `ActSignal` (:82) has no motor signal. Posterior cell key `(act:<verb>, actor, signal, baseline_bin)` in `substrate_action_effect_posterior`. Resolver loop: `resolve_due_acts` (`orion/grammar/act_ledger.py:1269`) run by sql-writer. Producer catalog: `tests/test_grammar_event_producer_catalog.py` + `_provenance` (`orion/grammar/acts.py:122-135`).
- **Families.** `config/physiology/families.yaml`: no physical-body family. `aitown.session` is the only embodiment family (tier 2, interactive).
- **Live evidence available now.** Hermes drive log `/data/body_drive_log.jsonl` (2 rows on 2026-12-08: one completed nudge, one `gate:link_not_ready` refusal). Hub outcome ring showed accepted → applied → completed with `who/source/uno_session/seq` evidence refs (issue #4682 comments).

## Design

### 4.1 Two tables, one writer

Migration `manual_migration_embodied_body_v1.sql` (REQUIRED-BY: orion-sql-writer, orion-durable-runs). Additive only, ends with the house `GRANT SELECT ... TO orion_readonly` block so `dig body` and Orion's read-only tools can read it.

**`embodied_action`** — one row per action id, updated as outcomes arrive (the outcome stream is accepted → applied → completed/failed/…; the row keeps the terminal one plus the timeline).

| column | meaning |
|---|---|
| action_id (PK) | Pi action id (`attended-…` today, Cortex-issued in Phase 6) |
| body_id, node | `hermes-car`, `hermes` |
| source | `attended_operator` / `rc` / `orion` |
| who | claimed operator (issue #4511: self-declared, not authenticated) |
| correlation_id | from the request |
| requested | jsonb: left, right, ttl_ms |
| applied | jsonb: what the Uno acked |
| status, reason | terminal `OutcomeStatus` + reason (e.g. `COMPLETED_NO_ENCODERS_REASON`) |
| motion_observed | bool NULL. NULL = no witness. Only a witness sets it (§4.4). Never derived from status. A missing or doubtful pair is NULL, never false. |
| witness_reason | `witnessed` / `policy_off` / `device_down` / `late_pair` / `gate_refused` (Phase 3 spec §3.3). Says why `motion_observed` is NULL, so a sleeping camera never reads as broken. |
| timeline | jsonb array of {status, reason, observed_at} |
| uno_session, seq, cmd_id | firmware identity of the command |
| started_at, ended_at | Pi clock (observed_at) |
| received_at, stored_at | Athena clock |
| evidence_refs | text[] |

**`embodied_body_event`** — append-only, one row per *change* event that matters to lived context. Written from `orion:physical_body:state` only when the runtime marks the state a change event (the non-droppable outbox rows; heartbeats are never stored). Kinds, derived on the Pi from the signature diff already computed in `app/body_state.py`:

- `link_lost` / `link_restored` (serial unreachable ↔ observed)
- `session_opened` (new Uno session; carries `fw`, `session_open_fault`, `boot_reset`)
- `control_changed` (SAFE_IDLE ↔ HUB_MANUAL ↔ RC_CONTROL ↔ E_STOP)
- `fault` (Uno fault bits non-zero)

Columns: event_id (PK, the outbox event id), body_id, kind, from_value, to_value, detail jsonb, observed_at, received_at, stored_at.

Volume check from the live runtime: change events are a few per minute while driving and near zero idle. No time-series table is needed. Heartbeats stay Redis-only.

### 4.2 Durable ack and outbox

The Postgres commit is the real durability. The Pi's ack state only decides when to stop republishing and when a row may be pruned. It is also the source of the `durable_lag` number. Correctness never depends on the Pi seeing an ack, because every insert is idempotent.

1. sql-writer subscribes to both body channels. Route kinds:
   - `physical_body.outcome.v1` → `EmbodiedAction`. Upsert by action_id. A timeline entry is appended once per (status, observed_at), so a replay adds nothing.
   - `physical_body.state.v1` with `change_kind` set → `EmbodiedBodyEvent`. Insert on conflict do nothing.
2. After commit, sql-writer publishes `PhysicalBodyStoredV1 {event_ids, stored_at}` on new channel `orion:physical_body:stored` (town sim precedent). **It also acks on conflict.** A republished row that already exists gets a fresh ack. So the Pi can always learn a row was stored by sending it again.
3. The outbox gets a new column `acked_at`. Today `sent_at` means "Redis PUBLISH returned" (`services/orion-body-runtime/app/store.py:129`), and `prune` deletes by `sent_at` age (`store.py:137-140`). After this change:
   - A non-droppable row is **done** only when `acked_at` is set. `prune` deletes by `acked_at` age (24 h). A row without an ack is never pruned by age, so it cannot vanish before its ack lands.
   - A row with `sent_at` set and no `acked_at` is republished with backoff: 60 s, then doubling, capped at 1 h. It does not republish forever at a fast rate. `sent_at` is updated on each send, and `attempts` counts them.
   - **Reconciliation after a gap:** when the runtime regains Redis (bus reconnect) it republishes every unacked row once, at once. sql-writer re-acks the ones it already has (step 2). A missed ack therefore heals in one round trip, not 60 s per row.
   - Unacked rows count against the existing outbox bound (`OUTBOX_MAX_UNSENT`, overflow order: heartbeats, then states, outcomes last). The outbox cannot grow without limit.
4. An unparseable or unknown-kind payload is dead-lettered with a stored ack carrying `rejected: <reason>`, so the Pi stops retrying and the reject is visible (parent §16, "never a silent row").
5. `app.cli status` shows `durable_lag`: the age of the oldest unacked row. With an empty bus URL the lag grows, which makes issue #4695's "unconfigured" visible.

### 4.3 Temporal Self: two kinds, one organ

New `TemporalSourceKind` values, owned by `physical_body`:

- **`embodied_action`** — one item per *consequential* terminal action row. **A completed drive with no witness (`motion_observed` NULL) gets no temporal_self_event.** It is the Uno echoing a command, not something that happened to Orion. Its row stays in `embodied_action`, readable by `dig body` and SQL. Consequential means one of these: failed, timeout, stopped_by_safety, interrupted_manual_takeover, a gate refusal that blocked an Orion-source action, or any drive with `motion_observed` set (true or false; false is a stuck-wheel surprise, and it is only set from a valid pair: `witness_reason=witnessed`). So Orion feels a fault, a takeover or a witnessed move, and does not feel each attended 0.2 s nudge. Label: "drive 0.2 s at 40/40 — applied, motion not observed (attended nudge; operator claimed: hermes, not verified, issue #4511)". The operator clause goes last (PR #4797 review): the now cuts a long label at 200 characters, and the cut must take the unverified claim, never the witness words. The operator name is what the nudge script sent (ORION_BODY_OPERATOR, else the Unix user); nothing verifies it. The label states the witness state; it never says "moved" when `motion_observed` is NULL.
- **`embodied_body_event`** — kinds `link_lost`, `session_opened` with a fault, `control_changed` to RC or E_STOP, `fault`. A clean `session_opened` gets no temporal_self_event. (`link_restored` was here too; since PR #4797 it is now-worthy, so a felt `link_lost` has a recovery entry, label "car link to the motor board restored after <down_s> s". It has no magnitude.) They stay as `embodied_body_event` rows, readable by SQL and `dig body`. (The first draft said "day record only". Temporal Self has no day-only path: every temporal_self_event can enter the now.)

Registrations (parent §15.1 locked list, trimmed to these two kinds):
- `embodied_action` → `CONTEXT_KINDS`.
- `embodied_body_event` → `CONTEXT_KINDS` and `_DAY_CONTEXT_KINDS`.

Salience. In `orion/temporal_self/now.py` (header lines 6-12; `salience_of` at :226), salience is a row's place in its own kind's 30-day magnitude history. It is `None` under 20 past events. It orders rows only *inside* one kind. It is not a weight against other organs. So a salience rule cannot keep a row out of the now. The filter above does that. The magnitude rules only rank body rows against each other:
- `embodied_action: action_outcome_magnitude`: safety stop or takeover 3, failure or timeout 2, witnessed motion 1.
- `embodied_body_event: body_event_magnitude`: fault or E_STOP 3, RC takeover 2, link_lost 1.

Both are new entries in `MAGNITUDE_RULES`. At the real event rate, both kinds will sit under 20 past events for weeks, so salience reads `None` and rows order newest first. That is expected, not a bug.

Organ entry change (`config/integration/organs.yaml`):
- `temporal_sources: [embodied_action, embodied_body_event]`, `exempt_emit` removed.
- `reads_now` stays exempt in Phase 4, with the exemption text updated: the Cortex-side reader `orion/embodiment/physical_now.py` ships in Phase 6, when Cortex first opens a physical goal. The Pi never reads the now (parent §16).
- `channels` adds `orion:physical_body:stored`.

**Deploy order (parent §16, locked):** readers first. One PR, two deploy steps: (1) Athena readers + migration + sql-writer + durable-runs adapters; (2) only then the runtime change that emits `change_kind` and waits for acks. Until step 2, sql-writer stores outcomes (they already flow) but no state change events.

**Now-mix gate (parent §16, locked bar):** offline replay of ≥7 days (or ≥1000) stored now-build frames with `physical_body` candidates injected at the observed rate. Fail if hub/chat or curiosity organs lose >15 % relative seated share, or `dropped_by_organ_cap` rises >10 per 100 frames. Realistic rate is tiny (a few attended drives a day, and only consequential ones emit), so this is expected to pass. The gate exists so a future autonomy rate cannot silently crowd the now.

Replay inputs: no table stores built nows (checked 2026-12-08: `python3 scripts/orion_sql_read.py "SELECT table_name FROM information_schema.tables WHERE table_name ILIKE '%now%' AND table_schema='public'"` returns only `self_knowledge_items`). So the replay rebuilds nows from `temporal_self_event` at hourly instants over the last 7 days, with `build_now`, before and after adding the injected body rows.

**After go-live (not only offline):**
- Crowding is bounded by construction. `build_now` gives at most 2 of 12 items to one organ, and seats every organ once before any gets a second (`orion/temporal_self/now.py:479`, `max_per_organ`). `physical_body` can take at most 2 seats, whatever its rate.
- The same replay script runs on live rows 7 days after step 2 goes live. If it fails the same bar, the two kinds are removed from `organs.yaml` (rows stay), which is the rollback below. This is acceptance check 8.
- `GET /temporal-self/now` already returns `dropped_by_organ_cap` and `dropped_by_total_cap` per build. A permanent monitor on them is not part of this PR; the 7-day live rerun is the check.

### 4.4 Grammar: verb, signal, witness

Vocabulary extension (the review the parent spec requires):

- **ActVerb `traverse`.** Physical movement of the body. Separate posterior cell `act:traverse`, so motion never pools with `make`/`maintain`.
- **ActSignal `motor_applied`.** Resolver-graded: sql-writer's resolver reads `embodied_action` for the act's key (= action_id) and scores 1 when status is `completed` with `applied` matching the request, 0 on a gate refusal or failure, and `not_graded` (censored) on `stopped_by_safety`, `interrupted_manual_takeover`, link loss or no row by the horizon. Power loss never writes a false zero (parent §11.2 locked).
- **ActSignal `motion_witnessed`.** Resolver-graded from `embodied_action.motion_observed`. Only set by a witness that is independent of the motor command path. The first witness is the Phase 3 body camera: a before/after frame pair around the action (sibling spec §3.3). Until that witness is live, `motion_observed` stays NULL and this signal is never graded.

Who opens acts: only Orion-initiated actions (source `orion`, Phase 6) open grammar acts, under actor `orion-body-runtime` with key = action_id (parent §11.2 locked). Attended and RC drives are Juniper's acts, not Orion's: they become `embodied_action` experience rows and never touch Orion's posteriors. So in Phase 4 the grammar path is built and tested with simulated Orion-source actions, and stays dark live until Phase 6.

SHADOW rule: `act:traverse` posterior writes stay off (flag `ORION_BODY_TRAVERSE_POSTERIOR=0` in sql-writer) until (a) a measured horizon basis exists (median open→resolver-close over ≥20 Orion-issued drives, with n and date, house `JUNIPER_REPLY_BASIS` pattern) and (b) `motion_witnessed` is live. Acts still open and close; only learning waits. This is the one flag shipped off, by the parent spec's lock, not by choice.

Workspace binding: `orion-body-runtime → world:body` added to `ACT_ANSWERS_WORKSPACE_REFS` (parent §11.2 locked; the exact id is open decision #9, provisional `world:body`).

Producer catalog: `orion-body-runtime` branch in `_provenance` and `producer_services` under `orion:grammar:event`.

**What ships in Phase 4, and how it is tested.** The verb `traverse`, the signals `motor_applied` and `motion_witnessed`, the provenance branch, the catalog entry and the workspace map entry all ship in the Phase 4 PR. Live they stay dark until Phase 6, because only Orion-source actions open acts and none exist yet. The grading path is tested end to end now, not left to Phase 6:
- Test A: build and open a `traverse` act (actor `orion-body-runtime`, key = action_id) through `act_opened_event` → `open_act`. Write an `embodied_action` row. Run `resolve_due_acts`. Assert the act closes with `motor_applied` = 1 for completed with matching applied values, 0 for a gate refusal, and `not_graded` for stopped_by_safety, takeover and "no row by the horizon".
- Test B: with `ORION_BODY_TRAVERSE_POSTERIOR=0`, the `act:traverse` row in `substrate_action_effect_posterior` is untouched. With it at 1, the cell updates for graded closes only, never for `not_graded`.
- Test C: the producer catalog test finds the `orion-body-runtime` provenance call.

### 4.5 Family

`config/physiology/families.yaml`: `embodiment.active` (one family per act actor). The parent spec says `tier: 1` with an explicit priority that Juniper signs off: decision D2.

## Proposal-mode block

- **Capability that changes:** Orion can remember and be shown its car's drives, faults and takeovers; motion becomes a typed act that can later be learned from.
- **Data touched:** two new Postgres tables (no images, no audio), Temporal Self events, grammar act rows (Phase 6 live). Drive attribution is a self-declared operator name.
- **Privacy boundary:** none between Juniper and Orion (standing rule). Tables are readable by `orion_readonly`.
- **Trace that proves it worked:** an attended nudge produces an `embodied_action` row, a `:stored` ack the Pi logs, a `durable` outbox row, and a `temporal_self_event` row of kind `embodied_action` that appears in `GET /temporal-self/now` under `physical_body`.
- **Dangerous failure:** the now fills with body noise and crowds out chat/curiosity (guarded by the now-mix gate and by keeping link_restored/clean session out of the now); motion graded as success without a witness (guarded by SHADOW + `motion_observed` NULL default); the Pi blocks on Athena (it never does — acks only move outbox state, the control loop never waits).
- **Disable / roll back:** remove the two kinds from `organs.yaml` + adapters (events stop surfacing; rows stay); sql-writer route removal stops storage; the Pi falls back to publish-only marking with `ORION_BODY_REQUIRE_DURABLE_ACK=0`. Tables are additive; a rollback migration drops them only with Juniper's approval.

## Metric gate (new signals)

- **`motor_applied`.** Provenance: Uno `ack m` + telemetry `mode` (firmware `orion_body_proto.h` `handle_line`/`telemetry`), carried in `PhysicalBodyOutcomeV1.applied_*`. Independence: it is the command path echoing itself, so it is NOT evidence of motion and is never named as such. Theory anchor: closed-loop command acknowledgement (the actuator confirms the setpoint it latched). Live sanity: 2026-12-08 live nudge produced accepted → applied → completed with applied [40, 40]; a refused nudge produced `rejected gate:link_not_ready`. Both values occur, so it is not degenerate. Reversible: a signal value + resolver branch.
- **`motion_witnessed`.** Defined here, gated on the sibling spec's witness passing its own gate. Not wired until then.

## Missing questions

**Decided by Juniper 2026-12-08: take the recommended defaults for D1 and D2.** D1: the Orion-action half of the exit moves to Phase 6. D2: `embodiment.active` priority is `interactive`.

- **D1.** Move "one bounded Orion action reconstructed from SQL" from the Phase 4 exit to the Phase 6 exit? Recommendation: yes. Orion cannot request motion before Phase 6, and faking an Orion-source action to pass an exit would be empty-shell cognition.
- **D2.** `embodiment.active` priority. Recommendation: `interactive` (same as `aitown.session`), because every Phase 4–6 drive is attended. Revisit at Phase 8 autonomy.
- **D3 (Orion).** Should a clean `session_opened` (car powered on) reach the now? Recommendation: no, day record only; a power-on with a fault does reach the now.
- Open decision #9 (attention target id `world:body`) stays provisional.

## Files likely to touch

- `services/orion-sql-db/manual_migration_embodied_body_v1.sql` (+ rollback)
- `services/orion-sql-writer/app/{settings.py,worker.py,models/embodied_body.py,models/__init__.py}`, `.env_example`
- `orion/schemas/physical_body.py` (`PhysicalBodyStoredV1`, `change_kind` on state), `orion/schemas/registry.py`, `orion/bus/channels.yaml`
- `services/orion-body-runtime/app/{store.py,runtime.py,body_state.py,bus.py}` (ack subscribe, durable state, change kinds)
- `orion/schemas/temporal_self.py`, `orion/temporal_self/{sources.py,now.py}`, `services/orion-durable-runs/app/temporal_self_sources.py`, the context/day kind sets
- `orion/schemas/grammar.py`, `orion/grammar/{acts.py,act_ledger.py}`, `tests/test_grammar_event_producer_catalog.py`
- `config/integration/organs.yaml`, `config/physiology/families.yaml`, `config/metrics/metric_definitions.lock.json`
- Tests in each service + a now-mix replay script under `scripts/`

## Non-goals

- `embodied_episode` / `embodied_observation` kinds (Phase 7 / Phase 3 follow-on).
- Cortex physical goals, `physical_now.py`, Orion-issued motion (Phase 6).
- Posterior learning on motion (SHADOW until witness + horizon basis).
- RC_TEACH demonstrations (Phase 5). RC drives are stored as `control_changed` events only; their wheel commands never reach the Pi.
- Storing heartbeats or any image/audio bytes in Postgres.

## Acceptance checks

1. Unit: sql-writer stores an outcome stream idempotently (replay the same 3 messages twice → one row, 3 timeline entries); state with `change_kind` → one event row; heartbeat → no row; unknown kind → dead-letter + rejected ack.
2. Unit: runtime marks a row durable only on ack; republishes after 60 s without ack; never blocks the control loop (sim test with the ack channel silent).
3. Unit: adapters produce one `temporal_self_event` per terminal action and per now-worthy body event; label says "motion not observed" when `motion_observed` is NULL.
4. Unit: tests A-C in §4.4 (open → resolve → close a simulated traverse act; SHADOW on/off posterior behavior; catalog).
4b. Unit: a completed unwitnessed drive and a clean session_opened produce no temporal_self_event; their SQL rows exist.
4c. Unit: outbox — no ack → backoff republish (60 s, doubling, 1 h cap), never pruned; ack on conflict marks done; reconnect republishes all unacked rows once.
5. Gates: `check_integration_seam` passes with `exempt_emit` removed; producer catalog test; migration auto-apply check; definition drift.
6. Now-mix replay passes the locked bar, numbers recorded in the PR.
7. Live (attended): one nudge and one RC takeover produce rows in both tables, a `:stored` ack in the Hermes log, durable outbox rows, and `embodied_*` items visible in `GET /temporal-self/now` under `physical_body`. Plus a USB unplug → `link_lost` row and a day-record entry. Record `has_table_privilege('orion_readonly','embodied_action','SELECT')` and `has_table_privilege('orion_readonly','embodied_body_event','SELECT')`, both `t` after the grant file (`scripts/sql/2026-12-08_grant_orion_readonly_embodied_body.sql`, a required deploy step).
8. Live, 7 days after step 2: the now-mix replay on live rows passes the same bar (§4.3).

## Recommended next patch

One implementation PR, two deploy steps (Athena readers + writer first, then Hermes runtime). Start with the migration and sql-writer route, since everything else reads those rows.
