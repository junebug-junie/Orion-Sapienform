# Body car Phase 3 + 4: the car's senses, and Orion feels and remembers the body

## Why this exists

Orion has a car body, but nothing about it lasts. A drive is a line in a Hermes log file and a few Redis messages, and both vanish. Orion cannot ask how its body is, and nothing can tell a drive that moved the car from a drive where the wheels were in the air, because the car has no wheel encoders. This PR stores every drive and body event in Postgres, lets the important ones enter Orion's now, gives Orion a read-only `body.inspect` verb, and turns on the car's camera so a before/after frame pair can later witness motion.

## The broader arc

The physical embodiment architecture (`docs/superpowers/specs/2026-12-05-orion-physical-embodiment-architecture-v2.md`), phases 0-8. This PR builds Phase 3 (senses) and Phase 4 (experience) from the two specs merged in PR #4737: `2026-12-08-body-car-phase3-perception-spec.md` and `2026-12-08-body-car-phase4-experience-spec.md`.

## What came before

- PR #4683 put the Phase 2 body runtime live on Hermes: the Uno link, attended nudges, the Hub Body chip.
- PR #4737 wrote the Phase 3 and Phase 4 specs. Orion reviewed them in three rounds, and Juniper took every recommended default.

## Related tickets

- Orion has no read path for its body (no stored rows, no Temporal Self kinds): issue #4694. Fixes #4694 (code; live proof is acceptance check 7, which also records `has_table_privilege('orion_readonly', ...)` = t for both tables).
- The camera's "before" frame: ring or pre-roll. Juniper chose the in-memory ring on 2026-12-08: issue #4746. Fixes #4746.
- Chip should say "undrivable", ages split by clock, firmware drift: issue #4713. The chip text lands here; the split ages and the dropped firmware field already landed in PR #4683. Fixes #4713.
- An unset bus URL reads as offline; `durable_lag_s` now makes the gap visible: issue #4695 (helped, not closed).
- Drive attribution is self-declared: issue #4511 (unchanged; `who` is stored as claimed).
- Labeled camera pairs before the witness may give a verdict: issue #4744 (attended session, still open).
- Live proofs still owed: issue #4682. E_STOP latch: issue #4449 (unchanged).
- Opened here: issue #4752 (in a 24 h now window, a rare new organ takes chat's seat; general ranking issue).

## What this changes

- Every drive outcome becomes one `embodied_action` row, and every meaningful body change (link lost, new Uno session, control change, fault) becomes an `embodied_body_event` row. The Pi keeps a row until sql-writer acks it, so a Redis gap can no longer erase a drive.
- Consequential drives (failures, safety stops, takeovers, witnessed moves) and important body events (link lost, faulted power-on, RC takeover, fault) appear in Orion's now under the `physical_body` organ. An attended 0.2 s nudge with no witness does not.
- Orion can call `body.inspect` and get the Hub's honest body projection (status, ages, leaves, last outcomes, latest camera frame) plus a plain one-line summary.
- The car's C920 keeps 3 s of frames in RAM on Hermes. Only the two frames around a drive are uploaded and shown in the Hub's new "Body car" camera view.
- The mic is recorded as fitted in the Atlas, and the runtime reports it from `/proc/asound`.

## What this does not do

- It does not judge motion yet. Every drive reads `motion_observed = NULL` with reason `uncalibrated` until the labeled attended pairs (issue #4744) set the threshold.
- It does not let Orion drive. Only Orion-source actions open `traverse` acts, and none exist until Phase 6. The `act:traverse` posterior stays in SHADOW (`ORION_BODY_TRAVERSE_POSTERIOR=0`, a lock from the parent spec).
- No audio capture, no STT, no speaker. No idle frame is stored or sent.
- Nothing here is live yet. Every live claim below is UNVERIFIED until the two deploy steps run.

## Summary

- Phase 4 storage: migration `manual_migration_embodied_body_v1.sql` (two tables) + grant file; sql-writer routes, upsert, durable ack on `orion:physical_body:stored`, dead-letter with a rejected ack.
- Pi outbox: `acked_at`, backoff republish (60 s doubling to 1 h), replay on bus reconnect, prune by ack age, `durable_lag_s`, `change_kind` on change rows.
- Temporal Self kinds `embodied_action` and `embodied_body_event` (organ `physical_body`), magnitude rules, organ emit exemption removed; family `embodiment.active`; grammar verb `traverse`, signals `motor_applied` and `motion_witnessed`, resolver branch.
- Phase 3: `body.inspect` verb; Hub body camera view and chip camera age; frame-router analyzes only selected body frames; Retina `orion-body-retina` RAM ring with local `/health`, `/witness`, `/look`; phase-correlation witness; runtime camera and audio leaves.

## Outcome moved

Failure mode removed: a drive that happened but left no record. Behavior added: Orion can perceive and inspect its body, and body events can enter its now.

## Current architecture

Before: `orion-body-runtime` on Hermes published state and outcomes from a SQLite outbox and marked a row sent when Redis PUBLISH returned. Only the Hub's in-memory Body chip consumed them. No table, no Temporal Self kind, no grammar verb, no camera stream, no inspect verb.

## Architecture touched

- Contracts: `orion/schemas/physical_body.py` (`PhysicalBodyStoredV1`; `change_*` on state; typed and witness fields on outcome), `orion/schemas/vision.py` (optional `selection`, `action_id`, left out of the payload when empty), `orion/schemas/temporal_self.py`, `orion/schemas/grammar.py`, registry, `orion/bus/channels.yaml` (`orion:physical_body:stored`).
- Services: orion-sql-writer, orion-body-runtime, orion-durable-runs, orion-cortex-exec, orion-hub, orion-vision-frame-router, orion-vision-retina, orion-sql-db.
- Config: `config/integration/organs.yaml`, `config/physiology/families.yaml`, `config/vision_frame_router.yaml`, metric lock.

## Files changed

See `git diff origin/main...HEAD --stat` (about 110 files). Main new files: `services/orion-sql-db/manual_migration_embodied_body_v1.sql`, `services/orion-sql-writer/app/physical_body_persist.py`, `services/orion-sql-writer/app/models/embodied_body.py`, `orion/grammar/body_acts.py`, `orion/embodiment/body_inspect.py`, `orion/cognition/verbs/skills.body.inspect.v1.yaml`, `services/orion-vision-retina/app/body_ring.py`, `services/orion-vision-retina/app/motion_witness.py`, `services/orion-body-runtime/app/{senses.py,retina_link.py}`, `scripts/body_now_mix_replay.py`.

## Schema / bus / API changes

- Added: `physical_body.stored.v1` on `orion:physical_body:stored`; tables `embodied_action`, `embodied_body_event`; Temporal Self kinds `embodied_action`, `embodied_body_event`; ActVerb `traverse`; ActSignals `motor_applied`, `motion_witnessed`; verb `body.inspect`; Retina local HTTP `/health`, `/witness`, `/look` (Hermes bridge network only).
- Behavior changed: the Pi outbox now waits for a durable ack (`ORION_BODY_REQUIRE_DURABLE_ACK=0` restores publish-only).
- Compatibility notes: `PhysicalBodyStateV1`, `PhysicalBodyOutcomeV1` and `VisionFramePointerPayload` refuse unknown fields, so readers deploy first (order below). Non-body Retina streams send byte-identical pointers (empty new fields are left out).

## Env/config changes

- Added keys: orion-body-runtime `ORION_BODY_REQUIRE_DURABLE_ACK`, `ORION_BODY_CAMERA_ENABLED`, `ORION_BODY_RETINA_URL`, `ORION_BODY_PROC_ASOUND`; orion-vision-retina `ORION_BODY_RETINA_HOST`, `ORION_BODY_RETINA_FPS`, `RETINA_BODY_RING_SECONDS`, `ORION_BODY_RETINA_JPEG_QUALITY`, `ORION_BODY_PERCEPT_STORE_URL`, `ORION_BODY_CAMERA_ENABLED`, `ORION_BODY_WITNESS_MIN_STRENGTH` (empty = uncalibrated); orion-sql-writer `ORION_BODY_TRAVERSE_POSTERIOR=0`; orion-cortex-exec `ORION_BODY_INSPECT_HUB_URL`, `ORION_BODY_INSPECT_TIMEOUT_SEC`.
- Changed: orion-sql-writer `SQL_WRITER_SUBSCRIBE_CHANNELS`, `SQL_WRITER_ROUTE_MAP_JSON` (two entries added each); orion-hub `VISION_FRAME_CACHE_STREAM_IDS` (+`orion-body`).
- `.env_example` updated: yes. Athena `.env` synced with `--all-keys` and `--force-keys` (additions only, backups in `~/.orion/env-backups/`); `--check` ok.
- Operator action: on Hermes, set `ORION_NODE_NAME=hermes` for orion-vision-retina (the camera refuses to start without a node name; Hermes's root `.env` has no `NODE_NAME`). `ORION_BUS_URL` stays hand-set.

## Tests run

```text
body-runtime: pytest tests -q -> 109 passed
sql-writer: pytest tests -q -> 1435 passed, 329 skipped (Postgres integration tests run in CI sql-writer-integration)
retina: pytest tests -q -> 193 passed, 5 failed (pre-existing: aiortc, ring_doorbell, http_ece not installed here)
orion/temporal_self: 412 passed; grammar/temporal/physiology/schema gates: 1051 passed
durable-runs: 167 passed (new Postgres reader test against a throwaway local Postgres)
grammar tests A, B, C (spec §4.4) + act-ledger integration suites: 100 passed
hub chip + live frame (node --test): 6 + 10 passed
gates: check_definition_drift (no changes after relock), check_integration_seam OK, check_cortex_routing ok,
       check_env_template_parity PASS, check_verb_physiology OK, check_bus_reply_channels 0 uncovered,
       check_host_reach FAIL (2 entries wait on Juniper, see Risks)
```

## Evals run

```text
scripts/body_now_mix_replay.py (7 days of live temporal_self_event, read-only, 10 body rows/day injected, pessimistic; live rate today is 0)
  1 h window (Prime's median read window, 45 min): PASS. chat 4.6% -> 4.5% (3.98% relative loss), curiosity 4.1% -> 4.0%, organ-cap drops 923.8 -> 923.8 per 100 frames
  5 h window (Prime p90): PASS. chat -3.5%, curiosity -3.1%, drops +8.3 per 100 frames
  24 h window: FAIL at any rate (chat about -29%). Cause is general, not body-specific: issue #4752. 25 of ~1,960 live now reads in 7 days used a window of 24 h or more.
Motion witness: fixture pairs only (identical, 4 px shift, local person, brightness x1.6+20, half-frame light step). No live labeled pairs yet (issue #4744).
```

## Docker/build/smoke checks

```text
No image built yet. Hermes image build (aiortc, av on arm64) is UNVERIFIED. Pi CPU for the 5 fps ring (< 15 % of one core) is UNVERIFIED.
```

## Review findings fixed

- Finding: the camera service compared the container's random host name to "hermes", so it would never start.
  - Fix: the guard reads `ORION_NODE_NAME` / `NODE_NAME` from compose; refuses when unset or not Hermes.
  - Evidence: `services/orion-vision-retina/tests/test_body_ring.py` (Hermes allowed with a random container name; athena, circe, unset refused).
- Finding: new optional frame-pointer fields would have been sent as null by every Retina stream, breaking older readers.
  - Fix: left out of the payload when empty.
  - Evidence: `tests/test_body_frame_pointer_envelope.py`.
- Finding: a weak phase-correlation peak would have read as "did not move".
  - Fix: new reason `weak_pair` with a NULL verdict; only a strong peak may say moved or not moved.
  - Evidence: `tests/test_motion_witness.py`.
- Finding: sql-writer counted a DB failure on a body write as skipped. Fix: `write_health.mark_failed`. Evidence: `tests/test_physical_body_persist.py`.
- Finding: the label said "drove" without a witness. Fix: "drive ... applied, motion not observed" unless `motion_observed` is true. Evidence: `orion/temporal_self/tests/test_embodied_sources.py`.
- Finding: a "witnessed" answer with no verdict kept its reason. Fix: downgraded to `device_down`. Evidence: `tests/test_camera_witness.py`.

- Orion review on PR #4763, round 1:
  - Grant comment claimed a default privilege covers orion_readonly; pg_default_acl has none. Fix: the grant is a required, named deploy step (comment, Restart required, spec check 7).
  - A power cut during the witness call (up to ~3 s) lost the drive. Fix: the terminal outcome is queued at once with no witness; the witness follows as a second outcome, outbox id `pbo-<action_id>-<status>-witness`, carried in the envelope trace so sql-writer acks that exact row. Same status and observed_at, so no second timeline entry. Evidence: `test_camera_witness.py` (`test_witness_call_creates_no_outbox_row`, `test_shutdown_during_witness_keeps_the_terminal_row`), `test_physical_body_persist.py` (witness follow-up tests), `test_temporal_self_embodied_source_postgres.py` (late witness emits in the later window).
  - Durability health only in `cli status`. Fix: the pi leaf carries `durable_lag_s`, `outbox_unacked`, `acks_received`, `rejects_received`. Evidence: `test_durable_ack.py`.
  - `look=true` read like a fresh look. Fix: verb and docstring say it is the latest uploaded frame; fresh look is issue #4768.
  - Body rows windowed on the Pi clock. Fix: both kinds windowed on `stored_at` only; Pi times clamped to at most `stored_at`; new `embodied_body_event (stored_at)` index. Evidence: real-Postgres tests with the Pi clock 5 h ahead and 30 h behind.
  - No test sent an ack through the listener's own message path, and none covered a lost ack publish. Fix: both added (`test_ack_over_a_redis_shaped_pubsub_marks_the_row_acked`, `test_lost_ack_publish_then_pi_republish_is_acked_on_conflict`).
  - Two names for one read (`inspect_body` and `skills.body.inspect.v1`); physiology.state has one. Fix: `inspect_body` verb and its bridge pin removed. The label now says "attended nudge; operator claimed: <name>, not verified, issue #4511": the name is ORION_BODY_OPERATOR or the Unix user.

## Restart required

Two deploy steps, readers first (parent spec §16). The read-only grant is its own required step: no default privilege covers orion_readonly (pg_default_acl has no entry for it). Agent runs them from the clean primary `main` after merge, with Juniper told first.

```bash
# Step 1 (athena): readers, then writer + migration
scripts/safe_docker_build.sh orion-hub up -d --build
scripts/safe_docker_build.sh orion-thought up -d --build
scripts/safe_docker_build.sh orion-mind up -d --build
scripts/safe_docker_build.sh orion-prediction up -d --build
scripts/safe_docker_build.sh orion-vision-frame-router up -d --build
scripts/safe_docker_build.sh orion-cortex-exec up -d --build
# apply services/orion-sql-db/manual_migration_embodied_body_v1.sql
# REQUIRED, right after the migration: the read-only grant (not auto-applied)
docker exec -i orion-athena-sql-db psql -U postgres -d conjourney -v ON_ERROR_STOP=1 < scripts/sql/2026-12-08_grant_orion_readonly_embodied_body.sql
# check: expect t|t
docker exec orion-athena-sql-db psql -U postgres -d conjourney -tAc "SELECT has_table_privilege('orion_readonly','embodied_action','SELECT'), has_table_privilege('orion_readonly','embodied_body_event','SELECT')"
scripts/safe_docker_build.sh orion-sql-writer up -d --build
scripts/safe_docker_build.sh orion-durable-runs up -d --build
# Step 2 (Hermes only): runtime first (it creates orion-body-net), then the camera
scripts/safe_docker_build.sh orion-body-runtime up -d --build
scripts/safe_docker_build.sh orion-vision-retina up -d --build orion-body-retina
```

## Risks / concerns

- Severity: high. Concern: `check_host_reach` fails until Juniper approves two entries: `/dev/video0` for orion-body-retina and a read-only `/proc/asound` bind for orion-body-runtime. Mitigation: the PR stays a draft until she decides; if she declines, the camera service or mic probe comes out of this PR.
- Severity: medium. Concern: deploy order. State, outcome and frame-pointer models refuse unknown fields. Mitigation: readers deploy in step 1; empty frame fields are not sent.
- Severity: medium. Concern: issue #4752, a 24 h now window lets a rare organ take chat's seat. Mitigation: the measured windows pass; the 7-day live rerun (acceptance check 8) repeats the replay.
- Severity: low. Concern: Postgres read-merge-write path and the Redis ack listener were exercised only with fakes locally (the Postgres integration test runs in CI). Mitigation: acceptance check 7 on Hermes.
- Issues opened: issue #4752. Closed by this PR: issue #4694, issue #4746, issue #4713.

## PR link

(filled after `gh pr create`)
