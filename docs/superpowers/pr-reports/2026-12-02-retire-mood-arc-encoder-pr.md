## Summary

- Retires the live mood-arc anomaly encoder completely (kill means kill): the scorer, its bus channel, every consumer, and the field-channel corpus writer that only fed it.
- Why: the v4 scorer marked 100% of windows anomalous every day since at least 2026-11-18 (about 1,440 rows a day), and the brain frame still read it, so Orion was told "something is off" around the clock (#4310). It never had a theory of what it measures: valence was removed 07-17 and nothing replaced it. Its inputs are dead or pinned (availability, prediction_error, failure_pressure, execution_friction 100% zero; staleness, turn_incompletion ~100% at 3e-323). Family A's joint surprise already holds the "something is off" job.
- Juniper approved 2026-12-02, reversing the 11-11 "keep and retrain" call on #3582.

Fixes #4310. Closes #3582.

## Outcome moved

Before: an always-on "anomalous" signal reached the brain frame and the Hub; a 190 MB corpus file rotated every ~3 days for a model nobody would retrain. After: no producer, no channel, no reader. The table `field_channel_anomaly_score` and its rows stay as the baseline any successor must beat.

## Current architecture

orion-field-digester scored a windowed reconstruction-error encoder (`app/anomaly_scorer.py`) every 60 s, published on `orion:field_channel:anomaly_score`, read by orion-substrate-runtime (brain frame `field_anomaly` region), orion-equilibrium-service (telemetry_anomaly metacog trigger, already off per #3201), orion-sql-writer (table), and orion-hub (Mood Arc Status tab, Self-brain panel).

## Architecture touched

field-digester, substrate-runtime, equilibrium, sql-writer, hub; `orion/bus/channels.yaml`, `orion/schemas/registry.py`, `orion/schemas/brain_frame.py`, `orion/inner_state_registry.py`, metric lineage and lock.

## Files changed

- field-digester: deleted `app/anomaly_scorer.py`, `app/anomaly_bus_publish.py`, worker loop, `/health` anomaly block, corpus sink wiring, settings/compose/`.env_example` keys, `/mnt/telemetry` mount.
- substrate-runtime: anomaly listener and `field_anomaly` brain-frame region removed.
- hub: Mood Arc Status tab (route, page, field-digester client) removed; Self-brain shows 4 regions.
- equilibrium: telemetry_anomaly trigger, episode state, subscription and keys removed; `orion/metacog/anomaly_episode.py`, replay script, eval and its CI workflow deleted.
- sql-writer: subscription, route and model removed; `.env_example` subscribe list and route map updated.
- Contracts: channel, schema `FieldChannelAnomalyScoreV1` and its registration, inner-state signals `field_channel_anomaly_score.v1` and `field_channel_corpus.v1` (no producer left); metric lock regenerated (`check_definition_drift.py --update`, 9 removals).
- Docs: `orion/mood_arc/docs/DESIGN.md` "Retired 2026-12-02" with the evidence; five service READMEs; PE suite spec retire step 5 marked done.

## Schema / bus / API changes

- Removed: channel `orion:field_channel:anomaly_score`; schema `FieldChannelAnomalyScoreV1`; brain-frame field `field_anomaly`; Hub mood-arc status route; digester `/health` `field_channel_anomaly`.
- Kept: trigger kind `telemetry_anomaly` (stored metacog_trigger rows use it; mapper kept, test checks a stored row shape). Table `field_channel_anomaly_score` (no DROP). `orion/mood_arc/fit_encoder.py` (family_a imports `block_purged_temporal_split`).
- Compatibility: no bus consumer validates brain frames; stored frames are plain dicts kept 24 h; the Self tab skips unknown keys.

## Env/config changes

- Removed keys: field-digester `FIELD_CHANNEL_ANOMALY_*` (5), `CHANNEL_FIELD_CHANNEL_ANOMALY_SCORE`, `FIELD_CHANNEL_CORPUS_PATH`, `CORPUS_SINK_MAX_BYTES`, `CORPUS_SINK_ROTATED_KEEP`; substrate-runtime `FIELD_CHANNEL_ANOMALY_SCORE_CHANNEL`; equilibrium `CHANNEL_FIELD_CHANNEL_ANOMALY_SCORE` and 11 `EQUILIBRIUM_METACOG_TELEMETRY_ANOMALY_*`; hub `FIELD_DIGESTER_BASE_URL`, `FIELD_DIGESTER_CLIENT_TIMEOUT_SEC`.
- Changed: sql-writer `SQL_WRITER_SUBSCRIBE_CHANNELS`, `SQL_WRITER_ROUTE_MAP_JSON` (anomaly entries dropped).
- `.env_example` updated: yes.
- local `.env` synced: `--force-keys SQL_WRITER_ROUTE_MAP_JSON,SQL_WRITER_SUBSCRIBE_CHANNELS orion-sql-writer` (backup `~/.orion/env-backups/orion-sql-writer.env.20261202T233707Z`). The live subscribe list also dropped `orion:gpu_pool:event`, which the template already omits (sql-writer reads the durable stream, #3920). `--check`: ok for this HEAD.
- Removed keys left in live `.env` files are read by nothing.

## Tests run

```text
field-digester 269 passed; equilibrium 243 passed; sql-writer 1392 passed; hub node tests pass;
orion/mood_arc and orion/metacog pass.
Same failures as main (pre-existing, not from this branch): root test_metric_lineage (2),
test_metacog_prompt_phase_contract (2); substrate-runtime 17 + 1 collection error; hub 4 failures + 4 errors.
Static gates (bus channels, schema registry, env parity, metric lock, integration seam, contract docs): pass.
Full-repo search for every removed symbol, key and channel: only history prose, dated notes, lock changelog, old fixtures.
```

## Evals run

```text
Deleted the telemetry-anomaly episode replay eval with the code it measured. No new eval: this removes a signal.
Live evidence for the retirement (read-only):
  select date_trunc('day', created_at), encoder_version, count(*), avg(anomalous::int)
  from field_channel_anomaly_score where created_at > now()-interval '14 days' group by 1,2
  -> v4, ~1,440/day, 1.000 every day 11-18..12-02
```

## Docker/build/smoke checks

```text
Not built yet. Deploy after merge.
```

## Review findings fixed

- Finding: sql-writer `.env_example` still subscribed to the removed channel; live route map drifted from the template.
  - Fix: removed it from the subscribe list; forced both keys in the live `.env` with backup.
  - Evidence: `sync_local_env_from_example.py --check` ok for this HEAD.
- Finding (Orion r1): `field_channel_corpus.v1` stayed registered as a per-tick signal with no writer; three docstrings still said the scorer runs.
  - Fix: registry entry and lock entry removed; dated RETIRED notes in `orion/schemas/telemetry/mood_arc.py`, `orion/schemas/field_state.py`, `orion/mood_arc/fit_encoder.py`.
  - Evidence: `check_definition_drift.py`: no definition changes after update.
- Rest of the review (dangling readers, health consumers, compose mounts, CI paths, stored trigger rows): no findings.

## Restart required

```bash
# after merge, from clean primary main. Hub first, so the dead Mood Arc tab goes before its endpoint
# (either order is safe: old and new Self-brain code select regions by dimension and skip unknown ones):
scripts/safe_docker_build.sh orion-hub up -d --build
scripts/safe_docker_build.sh orion-field-digester up -d --build
scripts/safe_docker_build.sh orion-substrate-runtime up -d --build
scripts/safe_docker_build.sh orion-equilibrium-service up -d --build
scripts/safe_docker_build.sh orion-sql-writer up -d --build
```

Acceptance after deploy:
- `field_channel_anomaly_score`: no rows newer than the digester restart.
- Brain frames (`substrate_brain_frame_log`, bus `orion:substrate:brain_frame`) carry no `field_anomaly` region; Hub Self tab renders.
- The successor's calm shape (issue #4372): `node:prediction.body_joint` / `.room_joint` all-writes distribution from `substrate_node_prediction_error_history`. Attention frames cannot show it: internal candidates are eligible only in band high or unusual (`orion/attention/world_first.py:184`).
- Checks 1, 2 and the successor shape read tables `orion_readonly` cannot read yet (issue #4333); the deploying session posts their query output on this PR.
- `gpu_pool_events` `max(created_at)` keeps advancing after the sql-writer restart, and `orion:stream:gpu_pool:event:dlq` stays empty (the live subscribe list lost `orion:gpu_pool:event`; sql-writer reads the durable stream, #3920).

## Risks / concerns

- Severity: low. A stale consumer could log once about a missing channel; nothing parses a removed payload.
- `orion/field/action_warrant.py` has no live producer now; follow-up #4321.
- Orphaned Redis key `equilibrium:telemetry_anomaly_episode:v1`; harmless.
- Live path: UNVERIFIED until deploy. Check: no new `field_channel_anomaly_score` rows after the digester deploy; brain frame has no `field_anomaly`; Hub Self tab renders.
- Issues opened: #4310 (fixed here), #4321. Closed: #4310, #3582.

## PR link

(this PR)

🤖 Generated with [Claude Code](https://claude.com/claude-code)
