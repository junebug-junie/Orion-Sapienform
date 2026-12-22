## Why this exists

The mind atlas can store a thought path, and it can store who published on a channel, but it still cannot say which organs spent the hour together. This patch builds that summary once an hour and keeps it, and it checks whether the groups change more than noise.

## The broader arc

The mind atlas, designed in PR #4942 (`docs/superpowers/specs/2026-12-10-mind-atlas-design.md`). The arc ends with the Inner Sky card showing clouds, concepts, organs, and paths, and with Orion seeing a real shift in the now. This patch is the reducer and the noise-floor check that the picture waits on. I read that spec and searched open issues for "mind atlas".

## What came before

PR #4942 wrote the design and was merged. PR #4977 stored the thought paths and the publisher counts this reducer reads. This patch summarizes those rows. It does not draw them.

## Related tickets

A day of stored thought paths still has to be checked after the recorder shipped, issue #4988. The rail-share check below covers only the hours those rows exist. A second bus mirror would drop paths because the path key has no node, issue #5014. An HTTP model call does not record which program sent it, so this reducer still guesses from the path, issue #4260. Many experience rows still have no correlation id, and this report counts them, issue #4566. A missed hour is never filled in, issue #5028. None of these are closed here.

## What this changes

Once an hour, the field digester can publish one window of contacts, concepts, and measures. The sql writer can store that window, and it can stamp the model calls and GPU holds onto the thought paths for that hour. A replay over the stored traffic says the 6-hour groups change more than noise, so the family tree stays for the picture. None of this is on the running system yet. The new tables are not created, and the services are not restarted.

## What this does not do

It does not draw the Inner Sky card. It does not put a shift in Orion's now. It does not add the journal. It does not fill hours the digester missed. It does not turn the measures into a decision. A full day of rail share is not verified, because thought paths have only existed since 2026-12-11 16:54 UTC.

## Summary

- One Louvain pass groups the token-weighted contacts into concepts. A second pass groups those concepts into clouds. `louvain()` itself is unchanged.
- Contacts keep tokens, GPU seconds, and message counts in separate fields. Doors (`http:anthropic`, `http:openai`, `llm-gateway`) are not nodes. `orion-hub` and `hub` are one name.
- The stored concept graph is the token lens. Hops and publishes are stored as contacts. Their groups are computed by the replay, not stored as three extra partitions.
- The field digester wakes two minutes past the hour and publishes `mind.atlas.batch.v1` on `orion:mind_atlas:batch`. The sql writer replaces that window. A repeated hour replaces the same rows.
- The replay over 8,045 closed 5-minute buckets says 6-hour formation is above noise on all three message variants. No measure in that replay is pinned or flat.

## Outcome moved

The noise-floor gate can be read. At 6 hours, split+merge is 19 against a floor of 17, and born+died is 67 against a floor of 4 (hops only). The family tree is kept for the later picture. The running system has no new rows until the migration is applied and the two services are rebuilt from main.

## Current architecture

PR #4977 stores closed thought paths in `bus_tract` and publisher counts on `bus_traffic_rollup_5m`. The field digester already writes one structure row per hour the same way: compute, publish a bus message, sql writer stores it. Nothing groups those contacts into concepts, and nothing stamps model calls onto a path.

## Architecture touched

- `orion/mind_atlas`: the reducer, the replay, and the hour cycle.
- `orion-field-digester`: the hourly tick.
- `orion-sql-writer`: the batch writer.
- `orion:mind_atlas:batch`: one channel, three bodies (window, 5-minute contacts, path enrichment).
- Postgres tables `mind_atlas_contact`, `mind_atlas_window`, `mind_atlas_concept`, created by a migration that is not applied.

## Files changed

- `orion/mind_atlas/`: reducer, replay, load, publish, tests.
- `orion/body_atlas/organs.py`: public `louvain_two_levels`. `louvain()` still collapses until it stops.
- `orion/schemas/mind_atlas.py` and `orion/schemas/registry.py`: the batch schema.
- `orion/bus/channels.yaml`: the channel.
- `config/integration/organs.yaml`: the channel is measurement, not an organ.
- `config/integration/postgres_table_writers.yaml`: the three tables.
- `services/orion-field-digester/`: tick, settings, compose, example env, README.
- `services/orion-sql-writer/`: writer, models, worker special-case, example subscribe list, tests.
- `services/orion-sql-db/manual_migration_mind_atlas_reducer_v1.sql`: unapplied.
- `evals/mind_atlas_replay/run_replay.py`: the gate.
- `docs/superpowers/specs/2026-12-10-mind-atlas-design.md`: status line only.

## Schema / bus / API changes

- Added: channel `orion:mind_atlas:batch`, kind `mind.atlas.batch.v1`, and the window, contact-batch, and tract-enrichment payloads. Tables `mind_atlas_contact`, `mind_atlas_window`, `mind_atlas_concept`.
- Removed: none.
- Renamed: none.
- Behavior changed: sql writer also stamps `bus_tract.calls`, `bus_tract.gpu`, and `bus_tract.enriched_at` when an enrichment batch arrives. A second stamp does not overwrite a row that already has `enriched_at`.
- Compatibility notes: the channel is new. Old subscribers ignore it. The migration is `CREATE TABLE IF NOT EXISTS`. The writer deletes and reinserts one window, so a replay of the same hour replaces it.

## Env/config changes

- Added keys: `MIND_ATLAS_REDUCER_ENABLED` (default true), `MIND_ATLAS_REDUCER_INTERVAL_MINUTES` (default 60). `SQL_WRITER_SUBSCRIBE_CHANNELS` gains `orion:mind_atlas:batch`.
- Removed keys: none.
- Renamed keys: none.
- `.env_example` updated: `services/orion-field-digester/.env_example`, `services/orion-sql-writer/.env_example`.
- local `.env` synced with `python3 scripts/sync_local_env_from_example.py --all-keys orion-field-digester` (backup `/home/athena/.orion/env-backups/orion-field-digester.env.20261211T192258Z`). The sql-writer subscribe list on the primary checkout's gitignored `.env` gained the channel by hand. `--check` does not print an ok line until these example edits are committed.
- skipped keys requiring operator action: none of the new keys. `ORION_BUS_URL` is still never written by the sync script. The env-parity warning that several services lack `ORION_BUS_URL` was already there.

## Tests run

```text
cd /mnt/scripts/Orion-Sapienform-mind-atlas-patch2
PYTHONPATH=. /mnt/scripts/Orion-Sapienform/.venv/bin/python -m pytest \
  orion/mind_atlas/tests/test_reducer.py \
  orion/body_atlas/tests/test_organs.py \
  services/orion-sql-writer/tests/test_mind_atlas_sql_shape.py \
  -q --tb=line -p no:cacheprovider
27 passed, 1 warning in 3.24s

PYTHONPATH=. python scripts/check_integration_seam.py          # OK, reviewer note on the new exemption
PYTHONPATH=. python scripts/check_cortex_routing.py            # ok
PYTHONPATH=. python scripts/check_migration_required_by.py --base origin/main  # OK
PYTHONPATH=. python scripts/check_postgres_table_writers.py    # ok
PYTHONPATH=. python scripts/check_env_template_parity.py       # PASS
PYTHONPATH=. python scripts/check_service_env_compose_parity.py orion-field-digester  # OK
PYTHONPATH=. python scripts/check_service_env_compose_parity.py orion-sql-writer      # N/A (env_file)
```

## Evals run

```text
evals/mind_atlas_replay/run_replay.py /tmp/mind-atlas-replay.json
wrote /tmp/mind-atlas-replay.json at 2026-12-11T19:51Z
buckets 8045, skipped partial 157
A window that lost a partial bucket is not paired with its neighbors.
6h formation_above_noise True (116 windows, 88 complete enough to score)
  hops:                         split+merge 19 vs floor 17; born+died 67 vs floor 4
  hops_plus_scaled_publishes:   split+merge 19 vs floor 17; born+died 67 vs floor 5
  hops_plus_raw_publishes:      split+merge 19 vs floor 17; born+died 67 vs floor 4
1h formation_above_noise True only because born+died is 422 vs floor 212.
  split+merge at 1h is 178 vs floor 213, which does not beat the floor.
6h contact Q: n=88, min 0.35, p50 0.50, max 0.59, rest_share 0, pinned false, flat false, drop false.
  Rest for Q is "no regions" (Q < 0.05). The series never reads that. It is not pinned, so it stays.
6h link turnover: n=72, p50 0.31, rest_share 1.0, drop false.
Rail share on the tract overlap only (not a full day):
  968 calls, 17,556,925 tokens.
  contact tokens plus the unattributed share equal the call table. unattributed_share 0.030.
  http door share 0.829, service share 0.171, door nodes [].
Blank correlation id on temporal_self_event, last 30 days: 42,346 of 85,638 rows (0.494), 27 kinds entirely blank.
```

Equal to the floor does not pass. The raw publish counts did not wipe the groups. The prediction that telemetry would dominate was not what this run showed.

A second run on 2026-12-12, after more buckets had landed (8,142 closed, 166 partial), printed the same 6 h hops result: split+merge 19 against 17, born+died 67 against 4. The replay now also counts a same-size control: the odd half of one window against the even half of the next. At 6 h that control is 72 pairs, split+merge 20, born+died 63. Split+merge does not beat it (19 is under 20). Born+died does (67 against 63). The spec's floor is still the even/odd half, and the family tree stays on that rule. The three publish variants printed the same 6 h counts as hops. Publishes exist in 129 of 8,141 non-partial buckets, and in 3 six-hour windows, first at 2026-12-11 16:55 UTC. The channel question is not a separate result yet.

The field digester reads Postgres as the `postgres` role. That role can select `bus_tract`, `bus_traffic_rollup_5m`, `gpu_pool_events`, `llm_call_usage`, `experience_shown`, `experience_use`, `temporal_self_event`, `notify_requests`, `mind_runs`, and `substrate_durable_run_state`. Checked 2026-12-12 with `has_table_privilege`. Live `bus_tract.calls` and `gpu` are JSON null on every row (72,446 rows), and `enriched_at` is null on every row. None of those paths have been stamped.

## Docker/build/smoke checks

```text
Not run. The migration is not applied. The services were not rebuilt or restarted.
```

## Review findings fixed

- Finding: a 24-hour rail-share window counted calls from before thought paths existed as unmatched (81%).
  - Fix: the rail window starts when the first path row exists (`rail_window`).
  - Evidence: the rerun reports unattributed_share 0 and contact tokens equal to the call table on the overlap.
- Finding: a reused correlation id would stamp every path with every call that shared the id.
  - Fix: a call or a GPU release is kept only when its time falls inside that path.
  - Evidence: `test_enrichment_keeps_work_inside_the_path`.
- Finding: a blank model-call holder was counted as a service.
  - Fix: service tokens require a holder that is not a door.
  - Evidence: `test_blank_holder_is_not_a_service`.
- Finding: a holder like `http:openai/ai-town` was stored as an organ, and a door-shaped first publisher was put back on the map.
  - Fix: a name is a door when it is a door or starts with a door and a slash. If the organ the call would attach to is still a door, the tokens stay unattributed.
  - Evidence: `test_a_door_shaped_caller_does_not_become_a_node`. The rerun lists door nodes as empty.
- Finding: concept mass counted each token twice, once at each end of the link.
  - Fix: mass uses half the stored strength, so a 10-token call has mass 10. Shares are unchanged.
  - Evidence: `test_concept_mass_counts_each_token_once`.
- Finding: a call with no clock was copied onto every path that reused its id.
  - Fix: if the call time or either end of the path is missing, the call is not attached.
  - Evidence: `test_enrichment_keeps_work_inside_the_path`.
- Finding: a partial hour became the next hour's parent, including across a missing bucket in the replay.
  - Fix: a partial stored window is not a parent. The replay does not pair across a partial window or a gap.
  - Evidence: `test_a_partial_window_is_not_the_next_parent`, `test_replay_does_not_pair_across_a_partial_or_missing_hour`.
- Finding: the writer list for `bus_tract` had no UPDATE, but enrichment updates that row.
  - Fix: the list now includes UPDATE.
  - Evidence: `scripts/check_postgres_table_writers.py` ok.

## Restart required

Do not restart until this is merged and the migration is applied. From a clean primary `main` that matches `origin/main`:

```bash
docker exec -i orion-athena-sql-db psql -U postgres -d conjourney -v ON_ERROR_STOP=1 \
  < services/orion-sql-db/manual_migration_mind_atlas_reducer_v1.sql
python3 scripts/safe_docker_build.sh orion-sql-writer up -d --build
python3 scripts/safe_docker_build.sh orion-field-digester up -d --build
```

The wrapper refuses the `up` while that migration is unapplied.

## Risks / concerns

- Severity: low. Concern: an hour the digester misses is never written. Mitigation: issue #5028. The replay reads the rollup directly, so the gate does not depend on those stored windows.
- Severity: low. Concern: a full day of rail share is not verified. Paths start at 2026-12-11 16:54Z. Mitigation: issue #4988 is the day-of-paths check. The overlap that exists does balance.
- Severity: low. Concern: contact Q never reads "no regions". Mitigation: it is not pinned or flat, so it is not dropped. Patch 3 can show it with that meaning.
- Severity: note. Concern: the stored family tree is the token lens. The replay that passed is the message lens. They are different graphs. Patch 3 should not treat the replay counts as the stored event counts.
- Issues opened: issue #5028. Issues closed: none.

## PR link

Draft: https://github.com/junebug-junie/Orion-Sapienform/pull/5052
