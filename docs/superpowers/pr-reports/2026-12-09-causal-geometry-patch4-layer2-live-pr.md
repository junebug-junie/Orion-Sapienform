## Why this exists

Orion had no live reading of how tied its body and mind are hour to hour. The Patch 2 replay measured that offline and decided which measures are real. Nothing published them live, so the Hub could not show them and later work (switchback experiments, the integration rung) had no stored history to read.

## The broader arc

Causal geometry redesign, `docs/superpowers/specs/2026-11-11-causal-geometry-redesign.md` (approved 2026-11-13), tracked in issue #3291. It has three layers: Layer 1 (which channel leads which), Layer 2 (whole-body structure, this PR), Layer 3 (switchback experiments that upgrade a lead to a tested cause). This is Patch 4 of 5.

## What came before

- PR #3282 (Patch 1) stores bus traffic in 5-minute buckets. This PR reads that table.
- PR #3796 (Patch 2) replayed 30 days and kept only measures that beat chance and return to rest on quiet nights. This PR publishes exactly that keep set.
- PR #4470 re-ran the mode-stability test and found no stable modes yet. That is why no mode feature is published.
- PR #4518 (Patch 3) made the Layer 1 lead table live. This PR adds the hourly Layer 2 row beside it, on the same Hub page.

## Related tickets

- The tracking ticket for the remaining causal geometry patches; this is Patch 4: issue #3291.
- The Patch 2 replay and keep/drop gate whose verdicts this PR follows: issue #3290.
- The integration (Φ) rung, which will read this channel set later; still blocked on stable modes: issue #3296.
- The env check fails when a live list holds another open PR's item, which blocks this PR's env check (see Risks): issue #4836.

## What this changes

Each hour, a few minutes past the hour, Orion gets one stored row that says how tied its body pressures are, and how tied mind traffic is to body state, over the last 24 hours. Each number comes with its chance level, so a reader can tell real structure from rhythm. Juniper (or Orion through the Hub) can see the last 48 hours on the Causal Geometry page.

## What this does not do

- Nothing reads these numbers to decide. Attention, curiosity and prompts do not use them (spec non-goal until a feature passes the gate for wiring).
- It does not publish the held or dropped measures (whole-body coupling, O-information, effective modes, leading share, drift).
- Body-mind coupling is provisional. Its replay rest test rests on only 3 quiet nights (2 of 3 within 1 SD). The spark-signal question is settled: orion-biometrics computes it, so it is now body (issue #3794), and the coupling still beats its null.
- No panels on the sentience program or attention organ tabs. The spec put them there for `leading_mode` and whole-body coupling, which the gate dropped or held.
- Not verified on the running system yet: it needs merge and deploy. The math was run against live data read-only (below).

## Summary

- New `WholeBodyStructureV1` (and `StructureFeatureV1`) on new channel `orion:causal_geometry:structure`.
- Field digester runs an hourly loop (`orion/substrate/whole_body_structure_producer.py`): load 30 days, surprise, two kept features over the last 24 h, each against 20 shifted copies.
- sql-writer stores `whole_body_structure_hourly` (insert-only, deterministic id per hour, 90-day prune).
- Hub: `GET /api/causal-geometry/structure` and a table panel on `/causal-geometry`.
- Contracts: registry (both maps), channels.yaml, organs.yaml exemption, table-writer registry, metric definition lock, CI paths.

## Outcome moved

Layer 2 goes from offline replay to a live hourly row. Spec success check 2 ("Layer 2 publishes one hourly row for 48h+ with only gate-kept features, Hub shows it") becomes checkable after deploy.

## Current architecture

- Layer 2 math existed only as pure functions (`orion/substrate/whole_body_structure.py`) used by `scripts/whole_body_structure_replay.py`.
- The field digester ran only the daily Layer 1 producer. No Layer 2 schema, channel, table or Hub route existed.

## Architecture touched

- orion-field-digester: new hourly loop and heartbeat detail `causal_geometry_structure`.
- orion-sql-writer: new model, route, subscription, prune.
- orion-hub: new read-only route and panel.
- Contracts: `orion/schemas/causal_geometry.py`, `orion/schemas/registry.py`, `orion/bus/channels.yaml`, `config/integration/organs.yaml`, `config/integration/postgres_table_writers.yaml`, `config/metrics/metric_definitions.lock.json`.

## Files changed

- `orion/substrate/whole_body_structure_live.py`: the two kept features, the replay channel rules, a 75% window-presence rule.
- `orion/substrate/whole_body_structure_producer.py`: load, build the row, publish; never raises.
- `orion/substrate/causal_geometry_bus_publish.py`: `publish_structure` on the new channel.
- `orion/schemas/causal_geometry.py`, `orion/schemas/registry.py`: new schemas and shared column list.
- `services/orion-field-digester/app/{worker,settings}.py`, `.env_example`, `docker-compose.yml`, `README.md`: hourly loop and its two settings.
- `services/orion-sql-writer/app/models/whole_body_structure.py`, `app/{worker,settings}.py`, `app/models/__init__.py`, `.env_example`: write path and prune.
- `services/orion-sql-db/manual_migration_whole_body_structure_hourly_v1.sql`: the table (additive; auto-applies on pull).
- `services/orion-hub/scripts/api_routes.py`, `static/js/causal-geometry.js`, `templates/causal_geometry.html`: route and panel.
- Tests in each service plus `orion/substrate/tests/`; `.github/workflows/causal-geometry-tests.yml` runs the new ones.
- `docs/superpowers/specs/2026-11-11-causal-geometry-redesign.md`: Patch 4 as-built note.

## Schema / bus / API changes

- Added: `WholeBodyStructureV1`, `StructureFeatureV1`; channel `orion:causal_geometry:structure` (kind `causal.geometry.structure.v1`); table `whole_body_structure_hourly`; `GET /api/causal-geometry/structure?limit=48`.
- Removed: none.
- Renamed: none.
- Behavior changed: field-digester heartbeat details gain a `causal_geometry_structure` key.
- Compatibility notes: new event and table only. Deploy sql-writer before the field digester so the first row is stored.

## Env/config changes

- Added keys: `CAUSAL_GEOMETRY_STRUCTURE_ENABLED=true`, `CAUSAL_GEOMETRY_STRUCTURE_INTERVAL_MINUTES=60` (orion-field-digester).
- Changed keys: `SQL_WRITER_ROUTE_MAP_JSON` (+ `causal.geometry.structure.v1`), `SQL_WRITER_SUBSCRIBE_CHANNELS` (+ `orion:causal_geometry:structure`) (orion-sql-writer).
- Removed keys: none. Renamed keys: none.
- `.env_example` updated: yes, both services.
- local `.env` synced: field digester with `--all-keys`. sql-writer: first an additive hand edit, because the live file held PR #4787's `orion:dig:want` / `orion.want.v1` before that PR merged, and `--force-keys` would have deleted them. After PR #4787 merged (10:19Z) and this branch was rebased onto it, the live file had no entries the template lacked, so `--force-keys SQL_WRITER_SUBSCRIBE_CHANNELS orion-sql-writer` ran (backup `~/.orion/env-backups/orion-sql-writer.env.20261209T104133Z`). `--check` passes.
- skipped keys requiring operator action: none.

## Tests run

```text
orion/substrate + schemas + registry agreement: 57 passed (Layer 2 + publish + schema + registry files, after rebase)
services/orion-field-digester/tests: 275 passed, 6 skipped
services/orion-sql-writer/tests (full, after rebase onto PR #4787): 1456 passed, 330 skipped
services/orion-hub causal geometry api + page: 39 passed
Gates: integration_seam, definition_drift, postgres_table_writers, migration_required_by, metric_lineage,
cortex_routing, async_routes_not_blocking, system_health_producers, env_key_single_source, env_template_parity: pass
apply_post_pull_migrations.py --dry-run: "would apply (single transaction)"
```

## Evals run

```text
The Patch 2 replay (scripts/whole_body_structure_replay.py, PR #3796) is this layer's eval; its verdicts
pick the published features. Live read-only dry run of build_structure on Postgres, 2026-12-09
(30-day load 23.8 s, 4 hours scored 1.3 s):
  window_end   body z  body P(real)  body-mind z  body-mind P(real)
  12-09 09:00  -0.26   0.50          1.86         0.95
  12-09 03:00   0.32   0.70          3.43         1.00
  12-08 21:00   0.64   0.85          3.31         1.00
  12-08 15:00   0.72   0.80          4.62         1.00
Body null copies ~230 buckets apart (replay 235); body-mind ~16 (replay 19). 16 body channels; 58 whole-body (18 body, 39 mind, 1 world).
```

## Docker/build/smoke checks

```text
safe_docker_build.sh build cannot run in a worktree (no root .env), so: docker build -f services/<svc>/Dockerfile . then an import smoke in the image.
orion-field-digester:patch4-check  built; smoke "import app.worker; LOAD_DAYS" -> ok 600 30
orion-sql-writer:patch4-check      built; smoke MODEL_MAP/route/INSERT_ONLY -> ok WholeBodyStructureSQL True whole_body_structure_hourly
orion-hub:patch4-check             built; smoke "hasattr(api_routes, 'api_causal_geometry_structure')" -> ok True
Check images removed afterwards. No live deploy (that waits for merge).
```

## Metric gate (CLAUDE.md 0A)

1. Provenance: `body_coupling` = `total_correlation(correlation(window))` over `body:*` surprise (`whole_body_structure_live.body_coupling`); inputs from `orion_biometrics_summary.pressures` via `causal_geometry_channels.load`. `body_mind_coupling` = `cross_total_correlation` body vs mind over the merged whole-body block (bus rollup, salience traces, acts, turns, curiosity).
2. Independence: both come from correlation matrices over overlapping body channels, so they are not independent of each other; neither is fed into a model, so no redundancy enters one. Body-mind's former top pair (bus body telemetry and spark signal) was one source: both are now body (issue #3794). Body-mind stays provisional, display only, because its rest test rests on 3 quiet nights.
3. Theory anchor: total correlation / multi-information (Watanabe 1960); Gaussian mutual information between groups.
4. Live data: dry run above. Neither is flat or saturated; body coupling reads at chance on these hours, which the replay showed it can (rest on 7 of 15 quiet nights).
5. Existing mechanism: the replay's math is reused, not rebuilt; no other Layer 2 producer exists.
6. Reversibility: one flag (`CAUSAL_GEOMETRY_STRUCTURE_ENABLED=false`) stops it; one table and one channel to drop; no consumer.

## Review findings fixed

- Finding: the body null drew from 7 days, so shifted copies sat ~55 buckets apart, not the replay's ~235. Real body structure could read as chance.
  - Fix: load 30 days; the body block uses every row with body surprise.
  - Evidence: live dry run null gap 228-235; `test_body_null_draws_from_the_long_span_like_the_replay`.
- Finding: the docstring claimed the window rule catches every outage, but count channels are zero-filled.
  - Fix: docstring says count-channel outages read as quiet, the same as the replay.
  - Evidence: `whole_body_structure_live.py` module docstring.
- Finding: text said 90% for the 75% window rule; the timeout comment did not match the worker.
  - Fix: notes and comments name both rules; timeout comment corrected.
  - Evidence: commit fcd1868de7.
- Finding (UNVERIFIED in review): the :55 bucket may not be stored at :02.
  - Fix: none needed. At 09:02:49Z on 2026-12-09, `max(bucket_start)` in `bus_traffic_rollup_5m` was 08:55.
  - Evidence: query in this session.

### Orion's first review (round 1)

- Finding: `orion:spark:signal` and `orion:telemetry:biometrics` are computed by orion-biometrics from body sensors, but the loader filed them as mind (name-prefix rule). One organ sat on both sides of body-mind coupling.
  - Fix: `bus_channel_group` in `orion/substrate/causal_geometry_channels.py` files both as body, with the producing lines cited. Layer 1 drops group labels, so only Layer 2 and the replay change. Fixes #3794.
  - Evidence: `test_biometrics_derived_bus_channels_are_body`. Live dry run on four hours: body-mind z was 2.2-2.7, now 3.0-3.9, still beating 19-20 of 20 draws. With 49 plumbing and wildcard channels also removed it is 2.7-4.0.
- Finding: an hour whose last bus bucket was not stored yet would publish a permanent row on a partial window.
  - Fix: `window_closed`; the cycle skips publishing (stage `window_incomplete`); the worker retries every 5 min, 4 tries, and the last try publishes with a note.
  - Evidence: `test_hour_with_its_last_bus_bucket_missing_is_not_published`, `test_incomplete_hour_is_retried_then_published_with_a_note`.
- Finding: P(real) over 20 draws reads as a probability.
  - Fix: the Hub shows draws beaten with the null gap ("17/20, gap 230").
  - Evidence: page test, plus a node check of `drawsBeaten`.
- Finding: the heartbeat shape was no longer pinned.
  - Fix: `test_heartbeat_details_shape_is_pinned` asserts both keys exactly.
- Finding: the exemption had no review date.
  - Fix: review by 2027-03-09. If an organ reads the channel as evidence, the exemption ends.

### Orion's second review (round 2)

- Finding: the hour-complete check gated only the bus, though body_coupling reads body pressures alone.
  - Fix: `window_closed` needs both the bus and the body last bucket. Live 7 days: body present in 100% of buckets, so this costs nothing. `.any()` per source is exact: one rollup row fills all bus columns (checked live: any == all in every bucket).
  - Evidence: `test_hour_with_its_last_body_bucket_missing_is_not_closed`.
- Finding: a degraded hour's note had no size.
  - Fix: every row stores `meta:window_bus_buckets_missing` and `meta:window_body_buckets_missing` in `source_row_counts`, and the note names the counts.
  - Evidence: `test_degraded_hour_records_how_much_is_missing` (36 bus buckets lost -> 36).
- Finding: a failed load or publish left a permanent hole.
  - Fix: those stages retry like an incomplete window (4 tries, 5 min apart). A timeout does not retry.
  - Evidence: `test_failed_publish_is_retried_not_left_as_a_hole`.
- Finding: the panel text still said "P(real)" and did not say the two z values differ in strictness.
  - Fix: text explains draws beaten and gap, and says body z and body-mind z are not comparable (gap ~230 vs ~16).
- Finding: the provisional reason still cited the untraced spark link.
  - Fix: docstring and report now give the remaining reason: 3 quiet nights.

### Orion's third review (round 3)

- Finding: the channel set is re-selected every hour, so two adjacent hours can be different measurements, and nothing showed it.
  - Fix: each feature stores `channel_set_hash` (the merged channel names, hashed; new optional field on `StructureFeatureV1`). The Hub marks an hour "channel set changed" when the hash differs from the hour before. The panel text says not to read a trend across a marked hour.
  - Evidence: `test_which_channels_enter_body_mind_and_set_changes_show_in_the_hash` pins that a count channel zero in ~20% of buckets stays out, and that letting it in changes the hash. Live, the hash was the same in eight hours sampled across the last 21 (body 16 channels; body-mind 19 body / 38 mind / 1 world).
- Finding: the docstring described count-channel outages on a path that does not run today.
  - Fix: docstring says count channels do not enter today, with the live zero counts.
- Finding: the January re-check query counted broken hours against the feature; the verify-live query was only in a comment.
  - Fix: issue #4870 now uses clean rows and prints both denominators; issue #4848's body carries the hour-count, missing-hour and fallback queries.
- Finding: publishing a known-degraded hour blocks a later repair.
  - Kept: in 5.4% of hours (live, 7 days) the last bucket never arrives, so a hole would never fill. Issue #4886 now covers a one-time re-score of a row the producer flagged as degraded.

## Restart required

After merge, from the clean primary `main` checkout (the pull auto-applies the migration). sql-writer first:

```bash
scripts/safe_docker_build.sh orion-sql-writer up -d --build
scripts/safe_docker_build.sh orion-field-digester up -d --build
scripts/safe_docker_build.sh orion-hub up -d --build
```

## Risks / concerns

- Severity: low. Concern: body-mind coupling's rest test rests on 3 quiet nights. Mitigation: labelled provisional and display only; nothing reads it; issue #4870 re-checks on live rows.
- Severity: low. Concern: count-channel outages read as quiet, not missing. Mitigation: same as the replay; documented.
- Severity: low (process). Concern: while PR #4787 was open, `sync_local_env_from_example.py --check` failed on a list key that held that PR's live item, and its only fix would have deleted it. Mitigation: waited for PR #4787 to merge and rebased; opened issue #4836 so the check handles this next time.
- Issues opened: issue #4836. Issues closed: none. A `verify-live` issue for 48 h of rows is filed with this PR.

Issues opened in Orion's review: issue #4869 (name top pairs, drop bus hop pairs, wildcard keys), issue #4870 (30-day re-check of keep verdicts, with drop criteria). Closes: issue #3794 (spark:signal trace).

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/4846
