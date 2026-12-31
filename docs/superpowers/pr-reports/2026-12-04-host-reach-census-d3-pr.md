## Summary

- Door gains a fifth supervised process: hourly live `host_reach` census over every running container.
- Census appends `census-YYYY-MM-DD.jsonl`, publishes `orion:record:host_reach_census`, and mirrors to Postgres `orion_host_reach_census`.
- Hub gains a Host reach panel that turns red on drift, `census_failed`, or a last good run older than two hours.
- Reuses `door.host_reach()` and `config/integration/host_reach.yaml` — no forked rule; registry decisions stay Juniper-only.

## Outcome moved

Live host-reach drift is visible on a Hub panel instead of a hand census. A missing or failed run reads red/stale, never calm.

## Current architecture

After PR #4423 the door recorded Docker calls and harness steps, with tripwires in shadow. Host-reach was CI-only (`scripts/check_host_reach.py` + `host_reach.yaml`). No hourly live census, no Hub surface for running-container drift.

## Architecture touched

- Producer: `services/orion-docker-door` census process (supervise child).
- Contract: `HostReachCensusV1`, channel `orion:record:host_reach_census`, organs exempt (audit).
- Consumer: `orion-sql-writer` → `orion_host_reach_census` (+ `orion_readonly` grant).
- UI: Hub `/host-reach` + `#host-reach` tab.

## Files changed

- `services/orion-docker-door/app/census.py`: hourly census, registry join, failed-row path.
- `services/orion-docker-door/app/{door,supervise}.py`: `docker_http_json`; supervise starts census.
- `services/orion-docker-door/{Dockerfile,.env_example,docker-compose.yml,requirements.txt,README.md}`: bake registry yaml; PyYAML; census env.
- `orion/schemas/docker_door.py`, `orion/schemas/registry.py`, `orion/bus/channels.yaml`, `config/integration/organs.yaml`: D3 contract.
- `services/orion-sql-db/manual_migration_orion_host_reach_census_v1.sql`, grant under `scripts/sql/`.
- `services/orion-sql-writer/app/{models,settings,worker}.py` + shape test.
- `services/orion-hub/scripts/{host_reach_census_routes,main}.py`, templates/JS/tab wiring + panel tests.
- Door/Hub/sql-writer tests for privileged-fake-daemon → red panel.

## Schema / bus / API changes

- Added: `HostReachCensusV1` / `host.reach.census.v1`; channel `orion:record:host_reach_census`; table `orion_host_reach_census`; Hub `GET /host-reach`, `GET /api/host-reach/census`.
- Removed: none.
- Renamed: none.
- Behavior changed: door container runs census hourly; Hub shows live drift.
- Compatibility notes: additive. A2 migration file unchanged aside from a pointer comment; D3 has its own migration file.

## Env/config changes

- Added keys: `DOCKER_DOOR_CENSUS_CHANNEL`, `DOCKER_DOOR_CENSUS_INTERVAL_SEC`, `DOCKER_DOOR_HOST_REACH_REGISTRY`.
- Removed keys: none.
- Renamed keys: none.
- `.env_example` updated: yes (`orion-docker-door`).
- local `.env` synced with `python3 scripts/sync_local_env_from_example.py --all-keys orion-docker-door`.
- skipped keys requiring operator action: none.

## Tests run

```text
/mnt/scripts/Orion-Sapienform/.venv/bin/python -m pytest \
  services/orion-docker-door/tests/test_d3_census.py \
  services/orion-hub/tests/test_host_reach_census_panel.py -q
# 11 passed

(cd services/orion-sql-writer && ... pytest tests/test_orion_record_sql_shape.py -q)
# 4 passed

... pytest services/orion-docker-door/tests/test_a2_a4.py -q
# 16 passed

python3 scripts/check_integration_seam.py
# OK (1 new exemption: orion:record:host_reach_census — audit, not experience)
```

## Evals run

```text
No new eval harness for D3. Acceptance is the unit test with a fake privileged container turning the panel red, plus live smoke after deploy.
```

## Docker/build/smoke checks

```text
Not built/deployed from this worktree (AGENTS.md: deploy only from clean primary main after Juniper OK).
After merge + OK: rebuild door, sql-writer, hub; apply census migration + grant; confirm census-*.jsonl grows and Hub panel matches.
```

## Review findings fixed

- Finding (Orion round 1): registry baked immutable; "without restart" claim false.
  - Fix: compose bind-mounts `host_reach.yaml` `:ro`; reload comment corrected; image COPY kept as no-mount fallback.
  - Evidence: `services/orion-docker-door/docker-compose.yml` volume + README.
- Finding: first census red for ~64 unreviewed; missing vs unreviewed not split; hand-started stays missing.
  - Fix: panel/API expose `missing_count` / `unreviewed_count` / `decided_count`; sort missing first; reason `missing` vs `unreviewed`. Hand-started clear = stop/remove the container (or Juniper adds a decided entry that can match).
  - Evidence: `build_panel` + `test_unreviewed_backlog_is_red_with_split_counts`.
- Finding: who watches — Hub tab only.
  - Fix: answered in session reply. D3 acceptance is the panel; unprompted notify is a follow-up (not in this patch). Organ exemption stays (audit, not experience).
  - Evidence: reply on thread `b250ae23b4fd`.
- Finding: deploy order rebuilt door before migration.
  - Fix: PR restart block + README: migration+grant → sql-writer → door → hub. Missing table → sql-writer logs + `bus_fallback_log`/retry then dead-letter; host JSONL still has the run.
  - Evidence: this report + door README.
- Finding: supervise test was source-grep only; no db_error / no-rows panel test.
  - Fix: import `CHILDREN`/`CRITICAL`; retention prefix assert; `test_db_error_and_no_rows_are_red`.
  - Evidence: `test_d3_census.py`, `test_host_reach_census_panel.py`.
- Finding: retention PREFIXES missed `census`; census daemon calls vs `orion_docker_call`.
  - Fix: `PREFIXES = (..., "census")`. Census inspects stay in `census-*.jsonl` (inside the door); caller turns still write `orion_docker_call`.
  - Evidence: `retention.py` + README.

- Finding (Orion rounds 2–3): relative registry bind; invisible socket reader; inspect abort; loose reason match; no census tripwire; env overwrite; PG retention.
  - Fix: `ORION_HOST_REPO_ROOT` absolute mount; one `CENSUS` docker_call summary per run; per-container `inspect_failed` continue; reason match only equal/specialize; `hand_started:<name>` registry keys; tripwire census rules; env backup diff shows census-only adds; PG retention deferred to issue #4427.
  - Evidence: commit answering rounds 2–3; tests for inspect race / broader path / hand_started.

## Restart required

```bash
# From clean primary main after merge + Juniper OK — ORDER MATTERS:
psql … -f services/orion-sql-db/manual_migration_orion_host_reach_census_v1.sql
psql … -f scripts/sql/2026-12-04_grant_orion_readonly_orion_host_reach_census.sql
scripts/safe_docker_build.sh orion-sql-writer up -d --build
scripts/safe_docker_build.sh orion-docker-door up -d --build
scripts/safe_docker_build.sh orion-hub up -d --build
```

## Risks / concerns

- Severity: low–medium
- Concern: first census after deploy will likely show red for every `unreviewed` registry entry (expected until Juniper decides or compose is fixed). Panel red on unreviewed is deliberate ("without a decided entry"); counts now split so missing/new is visible first.
- Mitigation: read the panel as a decision queue, not an outage. Forced daemon failure path is covered by tests.
- Issues opened: none this round (issue #4427 remains open, out of scope). Unprompted census notify deferred — ask Juniper before filing.
- Issues closed: none.

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/4432
