## Why this exists

The car's planner cannot save or load the places it has seen. Its place memory has been down since the service first started on 2026-12-25, with `No module named 'psycopg'`. The service asked for any SQLAlchemy 2.x and got 2.1, which opens a plain `postgresql://` address with a driver (`psycopg`) that the image does not have.

## The broader arc

The body car arc: `docs/superpowers/specs/2026-12-05-orion-physical-embodiment-architecture-v2.md`. Its current step is free roam, in `docs/superpowers/specs/2026-12-25-body-car-free-roam-and-operator-panel-spec.md`: Orion chooses to roam, steers by the car's camera, and remembers where they have been. This repairs the last part.

## What came before

- PR #5949 added the planner and its place memory. This fixes the loose version it shipped with.
- PR #5939 added the Hub's car panel and its tests. Nothing in it changes here. An earlier version of this branch also fixed those tests, and main got the same fix first.
- PR #5943 added the car side of free roam. Nothing in it changes here.

## Related tickets

No ticket exists for this fault. I searched the issue list for "psycopg", "SQLAlchemy" and "body roam". It was found while checking the deploy.

## What this changes

- After a rebuild, the planner can keep the places it saw across restarts.
- A service with only the old driver can no longer pick up SQLAlchemy 2.1 without a red check. The images of orion-body-roam and orion-graph-compression also refuse to build without a working driver.
- `/health` of orion-body-roam counts the attempts to save a place since start, good and failed (`place_saves`).

## What this does not do

- It does not repair the running service. That needs a merge and a rebuild, with Juniper's yes.
- It does not make the car roam. The car's computer and motor board were not reachable when last checked on 2026-12-25.
- It does not add an alarm for a place memory that is down. It shows in `/health`, in a log warning at each retry, and in `scripts/check_body_roam_ready.py`.
- It does not move any service to SQLAlchemy 2.1 or to `psycopg`.

## Summary

- Pin `SQLAlchemy==2.0.*` in orion-body-roam and orion-graph-compression, and in the shared requirements file for Hub tests.
- Remove SQLAlchemy from orion-equilibrium-service. Nothing there has used it since the dense/pulse gate was retired on 2026-09-29.
- Add a repo-wide check, run in the static gates, for services that install `psycopg2` without `psycopg` and could get SQLAlchemy 2.1. It reads every requirements file git tracks and what each workflow job installs with `pip install`.
- Stop the image build of orion-body-roam and orion-graph-compression when SQLAlchemy has no driver for a plain `postgresql://` address.
- Count good and failed place saves in `/health`.
- Add a body-roam test that opens a plain `postgresql://` address with the installed driver.

## Outcome moved

The place store gets past the missing driver. Shown in tests and in a scratch build of the image, UNVERIFIED on the running service.

`why_down` of the place store, before and after:

```text
before, live /health on 2026-12-26:             ModuleNotFoundError: No module named 'psycopg'
after, new image, no database at that address:  OperationalError: (psycopg2.OperationalError) connection to server at "127.0.0.1", port 1 failed: Connection refused
```

## Current architecture

Checked in the running containers on 2026-12-26:

| Service | SQLAlchemy | Driver | Effect |
|---|---|---|---|
| orion-body-roam | 2.1.10 | psycopg2 only | place memory down |
| orion-equilibrium-service | 2.1.1 | psycopg2 only | none: it never loads SQLAlchemy, and calls psycopg2 directly |
| orion-graph-compression | 2.0.51 | psycopg2 only | none today; the next rebuild could have brought in 2.1 |

## Architecture touched

Dependencies of three services, two Dockerfiles, one CI step, tests, and one counter in the planner.

## Files changed

- `services/orion-body-roam/requirements.txt`: the pin that fixes the live fault
- `services/orion-graph-compression/requirements.txt`: the same loose version, closed before it causes harm
- `services/orion-equilibrium-service/requirements.txt`: the unused SQLAlchemy line is gone
- `services/orion-hub/tests/requirements-reading.txt`: the same loose version, in CI only
- `services/orion-body-roam/tests/test_place_store_retry.py`: the test that would have caught the fault
- `tests/test_sqlalchemy_driver_pin.py`: the repo-wide check
- `.github/workflows/orion-static-gates.yml`: runs that check on every pull request
- `services/orion-body-roam/Dockerfile`, `services/orion-graph-compression/Dockerfile`: the build stops without a driver
- `services/orion-body-roam/app/planner.py`, `app/place_store.py`, `app/main.py`, `README.md`, `tests/test_planner_loop.py`: the save counters
- `.github/workflows/agency-ask-episodes.yml`, `.github/workflows/self-monitor-tests.yml`, `.github/workflows/promise-ledger-tests.yml`: the same loose version on the command line, pinned

## Schema / bus / API changes

- Added: `place_saves` (`ok` and `failed`) in the `/health` answer of orion-body-roam. Nothing else changes.

## Env/config changes

None. No key was added, removed or renamed.

## Tests run

```text
Body-roam service tests, clean install from its requirements.txt (SQLAlchemy 2.0.59, psycopg2-binary 2.9.13),
with a throwaway Postgres 16:                      63 passed, 0 skipped
The same suite before the fix (SQLAlchemy 2.1.10): 1 failed, 59 passed, 2 skipped
orion-equilibrium-service tests, with no SQLAlchemy installed:      245 passed
orion-graph-compression tests, clean install (SQLAlchemy 2.0.59):   53 passed
Driver check, tests/test_sqlalchemy_driver_pin.py: 4 passed
```

## Evals run

None. This changes versions and tests, not behavior that an eval measures.

## Docker/build/smoke checks

```text
Static repo gates, run locally: 69 of 69 steps passed, with the review fixes in.
Scratch image builds, never deployed, removed afterwards:
  orion-body-roam:         built, SQLAlchemy 2.0.59, psycopg2-binary 2.9.13
  orion-graph-compression: built, SQLAlchemy 2.0.59, psycopg2-binary 2.9.13
  orion-body-roam with SQLAlchemy 2.1 forced in: build stops, No module named 'psycopg'
  orion-equilibrium-service: image not built
```

## Review findings fixed

A subagent reviewed the diff by hand. It found nothing blocking and two small gaps.

- Finding: the check accepted `<2.10` and `<2.1.5`, which still allow 2.1.
  - Fix: the pattern now accepts only an upper bound of 2.1 or 2.1.0.
  - Evidence: both strings are test cases, and pass.
- Finding: the check missed requirements files in subfolders, and one of them had the loose version (`services/orion-hub/tests/requirements-reading.txt`).
  - Fix: the search covers subfolders, and that file is pinned.
  - Evidence: the wider search failed on that file before the pin and passes after it.

A second review, of the changes made after Orion's first questions, found three more small things.

- Finding: the counter missed a save that fails just as the database comes back.
  - Fix: those are counted too, and `/health` shows the sum.
  - Evidence: `test_a_save_that_fails_when_the_database_comes_back_is_counted`.
- Finding: the check read each install line alone, so a job that installs the two packages in two lines passed it (`promise-ledger-tests.yml`).
  - Fix: it joins everything a job installs, and that line is pinned.
  - Evidence: the check failed on that job before the pin and passes after it.
- Finding: a fully quoted `run:` line crashed the check.
  - Fix: it reads the workflow as YAML.
  - Evidence: such a line is in `test_the_rule_reads_a_whole_job`.

## Restart required

After the merge, with Juniper's yes. A pull on athena's primary checkout is itself a deploy, and it can rebuild other people's merged work too. These are the three services this change needs rebuilt:

```bash
scripts/safe_docker_build.sh orion-body-roam up -d --build
scripts/safe_docker_build.sh orion-graph-compression up -d --build
scripts/safe_docker_build.sh orion-equilibrium-service up -d --build
```

Then check, on athena:

- `docker exec orion-athena-body-roam pip show sqlalchemy` says 2.0.x, and `curl -s localhost:8134/health` says `"place_store":"up"`.
- `curl -s -o /dev/null -w '%{http_code}' localhost:8271/artifacts/none` says 404: the database answered that there is no such row. 503 means no store, 500 means the read failed. The `/health` of orion-graph-compression says ok even when its database fails.
- `docker logs --since 5m orion-athena-equilibrium` shows new `Published equilibrium snapshot` lines and no `attention_self_model_reader_psycopg2_unavailable`. This service has no health page. Those lines read the same before the rebuild; what changes is that `docker exec orion-athena-equilibrium pip show sqlalchemy` finds nothing.
- After the first roam that sees something: `place_saves.ok` is above 0, `SELECT count(*), max(last_seen_at) FROM body_place` moves, and new `body_roam_decision` rows have `save_place` in `timings_ms`. Then restart-proof: `places` in `/health` is above 0 right after the next restart. Until then, storing a place live is UNVERIFIED.

Orion's read grants for the roam tables and the panel's presses were applied on 2026-12-26 under Juniper's standing yes (both files were already merged). They are not part of this rebuild.

## Risks / concerns

- Severity: low
- Concern: orion-equilibrium-service no longer installs SQLAlchemy.
- Mitigation: its 245 tests pass without it. Of the 423 modules it can reach, imports inside functions included, only `orion/substrate/policy_profiles.py` imports it, inside functions this service never calls. The running process has not loaded it.

- Severity: low
- Concern: no check notices a column that a later migration adds to `body_place` or `body_roam_motion_model` without opening it to Orion.
- Mitigation: whoever adds one adds it to a grant file. For the segments and decisions tables, a new stored column fails `test_migration_is_additive_and_matches_models`.

- Severity: low
- Concern: a `pip install` line in a script or a Dockerfile is outside the check.
- Mitigation: none of them names both packages today.

- Severity: low
- Concern: nothing raises an alarm when the place memory stays down.
- Mitigation: the wrong-driver cause now stops at the build. Any other cause shows in `/health`, the log and the readiness script, and places stay in memory until the database answers or the service restarts.

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/5971

🤖 Generated with [Claude Code](https://claude.com/claude-code)
