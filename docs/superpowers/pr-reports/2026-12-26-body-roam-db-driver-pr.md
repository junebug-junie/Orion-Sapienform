## Why this exists

The car's planner cannot save or load the places it has seen. Its place memory has been down since the service first started on 2026-12-25, with `No module named 'psycopg'`. The service asked for any SQLAlchemy 2.x and got 2.1, which opens a plain `postgresql://` address with a driver (`psycopg`) that the image does not have.

This pull request also fixes a Hub panel test that failed once on main. The fault was in the test, not in the Hub.

## The broader arc

The body car arc: `docs/superpowers/specs/2026-12-05-orion-physical-embodiment-architecture-v2.md`. Its current step is free roam, in `docs/superpowers/specs/2026-12-25-body-car-free-roam-and-operator-panel-spec.md`: Orion chooses to roam, steers by the car's camera, and remembers where they have been. This repairs the last part.

## What came before

- PR #5949 added the planner and its place memory. This fixes the loose version it shipped with.
- PR #5939 added the Hub's car panel and its tests. This fixes the setup of those tests.
- PR #5943 added the car side of free roam. Nothing in it changes here.

## Related tickets

No ticket exists for either fault. I searched the issue list for "psycopg", "SQLAlchemy" and "body roam". The place memory fault was found while checking the deploy, and the test fault came from one red CI run.

## What this changes

- After a rebuild, the planner can keep the places it saw across restarts.
- A service with only the old driver can no longer pick up SQLAlchemy 2.1 without a red check.
- The Hub panel tests no longer fail now and then on correct code.

## What this does not do

- It does not repair the running service. That needs a merge and a rebuild, with Juniper's yes.
- It does not make the car roam. The car's computer and motor board were not reachable when last checked on 2026-12-25.
- It does not give Orion read access to the roam tables. That grant is still to be applied.
- It does not move any service to SQLAlchemy 2.1 or to `psycopg`.

## Summary

- Pin `SQLAlchemy==2.0.*` in orion-body-roam, orion-graph-compression and orion-equilibrium-service, and in the shared requirements file for Hub tests.
- Add a repo-wide check, run in the static gates, for services that install `psycopg2` without `psycopg` and could get SQLAlchemy 2.1.
- Add a body-roam test that opens a plain `postgresql://` address with the installed driver.
- Give each thread its own database connection in the Hub panel tests.

## Outcome moved

The place store gets past the missing driver. Shown in tests, UNVERIFIED on the running service.

## Current architecture

Checked in the running containers on 2026-12-26:

| Service | SQLAlchemy | Driver | Effect |
|---|---|---|---|
| orion-body-roam | 2.1.10 | psycopg2 only | place memory down |
| orion-equilibrium-service | 2.1.1 | psycopg2 only | none seen: it calls psycopg2 directly |
| orion-graph-compression | 2.0.51 | psycopg2 only | none today; the next rebuild could have brought in 2.1 |

The Hub panel tests shared one SQLite connection between threads. The end of a read rolled back an answer another thread had not committed yet. The live Hub gives each thread its own Postgres connection.

## Architecture touched

Dependency pins of three services, one CI step, and tests. No service code changed.

## Files changed

- `services/orion-body-roam/requirements.txt`: the pin that fixes the live fault
- `services/orion-graph-compression/requirements.txt`, `services/orion-equilibrium-service/requirements.txt`: the same loose version, closed before it causes harm
- `services/orion-hub/tests/requirements-reading.txt`: the same loose version, in CI only
- `services/orion-body-roam/tests/test_place_store_retry.py`: the test that would have caught the fault
- `tests/test_sqlalchemy_driver_pin.py`: the repo-wide check
- `.github/workflows/orion-static-gates.yml`: runs that check on every pull request
- `services/orion-hub/tests/test_embodiment_panel_routes.py`: one connection per thread

## Schema / bus / API changes

None.

## Env/config changes

None. No key was added, removed or renamed.

## Tests run

```text
Body-roam service tests, clean install from its requirements.txt (SQLAlchemy 2.0.59, psycopg2-binary 2.9.13),
with a throwaway Postgres 16:                      62 passed, 0 skipped
The same suite before the fix (SQLAlchemy 2.1.10): 1 failed, 59 passed, 2 skipped
orion-equilibrium-service tests, clean install (SQLAlchemy 2.0.59): 245 passed
orion-graph-compression tests, clean install (SQLAlchemy 2.0.59):   53 passed
Driver check, tests/test_sqlalchemy_driver_pin.py: 2 passed
Hub panel tests, test_embodiment_panel_routes.py:  59 passed
  old test setup, storing the answer slowed down:  failed 2 of 2 runs with the CI message
  new test setup, slowed down the same way:        passed
```

## Evals run

None. This changes versions and tests, not behavior that an eval measures.

## Docker/build/smoke checks

```text
Static repo gates, run locally: 68 of 68 steps passed, with the review fixes in.
Docker images: not built here. UNVERIFIED until the rebuild.
```

## Review findings fixed

A subagent reviewed the diff by hand. It found nothing blocking and two small gaps.

- Finding: the check accepted `<2.10` and `<2.1.5`, which still allow 2.1.
  - Fix: the pattern now accepts only an upper bound of 2.1 or 2.1.0.
  - Evidence: both strings are test cases, and pass.
- Finding: the check missed requirements files in subfolders, and one of them had the loose version (`services/orion-hub/tests/requirements-reading.txt`).
  - Fix: the search covers subfolders, and that file is pinned.
  - Evidence: the wider search failed on that file before the pin and passes after it.

## Restart required

After the merge, with Juniper's yes. A pull on athena's primary checkout is itself a deploy, and it can rebuild other people's merged work too. These are the three services this change needs rebuilt:

```bash
scripts/safe_docker_build.sh orion-body-roam up -d --build
scripts/safe_docker_build.sh orion-graph-compression up -d --build
scripts/safe_docker_build.sh orion-equilibrium-service up -d --build
```

Then check that `curl -s localhost:8134/health` on athena shows `place_store` as up.

## Risks / concerns

- Severity: low
- Concern: orion-equilibrium-service goes from SQLAlchemy 2.1.1 back to 2.0.
- Mitigation: its 245 tests pass on 2.0.59, and it calls psycopg2 directly.

- Severity: low
- Concern: the check reads requirements files only. Two workflows install a loose `sqlalchemy` on the command line (`agency-ask-episodes.yml`, `thinking-rung3.yml`).
- Mitigation: neither sets a Postgres address, so neither can hit this fault today.

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/5971

🤖 Generated with [Claude Code](https://claude.com/claude-code)
