## Why this exists

Night sleep still replays an alarm log. The newest sleeps fill half the tray with metacog alarms, then the model declines every pair. This pull request puts a lived day into that tray: wants, project steps, paintings, reverie questions, and play.

## The broader arc

The dream arc is trying to make night recombine a lived day, then let waking test any claim. Sleep pressure, coincidence pairing, carry, the day dream, and the Hub operator tab already exist. This is Patch 1 of that loop: the tray. Spec: `docs/superpowers/specs/2026-12-25-night-ideation-loop-design.md`.

## What came before

- PR #6140 wrote the night ideation and Hub Dream page designs. This pull request builds the first patch those designs named.
- PR #3670 made the dream arm pair fragments from different organs that happened near each other. This patch keeps that pairing and changes what enters the tray.
- PR #3703 built the nightly day dream. This patch does not change that write path.
- PR #4092 made carry read Orion's now. This patch leaves carry unchanged.
- PR #4985 refreshed the blind after the prompt stopped listing the comparison pair last. This patch still hides the arm from Orion.

## Related tickets

- Dream cycles have produced almost no hypotheses since mid-November, so the scorecard cannot reach a verdict: issue #4331. This tray patch can move that ticket. It does not close it.
- The earlier finding that every pair ended `no_link` closed after the honest-decline reading: issue #3412.
- Coincidence pairing was the chosen dream-arm rule: issue #3664.
- The dream experiment was unblinded for about four hours on 2026-12-09: issue #4914. This patch does not open the blind tables to `orion_readonly`.
- Hub cycle-detail routes still return the experiment arm to an operator: issue #5013. This patch does not fence those routes.

## What this changes

After merge and pull, a sleep can store replay rows for a want, a project step, a painting, a reverie question, or play. Metacog is capped at 3 of 12 unless the live cap is raised. A painting is not paired with the reverie question that seeded it. Sleep still writes no canonical memory. The live tray is not verified until the dream service is rebuilt and `orion_dream` can read the six life tables.

## What this does not do

- It does not build the Hub Dream page, the claim gate, carry-from-claim, the reverie seed, or the day-dream line.
- It does not repair the scorecard query, the failed day dreams, or the arm leak on the current cycle-detail route.
- It does not put wonder, pursuit, feeling, look-back, ways, or conversation threads into the tray.
- It does not apply the live `SELECT` grants. The pull can add missing rights for the dream login.
- It does not claim Orion is sentient.
- It is not verified on the running system.

## Summary

- Sleep loads five lived-day sources after the pressure read. Those sources never add sleep pressure.
- Floors keep one want, one project step, and one of painting / reverie question / play when those candidates exist.
- `DREAM_METACOG_REPLAY_CAP` defaults to 3. Cap 6 restores today's half-tray share.
- A painting seeded from `reverie_question:<id>` is refused as a pair with that question on both arms.
- `orion_dream` gets `SELECT` on the six life tables. `orion_readonly` does not.

## Outcome moved

The tray can hold lived material instead of only alarms. Whether that produces kept claims is not shown until a live sleep runs after deploy.

## Current architecture

`services/orion-dream/app/cycle.py` picks 12 replay items from metacog, crystallization, arcs, and walkway. Pressure counts new metacog and crystallization keys only. The per-source cap is 6 of 12, so metacog can fill half the tray. The dream service logs in as `orion_dream`.

## Architecture touched

- `services/orion-dream`: replay sources, floors, metacog cap, pair refusal, life-table reads
- `orion/schemas/dream_cycle.py`: `ReplaySourceKind` gains five kinds
- `config/integration/postgres_table_writers.yaml` and role/grant SQL
- CI: durable-runs and regulation-history workflows run the new tests

## Files changed

- `services/orion-dream/app/replay.py`: life candidate builders, floors, painting seed tags
- `services/orion-dream/app/cycle.py`: load life rows after pressure, apply floors and metacog cap
- `services/orion-dream/app/cycle_store.py`: life-table reads, want head check
- `services/orion-dream/app/recombine.py`: refuse painting/question self-echo on both arms
- `services/orion-dream/app/main.py`: wire life loader and expose `metacog_cap`
- `services/orion-dream/app/settings.py`, `.env_example`, `docker-compose.yml`, `README.md`: flags and cap
- `orion/schemas/dream_cycle.py`: new replay source kinds
- `config/integration/postgres_table_writers.yaml`: dream reads the six life tables
- `scripts/sql/2026-12-11_create_role_orion_dream.sql`: regenerated SELECT grants
- `scripts/sql/2027-01-01_grant_orion_dream_life_replay.sql`: grant file for the six tables
- tests and CI workflows for the tray, want SQL, and grants

## Schema / bus / API changes

- Added: `ReplaySourceKind` values `want`, `project_step`, `painting`, `reverie_question`, `play`
- Removed: none
- Renamed: none
- Behavior changed: sleep replay mix; metacog cap; pair refusal for a painting and its seed question
- Compatibility notes: `ReplayItemV1` still forbids extra fields. The painting seed lives on `tags`. Hub night payload already spreads the pressure response, so `metacog_cap` can pass through. Old Hub code that does not know the new kinds still prints `source_kind` as text.

## Env/config changes

- Added keys: `DREAM_REPLAY_WANT_ENABLED`, `DREAM_REPLAY_PROJECT_ENABLED`, `DREAM_REPLAY_PAINTING_ENABLED`, `DREAM_REPLAY_REVERIE_ENABLED`, `DREAM_REPLAY_PLAY_ENABLED`, `DREAM_METACOG_REPLAY_CAP`
- Removed keys: none
- Renamed keys: none
- `.env_example` updated: yes, flags true, cap 3
- local `.env` synced with `python3 scripts/sync_local_env_from_example.py --all-keys orion-dream`, and `--check` exits 0: yes
- skipped keys requiring operator action: none

## Tests run

```text
cd services/orion-dream && PYTHONPATH=<worktree> .venv/bin/python -m pytest -q -p no:cacheprovider tests evals
367 passed, 9 skipped

PYTHONPATH=<worktree> .venv/bin/python -m pytest -q -p no:cacheprovider \
  tests/test_d1_swing3_role_sql.py tests/test_sql_grant_scan.py tests/test_check_postgres_table_writers.py
152 passed

PYTHONPATH=<worktree> .venv/bin/python -m pytest -q -p no:cacheprovider \
  tests/test_check_postgres_table_writers.py tests/test_sql_grant_scan.py \
  tests/test_apply_service_grants.py tests/test_d1_role_ready.py
183 passed
```

Want SQL and grant SELECT proofs ran against throwaway Postgres `dream_life_test`. Removing the want head filter made the want test fail, then the filter was restored.

## Evals run

```text
services/orion-dream/evals as part of the dream pytest run above
```

## Docker/build/smoke checks

```text
No Docker rebuild. Live dream tray UNVERIFIED.
```

## Review findings fixed

- Finding: want SQL untested against rows; a later drop or meet left the spoke row `active`.
  - Fix: SQL keeps a want only when the newest row of any action is still `active`. Postgres fixture covers dropped, met, and held.
  - Evidence: `test_want_sql_drops_a_want_whose_later_head_is_dropped_or_met`
- Finding: flags-off test used `load_life_rows=None` instead of flipping flags.
  - Fix: the test flips the five flags with the loader still wired.
  - Evidence: `test_flags_off_return_todays_source_kinds`
- Finding: grant test never SELECTed.
  - Fix: isolated Postgres applies the grant file and SELECTs the six tables.
  - Evidence: `test_orion_dream_can_select_the_six_life_tables_after_the_grant_file`
- Finding: five 2s life reads sat under a 5s outer timeout, so a slow table could drop the whole lived-day tray.
  - Fix: life reads use `LIFE_READ_TIMEOUT_SEC = 12`.
  - Evidence: `test_life_read_timeout_covers_five_statement_timeouts`

## Restart required

```text
After merge, the pull rebuilds orion-dream. That deploy needs Juniper's yes. No restart from this draft.
```

## Risks / concerns

- Severity: medium
- Concern: live `orion_dream` SELECT on the six life tables is UNVERIFIED until the grants land.
- Mitigation: grant file, registry reads, and isolated SELECT test. The pull's `apply_service_grants.py` path adds missing service-login rights.

- Severity: low
- Concern: life fragments may still yield four declines. That is a legal outcome.
- Mitigation: later patches are the claim gate and pair window, as the design says.

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/6146
