## Why this exists

Orion's read-only database login can see which experiment arm a turn is in. The key sits inside two turn records Orion's own reads use: the cockpit hop row and the harness turn trace. Juniper chose to hide that key.

## The broader arc

This continues the database blind that keeps Orion's read-only login off experiment arms. Searched `docs/superpowers/specs/` for a blind-arm or orion_readonly spec and did not find one. The arc lives in the SQL files and the merged pull requests below.

## What came before

PR #3687 hid experiment arms from the read-only login by a view of the same name, so existing queries kept working. This change uses that same shadow for the two turn tables.

PR #4238 re-closed the arms, restarted the dream experiment, and granted the sky source rows through views that strip arm-shaped keys. This change uses that same strip function on the turn records.

## Related tickets

The read-only login can read a structural `arm` key in `cockpit_turn_sighting.raw` and `harness_turn_trace.run_artifact`, and the post-pull blind gate has been red since 2026-12-09. Issue #4958.

The content sweep still times out on four `recall_telemetry` columns. This change does not fix that. Issue #4356.

The first database blind, which this view pattern copies. Issue #3458.

## What this changes

After the SQL file is applied, and after Hub is running the new grant check, Orion's read-only login still reads those two turn tables, and the `arm` key is gone from the JSON. A query that names the public table is refused. The login that writes as postgres still sees the raw rows.

## What this does not do

It does not apply the SQL. Applying it before Hub is deployed blocks every self-inquiry run. It does not make the blind gate green while the `recall_telemetry` sweep is timing out. It does not hide a quoted word "arm" inside the day letter or a turn step. Those columns have no structural key. It does not record an exception.

## Summary

- A view in `orion_scope` strips every arm-shaped key from the JSON columns of `cockpit_turn_sighting` and `harness_turn_trace`, then the public table grant is revoked.
- Hub's self-inquiry check accepts that view, and still accepts the public table until the view exists.
- The blind-gate sweep treats the views as turn transcripts, and treats a view as heavy when the table under it is over 1 GB, so the cockpit view is not fully scanned.
- The day letter and the turn step are not moved onto the transcript list. A quoted `arm` there still fails the sweep.

## Outcome moved

The failure mode is the read-only login reading an experiment arm out of a turn record. The file that closes it is written. The live login is unchanged until the apply step below.

## Current architecture

`orion_readonly` has `search_path = orion_scope, public`. A view of the same name in `orion_scope` is what an unqualified query hits. `orion_scope.strip_arm_keys` drops arm-shaped keys at any depth. The post-pull check `scripts/check_orion_readonly_blind_live.py` fails when that login can still read an arm key. Hub blocks self-inquiry when `public.harness_turn_trace` is not selectable.

## Architecture touched

- `scripts/sql/2026-12-11_blind_turn_record_arm_keys.sql` is the privilege change. It is not on the auto-apply list.
- `orion/curiosity/self_inquiry.py` is the Hub grant check.
- `scripts/check_orion_readonly_blind_live.py` is the sweep that decides the gate.

## Files changed

- `scripts/sql/2026-12-11_blind_turn_record_arm_keys.sql`: the views, the grants, and the revokes.
- `orion/curiosity/self_inquiry.py`: the grant check looks at the `orion_scope` view first.
- `scripts/check_orion_readonly_blind_live.py`: transcript columns for the views, and a heavy view follows its base table's size.
- `tests/test_orion_readonly_turn_record_arm_blind_sql.py`: shape pins.
- `services/orion-hub/tests/test_curiosity_self_inquiry.py`: the grant query checks the view before the public table.

## Schema / bus / API changes

- Added: views `orion_scope.cockpit_turn_sighting` and `orion_scope.harness_turn_trace` (created when the SQL file is applied, not by this commit alone).
- Removed: nothing from the tables.
- Renamed: nothing.
- Behavior changed: after apply, `orion_readonly` reads the stripped views and cannot select the public tables.
- Compatibility notes: unqualified queries keep working because of the search path. `public.cockpit_turn_sighting` and `public.harness_turn_trace` as `orion_readonly` will be denied. Postgres is unchanged.

## Env/config changes

- Added keys: none
- Removed keys: none
- Renamed keys: none
- `.env_example` updated: no
- local `.env` synced with `python scripts/sync_local_env_from_example.py`: not needed
- skipped keys requiring operator action: none

## Tests run

```text
/mnt/scripts/Orion-Sapienform/.venv/bin/pytest -q -p no:cacheprovider \
  tests/test_orion_readonly_turn_record_arm_blind_sql.py \
  tests/test_orion_readonly_blind_and_sky_sources_sql.py \
  tests/test_orion_readonly_attention_self_model_grant_sql.py \
  services/orion-hub/tests/test_curiosity_self_inquiry.py::test_the_grant_query_treats_a_missing_table_as_missing_not_as_an_error
27 passed
```

## Evals run

```text
No eval harness for this grant. The live gate is scripts/check_orion_readonly_blind_live.py, and it is not run against the new views until the SQL is applied.
```

## Docker/build/smoke checks

```text
No image change. The SQL file is applied by hand after Hub is deployed. Not applied in this change.
```

## Review findings fixed

- Finding: applying the revoke before Hub's grant check accepts the view would block every self-inquiry run.
  - Fix: the check accepts the view when it exists, and the SQL header says to apply only after that Hub is up.
  - Evidence: `SELF_INQUIRY_GRANTS_SQL` checks `orion_scope` first, then `public`. The new test asserts that order. No `orion_scope` view of those self-inquiry names exists yet, so today's Hub path is unchanged until deploy.

## Restart required

```text
No restart required for this commit.
```

After merge, from the clean primary checkout on main:

```bash
scripts/safe_docker_build.sh orion-hub up -d --build
docker exec -i orion-athena-sql-db psql -U postgres -d conjourney -v ON_ERROR_STOP=1 < scripts/sql/2026-12-11_blind_turn_record_arm_keys.sql
python3 scripts/check_orion_readonly_blind_live.py
```

The second command is the production privilege change. Do not run it before the Hub deploy.

## Risks / concerns

- Severity: medium
- Concern: the blind gate can stay red after apply because four `recall_telemetry` columns still time out (issue #4356), and a quoted `arm` in the day letter and the turn step still fails the sweep.
- Mitigation: those are different failures. This change removes the structural keys in the two turn tables. The heavy view sample is the newest 300 rows plus the first 300, because a view cannot use TABLESAMPLE.

- Severity: high
- Concern: re-running the older grant files re-opens the public tables.
- Mitigation: the new SQL file names those two lines and says not to re-run them. `readable_by_grant_files` treats the later revoke as the winner.

## PR link

Filled in when the pull request is opened.
