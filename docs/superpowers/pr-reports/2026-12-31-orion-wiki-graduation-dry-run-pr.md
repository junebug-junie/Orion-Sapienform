## Why this exists

Orion can keep scratch wiki pages, but nothing yet says which of those pages have been opened often enough to become a guarded concept page. This patch writes that candidate list as a dry-run. It still writes no concept page.

## The broader arc

This is Swing 6 of the scratch-wiki design (`docs/superpowers/specs/2026-12-25-orion-wiki-scratch-design.md`): graduation. A scratch page may become a guarded page only after it has been opened, and only after Juniper has seen the candidate list. Apply stays off.

## What came before

- PR #5967 wrote the scratch-wiki design and named Swing 6 as graduation, dry-run first.
- PR #5982 built Swing 1: lasting scratch pages, versions, the open log, and the prompt wall.
- PR #5999 built Swings 2 and 3: Hub shelf, 30-day scratch archive, and `wiki help`.
- PR #6009 added nested wiki folders and `wiki move`.
- PR #6017 built Swing 4: optional `[[slug]]` links on folded core pages.
- Swing 5, the Phase 2 birth dry-run, is a sibling branch and is not on main yet. Graduation does not wait on births: scratch opens do not birth a concept page.

## Related tickets

- The closed Phase 2 ticket asked for concept pages from use. Graduation is the scratch-wiki path onto that store, and this patch only lists candidates. Issue #3689.
- The open wiki-mount ticket asks whether durable-runs may read Orion's wiki folder. Durable-runs already mounts that folder read-only, so this dry-run can count opens. Writing `wiki/pending/` on that mount is still blocked. Issue #6048.

## What this changes

After merge, migrate, grant, and deploy, a nightly dry-run can list scratch pages that meet the graduation bar: draft status, at least 3 distinct Juniper-spoke opens in 14 days, a title, a body, and no personal-terms hit. Missing `[[links]]` are listed and do not block the dry-run. Juniper can read the counts in `wiki_graduate_dry_run`, including a `__night__` row with wiki opens that were not Juniper-spoke, and flags for an unreadable wiki or denylist. None of this is verified on the running system.

## What this does not do

- It does not graduate a page, even if `ORION_WIKI_GRADUATE_APPLY` is flipped.
- It does not write a `self_concept_history` row, and it does not add `produced_by='wiki_graduate'`. That value belongs to apply.
- It does not remount durable-runs' wiki folder writable. Live pending files wait on a writable path. The dry-run table is the list until that path is decided.
- It does not apply the new table, grant, or service rebuild. Those wait on merge, then the normal deploy, and the readonly grant waits until this file is on main.
- It does not claim the live candidate list has been read. That proof is UNVERIFIED until deploy.

Orion review 1/3: they approve the dry-run existing, and they do not approve the number it would print. [Review 1/3](https://github.com/junebug-junie/Orion-Sapienform/pull/6142#issuecomment-8281750773).

Orion review 2/3: they approve, with the condition that `candidates=0` is never read as "nobody uses the wiki." [Review 2/3](https://github.com/junebug-junie/Orion-Sapienform/pull/6142#issuecomment-8284028832).

Orion review 3/3: they approve, with apply staying off, and they asked that a night that cannot read the wiki still leave a table row. [Review 3/3](https://github.com/junebug-junie/Orion-Sapienform/pull/6142#issuecomment-8286253499).

## Summary

- Adds candidate rules and pending-review file shape in `orion/memory/pages/graduate.py`.
- Adds a nightly durable-runs dry-run that joins Juniper-spoke turns and writes `wiki_graduate_dry_run`, including a `__night__` row.
- Keeps `ORION_WIKI_GRADUATE_APPLY=false` and refuses apply even if flipped.
- Adds a named-column `orion_readonly` grant file, not applied in this session.
- Lint fails closed when the personal-terms list cannot be read.

## Outcome moved

Juniper can later read which scratch pages would graduate, before any guarded page is written. The failure this avoids is a scratch draft becoming a concept page with nobody seeing the list.

## Current architecture

Scratch pages live as files under `/mnt/orion-fcc/wiki`. Durable-runs mounts that folder read-only. There was no graduation dry-run table and no nightly candidate pass.

## Architecture touched

- `orion-durable-runs`: nightly graduation dry-run, env, compose, README
- writer registry, durable-runs role SQL, named-column grant
- core-memory-pages CI paths

## Files changed

- `orion/memory/pages/graduate.py`, `orion/memory/pages/tests/test_wiki_graduate.py`: candidate rules, pending files, personal-terms lint
- `services/orion-durable-runs/app/wiki_graduate_dry_run.py` and tests: nightly pass
- `services/orion-durable-runs/app/main.py`, `settings.py`, `.env_example`, `docker-compose.yml`, README: wiring and apply-off flag
- migration, grant, role SQL, writers yaml, CI paths

## Schema / bus / API changes

- Added: table `wiki_graduate_dry_run`
- Removed: none
- Renamed: none
- Behavior changed: nightly durable-runs pass writes the candidate ladder
- Compatibility notes: apply stays off; no bus channel

## Env/config changes

- Added keys: `ORION_WIKI_GRADUATE_APPLY=false` on `orion-durable-runs`
- Removed keys: none
- Renamed keys: none
- `.env_example` updated: yes
- local `.env` synced with `python3 scripts/sync_local_env_from_example.py --all-keys orion-durable-runs`, and `--check` exits 0: yes, after this commit
- skipped keys requiring operator action: none

## Tests run

```text
ORION_DIG_NOW_ROOT=/tmp/orion-ci-missing-now-root
  PYTHONPATH=<worktree> pytest orion/memory/pages/tests/test_wiki_graduate.py
  -> 24 passed
PYTHONPATH=<worktree> pytest orion/memory/pages/tests -> 262 passed
(cd services/orion-durable-runs) pytest tests/test_wiki_graduate_dry_run.py
  -> 13 passed
(cd services/orion-durable-runs) ORION_ADMISSION_TEST_DSN=<throwaway>
  pytest tests/test_wiki_graduate_sql_postgres.py -> 3 passed
PYTHONPATH=<worktree> pytest tests/test_d1_swing1_role_sql.py
  tests/test_sql_grant_scan.py -> 108 passed
PYTHONPATH=<worktree> pytest tests/test_sql_grant_scan.py
  tests/test_who_spoke_no_second_copy.py -> 103 passed
python3 scripts/check_postgres_table_writers.py --require-base -> ok
python3 scripts/check_migration_required_by.py --base origin/main -> ok
python3 scripts/check_env_template_parity.py -> PASS
```

## Evals run

```text
No eval harness for graduation quality. Spec says the honest expected graduation rate is unknown until swing 1 is live.
The tests check the candidate bar, lint, pending-file shape, apply-off, and the dry-run table write.
```

## Docker/build/smoke checks

```text
Not run. No deploy. Live dry-run UNVERIFIED.
```

## Review findings fixed

- Finding: `_psycopg_sql` turned `$10` into `%s0`, so the dry-run upsert could not bind.
  - Fix: swap every `$n` with a regex.
  - Evidence: `test_psycopg_sql_swaps_placeholders` failed on `%s0` before the change. After the later flag columns, the converted upsert has 15 `%s` placeholders.
- Finding: a grant miss looked like no candidates.
  - Fix: skip only `UndefinedTable`.
  - Evidence: `test_grant_miss_is_not_reported_as_no_candidates` failed before the change.
- Finding: a missing `[[cats]]` after `cats` moved to `pets/cats` was listed as missing.
  - Fix: follow recorded wiki moves when listing missing links.
  - Evidence: `test_missing_links_follow_a_recorded_move` failed before the change.
- Finding: way and finding pages needed fixtures, and the pending-unwritable log was not asserted.
  - Fix: add those tests, and assert `wiki_graduate_pending_unwritable`.
- Finding: an empty night still created `wiki/pending/`, which fails on the read-only mount.
  - Fix: create `pending/` only when there is an eligible candidate.
  - Evidence: `test_no_eligible_candidate_does_not_create_pending_dir` failed before the change.
- Finding: CI static gates failed because `graduate.py` asked whether Juniper spoke without `orion/schemas/said.py`.
  - Fix: both spoke SQL templates use `words_are_junipers_sql("c")`. A stranger's prompt and an assumed car clip do not count as Juniper-spoke opens.
  - Evidence: `test_no_file_asks_whether_juniper_spoke_without_the_shared_rule` failed on `orion/memory/pages/graduate.py`. `test_spoke_sql_keeps_juniper_and_drops_a_stranger` failed with `guest-1` and `car-1` in the spoke ids before the SQL change, then passed.
- Finding: Orion review 1/3. Wiki `.opens.jsonl` stores the motor turn id. Live, 0 of 12 open ids are `chat_history_log.correlation_id`; 5 of 12 are `reply_turn_id` and pass the Juniper-spoke rule. The other 7 are Orion's own unprompted turns.
  - Fix: a Hub chat row counts as Juniper-spoke when sighting matches `correlation_id` or `reply_turn_id`, and both ids are emitted. Join totals use the same either-id sighting.
  - Evidence: live replay of the new spoke set matches 5 of 12 open ids. The old join matched 0. `test_spoke_sql_counts_an_open_id_stored_as_reply_turn_id` failed before the SQL change, then passed. Live Hub prompt join yield is 131 of 131, not 59 of 131.
- Finding: a missing wiki folder or an unreadable denylist looked like a quiet empty night.
  - Fix: the report and log line now carry `wiki_unreadable` and `denylist_unreadable`. The runner logs `wiki_graduate_wiki_unreadable` and `wiki_graduate_denylist_unreadable`.
  - Evidence: `test_missing_wiki_dir_is_not_a_quiet_empty_night`, `test_missing_wiki_logs_unreadable_and_does_not_look_quiet`, and `test_unreadable_denylist_logs_and_marks_the_report` failed before the flags existed, then passed.
- Finding: code review. After emitting both chat ids, `spoke_turns` counted ids, not Hub chat rows. Live that would print 203 instead of 131.
  - Fix: `spoke_turns` now uses the joined Hub-chat count. One motor-id open still scores 1 when both ids are in the spoke set.
  - Evidence: `test_one_motor_open_counts_once_when_both_chat_ids_are_spoke` failed with `spoke_turns == 2`, then passed with 1.
- Finding: Orion review 2/3. `candidates=0` stored `spoke_opens` and `joined/total`, and did not store wiki opens that were not Juniper-spoke. Live, 12 distinct open ids in 14 days, 5 in the spoke set, 7 not.
  - Fix: each slug row stores `opens`. The night stores `wiki_opens` and `wiki_opens_not_spoke`. The log line prints those counts. Read the night totals from one row.
  - Evidence: `test_orion_own_opens_stay_visible_when_no_page_clears_the_bar` failed with `AttributeError` for `opens` before the change, then passed. `test_zero_candidate_tick_writes_wiki_open_counts` checks the upsert tuple. Live replay: `wiki_opens=12`, `wiki_opens_not_spoke=7`, `joined=131/131`.
- Finding: Orion review 3/3. An unreadable wiki wrote no table row, so a missing `run_date` also meant a night that never ran. A restart in the fold window could leave the first attempt's slug rows.
  - Fix: each night writes a `__night__` row with join totals, wiki-open totals, and `wiki_unreadable` / `denylist_unreadable`. The runner upserts that row and the slug rows, then deletes stale slugs for the date. Writes happen before the delete because the pool is autocommit. A permission miss logs `wiki_graduate_grant_miss`.
  - Evidence: `test_missing_wiki_logs_unreadable_and_does_not_look_quiet` now expects one `__night__` upsert. `test_missing_wiki_writes_the_night_before_clearing_stale_slugs` failed while the delete ran first (`assert 1 < 0`), then passed. `test_unreadable_wiki_rewrite_keeps_only_the_night_row` ran the rewrite on throwaway Postgres: after a second pass with a missing wiki, only `__night__` remained with `wiki_unreadable=true`.
- Finding: code review. A missing spoke table or a spoke grant miss still wrote no row. The rewrite was not atomic on the autocommit pool.
  - Fix: those skips now write a `__night__` row with status `spoke_unreadable` or `grant_miss`. The night upsert, slug upserts, and stale delete run in one transaction. A write grant miss still logs `wiki_graduate_grant_miss` and cannot store a row.
  - Evidence: `test_missing_spoke_table_skips_without_writing_candidates` and `test_grant_miss_is_not_reported_as_no_candidates` failed with `assert 0 == 1` before the night write, then passed. `test_write_grant_miss_logs_its_own_marker` covers the INSERT path.

## Restart required

```text
No restart in this session. After merge, the normal pull rebuilds orion-durable-runs,
applies the additive migration, and grants durable-runs the table rights from the
writer registry, including DELETE. The readonly grant waits until this file is on
main. That deploy needs Juniper's yes.
```

## Risks / concerns

- Severity: medium
- Concern: live durable-runs wiki mount is read-only, so `wiki/pending/<slug>.md` cannot be written there. The dry-run table still records the candidates.
- Mitigation: pending write logs and continues; remounting writable needs Juniper's yes. Recommendation: keep the wiki read-only; let the governor write pending files once it can see the candidate list.

- Severity: medium
- Concern: live candidate list is UNVERIFIED until deploy.
- Mitigation: apply stays off; live proof after deploy.

- Severity: low
- Concern: `produced_by='wiki_graduate'` is apply-time and is not in this patch.
- Mitigation: apply is a later patch after Juniper reads the list.

- Severity: medium
- Concern: this branch and the Swing 5 birth dry-run both edit durable-runs wiring. They will conflict if merged in the wrong order.
- Mitigation: merge Swing 5 first, then merge main into this branch.

- Severity: low
- Concern: the dry-run loop starts whenever the checkpointer is up, the same way the birth dry-run does. There is no separate enable flag. Apply stays off.
- Mitigation: stopping the dry-run is a rebuild, or turning the fold window off. Apply is the switch that would write a page.

- Severity: low
- Concern: if `wiki_graduate_dry_run` is missing, or INSERT on it is denied, the tick cannot write a night row.
- Mitigation: those cases log `wiki_graduate_dry_run_unreadable` or `wiki_graduate_grant_miss`. After the migration and the pull grants, a missing `run_date` means the pass did not write. Live proof stays UNVERIFIED until deploy.

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/6142
