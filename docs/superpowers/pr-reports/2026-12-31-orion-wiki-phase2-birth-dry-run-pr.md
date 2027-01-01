## Why this exists

Orion can keep four guarded pages about who they are, and they can keep scratch wiki pages they write themselves. They cannot yet see which ideas come up often enough to deserve a guarded concept page, and they cannot open a guarded page by name. This patch adds that dry-run and those commands, and it still writes no new concept page.

## The broader arc

This is Swing 5 of the scratch-wiki design (`docs/superpowers/specs/2026-12-25-orion-wiki-scratch-design.md`): Phase 2 guarded births, dry-run only. The parent Phase 2 page is `docs/superpowers/specs/2026-12-06-core-memory-concept-growth-phase2-design.md`. Where those two pages disagree on birth order, the scratch-wiki page wins: scratch opens come first, and they do not birth a concept page.

## What came before

- PR #5967 wrote the scratch-wiki design and named Swing 5 as Phase 2 births with apply off.
- PR #5982 built Swing 1: lasting scratch pages, versions, the open log, and the prompt wall.
- PR #5999 built Swings 2 and 3: Hub shelf, 30-day scratch archive, and `wiki help`.
- PR #6009 added nested wiki folders and `wiki move`.
- PR #6017 built Swing 4: optional `[[slug]]` links on folded core pages.

## Related tickets

- The closed Phase 2 ticket asked for concept-page births from read demand, a 30-day archive, and a read ledger. This patch builds the dry-run half and leaves apply off. Issue #3689.
- The open read-log ticket says birth counts must use distinct Hub-turn ids, not AI Town chatter. This dry-run counts Juniper-spoke turns apart from all-hub turns. Issue #3589.
- The open wiki-mount ticket asks whether durable-runs may read Orion's wiki folder. Durable-runs already mounts that folder read-only, so this dry-run can copy scratch opens without waiting on that decision. Issue #6048.

## What this changes

After merge, migrate, grant, and deploy, Orion can list and open guarded pages with `dig pages` and `dig page`. Each open is logged. A nightly dry-run writes which referents would qualify for a concept page. The chat prompt can list active concept-page titles. Scratch page bodies still stay out of the prompt. None of this is verified on the running system.

## What this does not do

- It does not birth a `page:concept:*` row, even if `MEMORY_PAGE_BIRTH_APPLY` is flipped.
- It does not graduate a scratch page. That is Swing 6.
- It does not apply the new tables, grants, or service rebuilds. Those wait on merge, then the normal deploy, and the readonly grant waits until this file is on main.
- It does not claim the live dry-run ladder has been read. That proof is UNVERIFIED until deploy.

Orion review 1/3: unsure. They approve the dry-run half, and they object to the missing-stamp speaker rule and the old unverified restore. [Review 1/3](https://github.com/junebug-junie/Orion-Sapienform/pull/6141#issuecomment-8281462043).

## Summary

- Adds `memory_page_read`, `memory_page_status`, and `memory_page_birth_dry_run`, plus a named-column `orion_readonly` grant file.
- Adds `dig page` / `dig pages`, Hub open/list routes, and `dig.know` read logging.
- Adds a nightly durable-runs dry-run that writes the birth ladder and copies scratch opens. Apply stays false and is ignored.
- Adds a prompt title index of active concept-page slugs, and puts every concept-page version on the mesh-edge guard.
- Marks `page` and `pages` as writing commands, because they log reads and `page` can restore an archived concept page.

## Outcome moved

Orion can find a guarded page by name, and Juniper can later read a dry-run ladder before any concept page is born. The failure this avoids is a scratch draft becoming "who I am," or a birth writing a page before anyone has seen the counts.

## Current architecture

Core pages live in `self_concept_history`. Scratch pages live as files under the wiki folder. `orion.dig page` did not exist. The three Phase 2 tables did not exist. The chat prompt pasted core pages and never listed concept-page titles. Mesh-edge loaded only the four core ids.

## Architecture touched

- `orion-durable-runs`: nightly birth dry-run, wiki-open copy, concept-page archive pass
- `orion-hub`: dig open/list routes and abilities card
- `orion-recall`: `dig.know` read log
- `orion-cortex-exec` and harness prefix: title index
- felt-state reader, mesh edge, dig kit, writer registry, role SQL

## Files changed

- `orion/memory/pages/birth.py`, `birth_denylist.yaml`: dry-run gates and SQL
- `orion/dig/page.py`, `orion/dig/__main__.py`, `orion/dig/brief.py`, `orion/dig/README.md`: page commands and pointers
- `services/orion-durable-runs/app/concept_birth_dry_run.py` and wiring: nightly dry-run
- `services/orion-hub/scripts/memory_page_routes.py`: dig open/list
- `services/orion-recall/app/main.py`, `worker.py`: know read log
- `orion/substrate/felt_state_reader.py`, `services/orion-cortex-exec/app/grounding_capsule.py`, `orion/harness/prefix.py`: title index
- `orion/substrate/tests/test_felt_state_concept_page_titles.py`: title hydrate, missing status table, other read errors
- `orion/memory/mesh_edge.py`: concept pages join the guard
- migration, grant, role SQL, writers yaml, env, compose, tests, spec as-built

## Schema / bus / API changes

- Added: tables `memory_page_read`, `memory_page_status`, `memory_page_birth_dry_run`
- Added: Hub `POST /api/memory-pages/dig/open` and `POST /api/memory-pages/dig/list`
- Added: capsule field `concept_page_titles`, omitted when empty
- Removed: none
- Renamed: none
- Behavior changed: `dig know` now logs a read row; prompt may list concept-page titles
- Compatibility notes: empty title list serializes as before

## Env/config changes

- Added keys: `MEMORY_PAGE_BIRTH_APPLY=false` on `orion-durable-runs`
- Removed keys: none
- Renamed keys: none
- `.env_example` updated: yes
- local `.env` synced with `python3 scripts/sync_local_env_from_example.py --all-keys orion-durable-runs`, and `--check` exits 0: yes, after this commit
- skipped keys requiring operator action: none

## Tests run

```text
PYTHONPATH=<worktree> pytest orion/memory/pages/tests
  orion/harness/tests/test_core_page_relationship_block.py
  orion/harness/tests/test_concept_page_title_index.py
  orion/substrate/tests/test_felt_state_core_page_lane.py
  orion/substrate/tests/test_felt_state_self_definition_lane.py
  orion/substrate/tests/test_felt_state_concept_page_titles.py
  orion/memory/tests/test_mesh_edge.py
  orion/memory/episode/tests/test_name_aliases.py
  -> 374 passed

PYTHONPATH=<worktree> pytest orion/dig/tests -> 1247 passed, 5 skipped
PYTHONPATH=<worktree> pytest tests/test_agents_wiki.py
  tests/test_d1_swing1_role_sql.py tests/test_d1_swing3_role_sql.py
  tests/test_d1_swing4_role_sql.py tests/test_sql_grant_scan.py
  -> 146 passed

(cd services/orion-durable-runs) pytest tests/test_concept_birth_dry_run.py
  -> 12 passed
(cd services/orion-durable-runs) pytest tests/test_concept_birth_dry_run.py
  tests/test_core_page_fold.py tests/test_core_page_fold_referents.py
  tests/test_core_page_fold_removed_facts.py -> 87 passed before the wiki-copy grant test
(cd services/orion-durable-runs) ORION_ADMISSION_TEST_DSN=<throwaway>
  pytest tests/test_phase2_birth_sql_postgres.py -> 6 passed
(cd services/orion-durable-runs) ORION_ADMISSION_TEST_DSN=<throwaway>
  pytest tests -> 2890 passed, 3 skipped  (before the later slug-join and dig.page motor-id cases; those two cases passed in the 6-test SQL file)
PYTHONPATH=<worktree> pytest tests/test_who_spoke_no_second_copy.py
  tests/test_who_spoke_migrations.py -> 18 passed
(cd services/orion-durable-runs) ORION_ADMISSION_TEST_DSN=<throwaway>
  pytest tests -> 2888 passed, 3 skipped
(cd services/orion-hub) pytest tests/test_memory_pages_ui.py
  tests/test_memory_page_dig_routes.py tests/test_orion_abilities_catalog.py
  -> 25 passed
(cd services/orion-hub) pytest tests -> 8134 passed, 1076 skipped, 2 failed
  locally: test_the_real_repo_is_clean needs repo-root cwd (passed from root);
  test_pdf_fills_fields_and_saves_nothing fails ModuleNotFoundError pypdfium2
  on this venv.
(cd services/orion-recall) pytest tests/test_know_page_read.py
  tests/test_lived_know_and_status.py -> 41 passed

python3 scripts/check_postgres_table_writers.py --require-base -> ok
python3 scripts/check_migration_required_by.py --base origin/main -> ok
python3 scripts/check_env_template_parity.py -> PASS
python3 scripts/sync_local_env_from_example.py --check -> exit 0
  (ok for HEAD d5cbe1386d)

Live read: episode_memory_referent.memory_id is uuid. The uncast join fails with
"operator does not exist: uuid = text". The patched join uses memory_id::text.
```

## Evals run

```text
No eval harness for the birth dry-run. Spec says there is no eval of "good wiki pages."
The tests check the ladder, the prompt wall, the read ledger, and apply-off.
```

## Docker/build/smoke checks

```text
Not run. No deploy. Live dry-run UNVERIFIED.
```

## Review findings fixed

- Finding: birth demand joined uuid `memory_id` to text.
  - Fix: join on `emr.memory_id::text`.
  - Evidence: live SELECT of the uncast join failed; the cast join returned.
- Finding: readonly grant opened whole tables.
  - Fix: named-column GRANT file, accepted by `plain_read` (`opened whole` false).
- Finding: role SQL files drifted from the renderer.
  - Fix: regenerated hub, durable-runs, cortex-exec, and recall role files.
- Finding: `page` / `pages` were marked reads while they write the ledger.
  - Fix: moved them to `DIG_WRITES` and the digs.md writer list.
- Finding: LIKE `%` would break psycopg binds.
  - Fix: `_psycopg_sql` doubles `%` before swapping `$n` for `%s`.
- Finding: weak-only `dig know` logged as a miss.
  - Fix: `concept_id` uses the first strong or weak hit.
- Finding: title-index status read failed open on any error.
  - Fix: fallback only when `memory_page_status` does not exist.
- Finding: felt-state full hydrate now queries concept-page titles, and the self-definition retry count did not include that read.
  - Fix: count the one cached title failure, and add a hydrate test that lists active concept slugs.
  - Evidence: `test_a_failing_query_emits_read_failed_for_self_definition_and_caches_retry` failed 23 != 22; after the count fix the core-memory-pages unit set passed 371. Breaking the slug strip made `test_hydrate_lists_active_concept_slugs_only` fail.
- Finding: Hub route pin still listed the old five memory-page routes.
  - Fix: pin `/api/memory-pages/dig/open` and `/api/memory-pages/dig/list`.
  - Evidence: `test_routes_are_mounted_on_the_hub_app` failed on those two extra paths, then passed.
- Finding: a missing wiki folder returned an empty slug set, so a colliding scratch slug could look eligible.
  - Fix: missing folder raises, and the dry-run skips the ladder.
  - Evidence: `test_missing_wiki_dir_does_not_mark_candidates_eligible` failed before the fix; restoring the empty-set return made it fail again.
- Finding: archive survival used the last write as well as the last `dig.page` open.
  - Fix: survive on last `dig.page` open, or on first write if never opened.
  - Evidence: `test_archive_sql_pins_dig_page_and_excludes_core_pages` failed when last-write `greatest(...)` was put back.
- Finding: birth demand counted recall serves only, not Juniper-spoke `dig.page` opens.
  - Fix: demand SQL unions `memory_page_read` rows with `source_kind='dig.page'`.
- Finding: a `dig know` timeout or error still wrote a miss row.
  - Fix: skip the read log when status is `timeout` or `error`.
  - Evidence: `test_know_endpoint_error_does_not_log_a_miss` failed before the skip, and failed again when the skip was removed.
- Finding: a grant or column miss on the demand query looked like an empty ladder.
  - Fix: skip only `UndefinedTable`. Privilege and column errors fail the tick.
  - Evidence: `test_grant_miss_is_not_reported_as_an_empty_ladder` failed before the change.
- Finding: the archive pass swallowed every error.
  - Fix: skip only `UndefinedTable`. Other archive errors fail the tick.
  - Evidence: `test_archive_query_error_fails_the_tick` failed before the change.
- Finding: `_psycopg_sql` left `$10` as `%s0`.
  - Fix: swap every `$n` with a regex.
  - Evidence: `test_psycopg_sql_escapes_like_percents_and_swaps_placeholders` now converts `$10`.
- Finding: window totals SQL had not been run on Postgres, and the demand test did not assert all-hub turns.
  - Fix: run `BIRTH_WINDOW_TOTALS_SQL` on the throwaway DSN and assert `all_hub_turns == 4`.
- Finding: help text said every archived `page` open restores.
  - Fix: help, `digs.md`, and the dig README say restore needs a turn id.
- Finding: a wiki-copy grant miss was logged and the tick still finished.
  - Fix: skip only a missing `memory_page_read` table.
  - Evidence: `test_wiki_copy_grant_miss_fails_the_tick` failed before the change.
- Finding: restore accepts any non-empty turn id.
  - Fix: Hub restore now requires that turn id in `cockpit_turn_sighting`. Archive survival uses the same sighting check. An unsighted id still logs the open, and does not restore or keep the page alive.
  - Evidence: `test_dig_open_with_an_unsighted_turn_id_does_not_restore` and `test_archive_ignores_a_dig_page_open_whose_turn_id_is_not_sighted`.
- Finding: CI static gates failed because `birth.py` asked whether Juniper spoke without `orion/schemas/said.py`.
  - Fix: both birth SQL templates use `words_are_junipers_sql("c")`. A stranger's prompt and an assumed car clip stay out of Juniper-spoke counts.
  - Evidence: `test_no_file_asks_whether_juniper_spoke_without_the_shared_rule` failed on `orion/memory/pages/birth.py`. `test_a_stranger_prompt_does_not_count_as_juniper_spoke` failed with 5 spoke turns before the SQL change, then passed with 3.
- Finding: Orion review 1/3. Live recall and `dig.page` store the motor turn id, which is often `chat_history_log.reply_turn_id`. The spoke join on `correlation_id` alone kept 59 of 131 Hub prompt turns in 14 days.
  - Fix: a Hub chat row counts as Juniper-spoke when sighting matches `correlation_id` or `reply_turn_id`, and both ids are emitted. The dry-run log line now says `recall_served_all_hub_turns`.
  - Evidence: live replay of the new join keeps 131 of 131 Hub prompt turns. Window totals move from 48 Juniper-spoke recall turns to 106. `test_spoke_turns_match_recall_when_sighting_is_on_reply_turn_id` failed with 0 spoke turns before the SQL change, then passed with 3. Live, 0 of 131 Hub prompt turns have recall or sighting on both ids, so emitting both ids does not double-count a serve.
- Finding: code review asked for a `dig.page` open on the motor id, and a test of the new log label.
  - Fix: add `test_phase2_birth` summary-line assert, and a Postgres case whose `dig.page` turn ids are `reply_turn_id`.
  - Evidence: those tests passed.

## Restart required

```text
No restart in this session. After merge, the normal rebuild of orion-durable-runs,
orion-hub, orion-recall, and orion-cortex-exec, plus the migration and the
readonly grant. That deploy needs Juniper's yes.
```

## Risks / concerns

- Severity: medium
- Concern: live dry-run, Hub open, and title index are UNVERIFIED until deploy.
- Mitigation: apply stays off; dry-run writes counts only; live proof after deploy.

- Severity: medium
- Concern: `said.py` still treats a missing speaker stamp as Juniper. Live, 5 of 131 Hub prompt turns in 14 days have a stamp. Apply stays off. A positive `speaker = 'juniper'` rule, or a wait for stamped history, is an apply-time decision for Juniper.
- Mitigation: this dry-run keeps the house rule and prints Juniper-spoke beside recall-served turns.

- Severity: medium
- Concern: the denylist blocks `person:juniper` and `person:orion` by key, and has no `person:` prefix. A `person:` prefix waits on Juniper, because the denylist is hers.
- Mitigation: apply is a later patch. Two keys that share a slug are already ineligible.

- Severity: low
- Concern: a `dig.page` open of `page:concept:<slug>` counts on every referent key with that slug, because the page id stores only the slug.
- Mitigation: `test_a_page_open_counts_on_every_referent_key_that_shares_the_slug` pins that join, and `evaluate_birth_candidates` marks both keys ineligible.

- Severity: low
- Concern: first apply night still needs Juniper's yes. Phase 2 recommends one birth a night. This patch writes no page.
- Mitigation: apply is a later patch after she reads the ladder.

- Severity: low
- Concern: first birth still has no concept page to open, so demand counts recall serves of referent memories.
- Mitigation: Juniper-spoke turns are counted apart from all-hub; scratch slugs cannot be stolen.

- Severity: low
- Concern: cite validator, Hub concept-page card, and nightly birth cap belong to apply, not this dry-run.
- Mitigation: apply is a later patch after Juniper reads the ladder.

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/6141
