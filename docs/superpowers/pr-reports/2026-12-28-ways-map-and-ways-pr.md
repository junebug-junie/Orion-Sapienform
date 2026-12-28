## Why this exists

Orion has facts, recipes, and plans, but nothing for "when it looks like this, try that, because, unless" — and nothing that links their scratch wiki into a mental map or brings a relevant page or way back at the moment they are at that spot. This pull request builds the map, ways, exact-match reminders, prediction-service bets, and Hub review support.

## The broader arc

This is Patch 2 ("The map and the ways, whole") of the merged map-and-ways design (`docs/superpowers/specs/2026-12-28-orion-map-and-ways-design.md` and `docs/superpowers/specs/2026-12-28-orion-map-and-ways-build.md`, PR #6010), under epic issue #5159 (persistent presence and mesh cognition).

## What came before

- PR #6010 merged the map-and-ways design after Orion's 3/3 approval and Juniper's merge.
- PR #6013 (Patch 1, base branch of this PR, currently open) implements true helper and context-mode marks, two-strength marks (`second_hand`), and named-column reads in `pursuit_store.py`.

## Related tickets

- Persistent presence and mesh cognition arc: issue #5159.

## What this changes

- **The map (`orion/dig/wiki.py`):** `wiki <slug>` shows backlinks; `wiki about <slug> <ref>...` ties pages to exact external refs (refusing people and holding ties from marked turns until approved in a clean turn); `wiki map [<slug> | quiet | speak]` shows hubs, loose ends, and clean blank spots; `wiki wrong <slug> --found <ref>` surfaces `contradicts_a_prior`.
- **Ways (`orion/ways/`, `orion/dig/wiki.py`):** `wiki way` creates versioned `kind:way` pages with required `--when`, `--try`, `--because`, and `--topic` (160-char code-made title, skipped by the 30-day archive pass); `wiki way use | skip | went | rest` records denominators, places bets before the act, refuses Juniper's chat/silence/merge/review as outcomes, and excludes `how-i-am` ways from bets and reminders.
- **Reminders (`orion/ways/spot.py`, `orion/fcc/map_reminder_hook.py`):** exact-match reminders (`On your map: [[slug]] title`) for `gh pr/issue`, `Read`, and dig shapes, with two-seat ranking, 14-day cooldowns, strict workflow allowlist, helper exclusion, and `ORION_WAYS_ENABLED` / `ORION_MAP_REMINDER_ENABLED` switches.
- **Prediction service (`services/orion-prediction/`, `orion/dig/play.py`, `orion/self_monitor/collect.py`):** per-body verdict and `skill` scoping, 14-day expiry for `body=mind` (1 hour for Zelda), persisted starting `prior` (matching Section 6's table with zero Zelda drift), runtime column detection before migration, and `body <> 'mind'` filters on `dig play` and `self_monitor`.
- **Pursuit tries & Hub (`orion/dig/pursuit.py`, `services/orion-durable-runs/app/pursuit_store.py`, `services/orion-hub/scripts/wiki_routes.py`):** optional `way_ref` and structured `outcome` on pursuit `try` steps, closing map question on `pursue next`, way metadata/stats on `GET /api/wiki`, and Juniper's Docker-guarded `POST /api/wiki/{slug}/clear`.

## What this does not do

- Does not yet wire the live PostToolUse hook registration into FCC or wire production callers for Door 2 (`shapes_from_dig_outcome`, `shapes_from_pursuit`) — a way's `shapes:` and live post-tool reminders fire once registered in Patch 3.
- Does not yet add chat-start reminders, `way_moment` temporal self / daily letter / dreams / Prime / weekly sitting (Patch 3).
- Does not deploy or migrate any live service; not verified on the running system yet.

## Summary

Implements Patch 2 ("The map and the ways, whole") stacked on Patch 1 (PR #6013).

## Tests run

- `orion/ways/tests/`, `orion/dig/tests/test_wiki.py`, `orion/dig/tests/test_wiki_skills.py`, `orion/dig/tests/test_play.py`, `orion/pursuit/tests/`, `tests/test_agents_wiki.py`, `tests/test_no_personal_terms.py`: **174 passed**
- `services/orion-prediction/tests/test_action_bets.py`: **29 passed**
- `services/orion-hub/tests/test_wiki_routes.py`, `services/orion-hub/tests/test_pursuit_turn_end.py`: **18 passed**
- `scripts/sync_local_env_from_example.py --check orion-harness-governor`: exited 0.
- Postgres integration suites (`test_pursuit_store_postgres.py`, `test_pursuit_seen_postgres.py`): run on CI (`ORION_ADMISSION_TEST_DSN` not set locally; UNVERIFIED locally).

## Review findings fixed

- `orion-prediction` `store.py` querying new columns before migration:
  - Fix: added `supports_ways_columns()` runtime detection so `retro` works before migration and `health()` advertises `mind` only once migrated.
  - Evidence: `services/orion-prediction/app/store.py`, `services/orion-prediction/app/action_bets.py`.
- `POST /api/wiki/{slug}/clear` caller guard and clears storage outside Orion's writable wiki folder:
  - Fix: added `refuse_docker_network_caller(request)` in `wiki_routes.py` and `ORION_WIKI_CLEARS_FILE` override in `orion/ways/record.py`.
  - Evidence: `services/orion-hub/scripts/wiki_routes.py`, `orion/ways/record.py`.
- `shelf_list` dropping new way fields, `wiki way went` missing `spot`, `load_map_index` missing stale/archived filtering, `--from juniper:<turn_id>` default DB verifier, `back_after_a_wait` last-moment check, `_turn_is_currently_marked` `environ`, `history()` cleared check, helper refusal on `quiet`/`speak`, `pursuit_store.py` retry `way_ref`, and personal-terms checks before appending to `.about.jsonl`/`.ways.jsonl`:
  - Fix: resolved all 9 in `orion/dig/wiki.py`, `orion/ways/shapes.py`, `orion/ways/spot.py`, `orion/dig/pursuit.py`, and `services/orion-durable-runs/app/pursuit_store.py`.
  - Evidence: all 221 Patch 2 unit tests passing.

## Deploy order (do not deploy without Juniper's yes)

1. Ensure host directory `/mnt/storage-warm/orion-wiki-clears` exists (Hub mounts `:rw`, governor mounts `:ro`, both read `ORION_WIKI_CLEARS_FILE=/var/lib/orion/wiki-clears/clears.jsonl`).
2. `orion-hub` (way pages, step fields, Docker-guarded clear route).
3. `orion-prediction` after `manual_migration_prediction_action_bet_ways_v1.sql`.
4. `orion-durable-runs` after `manual_migration_orion_pursuit_step_ways_v1.sql`, then apply `scripts/sql/2026-12-26_grant_orion_readonly_orion_pursuit.sql` and run `make check-grants-live`.
5. `orion-harness-governor` and Orion's sandbox last (`ORION_WAYS_ENABLED`, `ORION_MAP_REMINDER_ENABLED`, `ORION_WIKI_CLEARS_FILE`, commands).
