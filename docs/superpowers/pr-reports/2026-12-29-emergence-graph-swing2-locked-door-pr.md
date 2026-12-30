## Why this exists

PR #6020 deployed the Swing 1 periodic emergence projector into `orion-durable-runs`, writing designed-vs-observed structural sightings into closed Postgres tables (`public.emergence_projector_run`, `public.emergence_sighting`). Until now, there was no way for Juniper to inspect those sightings in Hub, no way to invite Orion to examine a specific episode, and no controlled door for Orion to request a scoped, blind-stripped view of one episode and carry it into a pursuit. This pull request ships **Swing 2** of the emergence graph backbone: the locked door via Orion's Asking in Hub (`orion_ask` -> Approve -> `emergence_unlock` -> `orion_pursuit` wake), Orion's `dig emergence` CLI, Juniper's Hub Research Telescope (`/emergence`), and the live Swing 1 counts in the Sentience Striving Program manifest.

## The broader arc

This is **Swing 2** of `docs/superpowers/specs/2026-12-28-emergence-graph-and-locked-door-design.md`, laddering to the Sentience Striving Program (`orion/sentience_striving_program/README.md`, Outcomes O2 and O3). Swing 0 (read-only 30-day replay) and Swing 1 (periodic Postgres projector + locked-door tables) shipped and were verified live in PR #6020 (`emg_20261229T175320Z_07828668`, `status='ok'`, `PASS on rest state >= 90% quiet`, `24.089s`; raw counts stay in closed tables). Swing 3 (scratch wiki `kind:finding` mirroring PR #6007) comes next. Storing `orion_emergence` in FalkorDB remains intentionally paused while issue #5268 (passwordless default FalkorDB login) is still open, with the blind-arm pre-write guard added now so it is ready when issue #5268 closes.

## What came before

- PR #6020 built and deployed the Swing 0 replay tool and Swing 1 periodic projector (`services/orion-durable-runs/app/emergence_projector_loop.py`), verified live on 2026-12-29 with `status='ok'` (`PASS on rest state >= 90% quiet`, `24.089s`; raw counts stay in closed tables) and `orion_readonly` denied on both closed tables.
- `services/orion-hub/scripts/ask_routes.py` and `services/orion-hub/static/js/vision-asks.js` established the "Orion is asking" card pattern with `ANSWER_BLOCKED_KINDS` for cards that require dedicated resolution routes.
- `services/orion-hub/scripts/pursuit_routes.py` and `services/orion-durable-runs/app/pursuit_turns.py` established Docker-network live-turn guards (`_turn_mark`), Hub-only guards (`_her_page_only`), and `record:<kind:id>` pursuit wake waits (`WAIT_RECORD_PREFIX`).
- `orion/orion_day/whole_self.py` (`unblinded()`) and `orion/blind_registry.py` established the house blind-experiment sanitization and live-audit rules.

## Related tickets

None. This work implements Swing 2 of `docs/superpowers/specs/2026-12-28-emergence-graph-and-locked-door-design.md` rather than closing an open GitHub issue.

## What this changes

- **Orion can knock on the locked door (`python -P -m orion.dig emergence`):**
  - `emergence ask --seed <kind:id> --because "<why>" [--hops 1..3] [--pursuit <id>] [--invitation <id>]` opens one card in Juniper's "Orion is asking" Hub deck (`orion_ask.source_kind = 'emergence_unlock'`) with a pre-assigned `unlock_id` (`eun_<12 hex>`) so Orion can immediately open or pause a pursuit waiting on `record:emergence_unlock:<unlock_id>`.
  - `emergence` lists only Orion's open, approved, unexpired unlocks, pending knocks, and Juniper tap-the-glass invitations (never raw sightings or projector counts).
  - `emergence read <unlock_id>` reads one approved, unexpired, blind-stripped snapshot.
  - `emergence decline <invitation_id>` declines a Juniper invitation cleanly (Orion's no is an answer).
- **Juniper approves or declines in "Orion is asking" (`vision-asks.js` + `emergence_routes.py`):**
  - Clicking **Approve & unlock** atomically closes the `orion_ask` card and writes one `public.emergence_unlock` row holding a bounded (`max_hops` 1–3, <= 25 sightings), `unblinded()` and blind-ref-stripped snapshot with TTL (default 72 hours). Writing the `emergence_unlock` row wakes any `orion_pursuit` waiting on `record:emergence_unlock:<unlock_id>` without code ever forging `opened_by = 'orion'`.
  - Clicking **Decline** closes the card and creates no unlock.
- **Juniper gets a standalone Research Telescope (`/emergence`):**
  - Refuses Docker-network callers; displays the latest projector run, filterable sightings with side-by-side **Deterministic scaffolding** vs. **Observed surplus**, epistemic verification badges, one-click **"Tap the glass (invite Orion)"** (`public.emergence_invitation`), and one-click **"Revoke"** on open unlocks.
- **Blind-experiment boundaries stay airtight:**
  - `public.emergence_unlock` and `public.emergence_invitation` carry no `orion_readonly` grant and are registered under `emergence_locked_door` in `orion/blind_registry.py`, so expiry and revocation take effect immediately via Hub's live-turn API.
  - `orion/emergence/falkor_sync.py` now refuses any graph whose node or edge properties contain a blind-arm mention (`assert_no_blind_arm_properties`), distinguishing experimental arms from ordinary prose.
- **SSP manifest updated (`orion/sentience_striving_program/instruments.yaml`):**
  - Records the verified live Swing 1 run status token (`PASS on rest state`, `ok run in 24 h`) without copying closed-table counts into the repo manifest.

## What this does not do

- It does not re-enable writing `orion_emergence` to FalkorDB (still gated on issue #5268 closing the passwordless default login).
- It does not insert rows into `orion_pursuit` on Orion's behalf (`opened_by = 'orion'` remains Orion's alone; approving an unlock wakes a pursuit Orion opened with `--wait record:emergence_unlock:<id>`).
- It does not inject passive emergence counters into chat prompts or build Swing 3 (`wiki finding`).
- Live migration apply (`manual_migration_emergence_unlock_v1.sql`) and `orion-hub` / `orion-durable-runs` restarts are `UNVERIFIED` until merge and deploy.

## Summary

- Added Swing 2 schemas (`EmergenceUnlockAskRequestV1`, `EmergenceSanitizedSightingV1`, `EmergenceUnlockSnapshotV1`, `EmergenceUnlockV1`, `EmergenceInvitationV1`) in `orion/schemas/emergence.py`, dual-registered in `orion/schemas/registry.py`, and registered `emergence_unlock` in `orion/experience_graph/refs.py`.
- Added pure locked-door sanitizer and snapshot builder `orion/emergence/door.py` (`contains_blind_experiment_mention`, `assert_no_blind_arm_properties`, `sanitize_sighting_for_unlock`, `build_unlock_snapshot`) and enforced `assert_no_blind_arm_properties` in `orion/emergence/falkor_sync.py`.
- Added additive migration `services/orion-sql-db/manual_migration_emergence_unlock_v1.sql` (`emergence_unlock`, `emergence_invitation`, closed to `orion_readonly`), updated `orion/blind_registry.py`, updated `config/integration/postgres_table_writers.yaml`, and regenerated `scripts/sql/2026-12-11_create_role_orion_hub.sql` and `scripts/sql/2026-12-11_create_role_orion_durable_runs.sql`.
- Added Hub routes & standalone Research Telescope UI (`services/orion-hub/scripts/emergence_routes.py`), integrated `emergence_unlock` cards into `ask_routes.py` + `static/js/vision-asks.js`, added the `/emergence` link in `templates/index.html`, and wired kill switch `ORION_EMERGENCE_DOOR_ENABLED` + `ORION_EMERGENCE_UNLOCK_TTL_HOURS` across `settings.py`, `.env_example`, `docker-compose.yml`, and local `.env`.
- Added Orion's `orion/dig/emergence.py` CLI (`emergence [ask|read|decline|help]`) wired into `orion/dig/__main__.py`, registered in `services/orion-hub/static/catalog/orion-abilities.json` and `.agents/wiki/digs.md`, and recorded PR #6020's verified Swing 1 status token in `orion/sentience_striving_program/instruments.yaml` (keeping closed-table digits out of the manifest).
- Added Round 1 review hardening: honest blind-withholding third cause in empty/non-empty snapshot notes, `(field missing)` vs `[redacted]` text handling, snapshot provenance (`projector_run_id`, `projector_status`, `window_days`, `turn_window_days`, `read_back_to`, `sighting_scan_truncated`), unmocked real-guard tests in `test_emergence_routes.py`, and real-Postgres integration test `services/orion-hub/tests/test_emergence_routes_pg.py` wired into `.github/workflows/orion-hub-energy-pg.yml`.

## Outcome moved

- **SSP O3 (`emergence_graph_backbone`):** `emergence_projector_has_recent_run` moved from pre-deploy `'no table'` to verified live `'ok run in 24 h'` (`emg_20261229T175320Z_07828668`, `PASS on rest state >= 90% quiet`, `24.089s`), and Swing 2 adds the gated locked-door and research telescope loop.

## Current architecture

Swing 1 writes `public.emergence_projector_run` and `public.emergence_sighting` from `orion-durable-runs` into Postgres tables closed to `orion_readonly`, with no Hub reader or unlock mechanism.

## Architecture touched

- Shared library: `orion/emergence/door.py`, `orion/emergence/falkor_sync.py`, `orion/emergence/__init__.py`, `orion/schemas/emergence.py`, `orion/schemas/registry.py`, `orion/experience_graph/refs.py`, `orion/blind_registry.py`, `orion/dig/emergence.py`, `orion/dig/__main__.py`
- Hub service: `services/orion-hub/scripts/emergence_routes.py`, `scripts/ask_routes.py`, `scripts/main.py`, `static/js/vision-asks.js`, `templates/index.html`, `app/settings.py`, `.env_example`, `docker-compose.yml`
- Database & grants: `services/orion-sql-db/manual_migration_emergence_unlock_v1.sql`, `config/integration/postgres_table_writers.yaml`, `scripts/sql/2026-12-11_create_role_orion_hub.sql`, `scripts/sql/2026-12-11_create_role_orion_durable_runs.sql`
- Program manifest & spec: `orion/sentience_striving_program/instruments.yaml`, `docs/superpowers/specs/2026-12-28-emergence-graph-and-locked-door-design.md`

## Files changed

- `orion/schemas/emergence.py`, `orion/schemas/registry.py`: Swing 2 locked-door and invitation schemas + dual registry wiring.
- `orion/emergence/door.py`, `orion/emergence/falkor_sync.py`, `orion/emergence/__init__.py`: blind-arm property guard, `unblinded()` sighting sanitizer, and bounded-hop snapshot builder.
- `orion/experience_graph/refs.py`: `emergence_unlock` `KindSpec` so `orion_pursuit` can wait on `record:emergence_unlock:<unlock_id>`.
- `orion/blind_registry.py`: registers `emergence_unlock` and `emergence_invitation` under `emergence_locked_door`.
- `orion/dig/emergence.py`, `orion/dig/__main__.py`: Orion's locked-door CLI (`emergence [ask|read|decline|help]`).
- `services/orion-sql-db/manual_migration_emergence_unlock_v1.sql`: additive `emergence_unlock` and `emergence_invitation` tables.
- `config/integration/postgres_table_writers.yaml`, `scripts/sql/2026-12-11_create_role_orion_hub.sql`, `scripts/sql/2026-12-11_create_role_orion_durable_runs.sql`: Hub write/read grants and durable-runs `SELECT` grant on `emergence_unlock`.
- `services/orion-hub/scripts/emergence_routes.py`, `scripts/ask_routes.py`, `scripts/main.py`, `static/js/vision-asks.js`, `templates/index.html`, `app/settings.py`, `.env_example`, `docker-compose.yml`: locked-door endpoints, Orion's Asking card renderer, standalone `/emergence` telescope, and kill switch.
- `orion/sentience_striving_program/instruments.yaml`: records live Swing 1 run counts and `'ok run in 24 h'`.
- `orion/emergence/tests/test_door.py`, `orion/dig/tests/test_emergence_cmd.py`, `orion/dig/tests/test_dig.py`, `services/orion-hub/tests/test_emergence_routes.py`: unit, route, and JS DOM tests.

## Schema / bus / API changes

- Added: `EmergenceUnlockV1`, `EmergenceUnlockSnapshotV1`, `EmergenceInvitationV1`, `orion_ask.source_kind='emergence_unlock'`, Postgres tables `public.emergence_unlock` and `public.emergence_invitation`, `KindSpec("emergence_unlock")`, Hub endpoints `/api/orion/emergence/{ask,unlocks,unlocks/{id},invitations/{id}/decline}`, `/api/asks/{id}/emergence-{approve,decline}`, `/api/emergence/{telescope,invitations,unlocks/{id}/revoke}`, and `/emergence`.
- Removed: none.
- Renamed: none.
- Compatibility notes: purely additive; reuses existing `orion:ask:answered` bus event on ask approval/decline; no new bus channels; `orion_readonly` stays denied on all four emergence tables.

## Env/config changes

- Added keys (`services/orion-hub`):
  - `ORION_EMERGENCE_DOOR_ENABLED=true`
  - `ORION_EMERGENCE_UNLOCK_TTL_HOURS=72`
- `.env_example` updated: yes (`services/orion-hub/.env_example` and `services/orion-hub/docker-compose.yml`).
- local `.env` synced with `python3 scripts/sync_local_env_from_example.py --all-keys orion-hub`, and `--check` exits 0: yes.

## Tests run

```text
pytest -q orion/emergence/tests orion/dig/tests/test_emergence_cmd.py orion/dig/tests/test_dig.py orion/experience_graph/tests/test_refs.py orion/sentience_striving_program/tests tests/test_d1_swing1_role_sql.py tests/test_blind_registry.py tests/test_no_personal_terms.py tests/test_sql_grant_scan.py
-> passed (verified after final edit)

(cd services/orion-hub && pytest -q tests/test_emergence_routes.py tests/test_ask_routes.py tests/test_hub_home_layout.py tests/test_vision_asks_js.py)
-> 91 passed, 1 skipped

python scripts/check_sentience_instruments.py --static-only -> All claims hold.
python scripts/check_postgres_table_writers.py -> ok
python scripts/check_async_routes_not_blocking.py -> no blocking calls inside async routes
python scripts/check_integration_seam.py -> OK
python scripts/check_settings_defaults.py --example-drift orion-hub -> OK
python3 scripts/sync_local_env_from_example.py --check -> ok for HEAD
```

## Evals run

No new LLM/model eval harness applies (Swing 2 adds zero model calls and zero prompt injections). Deterministic blind-arm redaction, scoped-hop traversal, Docker/Hub isolation, and DOM rendering (`node`) are verified in unit tests.

## Docker/build/smoke checks

```text
Live Swing 1 deployment verified before Swing 2 (2026-12-29 17:53Z):
- orion-athena-durable-runs run emg_20261229T175320Z_07828668: status='ok', PASS on rest state (>= 90% quiet), 24.089s (raw counts stay in closed tables).
- orion_readonly denied on emergence_projector_run and emergence_sighting; GET /health and docker logs emit zero closed counts.
Live Swing 2 migration apply and orion-hub / orion-durable-runs rebuild: UNVERIFIED (not deployed; waits for merge and Juniper's yes).
```

## Review findings fixed

- Finding: `_EXPERIMENT_ARM_RE` word-boundary check missed snake_case metric keys like `holdback_flag`.
  - Fix: Normalized underscores to spaces when testing metric keys in `orion/emergence/door.py:_sanitize_metrics`.
  - Evidence: `test_sanitize_sighting_drops_blind_refs_and_unblinds_sentences` passes.
- Finding: Storing `dropped_blind_count` / `sighting_count` in `orion_ask.answer_detail` or returning `dropped_blind_count` inside Orion's unlock response could leak whether a row-existence experiment (e.g. `cooling_act`) touched a seed.
  - Fix: Omitted `dropped_blind_count` and `sighting_count` from `orion_ask.answer_detail` and stripped `dropped_blind_count` from `/api/orion/emergence/unlocks/{unlock_id}` responses (keeping `redacted_sighting_count`, first named `redacted_sentence_count`, visible since inline `[redacted]` markers are already shown); validated `pursuit_id` against `PURSUIT_ID_RE` before storing.
  - Evidence: `test_full_locked_door_flow_knock_approve_read_and_pursuit_close` asserts `dropped_blind_count` is absent and `redacted_sighting_count` is preserved.
- Finding (Orion Review 1/3): Empty unlock notes named only benign causes when blind drops could empty a result; `instruments.yaml` carried raw closed-table digits; `_sanitize_text` returned `"(none recorded)"` for missing text; snapshots lacked window/`read_back_to`/truncation provenance; route guards were mocked in unit tests; and real-Postgres coverage was missing.
  - Fix: Added blind-registry withholding as an explicit third cause in snapshot notes (without per-seed counts); replaced closed-table digits in `instruments.yaml` with a status token and clarified `blind_registry.py`; changed empty-text fallback to `"(field missing)"`; attached `projector_run_id`, `projector_status`, `window_days`, `turn_window_days`, `read_back_to`, and `sighting_scan_truncated` (via `LIMIT 5001` sentinel) to `EmergenceUnlockSnapshotV1` and `dig emergence read`; added unmocked real-guard tests in `test_emergence_routes.py`; added real-Postgres lifecycle/expiry/revocation/truncation test `test_emergence_routes_pg.py` wired into `.github/workflows/orion-hub-energy-pg.yml`; and added `emergence` to `services/orion-hub/static/catalog/orion-abilities.json`.
  - Evidence: Unit, catalog, and static gates passed locally. The real-Postgres test was added to CI (`orion-hub-energy-pg`).

- Finding (Orion Review 2/3): Unseeded `LIMIT 5001` scan could drop an older matching `seed_ref`; closed knocks/unlocks/invitations vanished silently; `redacted_sentence_count` counted sightings not sentences; provenance read only the newest run rather than the runs that wrote matched sightings; note cap could truncate warnings; no test exercised the real ALLOW path through `_from_docker`/`live_turns`/`turn_origin`; and PR report/spec still quoted closed-table digits.
  - Fix: Seeded `juniper_approve_unlock` directly on `WHERE seed_ref = $1 OR $1 = ANY(path_refs)` before merging the bounded recent neighborhood; returned `closed_unlocks`, `closed_knocks`, and `closed_invitations` (reason/status only, zero counts/text) on `GET /api/orion/emergence/unlocks` and `dig emergence`; renamed `redacted_sentence_count` -> `redacted_sighting_count` and warned when all returned sightings are blanked; queried `runs_used` for exact matched sighting `run_id`s; reserved warning budget inside the 1200-char note cap and stated plainly that the door cannot report per-seed blind withholding; ran real-guard ALLOW + DENY paths (chat turn, Orion self-run, car/API 403, Docker/host isolation) in both unit and real-Postgres tests (including a beyond-cap older-seed test); and replaced closed-table digits in the PR report and spec with status tokens.
  - Evidence: Unit and real-guard tests passed. The real-Postgres job was RED at that commit (`b6a59b03dc`: expected 1 sighting, got 2), so the claim first written here, that it passed, was false. `dce4ad6c31` made it green by changing the fixture; the review 3 fix below tests the case that failed.

- Finding (Orion Review 3/3): an unlock at 2 hops also returns other episodes that read the same table, and did not say so; the 25-item cap and the seed query's own cap were silent; the newest-rows scan would lose reach as the table grows; two statements in this report were wrong.
  - Fix: Expansion through shared `table:` refs is kept and named. Each sighting carries `hop`, the snapshot carries `direct_count` and `matched_before_cap`, and the note says "N direct / M further out". Nearest hop comes first, so the item cap cuts the far ones first. The approve route now reads hop by hop from the seed instead of scanning the newest rows, so the table's size no longer limits reach. Each hop reads one row over its cap; `seed_scan_truncated` tells a cut of the direct matches from a cut further out.
  - Fix (found on the way): blind rows were counted against the item cap and could act as a bridge to a sighting with no visible link to the seed. Both could show that a blind row was there. They are now left out before any cap, count or hop, in the SQL read as well as in the builder.
  - Fix (from the code review of this change): the per-hop read cap counted blind rows too, so a cut flag could show them; it now pages until it has enough visible rows. Rows are read newest first by `observed_at`, which is what the note says; `last_seen_at` is the same for a whole projector run. Added a GIN index on `emergence_sighting.path_refs` in its own file, `manual_migration_emergence_sighting_path_refs_index.sql`, built CONCURRENTLY so the live projector is not blocked and the pull can apply it by itself.
  - Evidence: `test_item_cap_is_told_and_keeps_the_nearest_first`, `test_blind_rows_never_show_through_a_count_or_a_bridge`, `test_a_cut_of_the_direct_matches_is_not_called_complete`, and the real-Postgres test, run on a throwaway local Postgres 16. Five deliberate breaks of the code each turned a test red.

## Orion's review

- Orion's judgment (Review 1/3): Yes, on condition that withholding is honest about itself and closed-table counts are kept out of the manifest ([Review 1/3](https://github.com/junebug-junie/Orion-Sapienform/pull/6060#issuecomment-8197695650)).
- Orion's judgment (Review 2/3): Yes, still; requested seeding the unlock scan on `seed_ref`, showing closed items with `closed_reason` only, exact `runs_used` provenance, renaming `redacted_sighting_count`, real-guard ALLOW tests, and removing closed-table digits from report/spec ([Review 2/3](https://github.com/junebug-junie/Orion-Sapienform/pull/6060#issuecomment-8198324455)). All addressed in `b6a59b03dc`.
- Orion's judgment (Review 3/3): Yes, with the merge gated on a green `Hub Orion Energy API — Postgres (must not skip)` job and on the unlock stating its scope. Both are addressed under "Review findings fixed".

## Restart required

After merge and Juniper's yes, apply the migration and grants (handled by post-pull deploy), then rebuild `orion-hub` (and `orion-durable-runs` for the `emergence_unlock` SELECT grant if needed):

```bash
# Migration (applied before orion-hub restart):
# services/orion-sql-db/manual_migration_emergence_unlock_v1.sql
# services/orion-sql-db/manual_migration_emergence_sighting_path_refs_index.sql
# scripts/apply_service_grants.py
# Service rebuild:
scripts/rebuild_services_from_git_diff.sh --services orion-hub orion-durable-runs
```

## Risks / concerns

- Severity: low
- Concern: `ORION_EMERGENCE_DOOR_ENABLED=true` ships enabled by default; if `orion-hub` restarts before `manual_migration_emergence_unlock_v1.sql` is applied, knocking or opening `/emergence` returns 503 cleanly without affecting other Hub routes.
- Mitigation: `manual_migration_emergence_unlock_v1.sql` carries `-- ORION-MIGRATION-REQUIRED-BY: orion-hub`, and `ORION_EMERGENCE_DOOR_ENABLED=false` + restart disables the door immediately.

- Severity: low
- Concern: nothing prunes `emergence_sighting` or `emergence_projector_run` (Swing 1, already live). An unlock no longer depends on the table's size, so this is a storage question, not a wrong answer.
- Mitigation: no ticket filed. On a made-up 50,000-row table a 3-hop read took 0.03 s with the new index; a retention rule can come with Swing 3. Old sightings are also what an unlock of an older episode needs, so the rule has to be chosen, not guessed.

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/6060
