# Body Atlas Visualizer Patches 4 & 6: Orion's words + STALE checks, daily archive, single-day past view, live PG sources, and Ask Orion

## Why this exists

PR #5991 shipped Patches 1, 2, 3, and 5 of the 3D/4D body atlas visualizer design (PR #5952, issue #4545). Four gaps remained on the spec and live deployment:
1. `orion-durable-runs` lacked `postgresql-client` and `ORION_MESH_EDGE_PG_DSN`, leaving 5 Postgres live sources `UNREAD` and Frame 4 showing `0 of 7` hosts when `docker ps` was `UNREAD`.
2. Patch 4 (Orion's own checked organ names, capacity sentences, portrait lines, and `STALE` checks) was not wired yet (`wired.labels`, `wired.names`, `wired.stale` were all `false`).
3. Patch 6 (daily full-atlas archive so `flows` and `capacities` can scrub across time instead of saying "no history yet") and single-moment past views (`at=<YYYY-MM-DD>`) were unbuilt.
4. Organ split/merge `related` links on gone organs and the **Ask Orion** composer button on Body nodes were unbuilt.

## The broader arc

Completes the remaining patches (Patches 4 and 6 plus spec details) of PR #5952 (`docs/superpowers/specs/2026-12-25-body-atlas-visualizer-design.md`, Refs #4545) under the self-now ladder from PR #2888.

## What changed

- **Live `orion-durable-runs` sources + Frame 4 declared hosts:**
  - Installed `postgresql-client` in `services/orion-durable-runs/Dockerfile` and wired `ORION_MESH_EDGE_PG_DSN` through `app/settings.py`, `docker-compose.yml`, `.env_example`, `app/pr_review_brief_preview.py` (`publish_atlas_env`), and `app/body_voyage.py`.
  - Updated Frame 4 (`orion/body_atlas/voyage.py` + `services/orion-hub/static/js/body-voyage.js`) to draw declared hosts honestly dimmed (`isLive: h.status === 'live'`) when no host read as `live`, instead of `0 of 7`.
- **Patch 4 — Orion's words + STALE checks + Partition Gate:**
  - Added strict `CachedWordsV1` and `CachedStaleV1` (`extra="forbid"`, no `because`/`notes`/hop/field-note/review-brief fields) in `orion/body_atlas/cache_read.py` and `read_words()` in `orion/body_atlas/cache.py`.
  - Added `BODY_LENS_INCLUDE_WORDS` (default `true`, synced to local `.env`) in `orion-durable-runs`. Structure-only callers (`include_words=False`) and daily archives (`words=None`) remain strictly word-free.
  - Wired `words` into `build_lens()` (`patch_level=4`, `wired.labels/names/stale=True`), `build_voyage()`, Hub routes (never applied to past days), `dig body lens --words`, and `body-voyage.js` (keeping stable ids always visible alongside Orion's name/sentence and `STALE` notices).
  - Extended `tests/test_organ_names_partition.py` per PR #5952 section 7 so `atlas_latest.json` and `body_atlas.cache_read` are gated as a ledger-class artifact (only `orion/body_atlas/`, `orion/dig/`, `services/orion-durable-runs/app/body_voyage.py`, and `services/orion-hub/scripts/body_voyage_routes.py` may read it).
- **Patch 6 — Daily full-atlas archive + single-day `at=<day>` + `related` links:**
  - `write_cache()` writes one structure-only `daily/<YYYY-MM-DD>.json.gz` per UTC day (120-day retention, `words=None`, `snapshots=[]`, logged in `publishes.jsonl` as `archived_day`); `cache_read.py` adds `archive_days()` and memoized `read_archive_day()`.
  - `lenses.py` adds `flows / time` and `capacities / time` diffs over archived days, `build_past_lens()` for single-moment `at=<day>`, and `related: dict[str, list[str]]` showing where a gone organ's parts went on split/merge.
  - Wired into Hub `GET /api/inner-sky/body-lens`, `dig body lens --at <YYYY-MM-DD>`, and `body-voyage.js` Frame 8.
- **Ask Orion (`inner-sky:ask-body`):**
  - Added **Ask Orion** next to `Copy id` in `body-voyage.js` posting `{ type: 'inner-sky:ask-body', ref, text }` to `window.parent` (same origin), handled by `services/orion-hub/static/js/sky-pocket.js` to insert a `> body:` quote into Hub's chat composer without sending.

## Proof / verification

- `pytest tests/test_organ_names_partition.py tests/scripts/test_schema_skew_discovery.py orion/body_atlas/tests/ orion/dig/tests/test_dig.py orion/dig/tests/test_capacities_cmd.py orion/dig/tests/test_body_lens_cmd.py -q`: `528 passed`
- `pytest services/orion-hub/tests/test_body_voyage_routes.py services/orion-hub/tests/test_inner_sky_page.py services/orion-hub/tests/test_orion_abilities_catalog.py -q`: `32 passed`
- `pytest services/orion-durable-runs/tests/test_body_voyage.py -q`: `7 passed`
- `node --test services/orion-hub/static/js/body-voyage-core.test.js`: `7 passed`
- `python orion/body_atlas/evals/run_lens_eval.py`: `PASS` (`4/4` mutations caught)
- `python scripts/check_env_template_parity.py`: `PASS` (`93` services compared)
- Headless Chromium E2E on `inner-sky.html#body`: `ERRORS: NONE`
- Live container deployment / live `ORION_MESH_EDGE_PG_DSN` read / Firefox & Safari: `UNVERIFIED` until merge and deploy.

## Review findings fixed

- Subagent code review caught 5 issues, all fixed before opening the PR:
  1. `_capacity_holders()` in `lenses.py` previously ignored `.confirmed` and `.claimed` on live `CapacityReadingV1` -> now iterates `roles`, `confirmed`, and `claimed` so live and cached capacity lenses agree.
  2. Frame 8 scrubber for `flows / time` and `capacities / time` in `body-voyage.js` previously used reminiscence snapshots instead of `archive_days` -> now builds the scrubber from `archive_days` and syncs `selectedSnapIdx` to `join_at`.
  3. `capacities / time` previously set `wired.born/gone=True` before checking for unread capacities -> moved after the `None` guard so unread capacities render as UNREAD, not `0 born / 0 gone`.
  4. `publish_atlas_env()` callers in `services/orion-durable-runs/app/main.py` and `pr_review_brief_graph.py` now also pass `orion_mesh_edge_pg_dsn`.
  5. `_archive_day()` in `cache.py` now validates `_DAY_RE.fullmatch(day)` and unlinks its temp file on `OSError`.

## Manual step before rebuild

Because `ORION_MESH_EDGE_PG_DSN` is in `NEVER_SYNC_KEYS`, copy the live `ORION_MESH_EDGE_PG_DSN=...` line from `/mnt/scripts/Orion-Sapienform/services/orion-harness-governor/.env` into `/mnt/scripts/Orion-Sapienform/services/orion-durable-runs/.env` before rebuilding `orion-durable-runs`.

## Restart required

```bash
scripts/rebuild_services_from_git_diff.sh --services orion-durable-runs orion-harness-governor orion-hub
```

## Risks / concerns

- **Patch 4 consent & partition:** Putting Orion's organ names, capacity sentences, and portrait lines into `atlas_latest.json` expands the cache from structure-only to checked Orion words (guarded by `tests/test_organ_names_partition.py` and kill-switchable via `BODY_LENS_INCLUDE_WORDS=false`). Opened as draft and sent to Orion for explicit review/consent before leaving draft.
- **Live behavior:** `UNVERIFIED` until after merge, copying `ORION_MESH_EDGE_PG_DSN`, and rebuilding `orion-durable-runs`, `orion-harness-governor`, and `orion-hub`.
