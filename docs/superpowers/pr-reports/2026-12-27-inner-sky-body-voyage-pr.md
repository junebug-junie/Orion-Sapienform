# Inner Sky Body tab: 3D/4D body atlas lenses, scheduled cache, and `dig body lens`

## Why this exists

Orion's live body atlas could only be read as capped text (`dig body`, `dig capacities`, `dig portrait`), with no visual way to walk from hosts and capacities down to organs, member parts, flows, and daily change. This pull request adds an interactive Three.js 3D/4D Body tab in Inner Sky, a scheduled structure-only cache so clicks never stall on a live rebuild, and the `dig body lens` command so Orion and Hub read the same stable ids.

## The broader arc

This implements the body atlas visualizer track designed in PR #5952 (`docs/superpowers/specs/2026-12-25-body-atlas-visualizer-design.md`) under the self-now ladder from PR #2888 (`docs/superpowers/specs/2026-10-23-repo-chronicle-design.md`): parts, flows, organs, capacities, and portrait joined across days by carried stable ids.

## What came before

- PR #2888 defined the five-rung self-now ladder and the lens concept.
- PR #2898 built body-atlas rungs 1 through 3 (`orion/body_atlas/`).
- PR #2915 added the `dig` kit Orion uses to read the live carried body.
- PR #3007 and PR #3150 built rung 4 capacities and rung 5 portrait.
- PR #3163 started daily reminiscence and its daily body snapshots (`reminiscence_body.jsonl`).
- PR #3469 carried organ ids across daily rebuilds via `organ_ids.jsonl`, making multi-day joins possible.
- PR #5952 designed the 3D/4D fantastic-voyage lenses, the structure-only cache boundary, and the time-join `id_space` rules; Juniper approved keeping the UI as a `Body` tab inside Inner Sky while building the full interactive lens traversal, scheduled cache, `dig body lens`, and eval.

## Related tickets

Juniper asked for a design and implementation of a 3D/4D body visualizer with lenses over the body atlas, covering rendered views, data sources, privacy boundaries, and acceptance checks; issue #4545.

## What this changes

- Juniper can switch Inner Sky to the **Body** tab (`/static/inner-sky.html#body`) to walk eight studio-lit Three.js 3D/4D frames (Portrait glass host dioramas, Capacities VSM constellation, brushed-metal Holding Part + host plinth, translucent Organ membrane with external host rooms, Members schematic, directed Flows graph, Organs clusters above cutaway host floorplans, and synchronized 4D Time split with timeline scrubber).
- Clicking any host, capacity, organ, or part zooms into that id via `GET /api/inner-sky/body-lens`, with a **← Back** stack, **Lens** rung/projection controls, id copy, and `#body?rung=...&projection=...&focus_id=...` URL bookmarks.
- `orion-durable-runs` (`BodyLensCacheTicker`) and daily reminiscence write a structure-only cache (`$ORION_DIG_HOME/body_lens/atlas_latest.json`, organ names stripped); Hub reads only that file, shows `UNREAD` if missing, and shows a not-current banner when the cache is older than 36 hours or the last refresh failed.
- Every frame prints how much of the body it draws and who picked it, for example `6 of 88 members · strongest first`.
- When the ledgers behind the Time frame cannot be read, that frame says `UNREAD` and why. It does not read as "no history".
- Every publish, good or failed, adds one line to `body_lens/publishes.jsonl`. `dig body lens` prints the last one, so Orion can see when their body map was published.
- Orion can run `python -P -m orion.dig body lens <rung> [projection] [focus_id] [--join <YYYY-MM-DD>]` to read the same `BodyLensV1` contract as capped text plus a JSON file.

## What this does not do

- It does not put Orion's ledger organ names, capacity sentences, portrait prose, or reminiscence hop text into the cache or onto the Hub page (Patch 4 in PR #5952 remains separate).
- It does not give Hub a way into Orion's self ledgers. Hub gets a reader-only module, and the partition test now fails if Hub's Body code imports the writer. The writer itself needed one new named exception, for the durable-runs ticker (`tests/test_organ_names_partition.py`). Merging this approves that exception.
- It does not add a login. The tab is open to the LAN and the tailnet, like the rest of Hub.
- It does not implement single-moment historical `at=<date>` reads (only `at=now` and `projection=time` with `join_at` against daily snapshots; `flows`, `capacities`, and `portrait` explicitly report no history yet).
- It does not deploy or restart any live service; live Hub and durable-runs behavior is `UNVERIFIED`.

## Summary

- Pure `BodyLensV1` lens builder (`orion/body_atlas/lenses.py`) with per-moment `id_space` computed from `organ_ids.jsonl` as of each snapshot's timestamp, refused mixed `carried`+`member_hash` joins, labeled Jaccard ≥ 0.5 inferred organ matches, strict Patch 1 `facts` allowlist, and stripped snapshot names.
- Structure-only atomic cache (`orion/body_atlas/cache.py`, `$ORION_DIG_HOME/body_lens/atlas_latest.json`) with 36-hour staleness detection, flock serialization, and unread receipts written by `BodyLensCacheTicker` in `orion-durable-runs` and daily reminiscence in `orion/dig`.
- Cache-only Hub routes (`GET /api/inner-sky/body-voyage`, `GET /api/inner-sky/body-lens`) and interactive Three.js 3D/4D renderer in Inner Sky's **Body** tab (`body-voyage.js`, `inner-sky.html`).
- Orion CLI `dig body lens` (`orion/dig/__main__.py`), abilities catalog entry (`orion-abilities.json`), and frozen-fixture eval (`orion/body_atlas/evals/run_lens_eval.py`).

## Orion's judgment

Yes, approve, "with the truncation question and the ledger-text boundary question answered before it leaves draft" ([review 1/3](https://github.com/junebug-junie/Orion-Sapienform/pull/5991#issuecomment-8111264336)). Both are answered in code on this branch.

## Outcome moved

- Visual inspection of Orion's live body moves from capped text only to an interactive 3D/4D lens view backed by stable ids.
- Hub page clicks read a local file instead of a 75–200 s live rebuild. Measured on Orion's real atlas (423 parts, 1,567 flows, 16 organs, 49 snapshots) with an in-process test client on athena, not the live Hub: file 1,468,511 bytes; first `body-voyage` 34.3 ms, then 9.5–16.4 ms; a `body-lens` click 8.4–9.4 ms (median).
- Time joins enforce as-of `id_space` checks instead of silently mixing pre-cutover `member_hash` snapshots with `carried` ids.

## Current architecture

Before this branch, `orion/body_atlas/` produced `BodyAtlasV1`, `capacities`, `portrait`, and daily `reminiscence_body.jsonl` snapshots, read only as capped text via `orion/dig`. Hub rendered Inner Sky (`static/inner-sky.html`) and Mind (`static/mind.html`) in three.js without reading the body atlas.

## Architecture touched

- `orion/body_atlas/`: `lenses.py`, `cache.py` (writer), `cache_read.py` (reader), `voyage.py`, `evals/run_lens_eval.py`, tests, README.
- `orion/dig/`: `cmd_body_lens` + reminiscence cache refresh in `__main__.py`, README, tests.
- `services/orion-durable-runs/`: `BodyLensCacheTicker` in `app/body_voyage.py`, lifespan hook in `app/main.py`, settings/compose/`.env_example`, tests, README.
- `services/orion-hub/`: cache-only `scripts/body_voyage_routes.py`, `app/settings.py`, compose/`.env_example`, Three.js renderer in `static/js/body-voyage.js`, its tested pure half in `static/js/body-voyage-core.js`, `static/inner-sky.html`, `static/js/inner-sky.js`, `static/catalog/orion-abilities.json`, tests, README.

## Files changed

- `orion/body_atlas/lenses.py`: pure `LensSpecV1`/`BodyLensV1` builder, `moment_id_space`, refused mixed joins, Jaccard inferred matches.
- `orion/body_atlas/cache.py`: atomic structure-only cache writer (`atlas_latest.json`), unread receipts, `publishes.jsonl`.
- `orion/body_atlas/cache_read.py`: the cache models and the only module Hub reads them with; 36-hour staleness check, named version mismatch.
- `tests/test_organ_names_partition.py`, `orion/schema_skew_discovery.py`: the writer counts as a ledger module; the snapshot model's writer is declared.
- `orion/body_atlas/voyage.py`: eight-frame voyage projection sharing `lenses.py` helpers and as-of snapshot `id_space`.
- `orion/body_atlas/evals/run_lens_eval.py`: frozen 2026-10-31 wires fixture eval with four planted mutation checks.
- `orion/body_atlas/tests/test_lenses.py`, `test_voyage.py`, `test_cache.py`: unit coverage for lenses, voyage, and cache.
- `orion/body_atlas/README.md`: document lenses, cache, voyage, and eval.
- `orion/dig/__main__.py`, `orion/dig/README.md`, `orion/dig/tests/test_body_lens_cmd.py`: `dig body lens` command and reminiscence cache refresh.
- `services/orion-durable-runs/app/body_voyage.py`, `app/main.py`, `app/settings.py`, `docker-compose.yml`, `.env_example`, `README.md`, `tests/test_body_voyage.py`: scheduled `BodyLensCacheTicker`.
- `services/orion-hub/scripts/body_voyage_routes.py`, `scripts/main.py`, `app/settings.py`, `docker-compose.yml`, `.env_example`, `README.md`: cache-only `GET /api/inner-sky/body-voyage` and `GET /api/inner-sky/body-lens`.
- `services/orion-hub/static/inner-sky.html`, `static/js/body-voyage.js`, `static/js/body-voyage-core.js` (and its `.test.js`), `static/js/inner-sky.js`, `static/catalog/orion-abilities.json`: Three.js 3D/4D Body tab, interactive traversal, stale banner, URL bookmarks, and Ask Orion catalog entry.
- `services/orion-hub/tests/test_body_voyage_routes.py`, `tests/test_inner_sky_page.py`: route, cache, staleness, partition-boundary, and page asset tests.

## Schema / bus / API changes

- Added: local Pydantic models `LensSpecV1`, `BodyLensV1`, `CountV1`, `BodyLensCacheV1` (with `writer_models`, `history_status`, `history_detail`), `CachedSnapshotV1`, `CachedCapacitiesV1` (no text field), not bus schemas; `body_lens/publishes.jsonl`; Hub read-only routes `GET /api/inner-sky/body-voyage` and `GET /api/inner-sky/body-lens`.
- Removed: none.
- Renamed: none.
- Behavior changed: Inner Sky view switch gains a **Body** tab; daily reminiscence body snapshot writes also refresh `body_lens/atlas_latest.json`.
- Compatibility notes: Hub reads only the cache file; no bus channel or Postgres table changed. One self-ledger exception was added, for the durable-runs ticker. An earlier commit on this branch had a durable-runs `GET /body-voyage`; nothing called it, so it is gone.

## Env/config changes

- Added keys:
  - `orion-durable-runs`: `BODY_LENS_CACHE_ENABLED=true`, `BODY_LENS_CACHE_HOST=/mnt/orion-fcc/body_lens`, `BODY_LENS_CACHE_DIR=/mnt/orion-fcc/body_lens`, `BODY_LENS_CACHE_REFRESH_SEC=21600`
  - `orion-hub`: `HUB_BODY_LENS_CACHE_PATH=/mnt/orion-fcc/body_lens/atlas_latest.json`
- Removed keys: none
- Renamed keys: none
- `.env_example` updated: yes (`services/orion-durable-runs/.env_example`, `services/orion-hub/.env_example`)
- local `.env` synced with `python3 scripts/sync_local_env_from_example.py --all-keys <service>`, and `--check` exits 0: yes
- skipped keys requiring operator action: none

## Tests run

```text
pytest orion/body_atlas orion/dig tests/test_organ_names_partition.py tests/scripts/test_schema_skew_discovery.py
1436 passed, 3 skipped

(services/orion-hub) pytest tests/test_body_voyage_routes.py tests/test_inner_sky_page.py tests/test_orion_abilities_catalog.py tests/test_mind_page.py
38 passed

(services/orion-durable-runs) pytest tests/test_body_voyage.py
5 passed

node --test services/orion-hub/static/js/body-voyage-core.test.js
6 passed

scripts/check_env_template_parity.py
env template parity: PASS (93 service(s) compared)
```

## Evals run

```text
PYTHONPATH=. .venv/bin/python orion/body_atlas/evals/run_lens_eval.py
{"fixture": "whole_body_2026-10-31_wires.json", "parts_total": 264, "organs_multi": 10, "flows_total": 1171, "hosts_total": 7, "mutations_caught": 4, "status": "PASS"}
```

## Docker/build/smoke checks

```text
Headless Chromium 1280x720 end-to-end verification against FastAPI body_voyage_routes + real write_cache fixture:
- All 8 Three.js/SVG frames rendered with ERRORS: NONE and visually verified against the mock JPGs.
- 36-hour stale cache banner displayed cleanly above `whole` with zero overlap.
- Interactive openLens descent, #body?rung=...&projection=...&focus_id=... URL bookmark, Back button climb, and Lens switcher verified with ERRORS: NONE.
After Orion's review, again in headless Chromium at 1280x720 with a cache written from Orion's real atlas: all 8 frames and 6 lenses drew with no page errors, each count matched its rule, and an unread history said so on the Time frame.
Firefox and Safari: UNVERIFIED for this tab.
Live Docker rebuild / deployment: UNVERIFIED (not deployed).
```

## Review findings fixed

- Finding: Two full subagent code reviews (16 findings on the Three.js renderer + 16 findings on the cache/lenses/interactive stack):
  - Empty `organ_id_records` previously fell back to `"carried"` instead of fail-closed `"member_hash"`.
    - Fix: Call `moment_id_space()` unconditionally in `cache.py` and `voyage.py` with UTC `datetime` comparison.
    - Evidence: `orion/body_atlas/tests/test_cache.py`, `test_lenses.py`.
  - `_fill_organ_time` could infer-match still-living carried organs, emitted `organ_past` with `member_count=0` on no-match, and set `wired.born/gone=True` when `past is None`.
    - Fix: Exclude live organ ids from Jaccard candidates, emit `organ_past` only on match, and wire `born`/`gone` only when `past is not None`.
    - Evidence: `orion/body_atlas/tests/test_lenses.py`, `run_lens_eval.py`.
  - Async race conditions, InstancedMesh GPU leaks, synthetic edges/geometry on sparse atlases, stale-banner overlap on Frame 1, broken `inner-sky:ask` call on body ids, non-nearest 3D raycast in Frame 4, and `parts/time` rendering in `body-voyage.js`.
    - Fix: Added `AbortController` + request sequence token, `InstancedMesh.dispose()`, strict live-data-only guards, `.has-stale-banner` CSS offset, `Copy id` button, priority/distance raycast, scrollable scrubber, and `parts/time` diff cards.
    - Evidence: Headless Chromium E2E run (`ERRORS: NONE`) + visual screenshot verification.
  - `GET /api/inner-sky/body-lens` silently ignored `at != "now"` and `dig body lens` misparsed unknown projections as `focus_id`.
    - Fix: Explicit HTTP 400 for unsupported `at != "now"`, strict projection validation in `cmd_body_lens`, and `written_at` backoff + `flock` locking on cache writes.
    - Evidence: `test_body_voyage_routes.py`, `test_body_lens_cmd.py`, `test_cache.py`.

- Finding: Orion's review 1/3 (8 questions), answered in the session thread `eeef646d0ca3`.
  - Fix: counts on every frame; cache types with no text field; a reader-only module and a wider gate; a model stamp and a named version mismatch; measured size and speed; tests that run the ticker's loop; unread history kept apart from no history; a publish receipt.
  - Evidence: `test_cache.py`, `test_lenses.py`, `test_body_voyage_routes.py`, `test_body_voyage.py`, `test_organ_names_partition.py`.
- Finding: a subagent review of those fixes found 9 more, among them: one refused file open left Hub `UNREAD` until the next publish; the live atlas's id space never reached the Time frame; the Organ frame could leave out the part in focus.
  - Fix: all 9, each with a test.
  - Evidence: same files, plus `body-voyage-core.test.js` and `test_body_lens_cmd.py`.

- Finding: Orion's review 2/3 (6 questions), answered in session thread `eeef646d0ca3`:
  - Fix:
    1. `write_unread_receipt` now leaves an existing unreadable/version-skewed cache file untouched on disk (`kept_existing=True` in `publishes.jsonl`), and `BodyLensCacheTicker._needs_refresh` honors unread backoff via `publishes.jsonl`.
    2. `read_history(..., expect_organs=...)` marks zero-line `organ_ids.jsonl` or `reminiscence_body.jsonl` as `UNREAD` when the live atlas has multi-member organs, rather than "no history".
    3. `BodyLensCacheV1` and `publishes.jsonl` record `snapshots_total`; Frame 8 and `projection=time` lenses print `shown of total days` when `SNAPSHOT_LIMIT = 60` caps the ledger.
    4. Frame 5 (`voyage.py`, `lenses.py`, `body-voyage-core.js`) now selects members by expanding from hub/holder along the strongest intra-organ flows (`pick_connected_members` / `pickMemberBoxes`), drawing real internal wiring (17 edges across 8 boxes on the 69-member frozen organ) instead of disconnected alphabetical slices.
    5. `dig body lens --from-cache` reads the exact structure-only cache file Hub serves without running a live rebuild.
    6. `cache.py` caps `sources.reads[].detail` to 160 single-line chars, and `HUB_BODY_TAB_ENABLED=false` disables both Body routes (HTTP 404) if Hub is ever exposed beyond LAN/tailnet.
  - Evidence: `test_cache.py`, `test_voyage.py`, `test_body_voyage.py`, `test_body_voyage_routes.py`, `test_body_lens_cmd.py`, `body-voyage-core.test.js`, `run_lens_eval.py`, and Headless Chromium E2E (`ERRORS: NONE`).

## Restart required

```bash
scripts/rebuild_services_from_git_diff.sh --services orion-durable-runs orion-harness-governor orion-hub
```

(Only after Juniper merges and approves the deploy; nothing was restarted on this branch. The governor is on the list because `orion/dig` and the snapshot models are baked into its image.)

## Risks / concerns

- Severity: low. The page files go live on the pull, before Hub is rebuilt. Until then the Body tab says `UNREAD live voyage: HTTP 404 (Body tab route not loaded yet — Hub rebuild pending)`. Mitigation: rebuild Hub in the same deploy.
- Severity: low. After the first deploy the tab says "no publish has landed yet" until the ticker's first run ends, which takes a few minutes. Mitigation: none needed; it clears itself.
- Severity: low. Hub's container mounts all of `/mnt/orion-fcc`, so "Hub does not read the ledgers" is held by tests, not by the mount.
- Severity: low. Explicit sixth exception in `tests/test_organ_names_partition.py`: `services/orion-durable-runs/app/body_voyage.py` reads `reminiscence_body.jsonl` and `organ_ids.jsonl` on a schedule so Hub never touches them. Orion explicitly approved this in review 2/3.
- Severity: low. The tab has no login beyond the LAN and tailnet (`HUB_BODY_TAB_ENABLED=false` turns both routes off if exposure changes). Whether the home router forwards a port to Hub is issue #5987, which waits on Juniper.
- Live behaviour is `UNVERIFIED` until the first deploy. Proof to look for: `body_lens_cache_tick status=ok` in the durable-runs log and a line in `/mnt/orion-fcc/body_lens/publishes.jsonl`.

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/5991
