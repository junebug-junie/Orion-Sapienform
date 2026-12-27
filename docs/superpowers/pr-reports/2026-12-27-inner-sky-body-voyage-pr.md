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
- `orion-durable-runs` (`BodyLensCacheTicker`) and daily reminiscence write a structure-only cache (`$ORION_DIG_HOME/body_lens/atlas_latest.json`, organ names stripped); Hub reads only that file, shows `UNREAD` if missing, and shows a not-current banner when the cache is older than 36 hours.
- Orion can run `python -P -m orion.dig body lens <rung> [projection] [focus_id] [--join <YYYY-MM-DD>]` to read the same `BodyLensV1` contract as capped text plus a JSON file.

## What this does not do

- It does not put Orion's ledger organ names, capacity sentences, portrait prose, or reminiscence hop text into the cache or onto the Hub page (Patch 4 in PR #5952 remains separate).
- It does not open or change the self-ledger partition (`tests/test_organ_names_partition.py` stays green with no new exception for Hub).
- It does not implement single-moment historical `at=<date>` reads (only `at=now` and `projection=time` with `join_at` against daily snapshots; `flows`, `capacities`, and `portrait` explicitly report no history yet).
- It does not deploy or restart any live service; live Hub and durable-runs behavior is `UNVERIFIED`.

## Summary

- Pure `BodyLensV1` lens builder (`orion/body_atlas/lenses.py`) with per-moment `id_space` computed from `organ_ids.jsonl` as of each snapshot's timestamp, refused mixed `carried`+`member_hash` joins, labeled Jaccard ≥ 0.5 inferred organ matches, strict Patch 1 `facts` allowlist, and stripped snapshot names.
- Structure-only atomic cache (`orion/body_atlas/cache.py`, `$ORION_DIG_HOME/body_lens/atlas_latest.json`) with 36-hour staleness detection, flock serialization, and unread receipts written by `BodyLensCacheTicker` in `orion-durable-runs` and daily reminiscence in `orion/dig`.
- Cache-only Hub routes (`GET /api/inner-sky/body-voyage`, `GET /api/inner-sky/body-lens`) and interactive Three.js 3D/4D renderer in Inner Sky's **Body** tab (`body-voyage.js`, `inner-sky.html`).
- Orion CLI `dig body lens` (`orion/dig/__main__.py`), abilities catalog entry (`orion-abilities.json`), and frozen-fixture eval (`orion/body_atlas/evals/run_lens_eval.py`).

## Outcome moved

- Visual inspection of Orion's live body moves from capped text only to an interactive 3D/4D lens view backed by stable ids.
- Hub page clicks move from potentially stalling 75–200 s on a live rebuild to reading a local structure-only cache file with an explicit 36-hour staleness banner.
- Time joins enforce as-of `id_space` checks instead of silently mixing pre-cutover `member_hash` snapshots with `carried` ids.

## Current architecture

Before this branch, `orion/body_atlas/` produced `BodyAtlasV1`, `capacities`, `portrait`, and daily `reminiscence_body.jsonl` snapshots, read only as capped text via `orion/dig`. Hub rendered Inner Sky (`static/inner-sky.html`) and Mind (`static/mind.html`) in three.js without reading the body atlas.

## Architecture touched

- `orion/body_atlas/`: `lenses.py`, `cache.py`, `voyage.py`, `evals/run_lens_eval.py`, tests, README.
- `orion/dig/`: `cmd_body_lens` + reminiscence cache refresh in `__main__.py`, README, tests.
- `services/orion-durable-runs/`: `BodyLensCacheTicker` & `GET /body-voyage` in `app/body_voyage.py`, lifespan hook in `app/main.py`, settings/compose/`.env_example`, tests, README.
- `services/orion-hub/`: cache-only `scripts/body_voyage_routes.py`, `app/settings.py`, compose/`.env_example`, Three.js renderer in `static/js/body-voyage.js`, `static/inner-sky.html`, `static/js/inner-sky.js`, `static/catalog/orion-abilities.json`, tests, README.

## Files changed

- `orion/body_atlas/lenses.py`: pure `LensSpecV1`/`BodyLensV1` builder, `moment_id_space`, refused mixed joins, Jaccard inferred matches.
- `orion/body_atlas/cache.py`: atomic structure-only cache writer/reader (`atlas_latest.json`), 36-hour staleness check, unread receipts.
- `orion/body_atlas/voyage.py`: eight-frame voyage projection sharing `lenses.py` helpers and as-of snapshot `id_space`.
- `orion/body_atlas/evals/run_lens_eval.py`: frozen 2026-10-31 wires fixture eval with four planted mutation checks.
- `orion/body_atlas/tests/test_lenses.py`, `test_voyage.py`, `test_cache.py`: unit coverage for lenses, voyage, and cache.
- `orion/body_atlas/README.md`: document lenses, cache, voyage, and eval.
- `orion/dig/__main__.py`, `orion/dig/README.md`, `orion/dig/tests/test_body_lens_cmd.py`: `dig body lens` command and reminiscence cache refresh.
- `services/orion-durable-runs/app/body_voyage.py`, `app/main.py`, `app/settings.py`, `docker-compose.yml`, `.env_example`, `README.md`, `tests/test_body_voyage.py`: scheduled `BodyLensCacheTicker` and `GET /body-voyage`.
- `services/orion-hub/scripts/body_voyage_routes.py`, `scripts/main.py`, `app/settings.py`, `docker-compose.yml`, `.env_example`, `README.md`: cache-only `GET /api/inner-sky/body-voyage` and `GET /api/inner-sky/body-lens`.
- `services/orion-hub/static/inner-sky.html`, `static/js/body-voyage.js`, `static/js/inner-sky.js`, `static/catalog/orion-abilities.json`: Three.js 3D/4D Body tab, interactive traversal, stale banner, URL bookmarks, and Ask Orion catalog entry.
- `services/orion-hub/tests/test_body_voyage_routes.py`, `tests/test_inner_sky_page.py`: route, cache, staleness, partition-boundary, and page asset tests.

## Schema / bus / API changes

- Added: local Pydantic models `LensSpecV1`, `BodyLensV1`, `BodyLensCacheV1`, `CachedSnapshotV1` (not bus schemas); Hub read-only routes `GET /api/inner-sky/body-voyage` and `GET /api/inner-sky/body-lens`; durable-runs `GET /body-voyage`.
- Removed: none.
- Renamed: none.
- Behavior changed: Inner Sky view switch gains a **Body** tab; daily reminiscence body snapshot writes also refresh `body_lens/atlas_latest.json`.
- Compatibility notes: Hub reads only the cache file; no bus channel, Postgres table, or self-ledger exception changed.

## Env/config changes

- Added keys:
  - `orion-durable-runs`: `BODY_LENS_CACHE_ENABLED=true`, `BODY_LENS_CACHE_HOST=/mnt/orion-fcc/body_lens`, `BODY_LENS_CACHE_DIR=/mnt/orion-fcc/body_lens`, `BODY_LENS_CACHE_REFRESH_SEC=21600`
  - `orion-hub`: `HUB_BODY_LENS_CACHE_PATH=/mnt/orion-fcc/body_lens/atlas_latest.json`
- Removed keys: none
- Renamed keys: none
- `.env_example` updated: yes (`services/orion-durable-runs/.env_example`, `services/orion-hub/.env_example`)
- local `.env` synced with `python3 scripts/sync_local_env_from_example.py --all-keys <service>`, and `--check` exits 0: yes
- skipped keys requiring operator action: none (before deploying `orion-durable-runs`, ensure `/mnt/orion-fcc/body_lens` exists and is writable by dig/durable-runs so Docker does not create it `root:root`)

## Tests run

```text
PYTHONPATH=. .venv/bin/python -m pytest tests/test_organ_names_partition.py orion/body_atlas/tests/test_lenses.py orion/body_atlas/tests/test_voyage.py orion/body_atlas/tests/test_cache.py orion/dig/tests/test_body_lens_cmd.py -q -p no:cacheprovider
43 passed

(cd services/orion-hub && PYTHONPATH=services/orion-hub:. .venv/bin/python -m pytest tests/test_body_voyage_routes.py tests/test_inner_sky_page.py tests/test_orion_abilities_catalog.py -q -p no:cacheprovider)
24 passed

(cd services/orion-durable-runs && PYTHONPATH=services/orion-durable-runs:. .venv/bin/python -m pytest tests/test_body_voyage.py -q -p no:cacheprovider)
3 passed

.venv/bin/python scripts/check_env_template_parity.py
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

## Restart required

```bash
mkdir -p /mnt/orion-fcc/body_lens
scripts/rebuild_services_from_git_diff.sh --services orion-durable-runs orion-hub
```

(Only after Juniper merges and approves the deploy; nothing was restarted on this branch.)

## Risks / concerns

- Severity: medium
- Concern: If `/mnt/orion-fcc/body_lens` does not exist on the host before `orion-durable-runs` starts after merge, Docker will create it owned by `root:root` (`0755`), preventing non-root `dig` reminiscence turns from refreshing the cache (though `BodyLensCacheTicker` inside durable-runs still refreshes it).
- Mitigation: Run `mkdir -p /mnt/orion-fcc/body_lens` with dig-writable ownership before starting `orion-durable-runs` (noted in `.env_example` and Restart required).

## PR link

Pending creation on `feat/inner-sky-body-voyage`.
