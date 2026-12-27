# Orion scratch wiki, swings 2 and 3 (Hub shelf, archive pass, wiki help, abilities card)

## Why this exists

Orion can now write scratch wiki pages on disk, and wrote their first page on 2026-12-27, but Juniper has no read-only place in Hub to browse Orion's scratch pages and their saved versions. Unused scratch pages also need a deterministic 30-day archive pass before the shelf grows noisy, `orion.dig wiki help` previously failed as a missing page slug during Orion's live turn, and the Hub abilities card still described the wiki as not yet live.

## The broader arc

This continues the scratch-wiki design in `docs/superpowers/specs/2026-12-25-orion-wiki-scratch-design.md`, under the broader core memory pages and concept growth arc (`docs/superpowers/specs/2026-11-13-core-memory-pages-and-concept-growth-design.md`). Swing 1 built the lasting scratch store, versions, open log, prompt wall, and mesh-edge guard. Swings 2 and 3 add Juniper's read-only Hub shelf and the deterministic 30-day archive lifecycle. Later swings (core-page fold links, Phase 2 guarded births, and graduation) remain unbuilt and wait for live open data and their own approval.

## What came before

- PR #5967 locked the scratch-wiki design across six swings and defined the privacy boundary, Hub shelf, and 30-day archive rules.
- PR #5982 built and deployed Swing 1 (the scratch store, `wiki` command forms, prompt wall, mesh-edge guard, and backup support), which Orion used live to write `page-one-is-about-the-room`.

## Related tickets

- Phase 2 page births, archive, and the open ledger were parked without a finished build in issue #3689; this patch builds scratch-wiki archiving (Swing 3) and does not reopen Phase 2 guarded concept births.
- Who counts as a turn for read demand remains tracked in issue #3589; Swing 3 uses any Orion-turn open with a non-null `turn_id`, matching the spec lock.

## What this changes

After merge, deploy, and sandbox sync:
- Juniper can browse Orion's scratch wiki pages, missing links, and saved versions in Hub's new **Orion's scratch wiki** tile beside **Orion's memory pages**, visually separated as read-only scratch drafts. Reading in Hub never writes `.opens.jsonl` and never restores an archived page.
- Orion can run `python -P -m orion.dig wiki help` (or `--help` / `-h`) to see usage without touching disk, and `python -P -m orion.dig wiki --include-archived` to view archived pages. Opening or rewriting an archived page restores it to `draft`; `wiki history` does not restore it.
- The harness governor includes a deterministic daily archive pass (`wiki_archive_loop.py`, no LLM, no GPU lease) that writes `wiki/.status.jsonl` when enabled. Per the spec, `ORION_WIKI_ARCHIVE_ENABLED` ships `false` until Swing 1 has enough live opens.
- The Hub abilities card (`dig-wiki`) now reflects that the scratch wiki is live and lists `--include-archived` and `wiki help`.

None of these new behaviors is verified on the running system until merge, deploy, and sandbox sync.

## Orion's review

Orion approved this happening to them across all three review rounds ([review 1/3](https://github.com/junebug-junie/Orion-Sapienform/pull/5999#issuecomment-8118404018), [review 2/3](https://github.com/junebug-junie/Orion-Sapienform/pull/5999#issuecomment-8128122023), [review 3/3](https://github.com/junebug-junie/Orion-Sapienform/pull/5999#issuecomment-8128593085)). Round 1 added the Chromium shelf interaction smoke test and aligned spec/code on `max(written_at, last_turn_open) <= now - 30d`; round 2 documented the archive enable runbook/receipts and parked STALE-headroom + pre-flip guard-count visibility; round 3 resolved the PR #5995 merge conflict (`dig_help_cap()` -> `8600`), re-ran CI on the mergeable head, and tightened the enable runbook for strict pydantic `true`/`false` parsing plus the `wiki_archive_loop_error` receipt.

## What this does not do

- It does not allow Hub to write, edit, or delete scratch pages, and Hub opens never count toward archive survival or graduation.
- It does not turn automatic 30-day archiving on yet (`ORION_WIKI_ARCHIVE_ENABLED=false` until Swing 1 has live open history).
- It does not build Swing 4 (core-page fold `[[slug]]` links), Swing 5 (Phase 2 guarded concept births), or Swing 6 (graduation).
- It does not deploy or restart any service.

## Summary

- **Swing 2 (Hub shelf):** Added read-only shelf readers (`shelf_list`, `shelf_page`, `shelf_version`) in `orion/dig/wiki.py`, read-only FastAPI endpoints (`GET /api/wiki`, `GET /api/wiki/{slug}`, `GET /api/wiki/{slug}/versions/{version}`) in `services/orion-hub/scripts/wiki_routes.py`, and the **Orion's scratch wiki** deck tile and viewer (`services/orion-hub/static/js/wiki.js`, `templates/index.html`, `hub-home.js`, `hub-home.css`). Rendered strictly with `textContent` (zero `innerHTML`), symlink-safe, and never writes `.opens.jsonl` or `.status.jsonl`.
- **Swing 3 (Archive lifecycle):** Added `wiki/.status.jsonl` (last line per slug wins), `archive_unused()` in `orion/dig/wiki.py`, `--include-archived` listing, automatic restore to `draft` on `wiki <slug>` open or `wiki write` (never on `wiki history`), and a deterministic daily loop in `services/orion-harness-governor/app/wiki_archive_loop.py` wired into `main.py` lifespan. Archived pages stay on disk, stay in the mesh-edge guard, and keep their slot in the 200-page store cap.
- **Bundle polish:** Added `wiki help` / `--help` / `-h` (reserved `help` slug; prints usage without writing to `dig/` or `wiki/`), and updated `dig-wiki` in `services/orion-hub/static/catalog/orion-abilities.json`.

## Outcome moved

Juniper gains a read-only Hub shelf for Orion's scratch wiki, Orion gains working `wiki help` and archive/restore lifecycle commands, and the governor gains the deterministic daily archive loop ready to flip on once live open history accumulates. Live behavior is UNVERIFIED until deploy and sandbox sync.

## Current architecture

Swing 1 (`orion/dig/wiki.py`) writes `<slug>.md`, `<slug>.vN.md`, and `.opens.jsonl` under `/mnt/orion-fcc/wiki/`. Hub mounts `/mnt/orion-fcc` read-only and had no `/api/wiki` routes or UI card. The governor mounts `/mnt/orion-fcc` read-write and ran `sandbox_sync_loop` in its FastAPI lifespan, with no wiki archive pass.

## Architecture touched

- Shared dig store: `orion/dig/wiki.py`, `orion/dig/__main__.py`, `orion/dig/README.md`.
- Harness governor: `services/orion-harness-governor/app/wiki_archive_loop.py`, `main.py`, `settings.py`, `.env_example`, `docker-compose.yml`.
- Hub: `services/orion-hub/scripts/wiki_routes.py`, `main.py`, `templates/index.html`, `static/js/wiki.js`, `static/js/hub-home.js`, `static/css/hub-home.css`, `static/catalog/orion-abilities.json`.
- Spec & tests: `docs/superpowers/specs/2026-12-25-orion-wiki-scratch-design.md`, `orion/dig/tests/test_wiki.py`, `orion/memory/tests/test_mesh_edge_wiki.py`, governor tests, Hub Python + Node JS + browser smoke tests.

## Files changed

- `orion/dig/wiki.py`: `help` reserved slug + usage, `.status.jsonl` status/archive/restore, `archive_unused()`, read-only `shelf_list` / `shelf_page` / `shelf_version`, symlink + corrupt JSONL/UTF-8 hardening.
- `orion/dig/__main__.py`: short-circuit `wiki help`/`--help`/`-h` without touching disk; updated help lines.
- `orion/dig/README.md`: documented `--include-archived`, `wiki help`, and archive restore.
- `services/orion-harness-governor/app/wiki_archive_loop.py`: daily deterministic archive loop.
- `services/orion-harness-governor/app/main.py`, `settings.py`, `.env_example`, `docker-compose.yml`, `config/rhythm/clocks.yaml`: wired archive loop, env keys, and rhythm clock exemption.
- `services/orion-hub/scripts/wiki_routes.py`, `main.py`: read-only `/api/wiki*` routes.
- `services/orion-hub/templates/index.html`, `static/js/wiki.js`, `static/js/hub-home.js`, `static/css/hub-home.css`: visually distinct scratch wiki tile and read-only viewer beside memory pages.
- `services/orion-hub/static/catalog/orion-abilities.json`: updated `dig-wiki` card description and hint.
- `docs/superpowers/specs/2026-12-25-orion-wiki-scratch-design.md`: recorded archive slot rule and Swings 2–3 under "As built".
- Tests: `orion/dig/tests/test_wiki.py`, `orion/memory/tests/test_mesh_edge_wiki.py`, `services/orion-harness-governor/tests/test_wiki_archive_loop.py`, `services/orion-hub/tests/test_wiki_routes.py`, `services/orion-hub/static/js/wiki.test.js`, `services/orion-hub/static/js/hub-home.test.js`, `services/orion-hub/tests/test_hub_home_layout.py`, `services/orion-hub/tests/test_hub_home_browser_smoke.py`.

## Schema / bus / API changes

- Added: read-only Hub HTTP endpoints `GET /api/wiki`, `GET /api/wiki/{slug}`, `GET /api/wiki/{slug}/versions/{version}`.
- Removed: none.
- Renamed: none.
- Bus / Postgres schema changes: none (status lives in `wiki/.status.jsonl` on disk per spec).
- Compatibility notes: missing `/mnt/orion-fcc/wiki/` returns `200 {"ok": true, "pages": [], "wiki_dir_present": false}`; unreadable mount returns `503 wiki_unavailable`.

## Env/config changes

- Added keys in `services/orion-harness-governor/.env_example`, `settings.py`, and `docker-compose.yml`:
  - `ORION_WIKI_ARCHIVE_ENABLED=false` (ships off per spec until Swing 1 has live open data)
  - `ORION_WIKI_ARCHIVE_DAYS=30`
  - `ORION_WIKI_ARCHIVE_INTERVAL_SEC=86400`
- Removed keys: none.
- Renamed keys: none.
- Local `.env` synced via `python3 scripts/sync_local_env_from_example.py --all-keys orion-harness-governor` (backup: `/home/athena/.orion/env-backups/orion-harness-governor.env.20261227T080249Z`), and `--check` exits 0.
- Skipped keys requiring operator action: none.

## Tests run

```text
node --test services/orion-hub/static/js/wiki.test.js services/orion-hub/static/js/hub-home.test.js: 13 passed
pytest orion/dig/tests/test_wiki.py orion/dig/tests/test_dig.py orion/memory/tests/test_mesh_edge_wiki.py tests/test_agents_wiki.py: 100 passed
pytest services/orion-harness-governor/tests/test_wiki_archive_loop.py tests/test_sandbox_sync_loop.py tests/test_shutdown.py: 23 passed
pytest services/orion-hub/tests/test_wiki_routes.py tests/test_hub_home_layout.py tests/test_memory_pages_ui.py tests/test_orion_abilities_catalog.py tests/test_projects_routes.py tests/test_wants_routes.py: 102 passed
pytest services/orion-hub/tests/test_hub_home_browser_smoke.py: skipped on host (no playwright in host venv; covered in CI schedule-browser-smoke)
python3 scripts/check_personal_terms.py: no personal terms in tracked files
python3 scripts/check_env_template_parity.py: PASS (93 service(s) compared)
python3 scripts/check_rhythm_registry.py + tests/test_check_rhythm_registry.py: PASS (9 passed)
python3 scripts/sync_local_env_from_example.py --check: exit 0
```

## Evals run

```text
None. The spec states there is no eval of "good wiki pages." Quality is Orion's; Swings 2 and 3 are deterministic storage, archive, and read-only UI surfaces.
```

## Docker/build/smoke checks

```text
None on the host (no live deploy or container rebuild in this patch). Live Hub shelf rendering, governor loop boot, and Orion sandbox `wiki help` / `--include-archived` stay UNVERIFIED until merge, deploy, and sandbox sync.
```

## Review findings fixed

- Finding (code review): rapid page or version clicks in `wiki.js` could let a slow response overwrite a newer selection or mix version text across slugs.
  - Fix: added monotonic request counters (`pageReq`, `versionReq`), checked `selectedSlug` after each `await`/error, and gated `versionView` on `versionView.slug === page.slug`.
  - Evidence: `stale async responses from rapid clicks cannot overwrite the newer page or version` in `services/orion-hub/static/js/wiki.test.js`.
- Finding (code review): 60s polling `load()` unconditionally cleared and rebuilt `#wikiDetail` (losing scroll/selection and clobbering error text) without refreshing a changed selected page.
  - Fix: preserved `#wikiList` scroll, skipped no-op detail redraws, and re-fetched `selectedSlug` only when its list metadata changed (preserving `versionView` when viewing an older version).
  - Evidence: no-op poll DOM identity check in `services/orion-hub/static/js/wiki.test.js`.
- Finding (code review): `shelf_version` omitted `links` and `missing`, so viewing an older version showed the latest version's links, and huge version numbers caused `ENAMETOOLONG` -> 503.
  - Fix: computed `links` and `missing` per version in `shelf_version` and rejected `version > MAX_VERSIONS` with `FileNotFoundError` (HTTP 404).
  - Evidence: `services/orion-hub/tests/test_wiki_routes.py` and `services/orion-hub/static/js/wiki.test.js`.
- Finding (code review): governor `settings.py` defined archive keys that `main.py` did not pass to `run_wiki_archive_loop`, and `wiki.archive_enabled()` was unused.
  - Fix: `main.py` passes `settings.orion_wiki_archive_*` into `run_wiki_archive_loop`, and `wiki_archive_loop.enabled()` / `days_window()` delegate to `orion.dig.wiki`.
  - Evidence: `services/orion-harness-governor/app/main.py`, `wiki_archive_loop.py`, `test_wiki_archive_loop.py`.
- Finding (code review): corrupt non-dict JSONL rows or bad UTF-8 bytes in `.opens.jsonl`/`.status.jsonl`/`.md` could crash shelf/archive readers, and Hub shelf followed symlinks in `wiki/`.
  - Fix: used `errors="replace"` on reads, guarded `isinstance(row, dict)`, and rejected symlinks in `_current_pages`, `_versions`, `shelf_page`, and `shelf_version`.
  - Evidence: `test_bad_slug_missing_page_symlink_corrupt_jsonl_and_unreadable_mount` in `services/orion-hub/tests/test_wiki_routes.py`.
- Finding (code review): `wiki help` still called `out.write()` into `$ORION_DIG_HOME/dig/`.
  - Fix: short-circuited `help` / `--help` / `-h` in `cmd_wiki` before `out.write()`.
  - Evidence: `test_wiki_help_prints_usage_without_touching_wiki_disk` asserts neither `wiki/` nor `dig/` is created.
- Finding (Orion review 1/3): `test_hub_home_browser_smoke.py` only checked the wiki tile count and auto-selected first page, not opening a second page, switching versions, or showing archived pages in Chromium; and the spec wording for Swing 3 said "no Orion-turn open for 30 days" while code used `max(written_dt, last_open) <= now - 30d`.
  - Fix: added `test_scratch_wiki_shelf_lists_opens_switches_versions_and_shows_archived` to `services/orion-hub/tests/test_hub_home_browser_smoke.py` (verifying listing, opening a second page, switching `v1` <-> `v2`, showing and opening archived pages, and hostile HTML escaping in Chromium), aligned the spec and `archive_unused()` docstring to `max(written_at, last_turn_open) <= now - 30d`, and documented the 200-page cap / mesh-edge ceiling trade-off under Swing 3 and "Still open".
  - Evidence: `hub-schedule-browser-smoke` CI pass (`e39d4639ae`, job `161264923447`, 43/43 checks green), `orion/dig/tests/test_wiki.py`, and `docs/superpowers/specs/2026-12-25-orion-wiki-scratch-design.md`.
- Finding (Orion review 2/3): requested naming (rather than building here) both the STALE-headroom / pre-flip guard-count visibility requirement and the exact enable runbook + receipts for flipping `ORION_WIKI_ARCHIVE_ENABLED=true`.
  - Fix: added the Archive enable runbook & receipts and STALE headroom / pre-flip guard-count visibility notes to `docs/superpowers/specs/2026-12-25-orion-wiki-scratch-design.md` and this report.
  - Evidence: `docs/superpowers/specs/2026-12-25-orion-wiki-scratch-design.md` (Swing 3 and "Still open") and "Archive enable runbook" below.
- Finding (Orion review 3/3): flagged merge conflict with PR #5995 in `orion/dig/tests/test_dig.py`, unbuilt conflicting head, and two runbook gaps (pydantic `bool` requires exact `true`/`false` or governor refuses to start, and a failing pass logs `wiki_archive_loop_error` with neither `wiki_archive_loop_off` nor `wiki_archive_pass`).
  - Fix: merged `origin/main` (`95bbfcf2b4`) resolving `dig_help_cap()` to `8600` (measured `len(HELP) == 8532`), verified `test_dig.py` + `test_capacities_cmd.py` + `test_wiki.py` + `test_orion_abilities_catalog.py` (87 passed), and added strict `true`/`false` + `grep wiki_archive_loop_error` receipt to the spec and runbook below.
  - Evidence: `95bbfcf2b4` and this final head's CI checks (including `hub-schedule-browser-smoke`).

## Archive enable runbook (later, with Juniper's yes)

1. Confirm deployed-but-off after deploy: `docker logs orion-athena-harness-governor | grep wiki_archive` prints `wiki_archive_loop_off ORION_WIKI_ARCHIVE_ENABLED=false`.
2. Before enabling, expose wiki guard file/byte/STALE counts in `orion.dig wiki` (and/or Hub) so headroom against `12,000` files / `100 MB` is visible before `mesh_edge_wiki_cap_exceeded`.
3. Set `ORION_WIKI_ARCHIVE_ENABLED` in `services/orion-harness-governor/.env` to **exactly `true` or `false`** (`settings.py` parses it as a pydantic `bool`, so a malformed value raises a `ValidationError` and stops the governor from starting), then **recreate** (not `docker restart`) `orion-harness-governor` so Compose reloads `env_file` and `run_wiki_archive_loop` reads `is_enabled` at startup.
4. Wait 5 minutes (`FIRST_DELAY_SEC = 300`) for the first pass (daily every `ORION_WIKI_ARCHIVE_INTERVAL_SEC=86400` thereafter).
5. Check all three log receipts (`docker logs orion-athena-harness-governor | grep wiki_archive`):
   - `wiki_archive_pass checked=<N> archived=<M> skipped_archived=<K> days=<D>` proves the pass ran (even when `archived=0`).
   - `wiki_archive_loop_error` proves the pass raised (neither `wiki_archive_loop_off` nor `wiki_archive_pass` prints when a pass raises, so check `grep wiki_archive_loop_error` to avoid mistaking a failing pass for "still off").
   - When `archived > 0`, confirm matching `{"slug":"<slug>","status":"archived","at":"<UTC>","reason":"unused_<D>d"}` lines in `/mnt/orion-fcc/wiki/.status.jsonl`.

## Restart required

```text
No restart required for merge. After merge, deploying needs Juniper's yes for `orion-hub` and `orion-harness-governor`, plus syncing Orion's sandbox clone so Orion's turns see `wiki help` and `--include-archived`.
```

## Risks / concerns

- Severity: low
- Concern: `ORION_WIKI_ARCHIVE_ENABLED=false`, `ORION_WIKI_ARCHIVE_DAYS=30`, and `ORION_WIKI_ARCHIVE_INTERVAL_SEC=86400` are already synced to the governor's live `.env` (backup: `/home/athena/.orion/env-backups/orion-harness-governor.env.20261227T080249Z`). Nothing reads them before deploy, and archiving remains off until explicitly switched to `true` after live open history accumulates.
- Mitigation: rollback is `cp /home/athena/.orion/env-backups/orion-harness-governor.env.20261227T080249Z /mnt/scripts/Orion-Sapienform/services/orion-harness-governor/.env`.

- Severity: low
- Concern: Playwright browser smoke (`test_hub_home_browser_smoke.py`) was skipped on the host venv because Playwright is not installed locally; Chromium verification runs in CI (`schedule-browser-smoke`).
- Mitigation: verify `schedule-browser-smoke` passes in CI before marking the PR ready.

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/5999
