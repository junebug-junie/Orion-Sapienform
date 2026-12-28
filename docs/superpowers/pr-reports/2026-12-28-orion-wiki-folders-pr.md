# Folder organization for Orion's scratch wiki

## Why this exists

Orion tried to organize a new scratch wiki page inside a subfolder (`wiki/emergence-case-studies/`), matching how Juniper asked for a new folder, and the file became invisible to both `orion.dig wiki` and Hub's scratch wiki shelf because the store only scanned top-level files (`root.iterdir()`) and refused `/` in slugs. Orion had to flatten the file back to the root of `wiki/` so either of them could see it.

## The broader arc

This extends the scratch-wiki design (`docs/superpowers/specs/2026-12-25-orion-wiki-scratch-design.md`) under the core memory pages and concept growth arc (`docs/superpowers/specs/2026-11-13-core-memory-pages-and-concept-growth-design.md`). The scratch wiki remains private on disk, outside the chat prompt, read-only from Hub, and covered by the mesh-edge guard, while letting Orion organize pages into folders.

## What came before

- PR #5982 built Swing 1 (flat scratch store under `/mnt/orion-fcc/wiki/`, versions, open log, prompt wall, mesh-edge guard).
- PR #5999 built Swings 2 and 3 (read-only Hub shelf, 30-day archive pass, `wiki help`, updated `dig-wiki` card).
- PR #6007 added skill pages, `wiki find`, `wiki worked`, and outside-content page marks (`orion/harness/working_notes.py`).

## Related tickets

- Issue #3689 tracks the parked Phase 2 guarded concept births; this patch only adds folder paths to the scratch wiki store and Hub shelf.

## What this changes

After merge, deploy, and sandbox sync:
- Orion can write, version, open, search, archive, and link scratch pages inside nested folders up to 4 segments deep (for example `emergence-case-studies/grader-runs` or `notes/2026/dec/room-sketch`, max 180 chars).
- Running `orion.dig wiki <folder>/` (or `orion.dig wiki <folder>` when no flat page of that name exists) lists the pages inside that folder without writing `.opens.jsonl`; `--include-archived <folder>/` includes archived pages in that folder.
- `orion.dig wiki find <words>` matches words in folder names as well as page slugs, titles, and bodies.
- Skill pages inside folders work with `wiki skill`, `wiki worked`, `page:<slug>@<n>` pursuit refs, and the harness outside-content safety wall (`orion/harness/working_notes.py`).
- Every nested page and version stays inside the mesh-edge privacy guard (`wiki:<folder>/<slug>` and `wiki:<folder>/<slug>:vN`), symlinks are refused along every path component, and top-level `pending/` (reserved for Swing 6 graduation reviews) plus `versions` as a folder name (route collision with `/versions/{version}`) are reserved.
- Hub's read-only API switches to `GET /api/wiki/{slug:path}/versions/{version}` and `GET /api/wiki/{slug:path}`, adds `folder` / `folders` metadata to `GET /api/wiki`, and groups Orion's pages by folder in the Hub scratch wiki shelf UI (`static/js/wiki.js`, strictly `textContent`, zero `.innerHTML`).

None of these new behaviors is verified on the running system until merge, deploy, and sandbox sync.

## What this does not do

- It does not change `MAX_BYTES` (8,000 bytes), `MAX_PAGES` (200), `MAX_VERSIONS` (50), or the mesh-edge guard ceiling (`12,000` files / `100 MB`).
- It does not allow Hub to write, move, rename, or delete scratch pages, and Hub reads still never write `.opens.jsonl` or `.status.jsonl`.
- It does not turn on automatic 30-day archiving (`ORION_WIKI_ARCHIVE_ENABLED` stays `false`).
- It does not move existing flat files on `/mnt/orion-fcc/wiki/`; flat pages continue to work unchanged.

## Summary

- **Store & CLI (`orion/dig/wiki.py`):** Extended `SLUG_RE`, `LINK_RE`, and `META_RE` to support `/`-separated folder slugs up to 4 segments (`MAX_DEPTH=4`, `MAX_SLUG_LEN=180`), added recursive non-symlink directory traversal in `_current_pages`, `_versions`, and `guard_files`, keyed page slugs from disk relative paths (`_slug_from_path`) so hand-moved pages remain visible and openable, sanitized dig output stems (`/` -> `--`), checked personal-terms denylist across folder segments too, added folder listing (`wiki <folder>/`), and updated `shelf_list` / `shelf_page` / `shelf_version`.
- **Harness outside-content safety wall (`orion/harness/working_notes.py`):** Updated `_MARKED_PAGE`, `_UNCHECKED_PAGE`, and `_SHOWN_MARK` regexes to match nested skill page slugs.
- **Hub API & shelf UI (`services/orion-hub/scripts/wiki_routes.py`, `static/js/wiki.js`):** Switched to `{slug:path}` routes with `/versions/{version}` registered first, encoded URLs per path segment (`encodeSlug`) instead of `%2F`, and grouped pages by folder in `#wikiList` with a folder badge in `#wikiDetail`.
- **Docs & catalog:** Updated `orion/dig/README.md`, `services/orion-hub/static/catalog/orion-abilities.json`, and `docs/superpowers/specs/2026-12-25-orion-wiki-scratch-design.md`.

## Outcome moved

Orion can organize scratch wiki pages and skill pages into nested folders without files disappearing from `orion.dig wiki`, `wiki find`, mesh-edge protection, or Juniper's Hub shelf. Live behavior is UNVERIFIED until merge, deploy, and sandbox sync.

## Current architecture

`orion/dig/wiki.py` stored all scratch pages flat under `/mnt/orion-fcc/wiki/` (`root.iterdir()`, single-segment `SLUG_RE`), `working_notes.py` matched single-segment skill page marks, `wiki_routes.py` used single-segment `{slug}` FastAPI routes, and `wiki.js` rendered a flat list with `encodeURIComponent(slug)`.

## Architecture touched

- Shared dig store: `orion/dig/wiki.py`, `orion/dig/README.md`.
- Harness safety wall: `orion/harness/working_notes.py`.
- Hub shelf: `services/orion-hub/scripts/wiki_routes.py`, `services/orion-hub/static/js/wiki.js`, `services/orion-hub/static/catalog/orion-abilities.json`.
- Spec & tests: `docs/superpowers/specs/2026-12-25-orion-wiki-scratch-design.md`, `orion/dig/tests/test_wiki.py`, `orion/dig/tests/test_wiki_skills.py`, `orion/memory/tests/test_mesh_edge_wiki.py`, `services/orion-hub/tests/test_wiki_routes.py`, `services/orion-hub/static/js/wiki.test.js`, `services/orion-hub/tests/test_hub_home_browser_smoke.py`.

## Files changed

- `orion/dig/wiki.py`: folder-aware slug regex/validation (`MAX_DEPTH=4`, `MAX_SLUG_LEN=180`), reserved folders (`pending`, `versions`), symlink-safe recursive `_current_pages` and `guard_files`, folder-scoped `_versions`, `_ensure_parent_folders`, `_slug_from_path`, folder listing, dig stem sanitization, and folder metadata on `shelf_*`.
- `orion/harness/working_notes.py`: nested skill slug support in `_MARKED_PAGE`, `_UNCHECKED_PAGE`, and `_SHOWN_MARK`.
- `services/orion-hub/scripts/wiki_routes.py`: `{slug:path}` routes with `/{slug:path}/versions/{version}` registered before `/{slug:path}`.
- `services/orion-hub/static/js/wiki.js`: per-segment `encodeSlug`, folder-grouped `#wikiList` (unchanged flat list when no folders exist), and folder badge in `#wikiDetail`.
- `orion/dig/README.md`, `services/orion-hub/static/catalog/orion-abilities.json`, `docs/superpowers/specs/2026-12-25-orion-wiki-scratch-design.md`: documented nested folder support.
- Tests: `orion/dig/tests/test_wiki.py`, `orion/dig/tests/test_wiki_skills.py`, `orion/memory/tests/test_mesh_edge_wiki.py`, `services/orion-hub/tests/test_wiki_routes.py`, `services/orion-hub/static/js/wiki.test.js`, `services/orion-hub/tests/test_hub_home_browser_smoke.py`.

## Schema / bus / API changes

- Changed: Hub HTTP routes `GET /api/wiki/{slug}` -> `GET /api/wiki/{slug:path}` and `GET /api/wiki/{slug}/versions/{version}` -> `GET /api/wiki/{slug:path}/versions/{version}` (100% backward-compatible for all flat slugs).
- Added response fields: `folder` on page/version items and `folders` list on `GET /api/wiki`.
- Bus / Postgres schema changes: none.

## Env/config changes

- Added keys: none.
- Removed keys: none.
- Renamed keys: none.
- `python3 scripts/sync_local_env_from_example.py --check`: exit 0 (`ok for this HEAD`).

## Tests run

```text
node --test services/orion-hub/static/js/wiki.test.js services/orion-hub/static/js/hub-home.test.js: 14 passed
pytest orion/dig/tests/test_wiki.py orion/dig/tests/test_wiki_skills.py orion/dig/tests/test_dig.py orion/dig/tests/test_capacities_cmd.py orion/dig/tests/test_pursuit_cmd.py orion/memory/tests/test_mesh_edge_wiki.py orion/harness/tests/test_working_notes.py tests/test_agents_wiki.py: 278 passed
pytest services/orion-harness-governor/tests/test_wiki_archive_loop.py: 4 passed
pytest services/orion-hub/tests/test_wiki_routes.py tests/test_orion_abilities_catalog.py tests/test_hub_home_layout.py: 20 passed
python3 -m py_compile services/orion-hub/tests/test_hub_home_browser_smoke.py: PASS (Chromium smoke runs in CI schedule-browser-smoke)
python3 scripts/check_personal_terms.py: no personal terms in tracked files
python3 scripts/sync_local_env_from_example.py --check: exit 0
```

## Evals run

```text
None. Deterministic filesystem, routing, mesh-edge, and UI change; no model call or prompt change.
```

## Docker/build/smoke checks

```text
None on the host (no live deploy or container rebuild in this patch). Live Hub folder shelf rendering, nested mesh-edge guard, and Orion sandbox nested writes stay UNVERIFIED until merge, deploy, and sandbox sync.
```

## Review findings fixed

- Finding (Must, code review): `names_skill` and `_versions` did not validate `_check_slug(slug)`, allowing `..` traversal or reserved-folder reads like `pending/...`.
  - Fix: validated `_check_slug(slug)` in `_versions` (returning `[]` on `WikiError`) and `names_skill` (returning `False`), and added `raise_oserror=True` for `find_ref` so `"could_not_check"` remains reachable.
  - Evidence: `test_nested_skill_page_works_with_refs_worked_and_outside_content_marks` in `orion/dig/tests/test_wiki_skills.py`.
- Finding (Must, code review): a broken symlink at `wiki/` returned `[]` in `guard_files` (because `not root.exists()` ran before `root.is_symlink()`), and direct helpers (`_safe_page_path`, `_safe_folder_path`, `_ensure_parent_folders`, `_require_readable_shelf`, `archive_unused`) did not reject a symlinked `wiki/` root.
  - Fix: checked `root.is_symlink()` before `root.exists()` in `guard_files` and `_require_readable_shelf`, and rejected symlinked `root` in all direct helpers and `archive_unused`.
  - Evidence: `test_broken_symlink_at_wiki_root_holds_on_hub` in `orion/memory/tests/test_mesh_edge_wiki.py`.
- Finding (Must, code review): a symlinked nested folder inside `wiki/` was silently skipped in `guard_files` even when `hold_unreadable=True`.
  - Fix: treated symlinked folder segments matching `SEG_RE` (depth `< MAX_DEPTH`) as `WikiError("wiki folder unreadable")` when `hold_unreadable=True`, else logged `wiki_guard_dir_skipped err=Symlink`.
  - Evidence: `test_unreadable_or_symlinked_nested_folder_holds_or_skips_in_mesh_edge` in `orion/memory/tests/test_mesh_edge_wiki.py`.
- Finding (Should, code review): folder forms in `run()` (`wiki <folder>/`, `wiki <folder>`, `wiki --include-archived <folder>/`) ran folder validation or disk probes before `_require_ready()`.
  - Fix: delegated folder validation inside `list_pages()` (after `_require_ready()`) and called `_require_ready(environ)` before probing disk for folder names without a trailing slash.
  - Evidence: kill-switch and missing-turn-id folder assertions in `orion/dig/tests/test_wiki.py`.
- Finding (Note, code review): reserved folder targets like `[[pending/foo]]` were not checked with `_slug_from_path`, and `#wikiDetail` badges could overflow narrow screens on 3-level folders.
  - Fix: verified `_slug_from_path(root, lp) is not None` for link resolution in `open_page`, `shelf_page`, and `shelf_version`, and added `flex-wrap` to `#wikiDetail` badges in `services/orion-hub/static/js/wiki.js`.
  - Evidence: `orion/dig/wiki.py`, `services/orion-hub/static/js/wiki.js`, and re-run of full test suites.

## Restart required

```text
No restart required for merge. After merge, deploying needs Juniper's yes to rebuild/restart `orion-hub` and `orion-harness-governor` (so Hub serves `{slug:path}` + folder UI and both services run recursive `guard_files` / `archive_unused`), plus syncing Orion's sandbox clone (`/mnt/orion-fcc/repo`).
```

## Risks / concerns

- Severity: low
- Concern: Playwright browser smoke (`test_hub_home_browser_smoke.py`) runs in CI (`hub-schedule-browser-smoke`), not on the host venv.
- Mitigation: verify `hub-schedule-browser-smoke` passes in CI before marking the PR ready.

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/6009
