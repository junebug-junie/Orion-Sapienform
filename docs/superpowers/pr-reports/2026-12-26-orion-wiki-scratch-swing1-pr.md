# Orion scratch wiki, swing 1

## Why this exists

Orion cannot keep a thought they wrote in one turn and open it again next week. Chat turns start a new session each message. The four core pages are guarded and rewritten at night. This patch builds the scratch wiki from PR #5967: named pages Orion can write, version, list, and reopen.

## The broader arc

Core memory pages and concept growth: `docs/superpowers/specs/2026-11-13-core-memory-pages-and-concept-growth-design.md`. The scratch-wiki design is `docs/superpowers/specs/2026-12-25-orion-wiki-scratch-design.md`. Swing 1 is the lasting store, the open log, the prompt wall, and versions. Later swings wait for their own yes.

## What came before

- PR #5967 designed the scratch wiki and locked swing 1 as ideas 1, 2, 3 and 9. This patch builds that swing.
- PR #3319 designed core memory pages and concept growth. The four core pages stay the guarded store.
- PR #3418, PR #3734 and PR #3759 built `page:juniper`, `page:origin` and `page:lately`. This does not add a fifth core page.
- PR #4538 designed Phase 2 births, archive, and `memory_page_read`. This patch does not start that work.

## Related tickets

- Phase 2 page births, archive, and the open ledger were closed without a finished build: issue #3689. This swing does not reopen that work.
- Who counts as a turn for read demand is still open: issue #3589. Swing 1 logs opens and does not count them for births.

## What this changes

After merge, deploy, and sandbox sync, Orion can write a named scratch page, keep every version, list the pages, and open one later. Those pages stay out of the chat prompt. A GitHub write or outside email that quotes a wiki sentence is refused. This is not verified on the running system until that deploy.

## What this does not do

- It does not add the Hub shelf, archive, fold links, Phase 2 births, or graduation.
- It does not change the four core pages.
- It does not paste scratch pages into the chat prompt.
- It does not deploy or restart any service.
- Live checks 16–18 stay UNVERIFIED until deploy and sandbox sync.

## Summary

- `python -P -m orion.dig wiki` lists, opens, writes, and shows history.
- Pages live under `$ORION_DIG_HOME/wiki/`, with every version kept.
- `.opens.jsonl` is the swing 1 record. List does not log an open. Open does.
- Mesh-edge loads current pages and every version. It looks at the files on every outbound check and reads them again only when one changed. Hub (`SERVICE_NAME=hub`) and the governor hold if the wiki folder is unreadable. Notify is on the same list, but that branch cannot run live today: see "Risks".
- `write` and `history` are refused as slugs. A title that holds a word denied later is withheld from the list until Orion writes the page again.
- The only evidence that Orion used the wiki is the files under `/mnt/orion-fcc/wiki/` and the lines in `/mnt/orion-fcc/wiki/.opens.jsonl`. No act, journal row or other ledger shows it. Making a wiki write an act is a later decision (spec, "Missing questions").
- Backup copies `wiki/` when it exists and skips it when it does not.

## Outcome moved

Orion gains a lasting scratch store they can reopen. Live use is UNVERIFIED until deploy.

## Current architecture

Four core pages live in `self_concept_history`. Dig `notes` last for one dig. `/mnt/orion-fcc/wiki` did not exist. Mesh-edge loaded core pages and lived memories from Postgres only.

## Architecture touched

- Dig kit: `orion/dig/wiki.py`, dispatch, brief, help.
- Mesh edge: wiki file load and writer hold rules.
- Backup: optional `wiki/` folder.
- Governor env: `ORION_DIG_WIKI_ENABLED=true`.

## Files changed

- `orion/dig/wiki.py`: store, commands, denylist, versions, open log.
- `orion/dig/__main__.py`: dispatch and help.
- `orion/dig/brief.py`: wiki sentence; `MAX_BRIEF_CHARS` 1805.
- `orion/memory/mesh_edge.py`: load wiki bodies on each outbound check; startup read probe (`wiki_read_probe`).
- `orion/fcc/mesh_edge_hook.py`: block message names wiki and slug.
- `services/orion-hub/scripts/main.py`: log `wiki_read_probe()` at Hub startup.
- `services/orion-hub/docker-compose.yml`: set `SERVICE_NAME=hub-retro-gateway` on retro-gateway.
- `scripts/backup/orion_backup_databases.py`: optional `wiki/`.
- tests, docs, catalog, governor `.env_example` and compose.

## Schema / bus / API changes

- Added: none
- Removed: none
- Renamed: none
- Behavior changed: mesh-edge now reads wiki files as private text
- Compatibility notes: missing wiki folder keeps today's guard

## Env/config changes

- Added keys: `ORION_DIG_WIKI_ENABLED` (default `true`)
- Removed keys: none
- Renamed keys: none
- `.env_example` updated: `services/orion-harness-governor/.env_example`
- local `.env` synced with `python3 scripts/sync_local_env_from_example.py --all-keys orion-harness-governor`, and `--check` exits 0
- skipped keys requiring operator action: none

## Tests run

```text
orion/dig/tests: 848 passed, 3 skipped (before review fixes; wiki tests re-run after)
orion/dig/tests/test_wiki.py + mesh-edge wiki + backup wiki + agents wiki + paint: 117 passed after review fixes
orion/memory/tests/test_mesh_edge.py, mesh_edge_hook, abilities catalog, backup: included in 1328 passed
services/orion-cortex-exec/tests/test_wiki_prompt_wall.py: 1 passed
after Orion's first review: dig kit, guard, GitHub hook, privacy, agents wiki, backup: 1586 passed, 3 skipped
after Orion's first review: Hub consult and round-up tests: 172 passed, 75 skipped (before the last two hold fixes)
services/orion-hub/tests/test_consult_loop.py + harness prefix: 76 passed
after Orion's second review, main merge, and code review fixes: dig kit, guard, GitHub hook, agents wiki, backup, prompt wall: 1751 passed, 3 skipped; affected Hub tests (boundary, startup, abilities catalog, consult): 68 passed
after Orion's third review and code review fixes: wiki + mesh-edge + GitHub hook + agents wiki: 447 passed; affected Hub tests (boundary, startup, abilities catalog, consult): 68 passed
python3 scripts/check_personal_terms.py: no personal terms
python3 scripts/check_env_template_parity.py: PASS
python3 scripts/sync_local_env_from_example.py --check: exit 0
```

Break check: commenting out the current-file write made `test_write_creates_version_files_and_a_second_write_keeps_v1` fail. Restored.

Guard cost, synthetic fixtures of random words (so no sentence repeats), on top of a 22,757-shingle guard:

| Wiki | First check in a process | Next checks, nothing changed |
|---|---|---|
| 30 pages, 3 versions, 3,000 bytes each (120 files) | 134 ms | 4 to 6 ms |
| 200 pages, 50 versions, 900 bytes each (10,200 files, about 9 MB) | 4,470 ms, 159 MB more memory | about 400 ms |
| 200 pages, 50 versions, near 8,000 bytes each (10,200 files, 77.9 MB) | 28,687 ms, +716 MB RSS (21.6 -> 737.8 MB) | 170 ms warm `with_wiki_texts` (740.7 MB RSS, merged guard reused) |

The first figure in this report (411 ms load, 414 ms index) used one short sentence per version, so it was too low for a full wiki. Near the live cap (10,200 files, 77.9 MB) the first index in a process is about 28.7 s and adds ~716 MB resident memory on this host. Hub is long-lived, so `_wiki_index` and the cached merged guard stay resident there; the governor daemon itself does not call `load_guard` (only its short-lived `mesh_edge_hook.py` subprocess per GitHub write does, and releases memory on exit). A warm check with nothing changed takes ~170 ms; a warm check over 1,000 ms is broken. The 200-page write cap counts live (non-STALE) pages only, while stale files stay on disk for privacy; to keep guard work bounded without ever skipping a page, `with_wiki_texts` enforces a hard ceiling (`MAX_WIKI_GUARD_FILES = 12,000`, `MAX_WIKI_GUARD_BYTES = 100 MB`) that holds outbound sends (`MeshEdgeUnavailable("wiki guard cap exceeded")`) on hold services.

## Evals run

```text
None. The spec says there is no eval of "good wiki pages." Quality is Orion's.
```

## Docker/build/smoke checks

```text
None. No image rebuild in this patch. Live checks 16-18 UNVERIFIED.
Check 18 after deploy: take a later turn that did not open the page. Print `length(raw::text)` for `motor_boot` and `stance_inputs`. `motor_boot` must be at least 20,000 characters (last 12 hours: 200 rows, 28,266 to 257,952). A `stance_inputs` row under 1,000 characters does not count as clean. The positive control is `page:juniper` in `motor_boot`, not `orion.dig`. Both stages must not hold 8 plain words from the page.
```

## Review findings fixed

- Finding: Hub and notify never took the unreadable-wiki hold, because live `SERVICE_NAME` is `hub` and `notify`.
  - Fix: hold for `hub`, `notify`, and the governor names.
  - Evidence: `orion/memory/mesh_edge.py`; tests set `SERVICE_NAME=hub` and `notify`.
- Finding: `STALE` still printed through `wiki history <slug> <n>`.
  - Fix: history refuses a stale slug.
  - Evidence: `test_a_slug_that_later_hits_the_denylist_is_stale`.
- Finding: open-log writes skipped `wiki/.lock`.
  - Fix: open takes the exclusive lock.
  - Evidence: `orion/dig/wiki.py` `open_page`.
- Finding: the 8,000-byte test used an 8,000-byte body, so a body-only cap would pass.
  - Fix: body is 7,950 bytes; stored file exceeds 8,000.
  - Evidence: `test_a_write_over_8000_bytes_is_refused_and_names_the_cap`.
- Finding: `[[slug]]` denylist was untested.
  - Fix: write with `[[zzsecretname]]` is refused.
  - Evidence: `test_a_personal_term_in_a_link_target_refuses_the_write`.

- Finding (Orion, review 1): every outbound check read every wiki file again, also when the core guard was cached.
  - Fix: the index is kept while no file changed. A file written in the last 2 seconds is always read again.
  - Evidence: `test_unchanged_wiki_files_are_not_read_again_and_a_change_is`, `test_a_second_write_in_the_same_clock_tick_is_still_seen`.
- Finding (Orion, review 1): a failed import of the wiki module would crash callers that only catch the hold.
  - Fix: it holds. A byte that is not text no longer crashes the load either.
  - Evidence: `test_a_wiki_module_that_cannot_be_imported_holds_instead_of_crashing`, `test_a_damaged_byte_does_not_hide_the_rest_of_a_page`.
- Finding (code review of these fixes): an unreadable parent folder raised `PermissionError`, which the round-up does not catch; and one bad file dropped every wiki page from the check on writers that do not hold.
  - Fix: Hub and the governor hold in both cases. Other writers skip the folder, or that one file, and log it.
  - Evidence: `test_an_unreadable_parent_folder_holds_or_skips_and_never_crashes`, `test_one_bad_file_holds_or_is_skipped_alone`.
- Finding (Orion, review 1): a page named `write` or `history` could never be opened.
  - Fix: refused at write.
  - Evidence: `test_a_command_word_is_refused_as_a_slug`.
- Finding (Orion, review 1): the list printed a title that holds a word denied later.
  - Fix: the title is withheld until the page is written again.
  - Evidence: `test_a_title_that_later_hits_the_denylist_is_withheld_until_rewritten`.
- Finding (Orion, review 2): near the real cap the guard cost was unmeasured.
  - Fix: measured 10,200 files at 81 MB. First index about 28 s. Warm stat about 0.2 s. No byte ceiling that drops pages.
  - Evidence: the table under Tests run.
- Finding (Orion, review 2): `mesh_edge_wiki_loaded` waits on an outbound write.
  - Fix: Hub logs `mesh_edge_wiki_probe readable= files=` at start.
  - Evidence: `test_wiki_read_probe_reports_files_without_an_outbound_write`, `test_startup_event_logs_the_wiki_read_probe`.
- Finding (Orion, review 2): retro-gateway reports `SERVICE_NAME=hub` and has no FCC mount.
  - Fix: compose sets `SERVICE_NAME=hub-retro-gateway`.
  - Evidence: `test_gateway_compose_service_is_loopback_and_skips_the_bus_wait`.
- Finding (Orion, review 2): a STALE page kept a place in the 200.
  - Fix: only live pages count toward the cap. The stale files stay for the guard.
  - Evidence: `test_a_stale_page_does_not_use_up_a_store_slot`.
- Finding (Orion, review 2): the abilities card stated the wiki as live.
  - Fix: the card says it is not live until deploy and sandbox sync.
  - Evidence: `services/orion-hub/static/catalog/orion-abilities.json`.
- Finding (code review of review 2 + merge): in-place `write_text` on `<slug>.md` / `<slug>.vN.md` could expose a truncated file to concurrent readers (including Hub's mesh-edge guard), `readable=0` logged at INFO instead of WARNING, and a carriage return in `title` passed title validation.
  - Fix: write via dot-prefixed sibling temp file + `os.replace()`; log `readable=0` at `logger.warning` in `services/orion-hub/scripts/main.py`; reject `\r` in `title`.
  - Evidence: `orion/dig/wiki.py` (`_write_atomic`), `test_wiki_read_probe_reports_unreadable_folder`, `test_carriage_return_in_title_is_refused`.
- Finding (Orion, review 3): at deploy restart `wiki/` does not exist yet, so the startup probe always logs `files=0` and does not re-run after Orion's first write.
  - Fix: `wiki_read_probe()` now prints `wiki_dir=absent|present|unknown`; the report spells out the exact two-stage live proof sequence (startup probe proves `/mnt/orion-fcc` mount within 60 s of Hub ready; after check 16's first write, Hub reading `wiki/` is proved by `mesh_edge_wiki_loaded files>=2` on the next outbound Hub check or an operator one-shot `docker exec` probe).
  - Evidence: `test_wiki_read_probe_distinguishes_absent_wiki_dir_at_deploy`, `test_wiki_read_probe_reports_files_without_an_outbound_write`.
- Finding (Orion, review 3): counting only live pages toward 200 un-bounded total guard load from accumulated stale files, and the 81 MB fixture lacked an RSS memory figure (plus warm calls were copying merged dicts in 1,345 ms).
  - Fix: added hard guard ceiling (`MAX_WIKI_GUARD_FILES = 12,000`, `MAX_WIKI_GUARD_BYTES = 100 MB`) that holds closed (`MeshEdgeUnavailable("wiki guard cap exceeded")`) on hold services; cached the merged guard so warm checks drop from 1,345 ms to 170 ms; measured +716 MB RSS at 77.9 MB / 10,200 files.
  - Evidence: `test_guard_ceiling_holds_on_hold_service_and_skips_on_host_session`, `test_warm_check_reuses_merged_guard_without_copying_dicts`, and the table under Tests run.
- Finding (Orion, review 3): renaming retro-gateway to `SERVICE_NAME=hub-retro-gateway` took it out of `_WIKI_HOLD_SERVICES`, changing it from hold-closed to skip-and-log if it ever calls `load_guard`.
  - Fix: added `hub-retro-gateway` (and prefixed variants) to `_WIKI_HOLD_SERVICES`, pinned hold behavior in unit tests, and pinned in `test_boundary.py` that `retro_gateway.py` does not import `mesh_edge` or `load_guard`.
  - Evidence: `test_retro_gateway_service_name_holds_when_wiki_mount_is_missing`, `test_gateway_compose_service_is_loopback_and_skips_the_bus_wait`.
- Finding (code review of review 3): `with_wiki_texts` read `_wiki_index` twice without a lock (a race in Hub worker threads), and did not clear `_wiki_index`/`_wiki_merged` when wiki became empty/unreadable/capped.
  - Fix: added `_wiki_lock` around cache/rebuild in `with_wiki_texts`, cleared both caches on empty/unreadable/cap-exceeded, and added invalidation tests for base-guard reload and empty wiki.
  - Evidence: `test_warm_check_reuses_merged_guard_without_copying_dicts`, `test_wiki_read_probe_reports_unreadable_folder`.

## Restart required

```text
No restart required for merge. After merge, deploy needs Juniper's yes, naming the harness governor, Hub, and notify if mesh-edge load requires it. The sandbox must reach that commit before an Orion turn can run wiki.
```

## Risks / concerns

- Severity: low
- Concern: a nearly full wiki makes the first check in a process slow (about 28.7 s and +716 MB RSS at 77.9 MB / 10,200 files). The GitHub hook is a new process each time, so there it is always a first check (and frees memory on exit); Hub keeps the index resident and serves warm checks in ~170 ms.
- Mitigation: about 0.13 s at 30 pages with 3 versions. Hard guard ceiling (`12,000` files / `100 MB`) holds closed on hold services rather than growing memory without bound. Hub start logs `mesh_edge_wiki_probe`. Later checks log `mesh_edge_wiki_loaded` only when a file changed.

- Severity: low
- Concern: the notify hold is UNVERIFIED and cannot be shown live. Notify has a caller (`orion/notify/transport.py`, email to anyone but Juniper), but no Postgres driver, so that mail is refused before the wiki is reached.
- Mitigation: none needed today. If notify gets a driver, it also needs a read-only wiki mount, or it keeps refusing that mail.

- Severity: low
- Concern: nothing removes a page. At 200 live pages a new page is refused. A STALE page no longer uses a place. The planned archive (swing 3) still hides pages and must say whether a hidden page uses a place.
- Mitigation: stale files stay on disk for the guard. Swing 3 must settle archive slots.

- Severity: low
- Concern: `ORION_DIG_WIKI_ENABLED=true` is already in the governor's live `.env` (the sync step of `.agents/wiki/workflow.md`). Nothing reads it before this patch is deployed. If this pull request is dropped, the line stays until someone removes it.
- Mitigation: that one key in that one file. The backup is `/home/athena/.orion/env-backups/orion-harness-governor.env.20261226T070120Z`. `/root/.orion` is not that path.

- Severity: low
- Concern: live folder owner root mode 755, and Hub reading it, are UNVERIFIED until deploy. Live proof is two stages: (1) within 60 s of Hub ready at deploy restart, `mesh_edge_wiki_probe readable=1 wiki_dir=absent files=0` proves Hub can read `/mnt/orion-fcc` (`readable=0` or silence past 60 s is a failure); (2) after Orion's first `wiki write` creates `/mnt/orion-fcc/wiki/`, the startup probe does not re-run on its own — Hub reading `wiki/` is proved by `mesh_edge_wiki_loaded files>=2` on the next Hub outbound check (session-thread round-up within 5 min when a thread is open, or a consult / outside-mail check; silence on that check or a `mesh_edge_unavailable` hold is a failure), or immediately via an operator one-shot `docker exec orion-athena-hub python3 -c "from orion.memory.mesh_edge import wiki_read_probe; print(wiki_read_probe())"` returning `readable=1 wiki_dir=present files>=2`.
- Mitigation: deploy is a separate yes. Both probe and load lines log counts only.

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/5982
