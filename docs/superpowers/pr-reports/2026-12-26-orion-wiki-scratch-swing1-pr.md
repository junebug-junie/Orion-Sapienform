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
- Mesh-edge loads current pages and every version. Hub (`SERVICE_NAME=hub`) and notify (`SERVICE_NAME=notify`) hold if the wiki folder is unreadable.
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
- `orion/dig/brief.py`: wiki sentence; `MAX_BRIEF_CHARS` 1657.
- `orion/memory/mesh_edge.py`: load wiki bodies on each outbound check.
- `orion/fcc/mesh_edge_hook.py`: block message names wiki and slug.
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
services/orion-hub/tests/test_consult_loop.py + harness prefix: 76 passed
python3 scripts/check_personal_terms.py: no personal terms
python3 scripts/check_env_template_parity.py: PASS
```

Break check: commenting out the current-file write made `test_write_creates_version_files_and_a_second_write_keeps_v1` fail. Restored.

Guard cost at the cap, fixture of 200 pages and 50 versions (10,200 files): load 411 ms, index 414 ms, 10,000 phrases.

## Evals run

```text
None. The spec says there is no eval of "good wiki pages." Quality is Orion's.
```

## Docker/build/smoke checks

```text
None. No image rebuild in this patch. Live checks 16-18 UNVERIFIED.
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

## Restart required

```text
No restart required for merge. After merge, deploy needs Juniper's yes, naming the harness governor, Hub, and notify if mesh-edge load requires it. The sandbox must reach that commit before an Orion turn can run wiki.
```

## Risks / concerns

- Severity: medium
- Concern: guard cost at the 200-page / 50-version cap is about 0.8 s per outbound check on this host.
- Mitigation: bounded by the caps. A later patch can skip unchanged files by mtime and size.

- Severity: low
- Concern: live folder owner root mode 755 is UNVERIFIED until the governor writes the first page.
- Mitigation: first successful write creates the folder; deploy is a separate yes.

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/5982
