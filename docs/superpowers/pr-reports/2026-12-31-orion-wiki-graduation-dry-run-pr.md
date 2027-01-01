## Why this exists

Orion can keep scratch wiki pages, but nothing yet says which of those pages have been opened often enough to become a guarded concept page. This patch writes that candidate list as a dry-run. It still writes no concept page.

## The broader arc

This is Swing 6 of the scratch-wiki design (`docs/superpowers/specs/2026-12-25-orion-wiki-scratch-design.md`): graduation. A scratch page may become a guarded page only after it has been opened, and only after Juniper has seen the candidate list. Apply stays off.

## What came before

- PR #5967 wrote the scratch-wiki design and named Swing 6 as graduation, dry-run first.
- PR #5982 built Swing 1: lasting scratch pages, versions, the open log, and the prompt wall.
- PR #5999 built Swings 2 and 3: Hub shelf, 30-day scratch archive, and `wiki help`.
- PR #6009 added nested wiki folders and `wiki move`.
- PR #6017 built Swing 4: optional `[[slug]]` links on folded core pages.
- Swing 5, the Phase 2 birth dry-run, is a sibling branch and is not on main yet. Graduation does not wait on births: scratch opens do not birth a concept page.

## Related tickets

- The closed Phase 2 ticket asked for concept pages from use. Graduation is the scratch-wiki path onto that store, and this patch only lists candidates. Issue #3689.
- The open wiki-mount ticket asks whether durable-runs may read Orion's wiki folder. Durable-runs already mounts that folder read-only, so this dry-run can count opens. Writing `wiki/pending/` on that mount is still blocked. Issue #6048.

## What this changes

After merge, migrate, grant, and deploy, a nightly dry-run can list scratch pages that meet the graduation bar: draft status, at least 3 distinct Juniper-spoke opens in 14 days, a title, a body, and no personal-terms hit. Missing `[[links]]` are listed and do not block the dry-run. Juniper can read the counts in `wiki_graduate_dry_run`. None of this is verified on the running system.

## What this does not do

- It does not graduate a page, even if `ORION_WIKI_GRADUATE_APPLY` is flipped.
- It does not write a `self_concept_history` row, and it does not add `produced_by='wiki_graduate'`. That value belongs to apply.
- It does not remount durable-runs' wiki folder writable. Live pending files wait on a writable path. The dry-run table is the list until that path is decided.
- It does not apply the new table, grant, or service rebuild. Those wait on merge, then the normal deploy, and the readonly grant waits until this file is on main.
- It does not claim the live candidate list has been read. That proof is UNVERIFIED until deploy.

## Summary

- Adds candidate rules and pending-review file shape in `orion/memory/pages/graduate.py`.
- Adds a nightly durable-runs dry-run that joins Juniper-spoke turns and writes `wiki_graduate_dry_run`.
- Keeps `ORION_WIKI_GRADUATE_APPLY=false` and refuses apply even if flipped.
- Adds a named-column `orion_readonly` grant file, not applied in this session.
- Lint fails closed when the personal-terms list cannot be read.

## Outcome moved

Juniper can later read which scratch pages would graduate, before any guarded page is written. The failure this avoids is a scratch draft becoming a concept page with nobody seeing the list.

## Current architecture

Scratch pages live as files under `/mnt/orion-fcc/wiki`. Durable-runs mounts that folder read-only. There was no graduation dry-run table and no nightly candidate pass.

## Architecture touched

- `orion-durable-runs`: nightly graduation dry-run, env, compose, README
- writer registry, durable-runs role SQL, named-column grant
- core-memory-pages CI paths

## Files changed

- `orion/memory/pages/graduate.py`, `orion/memory/pages/tests/test_wiki_graduate.py`: candidate rules, pending files, personal-terms lint
- `services/orion-durable-runs/app/wiki_graduate_dry_run.py` and tests: nightly pass
- `services/orion-durable-runs/app/main.py`, `settings.py`, `.env_example`, `docker-compose.yml`, README: wiring and apply-off flag
- migration, grant, role SQL, writers yaml, CI paths

## Schema / bus / API changes

- Added: table `wiki_graduate_dry_run`
- Removed: none
- Renamed: none
- Behavior changed: nightly durable-runs pass writes the candidate ladder
- Compatibility notes: apply stays off; no bus channel

## Env/config changes

- Added keys: `ORION_WIKI_GRADUATE_APPLY=false` on `orion-durable-runs`
- Removed keys: none
- Renamed keys: none
- `.env_example` updated: yes
- local `.env` synced with `python3 scripts/sync_local_env_from_example.py --all-keys orion-durable-runs`, and `--check` exits 0: yes, after this commit
- skipped keys requiring operator action: none

## Tests run

```text
PYTHONPATH=<worktree> pytest orion/memory/pages/tests/test_wiki_graduate.py
  -> 12 passed
(cd services/orion-durable-runs) pytest tests/test_wiki_graduate_dry_run.py
  tests/test_core_page_fold.py -> 65 passed
PYTHONPATH=<worktree> pytest tests/test_d1_swing1_role_sql.py tests/test_sql_grant_scan.py
  -> 108 passed
python3 scripts/check_postgres_table_writers.py --require-base -> ok
python3 scripts/check_migration_required_by.py --base origin/main -> ok
python3 scripts/check_env_template_parity.py -> PASS
```

## Evals run

```text
No eval harness for graduation quality. Spec says the honest expected graduation rate is unknown until swing 1 is live.
The tests check the candidate bar, lint, pending-file shape, apply-off, and the dry-run table write.
```

## Docker/build/smoke checks

```text
Not run. No deploy. Live dry-run UNVERIFIED.
```

## Review findings fixed

- Finding: none yet. Code review of this branch is still to run.
  - Fix:
  - Evidence:

## Restart required

```text
No restart in this session. After merge, the normal rebuild of orion-durable-runs,
plus the migration and the readonly grant. That deploy needs Juniper's yes.
```

## Risks / concerns

- Severity: medium
- Concern: live durable-runs wiki mount is read-only, so `wiki/pending/<slug>.md` cannot be written there. The dry-run table still records the candidates.
- Mitigation: pending write logs and continues; remounting writable needs Juniper's yes. Recommendation: keep the wiki read-only; let the governor write pending files once it can see the candidate list.

- Severity: medium
- Concern: live candidate list is UNVERIFIED until deploy.
- Mitigation: apply stays off; live proof after deploy.

- Severity: low
- Concern: `produced_by='wiki_graduate'` is apply-time and is not in this patch.
- Mitigation: apply is a later patch after Juniper reads the list.

## PR link

(draft PR to be opened)
