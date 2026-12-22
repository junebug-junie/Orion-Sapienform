# PR report: projects framework, Swing B completion (handoff 2026-12-07)

## Summary

- Proved the projects loop live: Orion took on its own project step, worked and committed in `/mnt/orion-fcc/projects/proj_ff75fc8a0158`, and Hub closed the step with no chat ping. Issue #4579 closed with the evidence.
- Proved the step reaches Orion's experience: the step is a `temporal_self_event` and shows in `GET /temporal-self/now`. Hub's pre-step "now" read for the `projects` organ was recorded and closed.
- Swing 2 (code): the always-on dig line now tells Orion that lasting self-made work goes in a dig project folder, and that the repo is for Orion-Sapienform PRs only.
- Docs: slice-1, slice-2 and parent sandbox spec status lines now say LIVE. The handoff's "done" table records the proof.

## Outcome moved

- Before: the only `orion_project_step` row was a smoke row. Lifetime real closes: 0.
- After: `step_6bd466ca3bbf4c0e` (corr `50eefd8f-f98a-5166-8096-19ff4580f78c`, produced 1, commit `93b4195`, aware `closed_at` 2026-12-08 04:31:20+00) came from Prime's own take-on.
- Swing 2: every non-reading harness turn (chat, curiosity, Prime carry, dream, reverie; gated by `reading_only` and `HARNESS_FCC_DIG_BRIEF_ENABLED`) now names the project folders. Before, nothing in the turn did, and the default cwd is the repo checkout. That is why Orion built hang-person in a repo worktree.

## Current architecture

- Prime (`orion-mind`) opens a `project:<id>` concern per active project. A take-on orders one `intention.carry` run with cwd = project folder. Hub compares git HEAD before and after, then writes `orion_project_step`.
- `orion/dig/brief.py` `DIG_BRIEF_LINE` is appended to every non-reading harness turn (`orion/harness/prefix.py`, used by the governor runner and Hub turn orchestrator). It never mentioned projects.

## Architecture touched

- Harness turn prefix text only (`DIG_BRIEF_LINE`). No schema, bus, env or service changes.

## Files changed

- `orion/dig/brief.py`: one sentence pointing lasting self-made work at `/mnt/orion-fcc/projects/`; `MAX_BRIEF_CHARS` 850 -> 1100 with a dated reason.
- `orion/dig/tests/test_dig.py`: test that the line names the project list command, the folder root, `project open`, and "PRs only".
- `docs/superpowers/handoffs/2026-12-07-orion-projects-framework-completion.md`: the handoff, with the "done" table updated.
- `docs/superpowers/specs/2026-12-06-orion-projects-sandbox-swing-b-design.md`, `...-slice-2-design.md`, `2026-12-03-orion-safe-sandbox-and-mesh-least-privilege-design.md`: status lines.

## Added after Juniper took the recommendations (2026-12-08)

- `orion/dig/project.py` `_psql_rows`: pass `-q -At`. Before, real psql printed padded rows and the parser skipped them all. In the governor, `dig project list` showed 0 rows and `close` could not find a project. Proven live: the governor's reader parses 4 of 4 rows with `-At`.
- `cmd_open`: refuse a projects root that is not `ORION_PROJECTS_ROOT` when publishing to the live bus (issue #4706 recurrence).
- `orion/dig/tests/test_project.py`: the fake psql prints the aligned form when `-A -t` is missing (9 tests fail without the fix); guard tests.
- Live writes (Juniper approved): closed `proj_ff75fc8a0158`; removed the scripted 12-06 smoke step from Orion's experience (snapshots in `/tmp/smoke-step-cleanup-4706/`).

## Schema / bus / API changes

- Added: none
- Removed: none
- Renamed: none
- Behavior changed: harness turn prefix text gains one sentence (~250 chars).
- Compatibility notes: none.

## Env/config changes

- Added keys: none
- Removed keys: none
- Renamed keys: none
- `.env_example` updated: no
- local `.env` synced with `python scripts/sync_local_env_from_example.py`: not needed
- skipped keys requiring operator action: none

## Tests run

```text
PYTHONPATH=<wt> pytest -q orion/dig/tests/test_dig.py orion/dig/tests/test_know_cmd.py orion/dig/tests/test_review_fixes.py
74 passed
(cd services/orion-hub) PYTHONPATH=<wt> pytest -q tests/test_orion_abilities_catalog.py
10 passed
```

## Evals run

```text
PYTHONPATH=<wt> python orion/physiology/evals/physiology_state_skill_eval.py
scenario dig_brief_line: fails []
```

## Docker/build/smoke checks

```text
No build: text-only change. Live loop proof (Swings 1 and 3) ran on the deployed stack:
- Prime intentions.done: concern 621417804fac9c41, source project_step, outcome carried, pinged false
- Hub 04:31:20Z: intention_deliver ... stored=True detail=project step closed produced=1 artifact=93b4195...
- orion_project_step: step_6bd466ca3bbf4c0e | 50eefd8f-... | 1 | 93b4195... | 2026-12-08 04:31:20+00
- temporal_self_event project_step:step_6bd466ca3bbf4c0e ingested 04:37:56Z; in /temporal-self/now from as_of 04:38Z
- experience_shown 286e1286... reader_organ=projects run_ref=correlation:50eefd8f-... closed 03:43:54Z
```

## Review findings fixed

- Finding: the handoff's "What is not done" list contradicted its own "done" table (issue #4579 open, status lines stale, no real step rows).
  - Fix: removed the two finished bullets; the step-history bullet names the real row; the habit bullet points at issue #4681.
  - Evidence: `docs/superpowers/handoffs/2026-12-07-orion-projects-framework-completion.md` "What is not done" section.
- Finding (nit, not changed): the line says `project open` without its `"<title>" --why "<why>"` arguments.
  - Fix: none. A bare call prints the usage, and the line is 1097 of 1100 chars.
  - Evidence: `orion/dig/project.py` `parse_open_args`.
- Reviewer ran `orion/dig/tests`, `services/orion-hub/tests/test_orion_abilities_catalog.py`, `orion/harness/tests`: 1543 passed.

## Restart required

After merge, from the clean primary main checkout (tell Juniper first):

```bash
scripts/safe_docker_build.sh orion-harness-governor up -d --build && scripts/safe_docker_build.sh orion-hub up -d --build
```

## Risks / concerns

- Severity: low
- Concern: Swing 2 is a prompt nudge. Its live effect is UNVERIFIED until Orion makes a second lasting thing in a project folder (issue #4681).
- Mitigation: issue #4681 holds the check. If Orion still bounces to worktrees, the next step is presentation (default cwd), not new systems.
- Concern: Orion's step was again on the smoke project. Its artifact is a verification note, not creative work.
- Mitigation: the framework is proven; a real project needs Orion (or Juniper) to open one with a real why.
- Concern (Orion review r1): the step's commit shows author `smoke` (repo-local identity set by hand in the 12-06 smoke). Smoke rows reach Orion's experience. Commits made outside a Prime step never become experience. Step notes are empty.
- Mitigation: issue #4706 (smoke project + smoke rows; the cleanup is done live 12-08 08:31Z, and the live-root guard in this PR closes it on merge), issue #4707 (step note), issue #4708 (non-carry commits). Issue #4681 now uses a filesystem measure. Issue #4475 notes that the brief raises the backup stakes.
- Concern (Orion review r3): a step can claim a commit another turn made in the same folder (issue #4714). The new brief line sends chat turns to commit in project folders, so this gets more likely.
- Decision: merge now, without waiting for the issue #4714 fix. Juniper took the same call for issue #4708 (12-08). The fix needs a commit-time reader, the same work as issue #4707, so it ships with that. Today no project is active, so no carry can run until someone opens one. Until the fix lands, a step's produced=1 can name a chat turn's commit; read the commit's author time against the run window before trusting it.
- Issues closed: issue #4579. Issues opened: issue #4681, issue #4706, issue #4707, issue #4708. Still open, deferred: issue #4475 (backup, needs Juniper), issue #4476 (prune), issue #4477 (wall attest), issue #4441 (host-reach), issue #4524 (daily cap).

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/4684 (PR #4684)
