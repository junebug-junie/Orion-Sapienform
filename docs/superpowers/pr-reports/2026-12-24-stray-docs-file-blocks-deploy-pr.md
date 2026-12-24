## Why this exists

One small file left behind by a unit test stopped a whole deploy. On 2026-12-24 at 08:13Z Juniper pulled on athena; the code updated, but none of the 38 affected services was rebuilt and none of the 6 waiting database migrations was applied. The file was a 70-byte stub, `docs/superpowers/evidence/2026-12-06-lived-block-replay-motor.json`.

## The broader arc

No broader arc found. I searched the open pull requests for the deploy scripts and the history of the clean-checkout check. This is upkeep of the deploy tooling.

## What came before

- Commit a95b2bc7db (2026-12-23) made a pull stop once, with the file named, instead of refusing every service one by one. That is why the cause was clear this time. This change removes one harmless reason to stop at all.

## Related tickets

- On 2026-12-16 one empty stray file named `python3` made a pull restart none of 22 services, and nothing said so plainly. It is closed: issue #5256. A file like that still stops a deploy after this change, on purpose.

## What this changes

A new, uncommitted file under `docs/` no longer stops a deploy. The rebuild prints its name and goes on. The unit test that made the stub now writes to a temporary folder, so running it in the main checkout leaves nothing behind. This affects deploy and coding tools only.

## What this does not do

- An edited tracked file still stops a deploy, also under `docs/`. So does a stray file anywhere else.
- It does not remove stray files.
- It is not verified on a real pull. That needs the next deploy that happens with a stray docs file present.

## Summary

- `test_main_defaults_days_by_mode` ran the real save code against the real checkout. It now uses `tmp_path`, and asserts the file lands there.
- The four clean-checkout checks ignore untracked paths under `docs/`, including names git puts in quotes.
- The rebuild names those files on stderr.
- The deploy page in the wiki states the rule.

## Outcome moved

A stray docs file: 38 services and 6 migrations blocked before, 0 after (shown in tests with the real scripts in scratch repositories).

## Current architecture

`rebuild_services_from_git_diff.sh`, `safe_docker_build.sh`, `apply_post_pull_migrations.py` and `sync_fcc_sandbox_after_deploy.sh` each refused on any output from `git status --porcelain`.

## Architecture touched

Those four scripts only. Why `docs/` is safe: the rebuild planner already skips it (`scripts/service_rebuild_paths.yaml`), the only image that copies from it takes one named, tracked file (`services/orion-hub/Dockerfile:86`), and services that mount the repo see the file already, deploy or not.

## Files changed

- `scripts/safe_docker_build.sh`, `scripts/rebuild_services_from_git_diff.sh`, `scripts/apply_post_pull_migrations.py`, `scripts/sync_fcc_sandbox_after_deploy.sh`: the rule
- `services/orion-cortex-exec/tests/test_lived_relevance_evals.py`: writes to `tmp_path`
- four deploy test files: one or more new tests each
- `.agents/wiki/deployments.md`: the rule in words

## Schema / bus / API changes

None.

## Env/config changes

None.

## Tests run

```text
deploy, migration, sandbox-sync, rebuild-log and wiki tests: 471 passed
services/orion-cortex-exec tests/test_lived_relevance_evals.py: 23 passed, checkout clean afterwards
Old scripts with the first version of the new tests: 4 failed, as they should
Old lived-relevance test: passes, and leaves the stub file in the checkout (the incident, reproduced)
```

## Evals run

None apply. No model or cognition behavior changes.

## Docker/build/smoke checks

None run. The scripts were run against scratch repositories with a fake docker.

## Review findings fixed

- Finding: git quotes a name with a space or an accent, so such a docs file still stopped everything.
  - Fix: the pattern accepts the quoted form in all four scripts.
  - Evidence: each deploy test now uses a name with a space.
- Finding: a comment and the wiki said no container sees a docs file, but five services mount the repo.
  - Fix: both now give the true reason.
  - Evidence: the comment in `scripts/safe_docker_build.sh` and `.agents/wiki/deployments.md`.

## Restart required

No restart is needed for this change to work. The planner lists these for the pull that merges it: orion-cortex-exec, orion-cortex-orch, orion-cortex-exec, orion-cortex-orch.

## Risks / concerns

- Severity: low
- Concern: if a service later copies all of `docs/` into its image, an untracked file could enter that image.
- Mitigation: no image does this today; the comment in `scripts/safe_docker_build.sh` states the assumption.
