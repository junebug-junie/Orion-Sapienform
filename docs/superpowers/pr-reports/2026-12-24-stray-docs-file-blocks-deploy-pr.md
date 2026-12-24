## Why this exists

One small file left behind by a unit test stopped a whole deploy. On 2026-12-24 at 08:13Z Juniper pulled on athena; the code updated, but none of the 38 affected services was rebuilt and none of the 6 waiting database migrations was applied. The file was a 70-byte stub, `docs/superpowers/evidence/2026-12-06-lived-block-replay-motor.json`.

## The broader arc

No broader arc found. I searched the open pull requests for the deploy scripts and the history of the clean-checkout check. This is upkeep of the deploy tooling.

## What came before

- Commit a95b2bc7db (2026-12-23) made a pull stop once, with the file named, instead of refusing every service one by one. That is why the cause was clear this time. This change removes one harmless reason to stop at all.

## Related tickets

- On 2026-12-16 one empty stray file named `python3` made a pull restart none of 22 services, and nothing said so plainly. It is closed: issue #5256. A file like that still stops a deploy after this change, on purpose.

## What this changes

A new, uncommitted file under `docs/superpowers/` (reports, designs, evidence) no longer stops a deploy. The rebuild prints its name, writes it to the deploy log, and goes on. The unit test that made the stub now writes to a temporary folder, so running it in the main checkout leaves nothing behind. After a deploy with such a file present, Orion's sandbox is still brought up to date. Otherwise this affects deploy and coding tools only.

It also ends a false alarm. After this deploy was finished, every new coding session was still told that it was missing and asked to raise it with Juniper. The checker misread an October log line as a failed service named `deferred=orion-hub`, which nothing can ever rebuild.

## What this does not do

- An edited tracked file still stops a deploy, also under `docs/superpowers/`. So does a stray file anywhere else: the rest of `docs/`, and `.agents/`, on purpose.
- It does not remove stray files.
- It is not verified on a real pull. That needs the next deploy that happens with a stray docs file present.

## Summary

- `test_main_defaults_days_by_mode` ran the real save code against the real checkout. It now uses `tmp_path`, and asserts the file lands there.
- The four clean-checkout checks ignore untracked paths under `docs/superpowers/`, including names git puts in quotes. The three shell checks now treat a failed `git status` as unclean; before, they read it as clean.
- The rebuild names those files on stderr and in one `STRAY_DOCS` line in `~/.orion/post_pull_rebuild.log`.
- A test fails when the four checks stop agreeing. The CI job that runs the culprit test now fails when its tests leave a file in the checkout.
- The deploy page in the wiki states the rule.
- `scripts/check_rebuild_log.py` no longer reads the old `deferred=` part of a `DONE` line as a failed service.

## Outcome moved

A stray docs file: 38 services and 6 migrations blocked before, 0 after (shown in tests with the real scripts in scratch repositories).

## Current architecture

`rebuild_services_from_git_diff.sh`, `safe_docker_build.sh`, `apply_post_pull_migrations.py` and `sync_fcc_sandbox_after_deploy.sh` each refused on any output from `git status --porcelain`.

## Architecture touched

Those four scripts, and one pattern in `scripts/check_rebuild_log.py`. Why `docs/superpowers/` is safe: the rebuild planner already skips `docs/` (`scripts/service_rebuild_paths.yaml`), no image copies it, and no service code reads that folder from disk. The rest of `docs/` is not exempt, because Hub reads `docs/charter/` live from the mounted repo.

## Files changed

- `scripts/safe_docker_build.sh`, `scripts/rebuild_services_from_git_diff.sh`, `scripts/apply_post_pull_migrations.py`, `scripts/sync_fcc_sandbox_after_deploy.sh`: the rule
- `services/orion-cortex-exec/tests/test_lived_relevance_evals.py`: writes to `tmp_path`
- `scripts/check_rebuild_log.py`: the `DONE` pattern
- five deploy test files: one or more new tests each
- `.github/workflows/core-memory-pages-tests.yml`: the left-the-checkout-clean step
- `.gitignore`: `.claude/settings.local.json`
- `.agents/wiki/deployments.md`: the rule in words

## Schema / bus / API changes

None.

## Env/config changes

None.

## Tests run

```text
deploy, migration, sandbox-sync, rebuild-log and wiki tests: 484 passed
services/orion-cortex-exec tests/test_lived_relevance_evals.py: 23 passed, checkout clean afterwards
Old scripts with the first version of the new tests: 4 failed, as they should
Rebuild-log checker, after the last commit: 47 passed; its new test fails on the old pattern. On athena's real log it is now silent.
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
  - Fix: both now give the true reason, and the exemption is narrower (next finding).
  - Evidence: the comment in `scripts/safe_docker_build.sh` and `.agents/wiki/deployments.md`.

- Finding (Orion): Hub reads the bill of rights live from `docs/charter/`, so all of `docs/` was too wide.
  - Fix: only `docs/superpowers/` is exempt.
  - Evidence: a stray charter file stops the run in two tests.
- Finding (Orion): nothing recorded that a deploy ran past a stray file.
  - Fix: the `STRAY_DOCS` log line.
  - Evidence: `test_an_untracked_report_or_evidence_file_is_named_but_does_not_stop_the_run`.
- Finding (Orion): the same rule sat in four scripts with only comments tying them together.
  - Fix: a test compares them.
  - Evidence: `test_the_four_clean_checkout_checks_ignore_the_same_files`.
- Finding (Orion): the shell checks read a failed `git status` as clean.
  - Fix: it counts as unclean.
  - Evidence: one test for each of the three scripts.
- Finding (Orion, round 2): nothing would notice when a service starts to read the exempt folder.
  - Fix: a test that fails on a new user of that path, with five reviewed files that only name it.
  - Evidence: `test_the_folder_check_sees_a_reader` shows what it catches.
- Finding (Orion, round 3): the rebuild script still read a failed `git status` as clean when there was no repository, and its log counted folders, not files.
  - Fix: a failed `git status` always stops it, and it lists each file (`-uall`).
  - Evidence: `test_the_log_counts_files_not_folders`; the scratch tests now run in real repositories.
- Finding (Orion, round 3): `.claude/settings.local.json` shows as a stray file from inside their container.
  - Fix: the repo's `.gitignore` names it. It never blocked a deploy on athena, where the user's own git config ignores it.
  - Evidence: the 2026-12-24 08:42Z deploy ran with the file in place.

## Restart required

No restart is needed for this change to work. The planner lists these for the pull that merges it: orion-cortex-exec, orion-cortex-orch.

## Risks / concerns

- Severity: low
- Concern: if a service later copies or reads `docs/superpowers/`, an untracked file there could reach it.
- Mitigation: none does today, and `test_no_new_code_or_image_uses_the_folder_the_deploy_checks_ignore` fails when Python code or an image under `services/` or `orion/` starts to. It does not see a path built from pieces at run time, or a reader in another language.
- Severity: low
- Concern: the clean-checkout CI step covers one job. Other test jobs can still write into the checkout, and nothing checks that an evidence path cited in a report was committed.
- Mitigation: not fixed here.
