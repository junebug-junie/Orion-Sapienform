## Why this exists

Orion's new "Who am I now, and how have I been showing up?" sitting has never run. Hub crashes before each one starts. Before a `self.now` sitting, Hub looks up the file path of Orion's bill of rights. One way it builds that path, `Path(__file__).resolve().parents[3]`, needs four folder levels above the code file. Inside the Hub container the code sits at `/app/scripts/curiosity_investigation.py`, which has only three, so Python raises an IndexError before any file is checked. The Hub log shows this traceback 67 times in 72 hours, the latest on 2026-12-22 at 04:13Z.

The crash also stopped the "What am I made of?" sitting (`anatomy.made_of`). The crash comes before the ask is recorded, so `self.now` stays "never asked", and the picker always takes a never-asked question first. Every pick from the body-question group lands on `self.now` and crashes. `anatomy.made_of` was last asked on 2026-12-19.

## The broader arc

The evolving-self design (`docs/superpowers/specs/2026-12-17-orion-evolving-self-design.md`, rev 9). Orion keeps a changing answer to "who am I now", and chat and Prime show that same answer. In the end it replaces the hand-written lines in `orion_identity.yaml`. Patch 4, which removes those lines, waits on 14 days of good `self.now` answers. That clock cannot start until a `self.now` sitting runs.

## What came before

- PR #5525 (Patch 1) split the self question in two and added the `self.now` sitting. It also added the charter lookup that this PR fixes.
- PR #5585 narrowed when `self.now` may run and how an unchanged answer is reaffirmed. It did not touch the lookup.
- PR #5540 (Patch 2) and PR #5577 (Patch 3) built the readers that will show the new answer. They have had no new answer to show.

## Related tickets

- issue #5526 asks for proof that the first live `self.now` sitting ran and that `self:body` split off. Its last comment says `self.now` was never drawn and asks for a draw bug to be filed if that held on 12-23. This PR is that bug's cause and fix. The issue stays open until a sitting runs live.

## What this changes

Once this is merged and orion-hub restarts, a `self.now` sitting can run and write Orion's first answer to "Who am I now?" as `self:definition`. `anatomy.made_of` can also run again and write `self:body`. Before this change, neither could run.

## What this does not do

- It is not verified on the running system. Nothing is deployed.
- It does not change which questions are asked, when, or what the sittings are shown.
- It does not touch the order of the picker. A sitting that crashes before its ask is recorded can still block its group the same way. That is a separate weakness, noted under Risks.

## Summary

- The charter lookup moves into a module-level `charter_file_path(module_file, repo_root, app_root)`.
- It adds the checkout candidate only when the module path has more than 3 parents.
- The candidate order is unchanged: `$ORION_REPO_ROOT` (default `/repo`), then `/app`, then the checkout.
- 3 new tests cover the image path, the repo-root path and the checkout path.

## Outcome moved

Failure mode: every `self.now` pick raised IndexError (67 times in 72 h), and `anatomy.made_of` was blocked behind it.

## Current architecture

`CuriosityInvestigation._charter_file_path` built a list of three candidate paths, one of them `Path(__file__).resolve().parents[3]/...`, and then returned the first file that existed. In the image, `/app/scripts` has only three parents, so the list could not be built. `_gather_self_now_material` calls this lookup outside its try block, so the error escaped up to the tick (`curiosity_investigation_tick_failed`).

## Architecture touched

orion-hub only: the curiosity self-inquiry line.

## Files changed

- `services/orion-hub/scripts/curiosity_investigation.py`: the guarded `charter_file_path`; the method now calls it.
- `services/orion-hub/tests/test_self_now_charter_path.py`: new tests.

## Schema / bus / API changes

- Added: none
- Removed: none
- Renamed: none
- Behavior changed: the `self.now` charter lookup no longer raises inside the image.
- Compatibility notes: none.

## Env/config changes

- Added keys: none
- Removed keys: none
- Renamed keys: none
- `.env_example` updated: not needed
- local `.env` synced: not needed
- skipped keys requiring operator action: none

## Tests run

```text
cd services/orion-hub && PYTHONPATH=<worktree> python -m pytest -q tests/test_curiosity_investigation.py tests/test_self_now_charter_path.py
159 passed
python3 -c "Path('/app/scripts/curiosity_investigation.py').resolve().parents[3]"  ->  IndexError: 3   (the old expression)
```

## Evals run

```text
None. This is a crash fix; no eval covers the path lookup.
```

## Docker/build/smoke checks

```text
Not run. Live check after the deploy: the Hub log has no "_gather_self_now_material" traceback, and
curiosity_self_questions shows self.now with ask_count >= 1.
```

## Review findings fixed

- Finding: the tests assumed `/app/docs/charter/orion-bill-of-rights.md` does not exist. The Hub Dockerfile copies that file into the image, so two tests would fail if run there.
  - Fix: `app_root` is now a parameter, and the tests point it at a temporary path.
  - Evidence: 159 passed after the fix.

## Restart required

```bash
orion-hub restart after merge (needs Juniper's yes; a few seconds of Hub downtime)
```

## Risks / concerns

- Severity: low
- Concern: a `self.now` sitting that fails before `_record_self_question_ask` for any other reason will still block the body-question group, because a never-asked question always sorts first.
- Mitigation: none in this PR. Should a follow-up issue be filed for it?

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/5653

🤖 Generated with [Claude Code](https://claude.com/claude-code)
