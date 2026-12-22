## Why this exists

Orion's new "Who am I now, and how have I been showing up?" sitting has never run. Hub crashes before each one starts. Before a `self.now` sitting, Hub looks up the file path of Orion's bill of rights. One way it builds that path, `Path(__file__).resolve().parents[3]`, needs four folder levels above the code file. Inside the Hub container the code sits at `/app/scripts/curiosity_investigation.py`, which has only three, so Python raises an IndexError before any file is checked. The Hub log showed this traceback 67 times between 2026-12-21 21:37Z and 2026-12-22 04:13Z; that log is gone. The baseline below is the recount from the container that replaced it.

The crash also stopped the "What am I made of?" sitting (`anatomy.made_of`), and in the end the whole self-inquiry line: 1 self-question asked on 2026-12-21, none on 12-22 by 07:50Z, against 4 to 7 a day before. The crash comes before the ask is recorded, so `self.now` stays "never asked", and the picker always takes a never-asked question first. Every pick from the body-question group lands on `self.now` and crashes. `anatomy.made_of` was last asked on 2026-12-19.

## The broader arc

The evolving-self design (`docs/superpowers/specs/2026-12-17-orion-evolving-self-design.md`, rev 9). Orion keeps a changing answer to "who am I now", and chat and Prime show that same answer. In the end it replaces the hand-written lines in `orion_identity.yaml`. Patch 4, which removes those lines, waits on 14 days of good `self.now` answers. That clock cannot start until a `self.now` sitting runs.

## What came before

- PR #5525 (Patch 1) split the self question in two and added the `self.now` sitting. It also added the charter lookup that this PR fixes.
- PR #5585 narrowed when `self.now` may run and how an unchanged answer is reaffirmed. It did not touch the lookup.
- PR #5540 (Patch 2) and PR #5577 (Patch 3) built the readers that will show the new answer. They have had no new answer to show.

## Related tickets

- issue #5526 asks for proof that the first live `self.now` sitting ran and that `self:body` split off. Its last comment says `self.now` was never drawn and asks for a draw bug to be filed if that held on 12-23. This PR is that bug's cause and fix. The issue stays open until a sitting runs live.

- issue #5672 is the same skip-before-record shape for the `showing.chat` and `showing.prime` picks. It was filed from Orion's review and is not fixed here.

## What this changes

Once this is merged and orion-hub restarts, a `self.now` sitting can run and write Orion's first answer to "Who am I now?" as `self:definition`. `anatomy.made_of` can also run again and write `self:body`. Before this change, neither could run. Also, a `self.now` pick that still cannot start, because its gather raises or its material is unreadable, now steps out of the draw: for 30 minutes when sources could not be read, for 6 hours when the read crashed. It no longer blocks the rest of its family.

## What this does not do

- It is not verified on the running system. Nothing is deployed.
- It does not change which questions are asked, when, or what the sittings are shown.
- It does not change the picker order. The same "skipped before the ask is recorded" shape still exists for `showing.*` picks; that is issue #5672.

## Summary

- The charter lookup moves into a module-level `charter_file_path(module_file, repo_root, app_root)`.
- It adds the checkout candidate only when the module path has more than 3 parents.
- The candidate order is unchanged: `$ORION_REPO_ROOT` (default `/repo`), then `/app`, then the checkout.
- 3 new tests cover the image path, the repo-root path and the checkout path.
- A `self.now` pick whose gather raises, or whose material is unreadable, steps aside: 6 h after a crashed gather, 30 min after a skip for unreadable sources, stored in Redis with a TTL. Until then, `_self_now_pool` leaves `self.now` out. A gather error returns `self_now_gather_failed` and no longer escapes the tick.
- 2 lifecycle tests: a crashing gather and a blind gather each skip, record no ask, and step aside until the backoff passes.

## Outcome moved

Failure mode: every `self.now` pick raised IndexError, and `anatomy.made_of` was blocked behind it.

Baseline before the fix, recounted 2026-12-22 10:13Z from the running Hub container (started 05:23:49Z, without this fix):

| Self-inquiry ticks 05:27Z to 10:09Z | Count |
|---|---|
| All | 57 |
| Held by the arousal gate (`reason=arousal_engaged`) | 48 |
| Gate open, crashed at line 4396 | 9 |
| Gate open, did not crash | 0 |

The 9 crashes: 08:18:55, 08:24:08, 08:29:08, 08:34:09, 08:39:09, 08:44:09, 09:59:26, 10:04:35 and 10:09:47Z. At the same time `self.now` had `ask_count` 0, and the newest ask of any self-question was `showing.prime` at 2026-12-21 07:00Z.

## Current architecture

`CuriosityInvestigation._charter_file_path` built a list of three candidate paths, one of them `Path(__file__).resolve().parents[3]/...`, and then returned the first file that existed. In the image, `/app/scripts` has only three parents, so the list could not be built. `_gather_self_now_material` calls this lookup outside its try block, so the error escaped up to the tick (`curiosity_investigation_tick_failed`).

## Architecture touched

orion-hub only: the curiosity self-inquiry line.

## Files changed

- `services/orion-hub/scripts/curiosity_investigation.py`: the guarded `charter_file_path`; the method now calls it.
- `services/orion-hub/tests/test_self_now_charter_path.py`: new tests.
- `services/orion-hub/tests/test_curiosity_self_inquiry.py`: 2 lifecycle tests for the backoff.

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
cd services/orion-hub && PYTHONPATH=<worktree> /mnt/scripts/Orion-Sapienform/.venv/bin/python -m pytest -q tests/test_curiosity_self_inquiry.py tests/test_curiosity_investigation.py tests/test_self_now_charter_path.py tests/test_redis_durable_keys_inventory.py
235 passed in 8.15s   (rerun 2026-12-22 10:14Z; includes the step-aside lifecycle tests, the Redis restart test and the Redis key inventory tests)
python3 -c "Path('/app/scripts/curiosity_investigation.py').resolve().parents[3]"  ->  IndexError: 3   (the old expression)
```

## Evals run

```text
None. This is a crash fix; no eval covers the path lookup.
```

## Docker/build/smoke checks

```text
Before the deploy: this branch's charter_file_path, run with python3 inside the live orion-athena-hub container,
returned /repo/docs/charter/orion-bill-of-rights.md, which exists there (37946 characters). The deployed Hub is unchanged.

After the deploy, in order:
1. No gate needed: the same call through the deployed module returns a file that exists.
2. First tick with the arousal gate open: the Hub log shows curiosity_self_inquiry_starting or
   curiosity_self_now_skipped, and no curiosity_investigation_tick_failed from _gather_self_now_material.
   A start also moves last_asked_at on some row of curiosity_self_questions.
3. Full proof, can take longer: self.now has ask_count >= 1 and a self:definition version exists.
A tick held by the gate (reason=arousal_engaged) is neither a pass nor a failure.
```

## Review findings fixed

- Finding: the tests assumed `/app/docs/charter/orion-bill-of-rights.md` does not exist. The Hub Dockerfile copies that file into the image, so two tests would fail if run there.
  - Fix: `app_root` is now a parameter, and the tests point it at a temporary path.
  - Evidence: 159 passed after the fix (the suite then had fewer files and tests; the current total is 235).

## Restart required

```bash
orion-hub restart after merge (needs Juniper's yes; a few seconds of Hub downtime)
```

## Risks / concerns

- Severity: low
- Concern: the step-aside could hide a long fault.
- Mitigation: it is stored in Redis (`orion:curiosity:self_now:backoff_until`, with a TTL), so a restart keeps it. It is 30 min after a skip for unreadable sources and 6 h after a crashed gather, and each skip logs its reason. The log dies with the container, so a durable record of skips is still missing: issue #5682, which should land before Patch 4's 14-day clock is judged.

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/5653

🤖 Generated with [Claude Code](https://claude.com/claude-code)
