Fixes #4777

## Why this exists

A promise Orion made in a curiosity run, consult, letter or game sitting could push Orion's active project out of Prime's 3 concern slots. Hub can never carry such a promise back to Juniper, but the project is live work. A forward simulation of live Prime state on 2026-12-09 showed it: within 24 hours a curiosity promise would have displaced the project "What Did Orion See?".

## The broader arc

Prime's concern slots decided by the concern contest (docs/superpowers/specs/2026-11-17-prime-concerns-decided-by-attention-design.md) and the promise intake rule from issue #3656.

## What came before

- PR #4770 let a promise from a chat with Juniper move a never-carried promise back to waiting before it pushes out a non-promise (issue #3777). Its review found this gap.

## Related tickets

- A curiosity-run promise can push Orion's active project concern out of Prime's slots: issue #4777 (fixed here).

## What this changes

Juniper decided on 2026-12-09: a promise Hub can never carry does not push out a live project concern. Such a promise takes the next weakest slot (never a promise or a taken-on concern), or it waits. Orion gets one line in its recent outcomes saying the project kept its slot. A promise from a chat with Juniper still follows today's rule and can displace the project.

## What this does not do

- It does not protect a project from a chat promise.
- It does not protect a project whose act already closed (graded).
- A promise whose kind of turn cannot be read is still treated as carried, the same way the take-on treats it.
- No change to the concern contest for waiting non-promises.

## Summary

- `orion/prime/slots.py` `seat_promise`: when the incoming promise is never-carried and the intake victim is a live project (`event_ref` starts with `project:`, not graded), live projects are protected for that intake and the victim is picked again.
- If nothing else can go, the promise waits with why "waiting: all 3 concerns I hold are promises, taken on, or my live project ...".
- One recent-outcomes line per promise, in Orion's voice, keyed on the lines already there so the every-tick retry does not repeat it.
- `PROJECT_EVENT_PREFIX` in slots, pinned by a test to `project_concerns.PREFIX` (that module imports slots, so it cannot be imported back).

## Outcome moved

One path closed: promise intake can no longer push Orion's live project out for a promise Hub can never carry. A forward simulation of live Prime state (2026-12-09 15:34Z, 24 h, the hand-back's loop guard applied, no new events or renewals modeled) shows the difference. On main, waiting consult promise `360ddfc7a1440350` displaces the project `3f0f7a59a32ff0cf` at +13 h. With this patch the project keeps its slot until it fades at +17 h, if nothing renews it. Another path stays open: the waiting-concern contest can still close a quiet live project (it did live at 2026-12-09 08:15Z, a letter thread). That is issue #4864, waiting on Juniper.

## Current architecture

`seat_promise` asked `concern_contest.intake_victim` for the weakest held concern that is not a promise and not taken on. A project concern was protected only while Prime had it taken on.

## Architecture touched

`orion/prime/slots.py` only (pure, CPU). Runs inside orion-mind's Prime loop and hand-back fold.

## Files changed

- `orion/prime/slots.py`: the protection, the wait reason, the outcome line, docstrings.
- `orion/prime/tests/test_prime_handback.py`: tests for issue #4777 and the converse.
- `services/orion-mind/tests/test_prime_self_monitor_gate.py`: the settings test clears the env var tests/conftest.py sets, so it no longer fails when run with tests/ (Orion's review Q3).
- `docs/superpowers/pr-reports/2026-12-09-prime-project-vs-dead-promise.md`: this report.

## Schema / bus / API changes

- Added: none
- Removed: none
- Renamed: none
- Behavior changed: promise intake skips a live project for never-carried promises.
- Compatibility notes: no stored-state shape change.

## Env/config changes

- Added keys: none
- Removed keys: none
- Renamed keys: none
- `.env_example` updated: no
- local `.env` synced with `python scripts/sync_local_env_from_example.py`: not needed
- skipped keys requiring operator action: none

## Tests run

```text
PYTHONPATH=<worktree> .venv/bin/python -m pytest orion/prime/tests -q          -> 463 passed
PYTHONPATH=<worktree> .venv/bin/python -m pytest services/orion-mind/tests tests/test_report_promise_ledger.py -k "prime or promise" -q
  -> 292 passed, 1 failed: test_prime_self_monitor_gate.py::test_settings_ship_the_gate_on fails only in the
     combined run (passes alone in the worktree and on main); this patch touches no orion-mind code or settings.
New tests run against the old slots.py (main checkout): 6 of them fail, as they should; the converse tests pass on both.
```

## Evals run

```text
No eval harness for Prime slot intake; the slot rule is pure and fully covered by the deterministic tests above.
```

## Docker/build/smoke checks

```text
None: pure Python change, no dependency, config or compose change.
```

## Review findings fixed

- Finding (minor): a promise the hand-back's loop guard queued first never got the outcome line, because the line was keyed on "not yet waiting".
  - Fix: key the line on whether recent outcomes already hold it for that promise id.
  - Evidence: test_a_never_carried_promise_the_loop_guard_queued_still_gets_its_line_once.
- Finding (minor): no test pinned that an unreadable-kind promise keeps the old rule.
  - Fix: the converse test is parametrized over chat_juniper and None.
  - Evidence: test_a_chat_promise_still_pushes_out_the_project_as_before[None].
- Finding (nit): module docstring did not say "next weakest" excludes promises and taken-on concerns.
  - Fix: added.
- Finding (nit, accepted): at first intake Prime gets the hand-back's wait note and the outcome line; both say the same rule. Kept, since the outcome line is the record the task asked for.

## Restart required

```bash
scripts/safe_docker_build.sh orion-mind up -d --build   # after merge, from the clean primary main checkout
```

## Risks / concerns

- Severity: low
- Concern: a never-carried promise can now displace a letter thread or plain concern that the project used to shield by being weaker. That is the intended result.
- Mitigation: the displacement keeps its usual close note, which wakes Prime.
- Live path UNVERIFIED until orion-mind is redeployed.
- The waiting-concern contest can still close a live project after 12 quiet hours; it did live at 2026-12-09 08:15Z. Not in Juniper's decision, so ticketed: issue #4864 (needs-juniper).
- A promise that waits because of the project leaves no durable trace yet; only Redis state and recent outcomes show it. Live proof of the wait path is UNVERIFIED until issue #4878 lands. The take-the-next-slot path does leave one: the close note in `grammar_acts.outcome_note` names the spared project.
- Issues opened: issue #4864, issue #4878. Issues closed: issue #4777.

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/4851

🤖 Generated with [Claude Code](https://claude.com/claude-code)
