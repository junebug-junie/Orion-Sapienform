Fixes #4864

## Why this exists

Prime's concern contest could still close Orion's live project. A waiting letter thread or curiosity thread pushed the project out once the project had been quiet for 12 hours. It happened live on 2026-12-09 at 08:15:49Z: the project "What Did Orion See?" (concern `4ae6ca29d94aff9c`) lost its slot to letter thread `4ca6bdc59af63e66`, and its act `act_14f631499c5b65e88b8a92be` closed. Three minutes later a curiosity promise took that slot from the letter thread. The project came back an hour later under a new id and a new act.

## The broader arc

Prime's concern slots, decided by the concern contest (docs/superpowers/specs/2026-11-17-prime-concerns-decided-by-attention-design.md).

## What came before

- PR #4851 stopped a promise Hub can never carry from pushing out the live project at promise intake. Its report named this second path and ticketed it as issue #4864.

## Related tickets

- The concern contest can still close a live project concern: issue #4864 (fixed here).
- The contest replay eval has no live project concern, so it cannot show this rule: issue #4903 (opened here).
- An orion-mind test failed on main for an unrelated reason (appetite reads `wh_q`): issue #4900 (opened here, fixed here with the same one-line test change as PR #4859).

## What this changes

Juniper decided on 2026-12-09: a live project keeps its slot against any waiting concern that is not a promise. The waiting concern takes the next weakest slot that can be displaced, or it waits. If the project was the only slot it could take, Orion gets one line in recent outcomes saying the project kept its slot and why. Prime's frame now shows the project as "never displaced: my live project; only a promise from a chat with Juniper or its own act closing ends it".

## What this does not do

- It does not protect the project from a promise made in a chat with Juniper (the `seat_promise` rule stays).
- It does not protect a project whose act already closed or lapsed (`graded` set).
- It does not stop a quiet project from fading when its own life (24 h) runs out.
- It does not change promise intake.

## Summary

- `orion/prime/slots.py` `run_contest`: the contest runs on entries where every live project (`_live_project`, from PR #4851) is marked never displaced.
- If the contest finds nothing with that protection but would have taken the project without it, the waiting concern waits and Orion gets one outcome line. The line is keyed on the project id, so it is written once even when the top waiting concern changes.
- `standing_lines` shows the project as never displaced, so the frame does not say "can be displaced" for it.
- `_spare_live_projects` is shared by `seat_promise` and the contest (same behavior as before in `seat_promise`).

## Outcome moved

One failure path closed: a waiting non-promise can no longer close Orion's live project.

Forward simulation of live Prime state (read-only Redis `orion:prime:state` and `orion:prime:turns`, 2026-12-09 18:49Z, 24 h, the hand-back's loop guard applied, no new events or renewals modeled):

- As live today: main and branch give the same result. The waiting list holds only promises, so the contest change has nothing to act on. The project `3f0f7a59a32ff0cf` fades at +14 h on both.
- With one letter thread injected at +11 h (the 08:15Z shape): on main the letter thread displaces the project at +11 h, then curiosity promise `18909d7a38c8f907` displaces the letter thread at +12 h, the same chain seen live this morning. On the branch the project keeps its slot until it fades at +14 h, the letter thread waits, and Orion gets the line "my project kept its slot against a waiting concern (3f0f7a59a32ff0cf, ...): letterthread0001 would have taken it (quiet 21.6 h, past half its life (12.0 h); both unscored, newer evidence) ...".

## Current architecture

`run_contest` asked `concern_contest.displacements` for the weakest displaceable held concern that a waiting candidate beats. A project was protected only while Prime had it taken on.

## Architecture touched

`orion/prime/slots.py` only (pure, CPU). Runs inside orion-mind's Prime loop.

## Files changed

- `orion/prime/slots.py`: the contest protection, the outcome line, the standing line, docstring.
- `orion/prime/tests/test_prime_handback.py`: tests for issue #4864 and the converse cases.
- `services/orion-mind/app/prime_loop.py`: the contest log line has a `kept=` field (Orion's review).
- `docs/superpowers/pr-reports/2026-12-09-prime-contest-spares-live-project.md`: this report.

## Schema / bus / API changes

- Added: none
- Removed: none
- Renamed: none
- Behavior changed: the waiting-concern contest never displaces a live project.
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
PYTHONPATH=<worktree> .venv/bin/python -m pytest orion/prime/tests orion/attention/tests/test_concern_contest.py -q  -> 504 passed
PYTHONPATH=<worktree> .venv/bin/python -m pytest services/orion-mind/tests -q  -> 473 passed
  (test_prime_loop.py::test_the_market_prices_prime_at_its_ceiling_not_a_whole_window failed on origin/main and here:
   appetite.py reads wh_q and the test fake lacked it, issue #4900. Fixed here with the same one-line change as
   PR #4859: wh_q=None on the fake, which means "no measurement", so the cost stays unpriced as the test expects.)
New tests run against origin/main's slots.py (git archive snapshot): the 4 contest tests fail, as they should;
the converse tests (closed project, chat promise, standing-line negatives) pass on both.
```

## Evals run

```text
PYTHONPATH=<tree> .venv/bin/python orion/prime/evals/run_concern_contest_replay.py
  -> byte-identical output on origin/main and the branch (md5 d0af2d34...). Its fixture has no project concern,
     so it cannot show this rule: issue #4903. The forward simulation above is the behavior check.
```

## Docker/build/smoke checks

```text
None: pure Python change, no dependency, config or compose change.
```

## Review findings fixed

- Finding (material): Prime's frame line for a quiet project said "can be displaced" and "never takes its slot" in one line.
  - Fix: `standing_lines` builds standings from the protected entries; the line now reads "never displaced: my live project; ...".
  - Evidence: test_a_waiting_letter_thread_does_not_displace_a_quiet_live_project asserts "can be displaced" is absent.
- Finding (minor): the appended note said "a waiting concern never takes its slot", false for chat promises.
  - Fix: removed with the fix above; the PROJECT_KEPT text names the chat-promise exception.
- Finding (minor): the line was keyed on (waiting concern, project), so a new top waiter each tick added a new line.
  - Fix: keyed on the project id only.
  - Evidence: test_a_new_top_waiting_concern_does_not_repeat_the_project_line.
- Finding (minor): no test for one displacement plus one blocked attempt in the same tick.
  - Fix: test_one_tick_can_take_another_slot_and_still_keep_the_project.
- Finding (minor): no negative tests for the standing line.
  - Fix: test_the_standing_line_marks_only_a_live_project (settled, lapsed, taken on, not a project).
- Finding (minor): the replay eval does not cover the rule.
  - Fix: ticketed as issue #4903.
- Orion's review (round 1):
  - No structured trace that the rule fired: `ContestReport.kept` added and logged as `kept=<project><<waiting>` in `prime_concern_contest`.
  - The outcome line had no time and said "waits for a slot" though the waiting list can overflow: stamped `HH:MM UTC` and says what happens.
  - PR #4851's waiting line was once per promise, so 8 waiting promises could take 8 of 10 recent-outcome lines: keyed on the project now (test_many_waiting_never_carried_promises_write_one_project_line).
  - No test of protection then fade: test_a_protected_project_still_fades_and_the_waiting_concern_then_gets_its_slot (runs `observe`).
  - Ticketed: project clock renewal (issue #4912), event_ref in the concern record (issue #4910), a cap on protected projects (issue #4913, needs Juniper), live proof (issue #4911).
- Orion's review (round 2):
  - The "only a chat promise or its act closing ends it" wording left out the 24 h fade: both texts now name it.
  - `kept=` logged on every 15 s tick while blocked (about 5,700 lines a day): logged only when the kept pairs change (test_the_runtime_logs_a_kept_project_once_while_the_contest_stays_blocked).
  - `_seat` keeps a waiting concern's evidence clock, and a project with a step closed today is not re-minted after a fade: recorded on issue #4912, not changed here (resetting the clock at seating changes the waiting-life design).
- Finding (nit, accepted): the chat-promise test passes on old and new code. It is a converse guard that the rule stays, not a regression test.

## Restart required

```bash
scripts/safe_docker_build.sh orion-mind up -d --build   # after merge, from the clean primary main checkout
```

## Risks / concerns

- Severity: low
- Concern: a waiting letter or curiosity thread now waits longer when the project is the weakest quiet slot. It can expire on the waiting list (its own 24 h life).
- Mitigation: that is Juniper's decision; the outcome line records it.
- The outcome line is keyed on lines in recent outcomes (10 kept). After it ages out, it can be written again for the same project. Same accepted pattern as PR #4851.
- Live path UNVERIFIED until orion-mind is redeployed and a waiting non-promise meets a quiet live project.
- Issues opened: issue #4900, issue #4903, issue #4910, issue #4911, issue #4912, issue #4913. Issues closed: issue #4864.

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/4904

🤖 Generated with [Claude Code](https://claude.com/claude-code)
