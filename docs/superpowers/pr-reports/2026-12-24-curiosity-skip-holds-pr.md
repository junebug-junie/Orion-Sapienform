# fix(curiosity): a skipped hold no longer hides the ones behind it

## Why this exists

When Juniper types "reflect on yourself" in chat and Orion has used up the day's self-inquiry runs, Hub starts the run even if Orion is tired or strained. The phrase may skip two holds, the pause between runs and the daily limit. Hub looked for the first hold, found the daily limit, dropped it, and never looked at the rest. Orion Prime is about to get the same right to start a run, so it would have inherited the fault.

## The broader arc

The design "Prime's one logged gate, and an email to Juniper as Prime acts" (`docs/superpowers/specs/2026-12-23-prime-gate-and-email-design.md`, section "Orion's body still decides"). It lets Prime act on a thought now, and keeps Orion's body in charge of whether a run may start. This is the curiosity half of it, without the wiring.

## What came before

- PR #5836 is that design. This builds the one part it says the chat phrase needs too.
- PR #2986 gave the chat phrase its narrow right: skip the pause and the daily limit, and nothing else. This makes the code do that.
- PR #2735 let Orion queue one question for the next curiosity run. A question carried by its own run uses the same table and leaves that waiting question alone.

## Related tickets

This closes no ticket. I found none for the fault; it is recorded in the design. One open ticket is close: more of Orion's acts should name the act that caused them, issue #5590. A carried question keeps the id of the Prime thought it came from, so that link is there when the wiring arrives.

## What this changes

- **The chat phrase obeys Orion's body.** At the daily limit it is still held by the time window, tiredness and arousal.
- **The phrase may also skip "in conversation".** Orion counts as in conversation for 45 minutes after a turn with Juniper, and self-inquiry waits for Orion to be idle. Typing the phrase is such a turn, so without this the phrase would almost never work. Juniper decided it on 2026-12-24. The scheduled self-inquiry still waits for idle.
- **Typing the phrase again does not start a second run** while the first self-inquiry run is waiting or running. The phrase skips the pause and the daily limit, and Hub's own lock ended as soon as the run was accepted.
- **Hub can start a run for one given question.** The caller learns whether it started, with the run id, or which hold stopped it.
- **Orion reads true words about it.** The kickoff, the curiosity tool and the atlas page say the run was asked for this question, not that the question was queued.

## What this does not do

- **Nothing calls the new part yet.** No Hub route offers it, and Prime cannot reach it. The second pull request of the Prime gate design, the curiosity "now" run, adds the caller. The gate and the email come before that.
- It does not change the operator's run-now buttons, on any line that has one.
- It does not count Prime's own daily limit. That belongs to the gate.
- It does not change the reply Juniper sees in chat. That text lists heat, strain, rest, the time window and a running turn, which is what can still hold the phrase.
- **UNVERIFIED on the running system.** Nothing here is deployed.

## Summary

- `scheduling_block_reason(gate, ignore=...)` leaves the ignored holds out before the check and returns the first one left. `disabled` can never be ignored.
- All three lines (investigate, self-inquiry, self-sense eval) use it. The chat phrase ignores `cooldown`, `daily_cap` and `arousal_engaged`; the operator's `force` ignores what it did before.
- `tick(carry=CarriedQuestion(...), skip=...)` starts one investigate run for one question and returns `CarriedRunResult`: `started`, `unconfirmed` or `held`.
- `skip` accepts only `cooldown` and `daily_cap`. A resting host, the backlog, the energy hold, the window, tiredness and arousal still hold the run.
- The carried question is written as `taken` by its run, so it never enters the one waiting slot.

## Outcome moved

At the daily limit, the chat phrase was held by 0 of the 4 holds the tests put behind it. Now the 3 it should obey hold it: the time window, tiredness and strain.

## Current architecture

`tick_self_inquiry` asked for the first hold and, when that one was in `force_reasons`, went on. `daily_cap` is checked first, so nothing behind it was seen. `tick` had only `force`, which also passes a resting model host, the backlog and the energy hold. A run took its question only from the one waiting slot.

Callers of `force`, all checked:

| Caller | Call | After this |
|---|---|---|
| `curiosity_routes.py`, run now | `tick(force=True)` | same |
| `curiosity_routes.py`, self-inquiry run now | `tick_self_inquiry(force=True)` | same |
| `curiosity_self_inquiry_request.py`, chat phrase | `tick_self_inquiry(force=True, force_reasons=CHAT_FORCE_REASONS)` | fixed |
| self-sense eval | `tick_self_sense_eval(force=...)`, no caller passes it | same |

## Architecture touched

Hub's curiosity loop and the focus store (`orion/curiosity/focus.py`). No change in orion-mind, `orion/prime` or cortex-orch.

How a carried question behaves:

- The same question from the same thought is asked by one run. A second ask answers `question_already_asked` with the first run's id.
- If the run never left Hub, the question, the daily slot, the cooldown and every offer it had claimed are given back.
- If the run was sent and no receipt came back, the answer is `unconfirmed`. Asking again never starts a second run. After ten minutes, if orion-durable-runs has no such run, asking again starts it.
- The regular curiosity tick clears such a question by itself, so it does not read as asked for good.
- If the question cannot be recorded, the run does not start (`question_not_recorded`).

## Files changed

- `services/orion-hub/scripts/curiosity_investigation.py`: the check, the three lines, `tick(carry=...)`
- `orion/curiosity/focus.py`: carry, release and lost-kickoff SQL, and the words Orion reads
- `services/orion-hub/scripts/curiosity_introspect_listener.py`, `services/orion-hub/scripts/curiosity_routes.py`, `services/orion-hub/templates/curiosity_atlas.html`: say "asked", not "queued"
- `services/orion-hub/scripts/curiosity_self_inquiry_request.py`: reads the chat phrase's holds from beside the check
- `orion/regulation/arousal_view.py`, `services/orion-hub/tests/test_regulation_must_not_readers.py`: the arousal rule names its exception, and a test pins it
- `orion/schemas/curiosity_self_inquiry_request.py`, `orion/bus/channels.yaml`: description text only
- `services/orion-hub/README.md`: who may skip which hold
- `orion/curiosity/tests/focus_fixtures.py`, `orion/curiosity/tests/test_focus_lifecycle.py`, `services/orion-hub/tests/test_curiosity_carried_question.py`: tests

## Schema / bus / API changes

- Added: `carried` and `asked_at` on the focus record in the atlas API; `asked_at` on a focus item in Orion's curiosity tool
- Removed: none
- Renamed: none
- Behavior changed: `expires_at` is null for a carried question, and `queued_at` is null when it never waited
- Compatibility notes: no migration. No channel, schema field or registry entry changes; one channel description and one schema docstring are reworded. `tick()` without `carry` returns what it did before.

## Env/config changes

None.

## Tests run

```text
Hub's full tests folder, from the repo root, no DATABASE_URL (final code):
  7018 passed, 423 skipped, 1 failed
  The failure is test_energy_bill_routes.py::test_pdf_fills_fields_and_saves_nothing. The local venv lacks a PDF
  package (ModuleNotFoundError). It fails the same way on the base commit.
services/orion-hub/tests/test_curiosity_carried_question.py: 50 passed
orion/curiosity/tests/test_focus_lifecycle.py, on a throwaway Postgres 16: 104 passed
orion/curiosity/tests, no database: 546 passed, 37 skipped
tests/test_no_personal_terms.py, tests/test_agents_wiki.py: 21 passed
check_settings_defaults orion-hub, check_integration_seam, check_env_template_parity, git diff --check: OK
```

On the base commit the new Hub file gives 43 failed, 6 passed (two new names stood in, so it can load). The chat phrase tests at the daily limit fail there because of the fault. The carried-run tests fail there because the function does not exist. The ones that pass cover behavior that must not change.

36 deliberate breaks, one rule each: every one turned at least one test red.

## Evals run

```text
services/orion-hub/evals/run_curiosity_focus_eval.py: PASS
```

## Docker/build/smoke checks

Not run. No dependency, Dockerfile or compose change.

## Review findings fixed

Two review rounds by a subagent.

- Finding: a kickoff lost on the way locked its question for good.
  - Fix: after ten minutes, a question whose run was never registered is freed.
  - Evidence: `test_a_kickoff_lost_on_the_way_frees_its_question_and_a_registered_one_never_does` (fake and Postgres)
- Finding: an error before sending locked the question and spent the slot.
  - Fix: the hand-over is marked right before the bus call; before it, everything is given back.
  - Evidence: `test_a_kickoff_that_never_left_hub_is_held_and_gives_everything_back`
- Finding: an error after the turn hid the run id from the caller.
  - Fix: the caller gets `started` with the id; the error is logged.
  - Evidence: `test_an_error_after_the_turn_still_tells_the_caller_the_run_id`
- Finding: an unsent run kept other offers it had claimed, and a refund could take a slot that was never counted.
  - Fix: every claim is released, and the refund takes back only what was counted.
  - Evidence: `test_an_unsent_run_gives_back_what_it_claimed_and_never_more_than_it_counted`
- Finding: with durable admission off, a stop during the kickoff could allow a second run.
  - Fix: once cortex may have the run, nothing is given back.
  - Evidence: `test_a_stop_while_cortex_may_have_it_never_allows_a_second_run`
- Finding: bad references were reported as a database fault, and some text called a carried question "queued".
  - Fix: references are checked when the question is made; the wording is its own.
  - Evidence: `test_hub_does_not_call_it_queued_or_expiring` and the lifecycle tests
- Finding: the chat phrase would almost always be held as "in conversation".
  - Fix: Juniper decided the phrase may skip that hold.
  - Evidence: `test_being_in_conversation_holds_the_schedule_but_not_the_chat_phrase`

## Restart required

Only Hub needs the change. But a `git pull` on the primary checkout also rebuilds and restarts orion-cortex-orch, orion-durable-runs, orion-thought and orion-mind, because they share files with it (`rebuild_services_from_git_diff.sh --list-only`), plus anything else merged by then. It needs Juniper's yes. Restarting Hub cuts off any chat reply in flight. The pull is the normal way; this is Hub alone, once main is pulled:

```bash
ORION_DEPLOY_ASK="orion-hub: restart, chat and Hub pages stop for the restart" scripts/safe_docker_build.sh orion-hub up -d --build
```

No migration. Hub goes before the later orion-mind change that calls this.

## Orion's round 3

- The clean-up log names the question, its lost run, when it was sent, who freed it and the count.
- The duplicate guard for the phrase ignores a run that orion-durable-runs has not touched for 3 hours. On a throwaway Postgres: last touched 2.6 hours ago holds it, 3.1 hours ago does not.
- Tests after this change: `orion/curiosity` 616 passed on Postgres, the four Hub curiosity files 286 passed.

## Risks / concerns

- Severity: low
- Concern: nobody is told when "reflect on yourself" is refused. The chat reply is a fixed text that lists what can hold it, sent before Hub decides. The reason is only in Hub's log.
- Mitigation: the text does not name a cause, so it is not wrong. Reporting the real answer back is a later change. The log line names the reason, and for `already_running` the open run's id. The log starts empty when Hub is rebuilt (Orion's round 3).

- Severity: low
- Concern: a run that durable-runs keeps taking up but can never close (its end can not be written) still holds the phrase, for at most 24 hours.
- Mitigation: a run that durable-runs has not touched for 3 hours no longer holds it. A turn ends within 8840 seconds. No open row was older than 2 hours on 2026-12-24 13:47Z.

- Severity: low
- Concern: a question from the waiting slot whose run got lost is not cleared by this change. It reads `failed` after 48 hours, as before. 0 live rows are in that state (Orion's count, 2026-12-24).
- Mitigation: `STALE_SQL` closes it.

- Severity: low
- Concern: "carried" is read from two saved times (`expires_at` not later than `offered_at`), not from a column of its own.
- Mitigation: no other path writes that shape, and 0 of the live rows have it (2026-12-24).

- Severity: low
- Concern: with durable admission off, a kickoff lost after sending leaves its question locked. Admission is on today.
- Mitigation: the caller is told `question_already_asked` with the run id.

- Severity: low
- Concern: when cortex is off, `tick(carry=...)` waits for the whole turn before it answers. Cortex kickoff is on today.
- Mitigation: the change that adds the caller must not block on it.

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/5872

🤖 Generated with [Claude Code](https://claude.com/claude-code)
