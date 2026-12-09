## Why this exists

Orion promised Juniper something in chat, and Prime could never act on it. On 2026-12-08 at 15:37Z, Orion said "I'm going to build it." (turn 74e983da). Prime keeps at most one promise from a turn at a time. Two promises from curiosity runs held that place. Prime can never carry a curiosity-run promise, because it has no chat thread to answer in. So the chat promise waited 9th of 9 in Prime's waiting list, behind promises that will never move.

## The broader arc

Living Prime and the intention ledger: Prime holds a few concerns, takes some on, and carries Orion's promises back to Juniper (design 2026-11-11 D2; concern contest design 2026-11-17, docs/superpowers/specs/2026-11-17-prime-concerns-decided-by-attention-design.md).

## What came before

- PR #3785 added `turn_who` to each promise concern, so Prime knows which kind of turn made the promise.
- The concern contest (issue #3574 patch 2, issue #3656) made a new promise wait instead of being lost. This PR fixes what it waits behind.
- The take-on refusal (issue #3772) already refuses curiosity, consult, letter and game promises. This PR uses the same rule for the slot.

## Related tickets

- issue #3777: a new promise can wait a day or more behind the hand-back's one-promise limit; the live 12-08 comment shows a chat promise to Juniper stuck behind promises that can never be carried. Fixes #3777.

## What this changes

A promise Orion makes to Juniper in chat is no longer held back by a promise that Prime can never carry.

1. The one-turn-promise limit now ignores such promises when the new promise is from a chat with Juniper.
2. When all 3 places are full, a chat promise first takes the place of the weakest promise that can never be carried. Before, it pushed out the weakest non-promise, which today is Orion's own project ("What Did Orion See?").
3. Waiting chat promises open before other waiting promises.
4. One contest pass can no longer open more than 4 turn promises in 24 hours (an older gap the review found).

Read-only dry run against live Redis state at 2026-12-08 23:56Z: the old code seats nothing. The new code seats the chat promise 308dee41f68ce2b6, closes curiosity promise 3859e80b792dd7af as displaced, and keeps the project concern.

## What this does not do

- It does not change the rules for curiosity, consult, letter or game promises. They still wait behind any turn promise.
- It does not raise the one-turn-promise limit or the 4-a-day limit (the question Juniper was asked in issue #3777 is still hers).
- It does not decide whether Prime then takes the chat promise on. That is still Prime's choice.
- Not verified on the running system: needs a deploy of orion-mind.

## Summary

- `orion/prime/state.py`: `CARRIED_PROMISE_WHO` and `promise_never_carried()`.
- `orion/prime/handback.py`: `thread_refusal(for_who=...)`; for a chat promise, never-carried promises do not count against `TURN_CONCERNS_MAX_OPEN`.
- `orion/prime/slots.py`: `seat_promise` takes a never-carried promise's place first (a done concern still goes before it; a promise with a question in flight goes last). `run_contest` seats waiting chat promises first.
- `services/orion-mind/app/prime_loop.py`: the contest's bound passes `turn_who` and counts promises seated earlier in the same pass toward the 4-a-day cap.
- `orion/prime/evals/run_concern_contest_replay.py`: the replay's bound passes `turn_who`.

## Outcome moved

Failure mode: a chat promise to Juniper sat behind promises that can never be carried, until it expired at 72 h.

## Current architecture

Prime (orion-mind) holds 3 concern places. A promise from a turn becomes a concern `turn:<corr>`. The hand-back's loop guard allows 1 turn promise held at a time (24 h from its last evidence) and 4 opened a day. A held-back promise waits in `state.waiting` and the contest pass seats it later. Only a chat_juniper promise can be taken on.

## Architecture touched

orion-mind's Prime loop only. No bus, schema, env or DB change.

## Files changed

- `orion/prime/state.py`: the never-carried check.
- `orion/prime/handback.py`: the loop guard reads who made the new promise.
- `orion/prime/slots.py`: seat order and victim choice for chat promises.
- `services/orion-mind/app/prime_loop.py`: passes who; day cap inside one pass.
- `orion/prime/evals/run_concern_contest_replay.py`: passes who.
- `orion/prime/tests/test_prime_handback.py`, `services/orion-mind/tests/test_prime_loop.py`: tests.

## Schema / bus / API changes

- Added: none
- Removed: none
- Renamed: none
- Behavior changed: `thread_refusal` takes an optional `for_who`; default keeps the old rule.
- Compatibility notes: Redis state shape unchanged.

## Env/config changes

- Added keys: none
- Removed keys: none
- Renamed keys: none
- `.env_example` updated: no
- local `.env` synced with `python scripts/sync_local_env_from_example.py`: not needed
- skipped keys requiring operator action: none

## Tests run

```text
PYTHONPATH=<wt> .venv/bin/python -m pytest orion/prime -q            -> 431 passed
(cd services/orion-mind) pytest tests -q                              -> 472 passed
```

## Evals run

```text
.venv/bin/python orion/prime/evals/run_concern_contest_replay.py -> all checks PASS (fidelity, threads_held, promise_3656,
  no_promise_lost, no_churn, never_a_promise, notes). On the live 11-17..11-24 replay, the 11-23 chat promise 1a25cb9a
  (one of the six from issue #3777's original evidence) now opens at once, taking the slot of never-carried curiosity
  promise ba9b129bcdd06506. The check never_a_promise now allows exactly that case (DEAD_PROMISE_INTAKE).
All steps of the CI "prime" job run locally: pass.
.venv/bin/python orion/prime/evals/run_turn_handback_replay.py   -> max_turn_concerns_24h 1 (bounded)
Live read-only dry run (scratch script over orion:prime:state / orion:prime:turns / orion:prime:intentions):
  old: seated [] ; new: seated ['308dee41f68ce2b6'], displaced [('3859e80b792dd7af', '308dee41f68ce2b6')]
```

## Docker/build/smoke checks

```text
Not run: pure Python change in orion-mind; no dependency or compose change.
```

## Review findings fixed

- Finding: the new victim choice could close a dead promise that has a question in flight.
  - Fix: same key as `intake_victim`: in-flight goes last.
  - Evidence: `test_a_chat_promise_spares_a_dead_promise_with_a_question_in_flight`.
- Finding: the dead-promise rule ran before a free (done) concern was considered.
  - Fix: a done concern from `intake_victim` goes first.
  - Evidence: `orion/prime/slots.py` seat_promise.
- Finding: a test comment was false and its assertion weak.
  - Fix: assert the exact seated list and that both dead promises still wait.
  - Evidence: `test_the_waiting_list_opens_a_chat_promise_before_older_dead_promises`.
- Finding: no test drove the runtime's bound, so losing `for_who` there would pass.
  - Fix: `test_the_runtime_contest_seats_a_chat_promise_past_dead_promises`.
  - Evidence: 2 new tests in services/orion-mind/tests/test_prime_loop.py.
- Finding (older, not caused here): one contest pass could open more than 4 turn promises a day.
  - Fix: the bound counts promises seated earlier in the same pass.
  - Evidence: `test_one_runtime_contest_pass_cannot_open_more_than_four_promises_a_day`.

## Restart required

```bash
# After merge, from the clean primary main checkout (ask Juniper first):
scripts/safe_docker_build.sh orion-mind up -d --build
```

## Risks / concerns

- Severity: low
- Concern: a chat promise now closes a curiosity-run promise as "displaced". Before, a promise never pushed out a promise. That promise could never be carried anyway, and Prime is told in its next frame.
- Mitigation: only chat_juniper promises get this; all other kinds keep the old rule.
- Concern: a promise saved before PR #3785 has no `turn_who` and still blocks. Such promises expire within 72 h, so none are live (all 12 live promise concerns carry `turn_who`).
- Issues opened: none. Issues closed: issue #3777 (on merge).

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/4770

🤖 Generated with [Claude Code](https://claude.com/claude-code)
