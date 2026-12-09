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
2. When all 3 places are full, a chat promise moves a promise Hub can never carry back to the waiting list (the one with the oldest evidence). That promise is not closed: it keeps its 72 h life, and Orion's own next run may still keep it. Before, the chat promise would have pushed out the weakest non-promise, which today is Orion's own project ("What Did Orion See?").
3. Waiting chat promises open before other waiting promises.
4. One contest pass can no longer open more than 4 turn promises in 24 hours (an older gap the review found).

Read-only dry run against live Redis state: the old code seats nothing. The new code seats the chat promise 308dee41f68ce2b6, moves curiosity promise 3859e80b792dd7af back to waiting, and keeps the project concern. A 72 h forward simulation (no new events, no thoughts) seats the second chat promise da814389f95a7973 at 12-09 ~16:34Z, after 308dee41's 24 h turn-slot hold ends; curiosity promise 6525676a seats at +24 h; 9 concerns were waiting at the start; 2 more were moved in. 8 run out their own life inside the window: 6 of the original 9 and both moved promises. The list never passed 9, under its cap of 10.

## What this does not do

- It does not change the rules for curiosity, consult, letter or game promises. They still wait behind any turn promise.
- It does not raise the one-turn-promise limit or the 4-a-day limit (the question Juniper was asked in issue #3777 is still hers).
- It does not decide whether Prime then takes the chat promise on. That is still Prime's choice.
- Not verified on the running system: needs a deploy of orion-mind.

## Summary

- `orion/prime/state.py`: `CARRIED_PROMISE_WHO` and `promise_never_carried()`.
- `orion/prime/handback.py`: `thread_refusal(for_who=...)`; for a chat promise, never-carried promises do not count against `TURN_CONCERNS_MAX_OPEN`.
- `orion/prime/slots.py`: `seat_promise` moves a never-carried promise back to waiting (not closed) before it would push out a non-promise. A done concern still goes first; a promise with a question in flight is never moved. Candidates come from the contest's own `entry()` protections. `run_contest` seats waiting chat promises first and reports `moved` apart from `displaced`.
- `orion/prime/state.py`: `WHO_WORDS`, `promise_concern_who` and `concern_turn_who` moved here from handback.py (re-exported), so the slot rule reads who exactly like the take-on.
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
PYTHONPATH=<wt> .venv/bin/python -m pytest orion/prime -q            -> 447 passed
(cd services/orion-mind) pytest tests -q                              -> 472 passed
```

## Evals run

```text
.venv/bin/python orion/prime/evals/run_concern_contest_replay.py -> all checks PASS (fidelity, threads_held, promise_3656,
  no_promise_lost, no_churn, never_a_promise, notes). On the live 11-17..11-24 replay, the 11-23 chat promise 1a25cb9a
  (one of the six from issue #3777's original evidence) now opens at once, taking the slot of never-carried curiosity
  promise ba9b129bcdd06506, which moves back to waiting and is never closed. The replay records the move itself; the
  check chat_promise_3777 fails when the move is disabled (then the step displaces non-promise ff478f08325a6d4e).
run_concern_evidence_clock_replay.py -> all checks PASS.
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
- Finding (Orion Q1): closing a curiosity promise throws away an intent Orion's own run can still keep.
  - Fix: move it back to waiting instead of closing it.
  - Evidence: `test_live_12_08_the_chat_promise_takes_a_dead_promises_slot_in_the_hand_back`; replay check `chat_promise_3777`.
- Finding (Orion Q7, Q8): a second victim rule and a second reader of "who".
  - Fix: candidates from `entry()`; one `concern_turn_who` in state.py; a test pins `promise_never_carried` to `take_on_refusal` across every kind.
  - Evidence: `test_never_carried_reads_who_exactly_like_the_take_on` (14 cases).
- Finding (Orion Q5, Q10): the replay's `never_a_promise` check and the evidence-clock replay.
  - Fix: `never_a_promise` strict again; new `chat_promise_3777` check; evidence-clock replay passes `for_who`.
  - Evidence: all checks PASS.
- Finding (older, not caused here): one contest pass could open more than 4 turn promises a day.
  - Fix: the bound counts promises seated earlier in the same pass.
  - Evidence: `test_one_runtime_contest_pass_cannot_open_more_than_four_promises_a_day`.

- Finding (Orion, round 3, Q1): a move on a full waiting list could push a non-promise off it, and that drop writes only an outcome line, which does not wake Prime. A second path did the same: a chat promise that was itself waiting was seated after the moved promise joined the list, so the list hit 11 for a moment.
  - Fix: no move when the other waiters already fill the list (any kind). The old intake rule runs instead; its close writes a record and a note that wakes Prime. The move now seats the chat promise first, then queues the moved one.
  - Evidence: `test_a_chat_promise_never_moves_a_promise_onto_a_full_waiting_list` (4 cases) and `test_a_chat_promise_moves_when_the_waiting_list_has_one_free_place`. The second test failed on the old order (one waiter dropped) before the fix.
- Finding (Orion, round 3, Q2): no runtime test made `moved` non-empty, so the log line never ran in a test.
  - Fix: `test_the_runtime_contest_moves_a_dead_promise_back_to_waiting_and_logs_it` (services/orion-mind): 3 slots full, one move, no close, and the `moved=` log line checked.
- Finding (Orion, round 3, Q3b): the move and the waiting-list order read the raw `turn_who` field, while the take-on reads `concern_turn_who` (the field, else the text).
  - Fix: every reader now uses `concern_turn_who`: the move, the order, the runtime bound and the replay bound.
  - Evidence: `test_a_chat_promise_saved_before_the_turn_who_field_still_moves_and_goes_first`.
- Q3a (a graded promise pushed out writes no record): no change. A concern is graded only after `close_concern` wrote its record (settled or lapsed, orion/prime/acts.py), so the census already has its one close. The push-out still writes a note that wakes Prime. That intake rule is older than this PR.

## Restart required

```bash
# After merge, from the clean primary main checkout (ask Juniper first):
scripts/safe_docker_build.sh orion-mind up -d --build
```

## Risks / concerns

- Severity: low
- Concern: a chat promise now moves a curiosity-run promise out of its seat. It is not closed, but it waits behind chat promises and may run out its 72 h life there.
- Mitigation: only chat_juniper promises do this; it keeps its life; a promise with a question in flight is never moved; Prime is told in its next frame.
- Concern: Orion's chat promise 308dee41 lapses about 2026-12-11 15:37Z, and da814389 about 4 h later. If the deploy lands after that, this fix saves nothing for them. Live proof then comes from the next fresh chat promise after deploy.
- Concern: a move adds to the waiting list. A move never happens when the list is full and holds only promises, so it never pushes a promise off the list.
- Concern (older, not caused here): a non-chat promise can push Orion's active project concern out (issue #4777, needs Juniper).
- Concern: a promise saved before PR #3785 has no `turn_who` and still blocks. Such promises expire within 72 h, so none are live (all 12 live promise concerns carry `turn_who`).
- Issues opened: issue #4777 (project concern pushed out by a promise). Issues closed: issue #3777 (on merge).

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/4770

🤖 Generated with [Claude Code](https://claude.com/claude-code)
