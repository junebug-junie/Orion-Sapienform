## Why this exists

Orion's main thinking hardly ever uses what the cameras see, and it has no way to ask them anything. From 2026-11-27 to 2026-12-24 Prime (that main thinking, in orion-mind) was offered 788 things the cameras made and used 2. This lets Prime ask one camera one question and get an answer back.

## The broader arc

Orion's parts should work on each other instead of side by side. The design is `docs/superpowers/specs/2026-12-25-prime-looks-design.md`, part of the epic on Orion's lasting presence (issue #5159).

## What came before

- PR #5902 measured which of Orion's parts use each other's work. Sight was the weakest. This is the first build that follows from it.
- The move that lets Prime commission an exploration (issue #5158) showed how a chosen act goes through cortex with an origin check. This uses the same road.

## Related tickets

- Orion gets a presence that lasts between thoughts, in stages: issue #5159. This follows it and does not close it.
- Findings from the explorers reach Prime, and Prime can answer them: issue #5158. This copies its pattern for a move that runs through cortex.

## What this changes

Nothing yet: it ships switched off (`PRIME_LOOK_ENABLED=false` in orion-mind, orion-vision-council and orion-durable-runs; the last two answer 404). Once it is on, Prime can choose the move `look`, with a camera (office or walkway), a question and a reason. The newest picture, at most 30 seconds old, goes to Orion's chat model with the question. The answer, or an honest "can not tell", is kept as one experience of the camera and shown first in Prime's next thought, with the time of the picture and an id Prime can cite.

## What this does not do

- It does not turn itself on. A new move changes what Prime reads, so turning it on is Juniper's yes. The attention test that was open when this was designed (`2026-12-h`) is now closed on main.
- It does not move a camera or take a picture on demand.
- It does not check the answer for names. The model is told not to say who a person is. That is an instruction and not a check, so a name it writes would be stored.
- The doorbell and the laptop save no pictures in this folder, so they can not be asked. The prompt says so.
- Only Prime can ask.

## Summary

- New move `look` with a limit of one a thought, one at a time, 6 in 24 hours, and none while the GPU pool sheds, is full, or does not answer.
- The road: orion-mind, cortex (`skills.perception.prime_look.v1`), orion-vision-council, the chat model, and back. Prime's thought does not wait.
- A real answer becomes one `temporal_self_event` row of the new kind `camera_answer`. No new table and no new bus channel.
- No answer in time is `unknown`. No fresh picture and an empty or unclear reply are failures. Nothing is asked twice, also not after a restart.
- Off, the prompt, the frame and the readings are the same to the byte, and no row, key or message is written.

It also carries the report that shows whether this helps:

- `scripts/report_integration_coverage.py` now prints who uses whose work: offered and used, for each pair of parts. It gives the same nine numbers PR #5902 published. `--by-kind` splits the cameras by kind.
- The side trial PR #5902 proposed is dropped (Juniper, 2026-12-25). Prime's old readings can not be rebuilt: 0 of 41 came back well enough. Counts are in `docs/superpowers/evidence/2026-12-25-prime-reading-rebuild/`.

## Outcome moved

None until it is on. The spec then judges it after two weeks and at least 30 answered looks: how often Prime cites an answer (0.3% today for camera items), how often it differs from what Prime expected, and how often it is "can not tell".

## Current architecture

orion-vision-council already had a closer look: newest office picture, percept store, gateway, chat model. It was used for a debug route and for arrivals in the room. Nothing in Orion's thinking could reach it.

## Architecture touched

- `orion/prime/look.py` has all rules, without I/O. `orion/prime/look_verb.py` has both ends of the cortex verb. `services/orion-mind/app/prime_look_side.py` is the loop's part.
- orion-vision-council: `app/prime_look.py` and `POST /looks/prime`. The one model call is now shared with the older closer look (`ask_gateway` in `app/foveal_probe.py`).
- orion-durable-runs: `POST /prime/look-answer` stores the experience.
- The model route is `prime`, with pool priority `system`. It is not `chat`, which is Juniper's priority.

## Files changed

- `orion/prime/look.py`, `orion/prime/look_verb.py`, `orion/schemas/prime_look.py`: the rules, the verb, the contracts.
- `services/orion-mind/app/prime_look_side.py`: asks, waits, takes in the answer. `prime_loop.py` and `orion/prime/thought.py` have only the hooks.
- `services/orion-vision-council/app/prime_look.py`: the picture and the model.
- `services/orion-durable-runs/app/camera_answers.py`: the row.
- `services/orion-cortex-exec/app/verb_adapters.py`, `app/main.py`: the verb, and a trace without the words.
- `orion/temporal_self/*`, `config/integration/organs.yaml`, `config/rhythm/clocks.yaml`, `orion/sky_trail/*`, `orion/understanding/evidence.py`, `orion/substrate/integration_rung_load.py`: the new kind, where every kind is listed.
- `orion/prime/evals/run_look_eval.py`: the eval.
- Four workflows in `.github/workflows`: paths and steps for the new tests.

## Schema / bus / API changes

- Added: `PrimeLookAskV1`, `PrimeLookResultV1`, `CameraAnswerV1`; the kind `camera_answer` in `TemporalSourceKind`; two HTTP routes; one cortex verb.
- Removed: none.
- Renamed: none.
- Behavior changed: none while it is off.
- Compatibility notes: a reader that does not know `camera_answer` drops that item and keeps the rest. No such row exists while the switch is off, so the order of this deploy does not matter. Before the switch goes on, all readers must run this code.

## Env/config changes

- Added keys: `PRIME_LOOK_ENABLED` (false) in three services: orion-mind, orion-vision-council, orion-durable-runs. orion-mind `PRIME_LOOK_DAILY_LIMIT` (6), `PRIME_LOOK_TIMEOUT_SEC` (90). orion-vision-council `PRIME_LOOK_LLM_ROUTE` (prime). orion-cortex-exec `PRIME_LOOK_COUNCIL_URL`.
- Removed keys: none.
- Renamed keys: none.
- `.env_example` updated: yes, all four.
- local `.env` synced: yes, 2026-12-25. The seven keys were added by name with `scripts/sync_local_env_from_example.py`, with the switch off. Nothing was restarted.
- skipped keys requiring operator action: none.

## Tests run

```text
Run on athena at the head of this branch, with origin/main (919d93ef83) merged in. The first merge of main (f05697fc1c) had conflicts in six files, all of them two entries added to the same list.
Both entries were kept each time.

pytest orion/prime orion/integration orion/temporal_self and the three hold and table tests in tests/   1818 passed
pytest tests/test_post_self_now_gate_changes.py tests/test_choice_sitting_hold.py tests/test_park_stale_tickets.py   61 passed
services/orion-vision-council:  pytest tests                                           184 passed
services/orion-durable-runs:    pytest tests/test_camera_answers.py tests/test_who_uses_whom_postgres.py (real Postgres)   5 passed
services/orion-durable-runs:    pytest tests (real Postgres)                          2214 passed, 3 skipped (no database set for those three)
services/orion-cortex-exec:     pytest tests/test_skill_verbs.py -k prime_look           1 passed
services/orion-cortex-exec:     pytest tests/test_prime_look_trace.py                    1 passed
services/orion-mind:            pytest tests                                            922 passed

Later the same day origin/main (724288dd04) was merged again. One conflict, two entries added to one workflow; both kept. Run again on that merge:
  orion/prime, integration, temporal_self, understanding and the three table tests 2149 passed; orion-mind 923 passed; orion-vision-council 184 passed;
  the cortex-exec look tests passed. The rest is left to the checks on the pull request.
After Orion's first review, with origin/main merged once more (2026-12-25 18:36Z, no conflict): 2150, 924 and 186 passed in the same three groups.
After Orion's second review, with origin/main (97bd4f7d32) merged (no conflict, no code of this branch changed): 2143 passed in orion/prime, integration,
  temporal_self, understanding and two of the table tests; orion-mind 929 passed. The vision council was not run again.
Later on 2026-12-25 origin/main was merged again. It brought two new Prime moves (investigate, request_review) and a new kind (understanding_version) into the same
  lists: 20 files in conflict, both sides kept in each. After it: 2714 passed and 1 count to correct (then 470 passed with it), orion-mind 959, orion-vision-council 186,
  the cortex-exec look and commission tests passed. tests/test_blind_registry.py, red on main before, passes again.
Then origin/main (90b51e0693) was merged, and the four fixes planned after Orion's second and third review were built: orion/prime, integration, temporal_self, self_monitor and
  the table test 2057 passed; orion-mind 961; orion-vision-council 188. Three breaks on purpose (old wait, old horizon, no margin in the council) each fail a new test.
  The new count ran read-only on the live database: 0 camera answers, and 33 stored with 3 not offered when pointed at `office_session` to see that it counts.

An older test in orion-durable-runs (test_lost_heartbeat_mid_turn_...) failed in three full runs of this branch and passed on main. Its cause is the
test's own timing: a 300 ms pause of the process makes it fail on plain main too. It now holds the heartbeats back while the fake clock jumps.

Breaking the code on purpose: 13 of 13 breaks of the first review's fixes make a test fail, and so do 25 of 25 breaks of the second's.
Off means off: the prompt, frame and readings (12319 texts) have the same hash as before this change.

After the second review the static gates and the Prime workflow ran again: all pass. The body economy gate had failed on the joined branch: the evidence
script of the prime-reading check was not listed as a reader. It is listed now.
Before the second review, every workflow whose paths this change touches was run here step by step, on throwaway Postgres and FalkorDB. The static gates and the
workflows for Prime, durable runs, temporal self, understanding, dig, vision council, cortex-exec, self-monitor, self-state, explorer, letters,
held turns and the integration test ran again after the last merge. The others ran on this branch with main at 919d93ef83.
All pass, but for these:
  orion-prediction tests   853 passed, 4 failed. The same 4 fail on plain origin/main here (forecast maths packages).
  orion-prediction evals   3 of 6 fail or stop: causal calibration, heat per watt, cabinet replay (same missing or unpinned packages).
  orion-vision-retina      250 passed, 5 failed (ring_doorbell, aiortc and http_ece are not installed here).
  hub full suite           7098 passed, 1 failed (pypdfium2 missing). With it installed that file passes (19 passed).
Not run here: the two graphify storage tests (they are about the shared graphs), the firmware compile for the Uno, the body-runtime compose
  check, the Hub node:test step, the disk rule payload step, the attachment sandbox step, the durable-runs Gateway install.
```

## Evals run

```text
python orion/prime/evals/run_look_eval.py
  29 made-up replies: answered 11, cannot_tell 6, failed 12. All five checks ok.
python orion/prime/evals/run_look_eval.py --live
  Run once, 2026-12-25 09:45Z, 8 questions about objects in the empty office, real picture, real model, 15 s apart.
  answered 5, cannot tell 1, failed 2. Seconds: fastest 6.2, middle 15.2, slowest 20.8.
  All 6 replies that came had the form that is asked. The "cannot tell" was the question no picture could answer.
  Both failures: the chat card had no room within 20 s. The model was never asked.
```

The live gate first waited for every GPU queue to be empty, which never happened. It now checks the chat card only, the one a look uses.
UNVERIFIED: whether the five answers are right. Nobody has compared them with the picture. The walkway camera was not tried.

## Docker/build/smoke checks

```text
The new code imports in the running images of orion-vision-council, orion-durable-runs, orion-mind and orion-cortex-exec
  (docker run --rm --init --network none, worktree mounted read-only)                                  ok
docker compose config --no-env-resolution for orion-mind, orion-vision-council, orion-cortex-exec      ok, keys present
```

UNVERIFIED: no image was built and nothing was deployed. No look has gone the whole way on the running system.

## Review findings fixed

A review in a subagent found ten things. All are fixed, each with a test. Two of them share one entry below.

- Finding: an answer was lost when the thought that showed it was thrown away (Juniper's turn, or a reply that could not be used).
  - Fix: it counts as read when the thought comes to its end.
  - Evidence: `test_a_thought_that_is_thrown_away_leaves_the_answer_for_the_next`
- Finding: one saved look that could not be read stopped every tick of Prime's loop.
  - Fix: a fault stays inside the looks, a try is counted first, and the stream is saved with the look.
  - Evidence: `test_one_look_that_can_not_be_read_stops_no_tick`, `test_the_camera_list_can_change_while_an_answer_waits_to_be_stored`
- Finding: the answer was also stored in the trace table of cortex runs.
  - Fix: the trace leaves the words out. The act's note names the experience and does not repeat it.
  - Evidence: `services/orion-cortex-exec/tests/test_prime_look_trace.py`
- Finding: a validation error could put the question or answer into a log.
  - Fix: a reason names the field and the kind of error only.
  - Evidence: `test_no_reason_and_no_trace_holds_what_was_asked_or_seen`
- Finding: "From this picture I cannot tell." counted as an answer, and an answer that began with "Error:" was dropped.
  - Fix: the model must start with `ANSWER:` or `CANNOT TELL:`. A reply with neither is a failure.
  - Evidence: `test_only_words_about_the_picture_are_an_answer`
- Finding: an answer stored late could never be cited.
  - Fix: it waits about a minute for one more try before a thought reads it.
  - Evidence: `test_an_answer_that_could_not_be_stored_at_first_waits_for_one_more_try`
- Finding: "can not tell" counted against the camera in the self-monitor.
  - Fix: its act closes without a grade (`void:`).
  - Evidence: `test_only_a_real_answer_is_an_experience_and_only_a_full_answer_produced_something`
- Finding: a badly written look was recorded as a gate refusal.
  - Fix: a mistake in the asking is told and is no gate record.
  - Evidence: `test_a_mistake_in_the_asking_is_no_gate_and_a_full_pool_is`
- Finding: the time of an answer was when the loop got to it.
  - Fix: it is when the answer came.
  - Evidence: `test_the_time_of_the_answer_is_when_it_came_not_when_the_loop_got_to_it`

An independent review of the joined branch found twelve more. All twelve were true and are fixed. The tests are in `services/orion-mind/tests/test_prime_look_loop.py` unless named.

- Finding: the live eval could not see a busy chat card, because it never asked the pool for its leases.
  - Fix: it asks for them.
  - Evidence: `orion/prime/tests/test_prime_look.py::test_the_live_eval_sees_who_is_using_the_chat_card`
- Finding: `camera_answer` was not kept from the "Who am I now?" trial (issue #5679, still open, count paused on 2026-12-24).
  - Fix: it is held with the others, and the reminder that lifts the hold names it.
  - Evidence: `tests/test_choice_sitting_hold.py::test_a_cameras_answer_is_held_from_the_trial_too_and_from_nobody_else`
- Finding: an answer could wake Prime before a thought could be shown it.
  - Fix: the loop is called once, when the answer is stored or has failed to store twice.
  - Evidence: `test_an_answer_calls_the_loop_when_a_thought_can_be_shown_it_and_only_once`
- Finding: storing could hold the loop for 45 seconds.
  - Fix: 4 seconds, and one answer a tick.
  - Evidence: `test_storing_waits_seconds_and_not_the_time_an_order_may_take`
- Finding: both new routes worked while the switch was off.
  - Fix: the same key in both services, and 404 while it is off. An answer that is refused is offered five times at most.
  - Evidence: `test_the_endpoint_is_not_there_while_the_switch_is_off`, `test_nothing_is_taken_while_the_switch_is_off`, `test_an_answer_the_other_side_does_not_take_is_offered_five_times_and_no_more`
- Finding: a name can be stored.
  - Fix: the office is described as "the office in the house". The spec, the READMEs and this report say the rule is an instruction and not a check. No word list.
  - Evidence: `orion/prime/tests/test_prime_look.py::test_no_camera_is_described_by_a_person`
- Finding: a look that was open when the switch went off ended days later with a false time and reason, and its act was opened and closed twice.
  - Fix: it ends when its time ran out, the reason says "restarted, or switched off", and an act past its horizon is left to the ledger, which closed it.
  - Evidence: `test_switched_off_during_a_look_and_on_again_days_later`
- Finding: after a failed save and a restart, the stored experience and what Prime is told could differ.
  - Fix: nothing is told, stored or closed before the end is saved.
  - Evidence: `test_an_end_that_can_not_be_saved_is_not_told_stored_or_closed_until_it_is`, `test_a_try_to_store_that_can_not_be_counted_is_not_made`
- Finding: a picture dated in the future passed as fresh.
  - Fix: pictures more than 3 seconds ahead are skipped, however many there are.
  - Evidence: `services/orion-vision-council/tests/test_prime_look.py::test_a_picture_dated_in_the_future_is_not_now`
- Finding: "ANSWER: I cannot tell from this picture." counted as an answer.
  - Fix: one rule for the marker's own words, and a plainer prompt. Other wordings are a known limit.
  - Evidence: `test_only_words_about_the_picture_are_an_answer`, and two more made-up replies in the eval
- Finding: `camera_answer` was missing from what seeing makes in the who-uses-whom table.
  - Fix: added. No such row existed in the published window, so the nine numbers stay the same.
  - Evidence: `tests/test_report_integration_coverage.py::test_part_membership_is_the_published_one_and_every_member_is_registered`
- Finding: five behaviors had no test.
  - Fix: tests for the listener check, the cancelled task, the renewed concern, and the two act times.
  - Evidence: `test_an_act_the_first_process_could_not_open_is_opened_after_a_restart_at_the_time_it_was_asked` and additions to four older tests

Orion's first review asked ten questions. Four led to a change.

- Finding: an answer that could never be stored still closed its act as "answered".
  - Fix: the act waits for the store. After two failed tries it closes as failed, and the note says the answer was lost and which row is missing.
  - Evidence: `test_the_ledger_says_when_an_answer_was_lost_and_waits_until_it_is_known`
- Finding: answers Prime asked for would move the old camera number (2 of 788).
  - Fix: the who-uses-whose table always prints "nobody asked for" and `camera_answer` apart.
  - Evidence: `tests/test_report_integration_coverage.py::test_what_prime_asked_a_camera_for_never_moves_the_old_number`
- Finding: nothing showed that the look at a room arrival still sends the same request.
  - Fix: a test that pins it. It passes on this branch and on the code of origin/main.
  - Evidence: `services/orion-vision-council/tests/test_foveal_probe.py::test_the_room_arrival_look_asks_exactly_as_the_probe_does`
- Finding: the restart list left out two readers of the now.
  - Fix: orion-thought and orion-prediction are in it.
  - Evidence: the list below

## Restart required

A merge rebuilds 27 services through the import graph (`python scripts/rebuild_affected_services.py --plan --base ORIG_HEAD`), because the schema registry and the act kinds changed. All of that is Juniper's yes. The seven that must run it before the switch goes on: the five with the new behavior, and orion-thought and orion-prediction, which read the now and would drop a `camera_answer` they do not know:

```bash
for s in orion-durable-runs orion-vision-council orion-cortex-exec orion-hub orion-thought orion-prediction orion-mind; do scripts/safe_docker_build.sh $s up -d --build; done
```

How to turn it on later (Juniper's yes):

1. Not while issue #5951 (a token on the routes) is open.
2. All of the above run this code.
3. Set `PRIME_LOOK_ENABLED=true` in orion-durable-runs, then in orion-vision-council.
4. Send an empty POST to `/prime/look-answer` and `/looks/prime`. 404 means the switch is still off. If Juniper chose a token: without it the answer must be 401 or 403, on these two and on `/debug/foveal-probe`; a 422 without a token means the route is open, so stop. With the token, 422 means on and guarded. Nothing is stored either way.
5. Only then set it in orion-mind.
6. Read the first real answers back from `temporal_self_event`, both `payload_json->>'answer'` (the whole answer) and `label` (the cut line other parts see).

Turn it off in the other order. If the "Who am I now?" trial (issue #5679) is still open then, nothing more is needed: `camera_answer` is kept from it.

## Risks / concerns

- Severity: medium
- Concern: a name can be stored. Only the prompt forbids it. This would also happen when a question already holds a name.
- Mitigation: none in code. A test shows where a name would land: in the row's label, in its payload and in what Prime reads, and not in the act ledger. The prompt tells the model to say "a person", and the office is no longer described by who works there.

- Severity: low
- Concern: "ANSWER: it is not clear from this picture" counts as an answer. Only the marker's own words after `ANSWER:` count as "can not tell".
- Mitigation: Prime reads the words themselves. The count of "can not tell" may be too low.

- Severity: medium
- Concern: a busy chat card ends a look. 2 of 8 live questions got no turn within 20 seconds, and a look is not tried again.
- Mitigation: Prime is told it failed and why, and can ask again in a later thought. Waiting longer than 30 seconds would make the pool take the card back from work that borrowed it.

- Severity: medium
- Concern: the picture itself stays in the percept store for up to one hour, as for every closer look. The spec now says so.
- Mitigation: the store deletes it by its own time limit. No lasting copy is made.

- Severity: low
- Concern: `POST /looks/prime` on orion-vision-council has no login, like the debug route beside it, and its port is published. The origin check is in cortex. `POST /prime/look-answer` on orion-durable-runs has none either, and its port is published too: once the switch is on, anyone who reaches it can write a made-up camera answer that Orion would read and could cite.
- Mitigation: both routes answer 404 while the switch is off. The first takes one look at a time and stores nothing. `POST /debug/foveal-probe` beside it already answers questions about the office picture without a login, today. What is new is the walkway camera. A token on one of the two would protect little, so whether they get one is Juniper's decision before the switch (issue #5951). The recommendation is one token on all three routes.

- Severity: medium
- Concern (Orion's second review): an answer stored on a late try (5, 30 or 120 minutes) leaves an act that says `failed:` beside an experience that exists. The first close wins, so nothing corrects it.
- Mitigation: fixed. The act stays open until the answer is stored or the last try failed, and its horizon is 7890 seconds (timeout 90, last try 7200, 600 to spare). With the old 690 the ledger would close it first, as a wrong guess. Prime is still told the answer after two tries. What it costs: the grade of a look whose answer is hard to store comes up to about two hours later.

- Severity: medium
- Concern (Orion's second review): when orion-mind is down, or looks are off, until a look's act is past its horizon, the ledger closes it as `expired` and the self-monitor counts that as a wrong guess (`refuted`). It was only a look nobody waited for.
- Mitigation: mostly fixed. The longer horizon above leaves it only when orion-mind is down, or looks are off, for more than about two hours. A late close from orion-mind can not help then: the ledger closes at the horizon plus 120 seconds, and the first close wins. What is left is accepted and named here. Changing how `expired` is graded would change the self-monitor, and is not part of this.

- Severity: low
- Concern (Orion's second review): nothing checks that `PRIME_LOOK_ENABLED` is the same in the three services. orion-mind on with one of the others off gives failed looks that use up the day's six.
- Mitigation: each case is told to Prime with its reason. The order for turning on puts orion-mind last. See the steps for turning it on.

- Severity: low
- Concern (Orion's second review): no single test holds the chain of time limits (95, 90, 85, 80, 75 and 20 seconds, from orion-mind to the wait for a seat).
- Mitigation: fixed. One test runs the code of all three services in a row and pins 95, 90, 85, 80, 75 and 20 (`test_each_service_stops_waiting_before_the_one_that_waits_for_it`). It uses the defaults; other values in a live `.env` are not checked.

- Severity: low
- Concern (Orion's second review): the who-uses-whose table gives no rate under 200 offers, and the spec judges at 30 answered looks. It does not say how many answers were never offered.
- Mitigation: the counts are printed even without a rate, and the spec now says to judge by the counts. The report also prints how many stored answers were not offered to Prime so far.

- Severity: low
- Concern: open PR #5924, PR #5908 and PR #5927 touch some of the same lists and `prime_loop.py`. Whichever merges second needs a small merge.
- Mitigation: the logic is in new files, and the shared files have only short hooks.

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/5947 (draft)

🤖 Generated with [Claude Code](https://claude.com/claude-code)
