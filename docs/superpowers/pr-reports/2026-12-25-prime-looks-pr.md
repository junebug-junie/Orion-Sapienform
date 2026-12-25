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

Nothing yet: it ships switched off (`PRIME_LOOK_ENABLED=false`). Once it is on, Prime can choose the move `look`, with a camera (office or walkway), a question and a reason. The newest picture, at most 30 seconds old, goes to Orion's chat model with the question. The answer, or an honest "can not tell", is kept as one experience of the camera and shown first in Prime's next thought, with the time of the picture and an id Prime can cite.

## What this does not do

- It does not turn itself on. A new move changes what Prime reads, so turning it on is Juniper's yes. The attention test that was open when this was designed (`2026-12-h`) is now closed on main.
- It does not name people, move a camera or take a picture on demand.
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

- Added keys: orion-mind `PRIME_LOOK_ENABLED` (false), `PRIME_LOOK_DAILY_LIMIT` (6), `PRIME_LOOK_TIMEOUT_SEC` (90). orion-vision-council `PRIME_LOOK_LLM_ROUTE` (prime). orion-cortex-exec `PRIME_LOOK_COUNCIL_URL`.
- Removed keys: none.
- Renamed keys: none.
- `.env_example` updated: yes, all three.
- local `.env` synced: **no**. The sync writes the primary checkout's files, which this session may not do. The defaults in compose are the same values, so nothing breaks before the sync.
- skipped keys requiring operator action: none.

## Tests run

```text
Run on athena at the head of this branch, with origin/main (f05697fc1c) merged in. That merge had conflicts in six files, all of them two entries added to the same list.
Both entries were kept each time.

pytest orion/prime/tests/test_prime_look.py orion/prime/tests/test_prime_reads.py      130 passed
services/orion-mind:            pytest tests/test_prime_look_loop.py                    36 passed
services/orion-vision-council:  pytest tests                                           182 passed
services/orion-durable-runs:    pytest tests (real Postgres)                          2214 passed, 1 skipped
services/orion-cortex-exec:     pytest tests/test_skill_verbs.py -k prime_look           1 passed
services/orion-cortex-exec:     pytest tests/test_prime_look_trace.py                    1 passed
services/orion-mind:            pytest tests                                            913 passed, 2 failed
    The two failures come from this runner, which switches the bus off. Without that setting their files pass (15 passed).

Breaking the code on purpose: 13 of 13 breaks of the review fixes make a test fail, and so does putting the words back in the trace.
Off means off: the prompt, frame and readings (12319 texts) have the same hash as before this change.

Every workflow whose paths this change touches was run here step by step, on throwaway Postgres and FalkorDB. The static gates and the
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
  27 made-up replies: answered 10, cannot_tell 5, failed 12. All five checks ok.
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

## Restart required

A merge rebuilds 27 services through the import graph (`python scripts/rebuild_affected_services.py --plan --base ORIG_HEAD`), because the schema registry and the act kinds changed. All of that is Juniper's yes. The five that carry the new behavior:

```bash
for s in orion-durable-runs orion-vision-council orion-cortex-exec orion-hub orion-mind; do scripts/safe_docker_build.sh $s up -d --build; done
```

## Risks / concerns

- Severity: medium
- Concern: a busy chat card ends a look. 2 of 8 live questions got no turn within 20 seconds, and a look is not tried again.
- Mitigation: Prime is told it failed and why, and can ask again in a later thought. Waiting longer than 30 seconds would make the pool take the card back from work that borrowed it.

- Severity: medium
- Concern: the picture itself stays in the percept store for up to one hour, as for every closer look. The spec now says so.
- Mitigation: the store deletes it by its own time limit. No lasting copy is made.

- Severity: low
- Concern: `POST /looks/prime` on orion-vision-council has no login, like the debug route beside it, and its port is published. The origin check is in cortex.
- Mitigation: one look at a time, and nothing is stored by the route.

- Severity: low
- Concern: open PR #5924, PR #5908 and PR #5927 touch some of the same lists and `prime_loop.py`. Whichever merges second needs a small merge.
- Mitigation: the logic is in new files, and the shared files have only short hooks.

## PR link

Not opened yet.

🤖 Generated with [Claude Code](https://claude.com/claude-code)
