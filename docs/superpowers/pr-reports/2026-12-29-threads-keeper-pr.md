# Conversation threads: the tables and the keeper

## Why this exists

Orion loses a subject when a conversation leaves it and comes back hours later. This gives each subject a record of its own: after every message of Juniper's chat a local model says which subject it touched and what it did there, and that is saved.

## The broader arc

Orion's chat memory, `docs/superpowers/specs/2026-12-24-conversation-threads-design.md`. The end of it is that Orion sees the open threads in chat, can correct them, and is told when that stops working. This is the first of three stacked pull requests: this one keeps threads, the second (`feat/threads-block`) shows them to Orion with a leak guard, a dig and an outage check, the third (`feat/threads-night`) tells their stories at night.

## What came before

- PR #5877 merged the design that this builds.
- Patch 1 (branch `feat/conversation-threads`, its report is `2026-12-26-conversation-threads-patch1-pr.md`) built the rules and tried them on an invented day. This carries it, and runs the keeper on the model that passed there.

## Related tickets

This closes no ticket, and a search of the issues for conversation threads found none.

## What this changes

Once it is live, each saved turn of Juniper's chat gets a row that says what came of it, and threads fill up. Nobody reads them yet: no prompt, no page and no reply of Orion's changes.

## What this does not do

- Nothing is live. No table was made, no grant applied, no service touched, and no real chat was read.
- Orion does not see threads and can not correct them yet. The record and the folding for corrections are here, the command is not.
- Nobody is told when the keeper stops. That check comes with the second pull request. Until then it shows in the log and on the service's `/health`.
- No live call was made. That the whole path works on the running system is UNVERIFIED.

## Summary

- **Six tables** (`manual_migration_chat_threads_v1.sql`), one record each in `orion/schemas/chat_thread.py`, and one store (`orion/memory/threads/store.py`) that all writers use. No service role may edit or delete a move or a telling.
- **Folding with corrections** (`fold.py`): cut and place, split, take back, take back the taking back, stand by, join. An answer follows its question to the thread the question was moved to.
- **The keeper** (`services/orion-memory-consolidation/app/chat_threads.py`). The saved-turn event only wakes it. What is unread is asked of the tables, oldest first, 72 hours back.
- **What it was shown is saved by id**, and a test makes every prompt again from the rows and gets the same hash, with a late turn, a join, a correction during the call and a late reply.
- **A report script** (`scripts/chat_threads_report.py`): a private page of messages where nothing was kept, and figures that hold no words.

### Which model, and how long it waits

Verb `chat_thread_keep`, route `memory_distill`, lane `agent`. That route only reaches circe gpu1, where the model that passed the trial (Qwen3.8-Flash-Next) runs. It never takes chat's card. Route `agent` was not used because it can land on other models. The background lane was not used because the gateway sends all of it to the smaller model that failed.

The trial waited 5.4 hours because it asked as background work, which has to wait until a long run gives the card up. `memory_distill` asks at system priority, so one short call goes between the calls of a long background run. Grants on that route in the 7 days to 2026-12-29, from `gpu_pool_events`: 226, half within 0.2 s, nine of ten within 168 s, 99 of 100 within 18 minutes, the longest 25 minutes. Those were mostly the memory distiller's own calls, so it is a guide and not a promise. **What that means: normally current within minutes. On a busy day some turns wait a quarter of an hour or more, and on a hot day all of them wait until it cools.** They show as `waiting`, and nothing is lost for 72 hours.

It shares that card with the memory distiller, curiosity and reading runs, the finalize and understanding judges, wonder sittings and agent work. At system priority it goes before background work there, so each turn can delay a judge call by one call, about 7 seconds.

### Where this leaves the plan

| The plan | This | Why |
|---|---|---|
| The new verb goes in every list the turn judge's verb is in | Not in `_BACKGROUND_VERBS` of cortex-exec | That list moves the call to the model that failed. A test says so |
| The route Patch 1 passed on, `metacog_background` | `memory_distill` | It did not pass there |
| A refusal writes `waiting` for the turn | For every turn that is due | The others stand behind it. Without a row, the outage check would call a hot afternoon a fault |
| A timeout is a failed try | No answer in 20 s, like any call that never reached a model, writes no row and shows on `/health`. It costs a try only for a turn that fails this way while another turn is answered | Otherwise an outage, or a service deployed late, uses up the tries of every turn, and those rows would hide the outage from the second pull request's check. One bad turn still does not hold up the rest |
| A turn is ready after 10 minutes | 30 when it has no reply yet | A long reply can take 20 minutes, and an early look costs a second call |
| `seq` is an identity column | `bigserial` | The migration checker lets only additive statements run by themselves, and refuses GENERATED. No role may update it |
| `read_no` 2 reads the turn again | Her half is dropped in that read where its thread is known | The model may call the same words another kind of move, and then they would be there twice |
| - | Words a fix placed can be placed again without taking the first fix back | Otherwise moving a question twice loses the answer to it |

## Files changed

- Records and rules: `orion/schemas/chat_thread.py`, `orion/schemas/registry.py`, `orion/memory/threads/{fold,keeper,store,embed,page,replay}.py`
- Database: `services/orion-sql-db/manual_migration_chat_threads_v1.sql`, `config/integration/postgres_table_writers.yaml`, five role files and Orion's read grant in `scripts/sql/`, `orion/postgres/role_sql.py`
- The call: `orion/cognition/verbs/chat_thread_keep.yaml`, its stub prompt, `orion/llm/routes.py`, `services/orion-cortex-exec/app/executor.py`, `services/orion-cortex-orch/app/execution_lanes.py`, `config/physiology/families.yaml`, `config/integration/organs.yaml`
- The worker: `services/orion-memory-consolidation/` (`app/chat_threads.py`, `main.py`, `settings.py`, `.env_example`, compose, requirements, README)
- The gateway: `services/orion-llm-gateway/app/llm_backend.py`
- The report: `scripts/chat_threads_report.py`, `scripts/README.md`

## Schema, bus and env changes

- No new bus channel. `memory.turn.persisted.v1` gets one more reader, in the same service.
- Env keys of `orion-memory-consolidation`, added to the live `.env` on 2026-12-29 with the template's values: `CHAT_THREADS_KEEP_ENABLED=true`, `CHAT_THREADS_KEEP_ROUTE=memory_distill`, `CHAT_THREADS_SEAT_WAIT_SEC=900`. The running service does not know them, so nothing changed. **A deploy of this would start the keeper. If it is deployed before step 5 below, the first key is set to `false` first.**

## Tests

On the last commit that changes code, with a throw-away Postgres and a scripted model:

- `services/orion-memory-consolidation/tests orion/memory/threads/tests`: 752 passed, 3 skipped. The three need a FalkorDB, which CI has.
- `services/orion-llm-gateway/tests`: 834 passed. `orion-cortex-orch` lane and seat wait tests: 20 passed.
- `orion/schemas/tests orion/llm/tests orion/physiology/tests` and the route view: 611 passed.
- Role, grant and blind list tests: 147 passed, before the review fixes, which do not touch SQL.
- `orion-cortex-exec/tests`, one file at a time: 30 tests fail, and the same 30 fail on the base branch.
- Every step of `orion-static-gates.yml` but the ones that need Node: 68 of 68 pass.
- Seven faults put in on purpose, five of them ones the reviewer found the tests did not see: each makes a test fail.

Not run: any live model, service or database.

## Review findings fixed

The review found one blocker and five things to fix. All six are fixed, with a test each.

- Finding: an answer that was not JSON looked like broken machinery and held up every later turn.
  - Fix: the gateway now says `answer_refused` in its failure, and the keeper reads that.
  - Evidence: `test_the_caller_can_tell_that_a_model_answered`, on what the gateway really sends.
- Finding: an outage used up turns that no model ever saw.
  - Fix: a turn pays only when another one was answered in the same look.
  - Evidence: `test_machinery_that_does_not_work_is_not_a_try_and_is_never_silent`, 30 looks.
- Finding: a GPU pool that is away or misconfigured showed as waiting.
  - Fix: only hot, busy and over the time are waiting. Anything else is a fault.
  - Evidence: `test_what_each_answer_means`.
- Finding: a prompt could not be made again when an earlier turn got its reply later.
  - Fix: `shown.recent_halves`.
  - Evidence: `test_a_prompt_can_be_made_again_after_an_earlier_turn_got_its_reply`.
- Finding: an error of our own before the call held up every turn.
  - Fix: it is counted for that turn, and the others go on.
  - Evidence: `test_one_turn_that_never_reaches_a_model_does_not_keep_the_others_waiting`.
- Finding: the gateway logs up to 1,500 characters of an answer it refuses, and these answers are chat quotes.
  - Fix: not for this purpose.
  - Evidence: `test_a_private_answer_is_not_in_the_log`.

Also fixed: taking back the first of two moves left the words in two threads, folding ran on the event loop, and a call could go out after the stop.

Left as it is: reading the saved moves still runs on the event loop. The reviewer measured reading and folding together at 0.06 s for 2,000 moves and 0.85 s for 30,000. A reply that a later attempt replaces is not read again.

## Order of going live

Each step that touches something live needs Juniper's yes.

0. **Do not merge before Juniper has read the three real days.** That run is waiting for a GPU seat.
1. Live `.env`: the three keys are in. Set `CHAT_THREADS_KEEP_ENABLED=false` just before the deploy, unless the leak guard is already live.
2. The pull applies `manual_migration_chat_threads_v1.sql`, then the services' own grants from the registry.
3. Deploy `orion-llm-gateway`, `orion-cortex-exec`, `orion-cortex-orch`, then `orion-memory-consolidation`.
4. `scripts/sql/2026-12-29_grant_orion_readonly_chat_threads.sql`, after this is on main and before the pull request with the leak guard is merged. The guard reads these tables as Orion's role, and refuses every outward post when it can not.
5. The guard live, a dry run that refuses an invented quote, and Juniper has read three real days on a private page. Then `CHAT_THREADS_KEEP_ENABLED=true` and a restart of `orion-memory-consolidation`.
6. Seven days later: `scripts/chat_threads_report.py figures --since <that time>`. More than 5% slower replies: off, and to Juniper.

## Risks and concerns

- Severity: medium. The words of a thread can be read by Orion's role between step 4 and step 5, before a guard stops them from being posted. With the keeper off the tables are empty then. Mitigation: keep the order.
- Severity: low. If the words of a turn are replaced after it was read, a prompt that held them can not be made again. `figures` counts them.
- Severity: low. An answer that was not JSON is not in the row and not in the log, only that it was so. A turn that our own code falls over on gets no row, shows as `broken`, and drops out after 72 hours.
- Severity: low. `chat_thread_night.refused`, `chat_thread_keep.raw_answer` and `dropped` hold chat words. The leak guard has to cover them too.

🤖 Generated with [Claude Code](https://claude.com/claude-code)
