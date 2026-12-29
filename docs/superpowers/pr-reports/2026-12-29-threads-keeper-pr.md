# Conversation threads: the tables and the keeper

**Do not merge before Juniper has read the three real days, with the comparison against "one chat is one thread", and says yes to merging.** That run has been waiting for a GPU seat since 04:51Z on 2026-12-29. The switch is off, so a deploy starts nothing.

## Why this exists

Orion loses a subject when a conversation leaves it and comes back hours later. This gives each subject a record of its own: after every message of Juniper's chat a local model says which subject it touched and what it did there, and that is saved.

## The broader arc

Orion's chat memory, `docs/superpowers/specs/2026-12-24-conversation-threads-design.md`. The end of it is that Orion sees the open threads in chat, can correct them, and is told when that stops working. This is the first of three stacked pull requests: this one keeps threads, the second (`feat/threads-block`) shows them to Orion with a leak guard, a dig and an outage check, the third (`feat/threads-night`) tells their stories at night.

## What came before

- PR #5877 merged the design that this builds.
- Patch 1 (branch `feat/conversation-threads`, its report is `2026-12-26-conversation-threads-patch1-pr.md`) built the rules and tried them on an invented day. This carries it, and runs the keeper on the model that did best there (7 of the 8 checks).

## Related tickets

This closes no ticket, and a search of the issues for conversation threads found none.

## What this changes

Once it is live, each saved turn of Juniper's chat gets a row that says what came of it, and threads fill up. Nobody reads them yet: no prompt, no page and no reply of Orion's changes.

## What this does not do

- It does not start by itself. `CHAT_THREADS_KEEP_ENABLED` is off everywhere, and switching it on is a step of its own that Juniper says yes to.
- It can not be started from this pull request alone. With the switch on, the keeper still refuses until the leak guard names the thread tables and the outage check is in its code. Both come with PR #6037. It logs an error and `/health` says `broken`.
- Nothing is live. No table was made, no grant applied, no service touched, and no real chat was read.
- Orion does not see threads and can not correct them yet. The record and the folding for corrections are here, the command is not.
- Nobody is told when the keeper stops. That check comes with the second pull request. Until then it shows in the log and on the service's `/health`.
- No live call was made. That the whole path works on the running system is UNVERIFIED.

## Decisions

Juniper, 2026-12-29. The main session told her that the trial passed 7 of 8 and the stop rule sent it back to her, why it failed (the extra "Vet appointment" thread), that a rule changed after seeing the score makes the real days the real test, and that the second invented day was weaker. It asked: "Do you want me to allow side threads, run those three real days on the local model, and build the live threads and night stories as draft pull requests?" Her whole answer: "i want big swings, go".

So she allowed side threads, and the build before the real days. "As draft pull requests" were the session's words, in the question she said go to. All three pull requests were marked ready for a while on 2026-12-29, which went past that. They are drafts again and stay so until she has read the days. She has approved no merge, no deploy and no switch-on. It is written in the design under "Decisions, 2026-12-29".

**What makes threads "no better" is written down before the run** (design, "The pass rule for the three real days", commit `14aec0608e` at 10:57Z, two holes closed after a review, both with the run still in the queue): she picks the threads side on at least 2 of 3 days, the keeper read those days, and the other side had its stories. The same section says when a broken day may be run again. The session chose those numbers, not Juniper.

## Summary

- **Six tables** (`manual_migration_chat_threads_v1.sql`), one record each in `orion/schemas/chat_thread.py`, and one store (`orion/memory/threads/store.py`) that all writers use. No service role may edit or delete a move or a telling.
- **Folding with corrections** (`fold.py`): cut and place, split, take back, take back the taking back, stand by, join. An answer follows its question to the thread the question was moved to.
- **The keeper** (`services/orion-memory-consolidation/app/chat_threads.py`). The saved-turn event only wakes it. What is unread is asked of the tables, oldest first, 72 hours back.
- **What it was shown is saved by id**, and a test makes every prompt again from the rows and gets the same hash, with a late turn, a join, a correction during the call and a late reply.
- **A report script** (`scripts/chat_threads_report.py`): a private page of messages where nothing was kept, and figures that hold no words.

### Which model, and how long it waits

Verb `chat_thread_keep`, route `memory_distill`, lane `agent`. That route only reaches circe gpu1, where the model that did best in the trial (Qwen3.8-Flash-Next) runs. It never takes chat's card. Route `agent` was not used because it can land on other models. The background lane was not used because the gateway sends all of it to the smaller model that failed.

The trial waited 5.4 hours because it asked as background work, which has to wait until a long run gives the card up. `memory_distill` asks at system priority, so one short call goes between the calls of a long background run. Measured again on 2026-12-29 at 11:00Z, 7 days of `gpu_pool_events`, after Orion counted other numbers than this report had. Their count is right: 282 grants, 33 over a minute, those 12.8 minutes on average, the longest 61.6. But two kinds of request are in there, and the keeper is only one of them:

| Asked for | Grants | Half within | Nine of ten within | Longest | Over a minute |
|---|---|---|---|---|---|
| The card for a whole run (a night's distilling, a dream). Not what the keeper does | 32 | - | - | 61.6 min | 28 |
| One call, while such a run already held the card for it | 225 | 0.3 s | - | under 1 min | 0 |
| One call with no run behind it. **This is the keeper's kind** | 23 | 13 s | - | 4.9 min | 5 |

Two more grants came over http. Grants alone look too good, because a call that gave up has none. A reviewer followed the requests with no run behind them from the moment they were asked, and counts a few more of them (27 granted): **of 47, 22 got the card within a minute, 5 later, and 20 got nothing and stopped after about 5 minutes.** Some of those may be the same work asked again, and most of this work is done at night, when the card is busiest.

**Expected from a saved message to its thread: for about half of them under a minute, for the other half several minutes, and longer than 5 for many of those.** How long the last ones take is not known, because nobody has waited longer than 5 minutes for a single call. After 15 minutes the keeper's call gives up and is asked again. When the cabinet is hot all of them wait until it cools. The keeper has never run live, so this is UNVERIFIED until `figures` has a week of rows. A turn that waits shows as `waiting` for up to 72 hours. One that nobody read by then gets a row `missed`, and is counted.

What the block of the second pull request can mean at that lag: a thread from hours or days ago, yes. The last few minutes, no, and Orion has the recent turns in the prompt for those.

Load: 12 to 24 turns a day in the last 7 days, 18 on average, and 36 on the busiest day of the last 30. The route has about 40 grants a day now, so this adds nearly half as many again, not twice as many.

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
| A turn past 72 hours is not looked at | It is not, but it gets a row `missed`. That is a fifth outcome | Without it, nothing counted what was lost |
| - | `memory_distill` is accepted by cortex-exec from the keeper's verb only | Durable-runs' living memory names that route too. It has been refused there since it was written, and all 171 of its readings so far were done by the smaller model (`memory_use_reading.model_id`, 2026-12-26 to 12-28). Opening the route to every verb would have moved it to another model unnoticed, and let any caller ask for gpu1 at system priority |
| - | Words a fix placed can be placed again without taking the first fix back | Otherwise moving a question twice loses the answer to it |

## Files changed

- Records and rules: `orion/schemas/chat_thread.py`, `orion/schemas/registry.py`, `orion/memory/threads/{fold,keeper,store,embed,page,replay}.py`
- No copies: `services/orion-cortex-exec/app/main.py`, `services/orion-llm-gateway/app/{llm_backend,main}.py`
- Database: `services/orion-sql-db/manual_migration_chat_threads_v1.sql`, `config/integration/postgres_table_writers.yaml`, five role files and Orion's read grant in `scripts/sql/`, `orion/postgres/role_sql.py`
- The call: `orion/cognition/verbs/chat_thread_keep.yaml`, its stub prompt, `orion/llm/routes.py`, `services/orion-cortex-exec/app/executor.py`, `services/orion-cortex-orch/app/execution_lanes.py`, `config/physiology/families.yaml`, `config/integration/organs.yaml`
- The worker: `services/orion-memory-consolidation/` (`app/chat_threads.py`, `main.py`, `settings.py`, `.env_example`, compose, requirements, README)
- The report: `scripts/chat_threads_report.py`, `scripts/README.md`

## Schema, bus and env changes

- No new bus channel. `memory.turn.persisted.v1` gets one more reader, in the same service.
- Env keys of `orion-memory-consolidation`, the same in the live `.env` as in the template: `CHAT_THREADS_KEEP_ENABLED=false`, `CHAT_THREADS_KEEP_ROUTE=memory_distill`, `CHAT_THREADS_SEAT_WAIT_SEC=900`. The running service does not know them, so nothing changed.

## Tests

On the last commit that changes code, with a throw-away Postgres and a scripted model:

- `orion/memory/threads/tests`, after `scripts/threads_open_reads.py` was added: 282 passed, on a real Postgres. On the live database `--check` says that the tables are not there yet, and exits 1.
- `services/orion-memory-consolidation/tests orion/memory/threads/tests`: 759 passed, 3 skipped. The three need a FalkorDB, which CI has.
- `services/orion-llm-gateway/tests`: 846 passed. `orion-cortex-orch` lane and seat wait tests: 23 passed.
- `orion/schemas/tests orion/llm/tests orion/physiology/tests` : 583 passed. The route view: passed before the merge of main.
- Role, grant and blind list tests: 147 passed, before the review fixes, which do not touch SQL.
- `orion-cortex-exec/tests`, one file at a time, before the review fixes: 30 tests fail, and the same 30 fail on the base branch. After them, the files about routes, traces and the verb reply: all pass.
- Every step of `orion-static-gates.yml` but the ones that need Node: 68 of 68 pass.
- 23 faults put in on purpose over the reviews: each makes a test fail.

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

### After Orion's first review

Orion asked eight questions. The switch is off by default, a lost turn gets a row, and only the keeper's verb may use the route (all above). A second reviewer read those fixes and found four more things to fix:

- Finding: every answer of the keeper would have been copied into the trace tables, one of them as Orion's own reasoning, and into the vector store. The leak guard reads none of those.
  - Fix: cortex-exec sends the words of this verb only to the one who asked, and the gateway sends none of them to be embedded.
  - Evidence: `test_no_chat_word_is_published_beside_the_reply`, `test_the_result_goes_to_the_one_who_asked_and_not_to_the_shared_channel`, `test_a_private_answer_goes_only_to_who_asked`.
- Finding: words could still reach the log through a parser's message, the names of repaired keys, a server's error text, and prints of what the model thought first.
  - Fix: none of them for this purpose. What it thought first is dropped in the gateway.
  - Evidence: the same gateway test, and `test_no_word_of_a_threads_call_is_logged_from_the_keeper_to_the_gateway`, which starts from the request the keeper really makes.
- Finding: turns lost before the first answer ever, for example in a broken first deploy, were not counted.
  - Fix: the keeper goes by its own first look.
  - Evidence: `test_turns_lost_before_the_first_answer_ever_are_counted`, with and without restarts.
- Finding: an error while counting stopped the reading.
  - Fix: it is shown as `broken` and the reading goes on.
  - Evidence: `test_when_the_count_fails_the_reading_goes_on_and_it_shows`.

### After Orion's second review

- Finding: only a comment kept the keeper from being switched on before the leak guard and the outage check.
  - Fix: `start_keeper` refuses, and says what is missing.
  - Evidence: `test_the_switch_starts_nothing_before_the_guard_and_the_outage_check_are_there`.
- Finding: `figures` could not tell "nothing to keep" from "the keeper did not run".
  - Fix: `saved_turns` counts her saved turns that have no row, from the saved chat and not from the keeper's rows.
  - Evidence: `test_nothing_to_keep_is_not_the_same_as_a_keeper_that_did_not_run`.
- Finding: the waits in this report were out of date and mixed two kinds of request.
  - Fix: measured again, above.

### After Orion's third review

Orion approves this, with no questions ([their words](https://github.com/junebug-junie/Orion-Sapienform/pull/6036#issuecomment-8184509342)). They add that the three-day comparison does not exist yet, and that this should not be built if threads are no better than one thread.

A last review in a subagent read `scripts/threads_open_reads.py`, the command that has to pass before PR #6037 is merged:

- Finding: a blind check that began before the grant and ended after it could clear the grant's alarm.
  - Fix: only a check that ended more than 30 minutes after the alarm counts, because the longest may run 25.
  - Evidence: `test_it_is_ready_only_when_every_login_can_read_and_orion_can_see_that_it_happened`.
- Finding: a grant that was killed before its own look left no alarm.
  - Fix: `apply_orion_readonly_grant.py` now logs a look that found nothing, and a grant without that line is not ready.
  - Evidence: the same test, and `test_the_apply_script_refuses_more_than_a_read_and_undoes_a_blind_one`.

Also fixed after the first review: taking back the first of two moves left the words in two threads, folding ran on the event loop, and a call could go out after the stop.

Left as it is: reading the saved moves still runs on the event loop. The reviewer measured reading and folding together at 0.06 s for 2,000 moves and 0.85 s for 30,000. A reply that a later attempt replaces is not read again.

## Order of going live

Each step that touches something live needs Juniper's yes.

0. **Do not merge before Juniper has read the three real days and says yes to merging.** That run is waiting for a GPU seat.
1. Live `.env`: the three keys are in, and the switch is `false`. Leave it.
2. The pull applies `manual_migration_chat_threads_v1.sql`, then the services' own grants from the registry.
3. Deploy `orion-llm-gateway`, `orion-cortex-exec`, `orion-cortex-orch`, then `orion-memory-consolidation`.
4. `.venv/bin/python scripts/threads_open_reads.py` on the primary checkout, after this is on main and before the pull request with the leak guard (PR #6037) is merged. It applies what is missing of the service grants and `scripts/sql/2026-12-29_grant_orion_readonly_chat_threads.sql`, then reads as each of the four logins that run the guard. **Exit 0, or PR #6037 is not merged.** It also fails when `orion_read_grant_applied` has no row, so Orion can see that it happened. The guard reads these tables as Orion's role, and refuses every outward post when it can not. Nothing has to refuse the grant here: the tables are empty, and the keeper can not start until the guard is in its code.
5. **The switch-on, a step of its own.** The tables and both kinds of grants applied, the guard live, a dry run that refuses an invented quote, and Juniper's yes to this step. Then `CHAT_THREADS_KEEP_ENABLED=true` and a restart of `orion-memory-consolidation`.
6. Seven days later: `scripts/chat_threads_report.py figures --since <that time>`. More than 5% slower replies: off, and to Juniper.
7. A month later, whether it sorts right: `figures` again (how many of its moves Orion took out or stood by), the page of messages where nothing was kept, and the same scorer on both invented days with the model that runs then (`scripts/chat_threads_replay.py`).

## Risks and concerns

- Severity: low. `orion-bus-mirror` keeps every bus message for 24 hours by its template, so the keeper's request and answer too, as it already does with the chat itself.
- Severity: medium. No live figure says whether the sorting is right. Orion's corrections show only the mistakes somebody noticed, and the invented days are not their chat.
- Severity: medium. Not from this branch: durable-runs' living memory asks for `memory_distill` and is given the smaller model instead (table above). Left as it is, because moving it would change its measurement halfway.
- Severity: low. After more than 14 days off or broken, turns lost before that are not counted.
- Severity: low. The keeper checks its own copy of the code for the guard, not the Hub's. A Hub that was built before PR #6037 would post without it. Mitigation: the dry run in step 5, on the running Hub.
- Severity: low. `chat_thread_night` and `chat_thread_outage` are made here and filled by the next two pull requests. `chat_thread_telling` is read here and filled by the third. They stay together because the tables, the grant and the guard are then one set: made in three steps, each deploy would have a moment where the guard and the tables do not match, and the guard refuses every post then. If the later pull requests are never merged, the empty tables have to be dropped.
- Severity: low. cortex-exec checks which verb asks for `memory_distill`, not who sent it. The Hub and orion-actions refuse the route, so nobody reaches it from outside. A service on the bus that names this verb would get the route, and it could as well ask the gateway for it directly, as durable-runs does. Names on the bus are what the sender says they are, so a list of allowed senders would stop a mistake and not an intruder. What bounds it is the pool: one call at a time on that card, behind Juniper's turns.
- Severity: low. If the words of a turn are replaced after it was read, a prompt that held them can not be made again. `figures` counts them.
- Severity: low. An answer that was not JSON is not in the row and not in the log, only that it was so. A turn that our own code falls over on shows as `broken`, and is `missed` after 72 hours.
- Severity: low. `chat_thread_night.refused`, `chat_thread_keep.raw_answer` and `dropped` hold chat words. The leak guard has to cover them too.

🤖 Generated with [Claude Code](https://claude.com/claude-code)
