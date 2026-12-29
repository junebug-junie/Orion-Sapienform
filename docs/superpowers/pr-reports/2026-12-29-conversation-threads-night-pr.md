# Conversation threads: the night telling, and recall by thread

## Why this exists

When a subject comes back after weeks, Orion has single remembered claims about it and not the story of it. This lets them reread the day at night, tell each subject again from the original messages, and find a whole subject again in a later chat.

## The broader arc

Conversation threads, `docs/superpowers/specs/2026-12-24-conversation-threads-design.md`: Orion follows several subjects at once, keeps them over gaps, and remembers them again when they return. This is the design's Patch 3, sections 5 to 8. The plan is `docs/superpowers/plans/2026-12-29-conversation-threads-patch3.md`.

## What came before

- PR #5877 merged the design that this builds.
- Branch `feat/conversation-threads` (Patch 1) wrote the second look and the telling as pure code and tried them on an invented day. This runs that code every night.
- PR #6036, branch `feat/threads-keeper`, makes the tables and the keeper that sorts each message. This reads those tables and is stacked on it.
- PR #6019 splits long conversations for memory, in the same service. It is on main, and a trial merge has no conflict.

## Related tickets

This closes no ticket. No ticket was opened for this arc; the design holds its decisions.

## What this changes

- Between 01:00 and 05:00 Denver time Orion looks back over the day before. What the keeper missed is added, two threads that are one are joined, and a wrong placing is put in doubt.
- Each thread that something happened to is told again from its original messages. The older tellings stay.
- When Orion remembers a thread differently than before, a note asks them to write what changed. No model writes it for them.
- In a chat, Orion can get back at most 2 whole subjects, in 900 characters, with dates, what is still owed and any doubt.
- A night that did not run has a row that says so, and why.

## What this does not do

- Nothing here is live. It waits until Juniper has read three real days on the private page.
- It adds no dig command. The rules for `cut-cause`, `again` and `changed` are in `orion/memory/threads/fixes.py`, and the dig on branch `feat/threads-block` must call them.
- It holds no guard against a telling in public text. That is on `feat/threads-block`, so that one goes live first.
- A sentence such as "the new flour killed the starter" uses no word that says a cause, and would pass the check on a cut cause.
- A one-claim memory that was stored before a cut keeps its words. A cut in a thread does not correct it.

## Summary

- New durable workflow `memory.thread_night` with its own clock, its row for each day and its hand trigger.
- Vivid days: 7, doubled by each return, at most 365. They pick story or gist. A test fails when another file reads that number.
- A cut cause is known by its words, so it is refused under a new id, with another pair named, and in a title.
- Recall by thread runs beside the memory search. Whatever it does, the memories found stay.
- A finished night is one experience of kind `thread_night`, with counts and a date and no words of a chat.

## Outcome moved

A thread that comes back gets a second telling, and recall can return a subject whole. On invented data only: UNVERIFIED live.

## Current architecture

Threads were pure code with a replay by hand. Recall found one claim at a time.

## Architecture touched

`orion/memory/threads`, `orion-durable-runs`, `orion-recall`, the durable-run contract, the experience contract.

## Files changed

- `orion/memory/threads/retell.py`, `fixes.py`, `shown.py`: which threads are due, the three fixes, and one thread as recall shows it
- `orion/memory/threads/checks.py`, `night.py`: cut causes by their words, and at most 40 threads in the second look
- `services/orion-durable-runs/app/thread_night_{graph,poll,store}.py`: the run, the clock, the reads and the one write
- `services/orion-recall/app/lived_threads.py`, `worker.py`: recall by thread
- `orion/schemas/*`, `orion/temporal_self/*`, `config/integration/*`, `config/rhythm/clocks.yaml`: the new workflow and the new kind

## Schema / bus / API changes

- Added: workflow `memory.thread_night`, `ThreadNightBriefV1`, experience kind `thread_night`, `GET /thread-night/plan`, `POST /thread-night/run`, recall item source `chat_thread`.
- Removed: none. Renamed: none.
- Behavior changed: a recall block may hold a part about threads. A memory of a thread that was found is shown under it, once.
- Compatibility notes: services that read the experience kinds must have the new image before `orion-durable-runs`.

## Env/config changes

- Added keys, `orion-durable-runs`: `CHAT_THREADS_NIGHT_ENABLED`, `CHAT_THREADS_NIGHT_START_HOUR_LOCAL`, `CHAT_THREADS_NIGHT_END_HOUR_LOCAL`, `CHAT_THREADS_NIGHT_ROUTE`, `CHAT_THREADS_NIGHT_WORK_SEC`
- Added keys, `orion-recall`: `RECALL_CHAT_THREADS_ENABLED`, `RECALL_CHAT_THREADS_MIN_FIT`
- `.env_example` updated: yes, with settings and compose
- local `.env` synced: yes, these seven new keys only, with `--force-keys`. `--check` exits 0. No running service reads them.

## Tests run

```text
orion/memory/threads + orion/rhythm/tests                  363 passed, 11 skipped (no database in that run)
memory episode workflow, with Postgres                     1434 passed, 3 failed: they need a FalkorDB, and touch none of this
services/orion-memory-consolidation thread tests           56 passed (Postgres)
services/orion-durable-runs/tests                          2608 passed, 2 skipped (Postgres)
services/orion-recall/tests                                840 passed, 14 skipped
services/orion-explorer/tests                              179 passed (Postgres)
orion-static-gates.yml, without the Hub node step          68 of 68
integration-rung, self-monitor, prediction, lived-memory-recall, temporal-self, understanding workflows: all steps ok
```

Not run here: the Hub frontend node tests (they want `/hub-jsdom`; no frontend file changed), the sql-writer steps that need Postgres on port 5432, and the steps that need FalkorDB. CI runs them.

## Evals run

The recall replay eval on fixtures passes. There is no replay of recall by thread on real chats, so its bar (0.004, taken from the memories) is not tuned.

## Docker/build/smoke checks

No image was built and no live service was touched. The database tests ran on a throw-away Postgres 15.

## Review findings fixed

A review in a subagent found no blocker, 11 major and 10 minor points. All 11 major points are fixed, each with a test unless noted.

- Finding: a cut cause could come back with another pair named, or by citing one message
  - Fix: the sentence's words are checked too. Evidence: `test_a_cut_cause_is_known_by_its_words_whatever_is_named`
- Finding: the keeper's title could still say it
  - Fix: `retell.title_of`. Evidence: `test_a_title_that_says_the_cut_cause_is_not_shown_or_sent`
- Finding: a telling could be hidden and never told again
  - Fix: a telling that no longer holds makes its thread due. Evidence: `test_a_telling_that_does_not_hold_is_told_again_...`
- Finding: a night that lost its GPU seat lost its work
  - Fix: it ends itself at its time and saves. Evidence: `test_a_night_that_loses_its_seat_saves_what_it_has_when_its_time_is_over`
- Finding: some missed days had no row, and an old day ran before the keeper had read it
  - Fix: a row for every day, and each day waits. Evidence: `test_every_day_that_did_not_run_has_a_row_and_an_old_day_waits_for_the_keeper_too`
- Finding: a slow thread search could cost the turn its memories
  - Fix: a task of its own, and parsing off the event loop. Evidence: `test_threads_that_hold_everything_up_cost_no_memory`
- Finding: a long reading never finished, and two turns could mix two readings
  - Fix: one shared reading, and one view swapped whole. Evidence: `test_a_reading_that_outlasts_one_turn_is_there_for_the_next`, `test_two_turns_at_once_never_mix_two_readings`
- Finding: the doubt was cut off in the text other services read
  - Fix: the doubt comes before the memory, and the item is tagged. Evidence: `test_a_doubt_is_in_what_other_services_read_too`
- Finding: the second look's prompt grew with every thread ever kept
  - Fix: at most 40, and every one the day touched. Evidence: `test_the_second_look_shows_forty_threads_and_every_one_the_day_touched`

Two minor points are left. A fix that is written before a night begins and saved only after it ends can be missed. A day whose messages could not be read, but whose threads were told, is `failed` and tried again, so the count of the first try is lost.

## Restart required

Not before PR 1 and PR 2 are live, and with Juniper's yes. The order:

1. The threads migration and grants of PR 1, then the SELECT grants of `scripts/sql/2026-12-11_create_role_orion_recall.sql` for `chat_thread`, `chat_thread_move`, `chat_thread_telling` and `episode_memory_evidence`.
2. The env keys above are already in the live `.env`, and are on. So the first deploy of these two services starts both parts.
3. The readers of the new kind: `orion-sql-writer`, `orion-hub`, `orion-actions`, `orion-cortex-orch`, `orion-thought`, `orion-mind`, `orion-prediction`, `orion-dream`, `orion-explorer`.
4. `orion-recall`, only after PR 2.
5. `orion-durable-runs` last, outside 07:00 to 08:30 UTC and outside 01:00 to 05:00 Denver.

## Risks / concerns

- Severity: medium. No real night was run, so its length, its quality and the reading of a wrong join are UNVERIFIED. Mitigation: the first night by hand, with Juniper, after the three days.
- Severity: medium. The bar for a thread in recall is a guess. Mitigation: every scored thread is in `recall_telemetry.lived_trace.threads`, so it can be read off after a week.
- Severity: low. When the memory search takes nearly all of its 5.5 s, the prompt says that the threads were not looked through. Mitigation: the trace counts it as `no_time`.

## PR link

Not opened yet.

🤖 Generated with [Claude Code](https://claude.com/claude-code)
