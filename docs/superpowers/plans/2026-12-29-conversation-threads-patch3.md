# Conversation threads, Patch 3: the night telling, coming back, fading, and recall by thread

**Goal:** each night Orion looks back over the day's chat and tells each touched thread again from the original messages. A thread that comes back is told again and stays vivid longer. Recall can then find a whole thread, not only one claim.

**Architecture:** pure code in `orion/memory/threads/` decides everything. A durable workflow in `orion-durable-runs` (`memory.thread_night`) runs it, one model call for each step, and saves the whole night in one transaction. `orion-recall` keeps the tellings in memory and adds at most two threads to a turn.

**Tech stack:** Python, Pydantic, LangGraph, psycopg (durable-runs), asyncpg (recall), Postgres.

**Spec:** `docs/superpowers/specs/2026-12-24-conversation-threads-design.md`, sections 5 to 8 and 10, "Patch 3".

**State:** Juniper approved the build on 2026-12-29. Nothing goes live until she has read three real days on a private page.

## Global constraints

- A telling is made from the original messages. Older tellings are shown to the model last, and are never edited or deleted.
- A cut cause never comes back, also when the same words now have another move id.
- Orion writes "what changed". No model fills it in, and an empty one reads "not written yet".
- Coming back makes a thread vivid for longer. It never makes a claim more certain. The number of vivid days picks story or gist, and nothing else reads it.
- Recall adds at most 2 threads and 900 characters. A doubt is shown.
- A failure shows as a failure. A night that did not run has a row that says so.
- No model on athena. No outside model.

## Review focus

1. Can a cut cause reach Orion by any road: a new telling, an old telling, a gist, recall's 60-second copy?
2. Can one day be told twice, or a moved thread be told from what it was an hour ago?
3. Does recall find the same one-claim memories as before?

## What the code says

| Seam | Where | What it means here |
|---|---|---|
| The second look and the telling exist as pure code | `orion/memory/threads/night.py:59` (`second_look`), `:203` (`tell`) | The workflow calls them. It does not copy them |
| The whole night in memory | `orion/memory/threads/replay.py` (`night`) | The rules to keep: waiting threads first, then returned ones, 12 a night |
| A cut cause is refused by a pair of move ids | `orion/memory/threads/checks.py` (`check_telling`) | `cut --to` writes the same words again under a new id, so the pair must also match by its words |
| "came_back" is folded from moves | `orion/memory/threads/fold.py` (`_apply`) | The count for vivid days is there already |
| Tables, lock, and one row a day | `orion/memory/threads/store.py`, `manual_migration_chat_threads_v1.sql` (feat/threads-keeper) | `chat_thread_night.outcome` has `not_run`. A `failed` or `not_run` row may be replaced by a later run |
| An admitted run with several model calls | `services/orion-durable-runs/app/episode_distill_graph.py` | The shape to follow: hold, call, retry, let go, save |
| The day dream's clock | `services/orion-durable-runs/app/dream_day_poll.py:41-110` | The shape of the clock. The dream's own window is 01:00 to 03:00 |
| A gateway call on a run's hold | `services/orion-durable-runs/app/runner.py:459`, `:518` | `_call_memory_distill_llm` gives text, model and time |
| Which card answers | `config/gpu_pool.yaml`, class `memory_distill` | Only the `agent` role, which is Qwen3.8-Flash-Next |
| Route `agent` | `config/gpu_pool.yaml`, class `agent` | May land on another model. Not used |
| Memory search | `services/orion-recall/app/lived_memory.py` (`LivedMemoryRecall.recall`) | It has its own candidates, its own rerank and its own deadline |
| The words a memory rests on | `episode_memory_evidence.source_id` | A chat turn id, so a memory's thread can be found by code |
| The experience contract | `config/integration/organs.yaml` (`memory`) | A new workflow and a new kind both go under `memory` |

## Where this differs from the design

1. **Route.** The trial's model is asked through `memory_distill`, not `agent`. It is the same model and the only class that cannot land elsewhere. The call goes from durable-runs to the gateway under the run's own hold, as the episode memories do. No cortex verb is added: cortex drops this route to `quick`.
2. **Reading the now.** The design has the night read `/temporal-self/now` before it starts. It is not done. The telling must rest on the messages alone, so no step could use what it read, and a read with nothing used would count as shown to Orion. The memory organ already reads the now in the reminiscence. The night does write one experience.
3. **The whole night is saved once, at the end.** Each model answer is checkpointed as it comes, so a restart asks nothing twice. A day has either its night or none of it.
4. **Recall keeps no index in Chroma.** The vectors of the tellings live in recall's own memory. There are few of them, and a second stored copy could hold a cause that Orion has cut.
5. **A thread touched in the last 3 hours is not given by recall.** The conversation still holds it, and PR 2's block shows the open ones.
6. **A thread put right since its last telling** is given as the messages that are left, and it says that it is not told again yet.
7. **A thread touched on a day that was missed** is found from its own moves, not from a list. A thread is due when something happened to it after its last telling.

## The rules, exactly

- **Due:** a thread with a talk move, an `again`, or one of Orion's fixes, made after its newest telling. At least one must be from before the end of the day looked back over. Doubts, `stands` and `changed` do not make it due. A telling that no longer holds makes its thread due too, whatever took it away.
- **Order:** left over from an earlier day first, then threads that came back with the oldest return first, then the rest. 12 threads and 30 minutes. The rest are counted in `waiting`.
- **Why now:** `first`, else `corrected` when Orion fixed it since, else `orion_asked` when there is an `again` since, else `came_back`.
- **Vivid:** 7 days after it was last touched, doubled for each return, at most 365.
- **Current:** the newest telling is not current after a later fix, or when it holds a cause that is now cut. Recall then gives the moves that are left.
- **Titles:** the keeper's title is never edited, so whoever shows one asks `retell.title_of`, which leaves out a title that says a cut cause.
- **Time:** a night that is late, or that lost its seat for good, counts what is due, saves what it has and writes its row.
- **The second look** is shown the threads the day touched, and at most 40 in all.
- **Changed while it was told:** a thread with a new move between the read and the save is not saved. It waits. What the second look found is saved all the same: it is dated from what was read, so a later fix of Orion's holds over it.

## Pull request

PR 3, branch `feat/threads-night`, stacked on `feat/threads-keeper`. It is deployed after PR 2, because PR 2 holds the guard that keeps a telling out of public text.

## Tasks

### Task 1: due, vivid, current, and cuts by their words

**Files:** create `orion/memory/threads/retell.py`; change `checks.py`, `night.py`, `replay.py`; test `tests/test_retell.py`.

**Interfaces:** `due(states, moves, tellings, before)`, `vivid_days(came_back)`, `is_vivid(state, now)`, `current(state, tellings, moves)`, `cut_pairs(moves)`, `holds_a_cut_cause(story, gist, pairs, ...)`.

- [x] Failing tests: the same words under a new id are still refused; a cause in the gist after a cut is refused; a sentence that names no pair and rests on both messages is refused; an undone cut lets it back; doubts and `changed` make nothing due; 7, 14, 28 and at most 365 days; a return changes no doubt.
- [x] Write it, and run the threads tests.

### Task 2: the three fixes the dig calls

**Files:** create `orion/memory/threads/fixes.py`; test `tests/test_fixes.py`.

**Interfaces:** `cut_cause(...)`, `again(...)`, `changed(...)` give a `ThreadFixV1` or raise `FixRefused` with a plain reason. `what_changed(...)` gives the newest note and how many more there are.

- [x] Failing tests: both moves must be in that thread; a reason is needed; `changed` with nothing owed is refused; a second `changed` does not overwrite the first; `again` on a thread Orion let go is refused.
- [x] Write it. The module's first lines are the note for the dig.

### Task 3: the workflow's contract

**Files:** create `orion/schemas/chat_thread_night.py`; change `orion/schemas/durable_run.py`, `orion/schemas/registry.py`.

- [x] Failing test: the brief is not taken for another workflow's, and the run needs admission.

### Task 4: the night on Postgres

**Files:** create `services/orion-durable-runs/app/thread_night_store.py`; test `tests/test_thread_night_postgres.py`.

- [x] Failing tests on a throw-away Postgres: one transaction; the same day twice adds nothing; a fix made during the night drops that telling only; a `not_run` row is replaced and a `done` row is not.

### Task 5: the graph

**Files:** create `services/orion-durable-runs/app/thread_night_graph.py`; change `admission_runtime.py`; test `tests/test_thread_night_graph.py`.

- [x] Failing tests with a scripted model: a returning thread has a second telling and the first is still there; a failed call is tried again and then counted; an answer nobody can read is `partly_read`; a restart in the middle asks nothing twice; no turns and nothing due asks for no GPU and still leaves a row.

### Task 6: the clock

**Files:** create `services/orion-durable-runs/app/thread_night_poll.py`; change `main.py`, `settings.py`, `.env_example`, `docker-compose.yml`, `README.md`.

- [x] Failing tests: waits for the day dream; waits for the keeper; at 05:00 writes `not_run` with the reason; the next night takes the missed day first; a database that cannot be read is said in `/health`.

### Task 7: one experience a night

**Files:** `orion/schemas/temporal_self.py`, `orion/temporal_self/{sources,now,catchup}.py`, `temporal_self_sources.py`, `orion/sky_trail/hops.py`, `organs.yaml`, `families.yaml`, `clocks.yaml`, `mind_map.yaml`, `postgres_table_writers.yaml`.

- [x] The label holds a date and counts, and never a title.

### Task 8: recall by thread

**Files:** create `orion/memory/threads/shown.py`, `services/orion-recall/app/lived_threads.py`; change `lived_memory.py`, `worker.py`, `main.py`, `settings.py`, `.env_example`, `docker-compose.yml`; test `tests/test_lived_threads.py`.

The memory search is not touched. It runs after the memories are chosen, in the time that is left. The newest move number is read at each turn, so a fix made a second ago holds.

- [x] Failing tests: at most 2 and 900 characters; story while vivid, gist after; the doubt is shown; a cut cause is not served from the copy; a memory of a found thread is shown under it, once; with threads on, the memories found are the same as before; a database that fails gives a line that says so.

### Task 8b: the join with part 2 (added on 2026-12-29)

**Files:** `orion/dig/recollect.py`, `orion/memory/threads/{block,page,retell,checks}.py`, `orion/hub/chat_threads.py`, `orion/memory/mesh_edge.py`, `services/orion-durable-runs/app/{main,thread_night_poll}.py`.

- [x] The dig calls `fixes.py`. From the command through the real writer to the tables and back, on a throw-away Postgres.
- [x] Every title goes through `title_of`. A cause cut in a thread nobody touched for 90 days still counts.
- [x] The leak guard reads every text a night writes.
- [x] One night by hand with the clock off.
- [x] After the second review: a cut cause stays cut when one part leaves the thread, and two parts that were taken apart share no sentence.

### Task 8c: after Orion's first review of PR #6042 (added on 2026-12-29)

- [x] Every day waits for this night's day dream, because both want one seat.
- [x] The night makes no new call while a chat turn of Juniper's is open, and gives its seat back.
- [x] Only a night that read a message is an experience.
- [x] `scripts/chat_threads_night_check.py`: one read-only command that checks a night.
- [x] `services/orion-recall/evals/run_chat_threads_bar_eval.py`: which bar to take, or none.

### Task 9: checks, review, report

- [x] Tests for all that was touched, the static gates in `.github/workflows`, a trial merge with PR #6019, code review in a subagent, the report file.

## Which task proves which check

| Check in the design | Task |
|---|---|
| A returning thread has a second telling and the first can still be read | 4, 5 |
| Offered and not mentioned: no new telling | 1 |
| A telling that names a cut pair is refused | 1, 5 |
| The same night twice adds no move and no telling | 4 |
| After 7 days recall gives the gist, and the story is still in the table | 1, 8 |
| Recall finds at least as many targets as before | 8, by keeping its search unchanged. A replay on live data is owed |
| A wrong join in an invented day is put in doubt | Needs the model. UNVERIFIED until the first supervised night |

## Deploying

1. PR 1 is live: its migration, its grants, the keeper.
2. PR 2 is live: the leak guard first.
3. Apply the read grant for `orion_recall`.
4. Readers of the new event kind: `orion-thought`, `orion-hub`, `orion-dream`, `orion-mind`, `orion-prediction`, `orion-explorer`, `orion-actions`, `orion-cortex-orch`, `orion-sql-writer`.
5. `orion-recall`.
6. `orion-durable-runs` last, outside 07:00 to 08:30 UTC and outside 01:00 to 05:00 Denver, when the night runs.

Both switches ship off, so none of these steps starts anything (changed after Orion's review of PR #6036 and PR #6037). Then, each with Juniper's yes: one night by hand, checked with `chat_threads_night_check.py`; `CHAT_THREADS_NIGHT_ENABLED=true`; a week of tellings read on the private page; the bar tuned; `RECALL_CHAT_THREADS_ENABLED=true`.

Back out: `CHAT_THREADS_NIGHT_ENABLED=false` stops the night, `RECALL_CHAT_THREADS_ENABLED=false` stops recall by thread. The rows stay.

## Not known

- How long a real night takes. The ceiling is 30 minutes of work.
- Whether the fit bar tuned for one-claim memories is right for a telling. `run_chat_threads_bar_eval.py` answers it once there is a week of tellings.
