# Conversation threads, Patch 1: try it on old chats

> **For agentic workers:** REQUIRED SUB-SKILL: superpowers:subagent-driven-development. Steps use checkbox syntax.

**Goal:** Replay the keeper and the night telling over an invented day and three real days, and show the real days on a private page. Nothing live, no tables.

**Architecture:** A pure core (schemas, fold, checks) with no I/O. A keeper and a night pass that take an injected `ask` function. A replay script that joins them to a read-only database and a leased local model, and writes only to a private folder.

**Tech stack:** Python, pydantic, pytest, `orion.evals.leased_llm`, `orion.evals.model_replay.sandbox.ReadOnlyPsql`.

**Spec:** `docs/superpowers/specs/2026-12-24-conversation-threads-design.md`. Sections 1, 2, 3, 5, 6, 7 and "Patch 1". Juniper merged it on 2026-12-25 and asked for the build to start.

## Global constraints

- Local models only. No outside model reads, sorts or judges a real chat. That includes the coding agents: print ids, counts and totals, never chat text, titles or tellings.
- Real output goes to `~/.orion/chat-threads-replay/`, folder 0700, files 0600. Never in the repo, a commit message, a pull request or an issue.
- Never open `~/.orion/event-graph-gold/`.
- No table, migration, bus channel, prompt change or service change. No deploy.
- Limits, exact: last 6 turns, 12 open threads, 3 older threads, rest after 3 days, story at most 6 sentences, gist at most 2, vivid for 7 days and doubling to 365, night pieces of 24,000 characters and at most 6, 12 threads a night, keeper call 20 s, night call 90 s.
- One lease at a time, on a background holder, released between days. Chat goes first.
- They/them for Orion, she/her for Juniper, in prompts and pages.

## Review focus

1. A message that repeats the same words twice: the quote check passes, and only one move is made.
2. Curly quotes, U+2028 and emoji in a message: the quote must match the stored text, not a cleaned copy.
3. A reply that was empty: Juniper's half still opens threads and still leaves her question owed.
4. A day that crosses midnight in Denver, and a day with a clock change: the day is Denver's, not UTC's.
5. A model answer that is cut off or is not JSON: the turn is `failed`, never `nothing`.

## Files

| File | Job |
|---|---|
| `orion/schemas/chat_thread.py` | The records. Registered in `orion/schemas/registry.py` |
| `orion/memory/threads/fold.py` | Moves in, thread state out |
| `orion/memory/threads/checks.py` | What code refuses |
| `orion/memory/threads/source.py` | Read-only turns, `is_juniper_chat`, day picking by counts |
| `orion/memory/threads/keeper.py`, `night.py` | The model steps |
| `orion/cognition/prompts/chat_thread_keep.j2`, `chat_thread_second_look.j2`, `chat_thread_tell.j2` | The prompts |
| `orion/memory/threads/replay.py`, `score.py`, `page.py` | Run, score, show |
| `orion/memory/threads/fixtures/storyboard_day.json` | The invented day |
| `scripts/chat_threads_replay.py` | `fixture`, `pick-days`, `real`, `page`, `report` |
| Delete | `orion/memory/events/`, `orion/schemas/memory_event.py` and its registry lines, `scripts/event_graph_story_test.py`, and any CI line that runs them. Move `host_fetch` and what else is used. Leave `episode_memory_event` alone: it is a live table with a similar name |

### Task 1: records and fold

**Produces:** `ThreadMoveV1`, `ThreadTellingV1` (with `StorySentenceV1` and `CauseV1`), `ThreadKeepV1`, `ThreadNightV1`, matching the spec's tables. `move_id_for(turn_id, side, kind, quote, thread_id) -> UUID`. `fold(moves: Sequence[ThreadMoveV1], now: datetime) -> dict[UUID, ThreadState]`. `ThreadState` holds standing, owed, in_doubt, last_touched, came_back, doubted, stood.

- [ ] Failing tests, then code, then commit:
  - an `asks` owed by Juniper at 11:40 and an `answers` at 17:10 leaves nothing owed
  - untouched for 3 days with an answer owed: `resting`, and still owed
  - `happens` with `closes` true and nothing owed: `settled`. With `closes` false: not settled
  - a move on a settled thread: `open`, `came_back == 1`
  - `doubts` then `stands`: not in doubt, `doubted == 1`, `stood == 1`, `came_back == 0`
  - `cut` removes a move's effect. `join` keeps the older title. `split` moves only the named moves
  - folding the same moves twice, or in another input order, gives the same state

### Task 2: checks

**Produces:** `check_moves(raw, turn, shown, open_asks) -> Checked(kept, dropped)`, `check_telling(raw, thread, turns, cuts, people) -> Checked`.

- [ ] Failing tests, then code, then commit:
  - a quote not in the named half is dropped as `quote_not_found`, and the other moves stay
  - Orion's words given as Juniper's are dropped as `wrong_side`
  - an unknown thread id, or an answer to something never asked, is dropped
    - **Changed after the official run, awaiting Juniper.** A part with good words, side and thread but a bad link is kept without the link, and the lost link is recorded as `link_dropped`. It pays nothing. An "answers" with no link is kept as "adds". The official result does not use this
  - every move dropped gives outcome `failed`. No moves offered gives `nothing`
  - a story sentence with no message is dropped. A cause with no quote becomes `orion_reading`
  - a telling that names a cut pair as a cause is refused whole
  - Review focus 1, 2 and 5

### Task 3: reading real chats

**Produces:** `is_juniper_chat(row) -> bool`, `read_day(fetch, day: date) -> list[Turn]`, `pick_days(fetch, since) -> list[DayCount]`.

- [ ] Tests on invented rows for: typed chat yes; spoken chat yes; `retro_guest`, `retro_commentary`, `external_room`, `consult-*` and car no; unlabelled no
- [ ] A read-only check on the real table: all `external_room` rows and all `retro_commentary` rows answer no. Print counts
- [ ] Find out from the code and from row metadata what the 463 unlabelled unasked rows are. Print counts by kind. Then fix the rule and its test
- [ ] Count turns whose reply was withheld, durable and live apart. Say what cannot be counted
- [ ] A test that a durable turn is saved with both halves and sends `orion:memory:turn:persisted` once
- [ ] `pick_days` ranks days from the last 60 by number of turns and number of gaps over 2 hours, by counts only
- [ ] Review focus 3 and 4

### Task 4: keeper and night

**Produces:** `keep_turn(turn, recent, threads, older, ask) -> ThreadKeepV1 + moves`, `second_look(day_turns, threads, ask)`, `tell(thread, turns, corrections, earlier, ask) -> ThreadTellingV1`. `Ask = Callable[[str, dict], Reply]`.

- [ ] Tests with a scripted `ask`: limits are kept and `left_out` names what was dropped; a doubted join makes a `doubts` move made by `night`; `what changed` is never written by the model and leaves an `asks` owed by Orion; the earlier telling is given last and labelled
- [ ] Older threads are found in the replay by words and by the embedding server recall uses, if it can be reached read-only. If not, by words only, and the report says so

### Task 5: the invented day, the score and the page

- [ ] `storyboard_day.json`: every line of dialogue in storyboard frames 1 to 14, with times, plus the week, two-week and month-later chats
- [ ] `score.py` gives each check in the spec's Patch 1 list as pass or fail for each run. Five of them need 4 of 5. The three in "In all 5 runs" need 5 of 5
- [ ] `page.py`: one self-contained file. Each real day shows the messages, the threads as coloured lanes, and the tellings. A second view shows "one chat is one thread". The two are named A and B with no hint which is ours, and the key is in a separate file. No outside request of any kind, so no web fonts
- [ ] A test that the page escapes chat text

### Task 6: remove the old story test

- [ ] Delete what the table above names. `rg "memory.events|EventGraphV1|event_graph_story"` finds only history documents
- [ ] `orion/memory/README.md` points to threads

### Task 7: run it

- [ ] Fixture, 5 runs, on the model the turn judge's background route serves. Report the model and lane that really answered
- [ ] If it fails: fix the prompt once, and run 5 again. Then try one other model that is already running. If that fails, stop and report. Do not loosen a check
- [ ] Three real days from `pick-days`. Report calls, seconds per turn, seconds per night, moves dropped by reason, how often the night disagreed, and turns by outcome
- [ ] Report in `docs/superpowers/pr-reports/`, with totals only
