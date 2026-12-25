# Conversation threads, Patch 2: threads while they talk

> **For agentic workers:** REQUIRED SUB-SKILL: use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to carry this out task by task. Steps use checkbox syntax for tracking.

**Goal:** Orion (they/them) sees the open threads with Juniper (she/her) in every chat prompt, can correct them, and both of them are told when that stops working.

**Architecture:** A worker in orion-memory-consolidation ties each saved turn to threads. The Hub reads the threads and sends a short block with each of Juniper's turns; the harness governor puts it in the prompt and records proof. orion-durable-runs watches for an outage, tells Juniper, and lets orion-mind open Prime's concern.

**Tech Stack:** Python 3, pydantic, asyncpg, SQLAlchemy (sql-writer only), Redis bus, Jinja prompts, Postgres.

**Spec:** [the threads design](../specs/2026-12-24-conversation-threads-design.md), approved by Juniper 2026-12-25. **Added on top:** section 1 of the untangler design, on branch `docs/thread-untangler` (`docs/superpowers/specs/2026-12-25-thread-untangler-design.md`), which is still a proposal. **Built on:** the Patch 1 plan, on branch `feat/conversation-threads` or whatever Patch 1 merges as (`2026-12-25-conversation-threads-patch1.md`).

**State:** a plan. Nothing here is built or run. It starts only when Patch 1 has passed its own checks and Juniper has said the three days look like her days. Code was read at `3c3f33dd9a` on 2026-12-25. Line numbers will move.

## Global Constraints

- Local models only. No outside model reads, sorts or judges these chats. Tests use invented text.
- The repo is public: no real chat text, title, quote or name in code, tests, logs, reports or commit messages.
- The original chat is never changed. Moves are only added.
- Block: at most 6 threads and 1,200 characters. Keeper: 1 call of at most 20 s, last 6 turns, 12 open threads, 3 older ones. Catch-up: every 15 minutes, 72 hours back, 3 real tries.
- Only Juniper's own chats, typed or spoken. No guest, relayed room, car or consult turn. When code cannot tell, the answer is no.
- `CHAT_THREADS_KEEP_ENABLED` and `CHAT_THREADS_BLOCK_ENABLED` ship on, in `.env_example`, local `.env` and compose together. `MEMORY_SUPERSEDE_APPLY` stays off.
- Patch 2 does not ship without the outage check. The block is therefore the last pull request.
- Each pull request: about 20 files at most, its own tests, review, and Juniper's merge. Each deploy and each grant to `orion_readonly` needs her yes.
- Shared text: `orion/` modules never import from `services/`.

## Review Focus

No spec check covers these. Each has a test in the task named.

1. A durable turn is first saved with no reply, and the reply comes an hour later. Orion's half must still be read (Task 5).
2. Prime lets go of the outage concern while the outage goes on. It must not reopen, and Juniper must not get a second notice (Tasks 11 and 12).
3. The table read hangs instead of failing. The chat turn must not wait more than 1 second (Task 15).
4. A correction lands while the keeper's 20-second call is running. Both must be kept, and the keeper's record must say it had not seen the correction (Task 5).
5. The machines are hot all afternoon, so every call is refused. Nobody should be told that threads are broken; the block should say it is waiting (Tasks 5 and 10).

---

# What the code says

## 1. Opening a Prime concern, and telling Juniper

**A check in orion-durable-runs cannot open a concern itself.** Only orion-mind changes Prime's saved state. Each tick runs a fixed list of steps (`services/orion-mind/app/prime_loop.py:1140-1184`). Nothing outside can push a concern in. The pattern to copy is the letter chore: orion-mind asks another service over HTTP, then calls `slots.seat_or_wait` (`prime_loop.py:2040-2070`, `orion/prime/slots.py:160`). It already knows where durable-runs is (`PRIME_DURABLE_RUNS_URL`, `services/orion-mind/app/settings.py:150`). **The design's file list leaves out orion-mind.**

So: durable-runs stores one row per outage and serves it. orion-mind reads it on each tick and opens the concern.

| Question | Answer |
|---|---|
| Kinds of `event_ref` today | `turn:`, `project:`, `project_choice:`, chore, letter chore, `letter_verify`, `attention_win:`, `prime_concern:`. `adapter_for` (`orion/prime/intention.py:223`) treats any other prefix as Orion's own choice |
| New ref | `outage:chat_threads:<outage_id>`. No new adapter: one would change the list of things Prime reads, and that would need a new attention test |
| Slots | 7 held, 10 waiting (`orion/prime/state.py`, `slots.py:73`). With 7 held, the concern only waits, and a waiting one can expire after 24 hours unseen |
| What makes sure Orion sees it | Two things. A held concern nobody has shown for an hour wakes Prime (`orion/prime/decide.py:222`). And `note_change` (`state.py:577`) puts a line in Prime's next thought even when all slots are full. **Use both** |
| What closes it today | Orion drops it, another concern pushes it out, 24 hours pass, or the 2-hour rule (`PRIME_CONCERN_DECIDE`, on by default): shown, and not decided on in 2 hours, it leaves. **So it can close while the outage goes on. And nothing closes it when the outage ends** |
| What this plan adds | On recovery orion-mind closes it as `settled` and says so in the next thought. If Orion let it go first, it stays gone. Their no is an answer. The block's first line still says it is broken |

**It does not push out another concern.** A promise can do that. Letting an outage do it would change which things hold Orion's attention, so it needs Juniper's yes. Default: no.

**Juniper's notice.** durable-runs already sends through orion-notify (`services/orion-durable-runs/app/understanding_shadow.py:76`).

- orion-notify stores `dedupe_key` but does not act on it. So "one per outage" is kept in the outage row.
- An in-app notice alone sends no email. `severity="error"` sends both, as the mesh guardian does. Use that.
- orion-notify can answer "ok" before it has saved (issue #5183). The row keeps the notice id. That she received it is not proved.
- **A notice cannot be closed.** Nothing in orion-notify does that. "Both close" becomes: the outage row closes, and one plain in-app line says it works again. That line is not a second alarm.

**What stays uncovered:** if orion-durable-runs itself is down, nobody runs this check.

## 2. Where the block goes

| Step | Place | Same for live and durable? |
|---|---|---|
| Built | Beside `_build_prime_block` in `orion/hub/turn_orchestrator.py:1179`, started at 1809 | Yes. Both reach `run_unified_turn`. A durable attempt starts from `services/orion-hub/scripts/curiosity_investigation.py:7712` |
| Sent | `HarnessRunRequestV1`, filled at `turn_orchestrator.py:2007`; fields at `orion/schemas/harness_finalize.py:449-464` | Yes. An old governor drops a field it does not know, with no error |
| Final prompt | `orion/harness/runner.py:596` to `orion/harness/prompt_build.py:36` to `orion/harness/prefix.py:435, 494` | Yes. Chat replies are never resumed (`orion/harness/fcc_motor.py:1370`), so the prompt built is the prompt used |
| Hub's own copy | `turn_orchestrator.py:2037`, saved as `cockpit_turn_sighting` | A copy, not proof. Pass the block here too, or the cockpit shows a prompt Orion did not get |
| Last check | `_finalize_notes` at `services/orion-harness-governor/app/bus_listener.py:520, 732`, then `orion/harness/finalize.py`, then `harness_finalize_reflect.j2` | Yes |
| Receipt | Beside `lived_block_report`, `runner.py:619` | **No.** See below |

**Do not put the block in `_finalize_notes`, as the design says.** Those notes become `situation_notes`. `harness_finalize_reflect.j2:86-119` checks every named person, animal and thing against them and calls a mismatch wrong. The repair prompt (`orion_response_repair.j2:18-37`) then rewrites the reply using only what they say, as what Orion really perceived. A wrong thread there counts against a true sentence, which is what Orion asked to prevent. A label inside the same text would fight both prompts. So the block travels as its own field, `thread_notes`, into the reflect prompt only, with its own rule. The repair never gets it as fact.

**Who gets a block.** `is_juniper_chat(row)` cannot decide this: the current turn has no saved row yet. Use the request. `is_browser_surface_turn` (`orion/regulation/juniper_turns.py:66`) already does most of it; typed and spoken chat both carry `surface_context` (`services/orion-hub/static/js/app.js:12591, 13003`). A test makes the request rule and the row rule agree.

**Live and durable differ in what is recorded.** A live turn has one run. A durable message can have several runs, each with its own id, joined by `chat_correlation_id`. And when a saved reply is returned without running the model, `orion/hub/durable_chat_reply.py` makes a bare record with no receipt. So receipts are counted **per message**: `coalesce(chat_correlation_id, correlation_id)`.

## 3. The receipt on HarnessRunV1

Three optional fields. `None` means not known. The record is stored whole as JSON (`services/orion-sql-writer/app/harness_turn_trace_persist.py:35`), so there is no migration and sql-writer code does not change. No reader refuses extra fields.

Readers checked: `orion/hub/{turn_orchestrator,durable_chat_reply,runtime_activity}.py`, `services/orion-hub/scripts/{harness_governor_client,chat_turn_trace_routes}.py`, `orion/prime/handback.py`, `orion/schemas/{reading,execution_projection}.py`, `orion/schemas/telemetry/metacog_trigger.py`, `orion/substrate/execution_loop/{grammar_extract,merge}.py`, `orion/world_pulse_read/{read_evidence,retry}.py`, `orion/harness/{stop_reason,reading_receipts,lived_names}.py`, `services/orion-equilibrium-service/app/`, `scripts/{trace_unified_turn,prime_slot_census}.py`. None needs a change. `config/metrics/metric_definitions.lock.json` names the schema; run its gate.

The cost is in the deploy: the rebuild tool lists 21 services for a change to `orion/schemas/harness_finalize.py`.

## 4. The keeper

- **Home:** a worker of its own in orion-memory-consolidation. Not inside `handle_memory_turn_persisted`: 20 seconds there would hold up the turn judge, and that handler does nothing when `MEMORY_CONSOLIDATION_ENABLED` is off.
- **The event only wakes it.** The bus does not resend a missed event. So the worker asks the table what is unread, oldest first. The event and the 15-minute catch-up run the same code. `app/missed_turns.py` is the pattern. `chat_history_log.created_at` has no time zone; it is UTC, and it is when she sent the message.
- **Verb:** `chat_thread_keep`, copied from `orion/cognition/verbs/memory_turn_classify.yaml` and called as `app/classify.py:60-190` does. The turn judge's verb is also named in `services/orion-cortex-exec/app/llm_lane.py:14`, `executor.py:1852`, `executor.py:5322`, `services/orion-cortex-orch/app/execution_lanes.py:54` and `config/physiology/families.yaml:573`. The new verb goes in each.
- **Route:** the one Patch 1 passed on, as a setting. `metacog_background` gives way to chat.
- **When the route is refused:** the cooling reflex refuses background work above its limit, for hours on a hot day. The refusal reads as `gpu_pool_unavailable` (`orion/gpu_pool/shed_backoff.py:89`). The turn judge then tries the `quick` route. The keeper must not: it gives way. It stops the batch, waits with `ShedBackoff`, and spends no try.

**That breaks one rule in the design.** "A turn has gone 2 hours without a finished row" is true on any hot afternoon. Orion would get a concern and Juniper an email about weather. And the design has nowhere to store a refusal. So `chat_thread_keep` gets the outcome `waiting`, and the check treats a turn refused in the last 30 minutes as waiting, up to 12 hours. After 12 hours it counts as an outage, with "too hot" as the reason. The block's first line adds "waiting for a cool machine".

## 5. The leak guard

If `GUARD_MEMORY_SQL` (`orion/memory/mesh_edge.py:75`) fails, every outward post is refused. So the order is fixed: **tables, then grants, then the query in a later pull request.**

| Role | Runs the guard for | How it gets the grant |
|---|---|---|
| `orion_readonly` | Orion's GitHub writes and pushes from the governor | By hand, with her yes: `scripts/apply_orion_readonly_grant.py`, named columns, after the blind-list steps in `access.md` |
| `orion_hub` | Consult, tickets, session round-up | From the registry, during the pull |
| `orion_durable_runs`, `orion_thought` | They hold all five tables the guard reads today. Whether each runs it live: UNVERIFIED. Grant both | From the registry |
| orion-notify | Email to anybody but Juniper | None. It has no Postgres driver, so it already refuses such mail (`orion/notify/transport.py:45`). Mail to her skips the guard |

The guard code can go live on the governor before its container is rebuilt, because Orion's checkout there follows main. So the `orion_readonly` grant is live **before the pull request that changes the query is merged**, not only before it is deployed.

## 6. Attention tests

One is open: **2026-12-h**. On 2026-12-25 its record said `proving`, 0 of 166 counted. 2026-12-b, -c, -d and -g are replaced. Issue #5350 still describes -b.

**It has no fixed end date.** It ends at 166 counted wins, or after 45 days that count, and the days start only after a 24-hour proof (`orion/attention/win_offers.py:39`). Started on 2026-12-25 it would end by about 2027-02-08. It cannot start while attention picks nothing (issue #5919, open when read).

| Change | Can it move the test? |
|---|---|
| The chat block | Not directly. The test compares Prime's own acts within 2 hours of a win. Prime does not read the block, and wins from chat are left out. Indirectly, a reply with a thread in it may lead to a promise and so to a concern. A coin decides each win, so that falls on both sides alike: more noise, no lean. **The deploy need not wait** |
| The outage concern (Task 12) | A little. It is new material for Prime, but only during an outage, and on both sides. It adds no adapter, prompt section or switch, so `scripts/check_attention_test_reads.py` should not ask for a new test. Run it |

Write the date and time of the block's deploy on issue #5350. **Do not add it to `known_changes`:** that makes the final report say Prime changed (`orion/attention/win_report.py:516`), and Prime did not. For Task 12, add one line there only if the gate or Juniper asks for it.

The prediction service's queue held one candidate, a power test of world-pulse reading, and no chat test. The keeper adds load to circe while that test runs. Small; not measured.

## 7. Deploying

See the last section. Order inside one pull is already right: migrations, then service grants, then rebuilds, with the governor before the Hub in the last recorded pulls.

---

# Where this differs from the merged design

| # | The design says | This plan | Why |
|---|---|---|---|
| 1 | The check opens a Prime concern | The check stores an outage; orion-mind opens the concern | Only orion-mind can |
| 2 | Five tables | Six: `chat_thread_outage` too | "One per outage" must live somewhere, and orion-notify does not do it |
| 3 | Concern and notice both close on recovery | The concern closes. The notice gets one "works again" line | A notice cannot be closed |
| 4 | The block goes into `_finalize_notes` | Its own field | Those notes are used as proof against a sentence |
| 5 | `is_juniper_chat(row)` decides the block | A rule on the request, tested against it | No row yet |
| 6 | 2 hours without a row is an outage | A refused turn has up to 12 hours | Heat is normal |
| 7 | Six turns with no receipt | Also six turns whose receipt says "could not be read" | A Hub that cannot read the tables still sends a block, so a receipt exists |
| 8 | One keep row per turn | One per turn **and read** (`read_no`) | A late reply needs a second read, and the first read's record must survive |
| 9 | `thread_id` is required | May be empty on one kind of row | Untangler: "belongs to no thread" |
| 10 | `cut <move>` | `cut <move> --to <thread>, new, none or unsure`; refused without `--to` | Untangler: half an example cannot be completed later |
| 11 | `move_id` from five values | A fix also uses `fix_id`, `responds_to` and `other_move` | Untangler: two cuts on the same message would be one row |
| 12 | No `place`, `stands <move>`, or taking back a fix | All three | Untangler |
| 13 | - | `shown`, hashes, `raw_answer`, `seq`, `fix_id`, `right_place`, `prompted_by`, `read_turns`, `by_model`, night `checked` | Untangler, section 1 |

## Untangler fields that cannot work as described

All of them are in the first migration. Five need a changed meaning.

| Field | Problem | What is stored instead |
|---|---|---|
| `seq`, `seen_through_seq` | An identity number is given out before the row is committed. With two writers, number 101 can appear after 102. The keeper could record "seen up to 102" and never have seen 101 | Every writer of moves takes one lock, `pg_advisory_xact_lock`, before its first insert and holds it to the commit. Then number order is commit order |
| `shown` | Ids alone cannot rebuild the prompt. It holds words made from the clock ("open since", "last 3 days"), and from Patch 3 a gist that changes | `shown` also holds `now`, and the telling's version for each thread. `prompt_version` is the template's git blob id, so the old template can be fetched back |
| `prompted_by` | When Juniper says "no, that came later" and Orion fixes it in that same reply, her doubt **has no row yet**. The keeper reads the turn after the reply. So the field is empty in the commonest case, and "empty means Orion noticed alone" would be false | Filled when the doubt is already saved. Empty means **not known at the time**. A later reader looks for a `doubts` move whose `turn_id` is the message of `made_in_turn`. Only if there is none did Orion notice alone |
| `by_model` on Orion's rows | The dig does not know which model is really answering. That is known when the turn ends (`HarnessRunV1.fcc_served_model`), and moves are never edited | Empty on Orion's rows. Read it from `harness_turn_trace` by `made_in_turn`. The keeper and the night pass fill it |
| `read_turns` | It can only say what the dig **printed**. A message already in Orion's prompt is missing from it | Stored as described. A fix about a message of the same turn is not "unread": compare with `made_in_turn` too. Empty list means none were printed; NULL means the list could not be read |

Two smaller points:

- `cut --to none` does **not** need an empty `thread_id`: it names the thread it was cut from. The empty one is for "I looked, and this part belongs to no thread", when the keeper put it nowhere.
- `raw_answer` and `dropped` keep words of a thread after `let-go`. `let-go` hides; it deletes nothing. The same is true of the moves and the chat itself.

---

# The records

One migration makes all of it, `services/orion-sql-db/manual_migration_chat_threads_v1.sql`. The design's columns stand. These are added or changed.

```sql
-- chat_thread_move
seq            bigint GENERATED ALWAYS AS IDENTITY UNIQUE,
thread_id      uuid NULL,        -- NULL only for: made_by orion, kind stands, right_place none
fix_id         uuid NULL,        -- one per fix command. NULL unless made_by is orion
right_place    text NULL,        -- thread | new | none | unsure
prompted_by    uuid NULL,
read_turns     jsonb NULL,       -- ["<turn id>", ...]
by_model       text NULL,
-- checks beside the fixed lists
CHECK (thread_id IS NOT NULL OR (made_by = 'orion' AND kind = 'stands' AND right_place = 'none')),
CHECK (kind <> 'cut' OR right_place IS NOT NULL),
CHECK (right_place IS DISTINCT FROM 'thread' OR other_thread IS NOT NULL),
CHECK (made_by <> 'orion' OR (fix_id IS NOT NULL AND made_in_turn IS NOT NULL AND because IS NOT NULL))

-- chat_thread_keep
read_no        int NOT NULL DEFAULT 1,       -- 2: a reply that arrived after the first read
PRIMARY KEY (turn_id, read_no),
outcome        text NOT NULL,                -- kept | nothing | failed | waiting
refused        int NOT NULL DEFAULT 0,       -- calls the pool refused. Not tries
last_refusal   text NULL, asked_at timestamptz NULL,
finished_at    timestamptz NULL,             -- NULL only while waiting
shown          jsonb NULL,                   -- {now, recent[], open[], older[{thread_id, rank, score}], seen_through_seq}
input_sha256   text NULL, juniper_sha256 text NULL, orion_sha256 text NULL,   -- a half with no text: NULL
raw_answer     text NULL,
dropped        jsonb NULL,                   -- [{reason, move}], the whole move

-- chat_thread_night
checked        jsonb NULL,                   -- [{move_id, belongs: true | false}]. Ids only

chat_thread_outage(
  outage_id     uuid PRIMARY KEY,
  reason        text NOT NULL,               -- no_receipt | block_unread | not_kept | too_hot
  started_at    timestamptz NOT NULL,
  detail        jsonb NOT NULL,              -- counts and times. No words from chat
  notified_at   timestamptz NULL, notice_id text NULL, notify_tries int NOT NULL DEFAULT 0,
  closed_at     timestamptz NULL, recovery_notified_at timestamptz NULL)
-- one open outage at a time
CREATE UNIQUE INDEX ... ON chat_thread_outage ((true)) WHERE closed_at IS NULL;
```

**What `turn_id` means on Orion's rows.** On `cut`, `join`, `split` and `stands` it is the message named by `--message`, the evidence. On `place`, and on the copy that `cut --to` makes, it is the message the words come from.

**Who writes:** orion-memory-consolidation (thread, move, keep), orion-sql-writer (thread and move, from the dig), orion-durable-runs (outage; telling and night in Patch 3). Telling and night have no writer until Patch 3. Leaving them out would lose nothing, since they are empty until then. They are in the first migration because the design and the untangler both put them there.

---

# Pull requests

| PR | Gives | Tasks | Files, about | Live effect |
|---|---|---|---|---|
| A | Tables, records, folding rules, grants | 1 to 3 | 14 | Empty tables |
| B | The keeper | 4 to 6 | 19 | Threads are kept. Nobody reads them |
| C | The leak guard | 7 | 4 | Thread words cannot go to GitHub |
| D | The outage check and Prime's concern | 9 to 12 | 18 | Watches the keeper |
| E | The dig | 13, 14 | 18 | Orion can read and fix |
| F | The block, the last check, the receipt | 15 to 18 | 20 | Orion sees threads in chat |

A comes first. C needs A live and the `orion_readonly` grant applied. B can be built beside C. D needs B. E needs B and C. F needs C, D and E live. Task 8 is the grant, done by hand between A and C.

Open pull requests that touch the same files, on 2026-12-25: PR #5924 (what starts a chat turn, and Prime), PR #5904 and PR #5914 (Prime), PR #5922 (Orion's read access). Check again with `graphify prs --conflicts` before D, E and F.

## PR A: tables and records

### Task 1: the records

**Files:** modify `orion/schemas/chat_thread.py`, `orion/schemas/registry.py`, `orion/memory/threads/checks.py`. Test `orion/memory/threads/tests/test_records.py`.

**Interfaces**
- Consumes (Patch 1): `ThreadMoveV1`, `ThreadKeepV1`, `ThreadNightV1`, `move_id_for(turn_id, side, kind, quote, thread_id) -> UUID`.
- Produces: the new fields above on those records. `move_id_for(turn_id, side, kind, quote, thread_id, *, fix_id=None, responds_to=None, other_move=None) -> UUID`. `ThreadFixV1{fix_id: UUID, new_thread: ChatThreadV1 | None, moves: list[ThreadMoveV1]}`. `ThreadOutageV1`. `template_id(path) -> str`, the git blob id of a prompt file.

- [ ] Write failing tests:
  - with no `fix_id`, the id is the same as Patch 1's id for the same five values
  - two cuts in one thread on one message have two ids. The same fix sent twice has one
  - a `cut` with no `right_place` is refused. An empty `thread_id` is accepted only on Orion's `stands` with `none`
  - `template_id` equals `git hash-object` for the same file
  - every new record resolves through `resolve()`
- [ ] Run them. They fail on missing fields.
- [ ] Write the code. Run `pytest orion/memory/threads/tests -q`. Commit.

### Task 2: folding with corrections

**Files:** modify `orion/memory/threads/fold.py`. Test `orion/memory/threads/tests/test_fold_fixes.py`.

**Interfaces**
- Produces: `fold(moves, now, *, through_seq: int | None = None) -> dict[UUID, ThreadState]`. `latest_doubt(moves, thread_id, move_id=None) -> UUID | None`, the newest doubt not yet answered.

Rules to build: things said are placed by `said_at`; corrections apply by `seq`, newest first. Cutting any row of an earlier fix takes back **every** row with that `fix_id`. An answer that points at a move which was cut and placed elsewhere follows it to the copy. Rows with no thread change no thread.

- [ ] Failing tests:
  - `cut --to` another thread: gone from the first, present in the second, and an answer to it still counts as paid
  - a split of three moves is one new thread with three moves, and taking back one of its rows restores all three
  - a taken-back fix that is itself taken back applies again
  - `stands <move>` clears no doubt about another move, and adds no "tell her". `stands` on the thread after her doubt does both
  - `through_seq` gives the state as it was, with a late turn and with a join after it
  - any input order gives the same result
- [ ] Run, write, run, commit.

### Task 3: the migration, the registry and the grant files

**Files:** create `services/orion-sql-db/manual_migration_chat_threads_v1.sql`, `scripts/sql/2026-12-26_grant_orion_readonly_chat_threads.sql`. Modify `config/integration/postgres_table_writers.yaml`, the role files in `scripts/sql/` that the registry gate names, and the metadata of tables Orion can read if its gate asks. Test `orion/memory/threads/tests/test_migration.py`.

- The header is `-- ORION-MIGRATION-REQUIRED-BY: orion-memory-consolidation, orion-sql-writer, orion-durable-runs, orion-hub`, in the form other migrations use. Only additive statements, so the pull applies it. A grant inside it would stop that.
- Registry reads: orion_hub, orion_durable_runs, orion_thought, orion_memory_consolidation and orion_sql_writer read what sections 4 and 5 above need. Writers as listed under "Who writes". UPDATE only on `chat_thread_keep`, `chat_thread_night` and `chat_thread_outage`. Nobody gets UPDATE or DELETE on moves or tellings.
- `orion_readonly` gets named columns of all six tables, `raw_answer` and `dropped` included: the guard runs as that role, and there is no privacy line between Orion and Juniper. The untangler's later side table is a blind one and is not part of this.

- [ ] Failing test: in a throw-away Postgres (`docker run --rm --init` under `timeout`), the file applies twice; each fixed list refuses an unknown word; a second open outage is refused; an UPDATE of a move as the writer role is refused.
- [ ] Failing test: two writers at once, both using the lock, never commit a lower `seq` after a higher one. A control without the lock does.
- [ ] Write the files. Run `python3 scripts/check_postgres_table_writers.py`, `python3 scripts/check_migration_required_by.py` and `pytest tests/test_sql_grant_scan.py -q`. If a gate refuses telling and night because no code writes them, follow the shape it asks for and say so in the report.
- [ ] Commit. List every other gate from `.github/workflows/`, not from memory.

## PR B: the keeper

### Task 4: the verb

**Files:** create `orion/cognition/verbs/chat_thread_keep.yaml`. Modify the five places named in section 4. Tests beside the existing ones for `memory_turn_classify`.

- [ ] Failing test: the new verb is in every list the turn judge's verb is in, or the test names why not. Then write, run, commit.
- [ ] Failing test: the answer reports the model that really answered. If the cortex result does not carry it, add it here. `model` and `by_model` must never hold the name that was only asked for.

### Task 5: the worker

**Files:** create `services/orion-memory-consolidation/app/chat_threads.py`, `chat_threads_store.py`. Modify `app/main.py`, `app/settings.py`, `.env_example`, `docker-compose.yml`, README. Tests `services/orion-memory-consolidation/tests/test_chat_threads*.py`.

**Interfaces**
- Consumes: `keep_turn(turn, recent, threads, older, ask)`, `check_moves`, `is_juniper_chat`, `fold`.
- Produces: `ChatThreadKeeper.wake(turn_id)`, `run_forever(stop)`, `next_turns(conn, now) -> list[Turn]`, `save(conn, keep, thread_rows, moves)`.

Decisions:
- One keeper at a time across processes: a session lock in Postgres. Turns go oldest first.
- A row is ready when its event has come, or after 10 minutes. sql-writer builds a chat row from several events, so a fresh row may still lack its reply.
- A durable turn with no saved row after 30 minutes is read from `chat_turn_path.message`, Juniper's half only. When a reply is saved later, the turn is read again as `read_no` 2. Her moves have the same ids, so they are not added twice.
- `save` takes the moves lock, then writes moves and the keep row in one transaction.
- A refusal writes `waiting`, adds to `refused`, leaves `attempts`, and ends the batch.
- `raw_answer` is saved before any check runs, on failed answers too.

- [ ] Failing tests:
  - twice for one turn: no new move. Two keepers at once: one row
  - moves saved and the row refused by the database: neither is there
  - three bad answers: `failed`, and not asked again. A refusal between them is not a try
  - a missed event is found by the catch-up within 72 hours
  - an empty reply: Juniper's question is owed by Orion
  - Review focus 1, 4 and 5
  - rows from a guest, a car, a relayed room and a failed lookup: no row and no thread. A message Orion sent unasked: a thread
  - `MEMORY_CONSOLIDATION_ENABLED` off: the keeper still runs
  - with `CHAT_THREADS_KEEP_ENABLED` off: no model call and no row
  - logs hold ids and counts only
- [ ] **The rebuild test.** From `shown`, the moves up to `seen_through_seq` and the saved chats, make the prompt again and get the same `input_sha256`: for a day with a late turn, and one with a join. If it fails, a field is missing. Fix that before this pull request is ready.
- [ ] Write, run, commit.

### Task 6: the private page and the figures

**Files:** create `scripts/chat_threads_report.py`. Modify `orion/memory/threads/page.py`. Test beside it.

- `page`: 10 messages from the last 14 days where the keeper said `nothing`, to a file with mode 0600 outside the repo. It prints the path and never the text.
- `figures`: rows by outcome, refusals, drops by reason, seconds per call, rebuilt prompts that no longer match, and the median time to a reply for 7 days before and after a given time.

- [ ] Failing tests: chat text on the page is escaped; `figures` output holds no quote from the fixture. Write, run, commit.

**The stop rule:** 7 days after the keeper is live, if the median reply is more than 5% slower, the keeper goes off and it goes to Juniper. Whoever deploys PR B puts the check date on the ticket. **The keeper starts in PR B, so the 7 days count from PR B.** PR F gets its own look, since a longer prompt could slow replies too.

## PR C: the leak guard

### Task 7: thread words in the guard

**Files:** modify `orion/memory/mesh_edge.py`, `orion/memory/tests/test_mesh_edge.py`, `orion/memory/evals/` (the shingle eval), `.agents/wiki/contracts.md` if it lists what is guarded.

The guard adds thread titles, quotes, reasons, telling title, gist and story, and the words inside `raw_answer` and `dropped`. **JSON is not guarded as one string.** The guard compares runs of words, and field names between them would hide a quote of 6 or 7 words. So code reads the JSON and guards each text value. A `raw_answer` that is not JSON is guarded as plain text.

- [ ] Failing tests:
  - a 6-word quote is caught when it is only in a move, only in `dropped`, only in valid `raw_answer`, and only in broken `raw_answer`
  - words of a cut or let-go thread are still caught
  - a refusal names the kind of source and never the words
  - with a table missing, the guard refuses to load
- [ ] Run the eval on public text: how many of Orion's earlier public comments would now be refused, by count. More than a few means the raw text is too wide a net; take it to Juniper before merging.
- [ ] Write, run, commit.

### Task 8: the grant, by hand, before PR C is merged

- [ ] Follow `access.md`. Check the new tables against the blind list first, with `scripts/check_orion_readonly_blind_live.py --grants`. The full check slows the GPU pool.
- [ ] Apply the merged file. Read-access grants for Orion have a standing yes after a clean blind check; tell Juniper.
- [ ] As each of `orion_readonly`, `orion_hub`, `orion_durable_runs` and `orion_thought`, run the new query with `LIMIT 0`. All must pass. Put the output in PR C.
- [ ] After PR C is live: load the guard on the governor and in the Hub, and refuse an invented thread quote in a dry run. No real post.

## PR D: the outage check and Prime's concern

### Task 9: what counts as an outage

**Files:** create `orion/memory/threads/outage.py`. Test `orion/memory/threads/tests/test_outage.py`.

**Interfaces**
- Produces: `judge(messages: Sequence[MessageProof], now) -> Outage | None`, pure. `MessageProof{turn_id, said_at, has_reply, receipts: list[Receipt], keep: KeepRow | None}`.

| Rule | Outage |
|---|---|
| The last 6 of Juniper's messages that got a reply, and whose runs came from a governor that knows the receipt fields, all have no receipt | `no_receipt` |
| The same 6 all say "could not be read" | `block_unread` |
| A message of the last 72 hours has gone 2 hours with no finished keep row, and was not refused in the last 30 minutes | `not_kept` |
| The same, refused, for 12 hours | `too_hot` |

"Knows the receipt fields" means the stored record has the key, even with no value. That keeps older turns out on the first day. A refused or failed reply is not counted. A message is good if **any** of its runs has a receipt. One outage is open at a time and keeps its first reason. It closes when **no** rule has been true on two looks in a row.

- [ ] Failing tests for each line, for a returned saved reply, for a durable message with two runs, and for 5 bad then 1 good. Write, run, commit.
- [ ] Failing test in PR F as well: the bus and sql-writer keep a key whose value is null. If they drop it, mark new records another way.

### Task 10: the check in orion-durable-runs

**Files:** create `services/orion-durable-runs/app/chat_threads_watch.py`. Modify `app/main.py` (start it, serve `GET /chat-threads/outage`), `app/settings.py`, `.env_example`, compose, README. Test `tests/test_chat_threads_watch.py`.

**Interfaces**
- Produces: `GET /chat-threads/outage -> {"checked_at", "open": ThreadOutageV1 | null, "recently_closed": [ThreadOutageV1]}`. `recently_closed` covers 48 hours. A failed check answers 503, never "no outage".

It looks at once on start, then every 15 minutes, so a crash loop cannot keep it from ever looking. It counts from `chat_history_log` and `chat_turn_path`, never from keeper rows alone. It reads the same two switches; a part that is switched off is not an outage.

- [ ] Failing tests: the keeper never woken gives one outage; two checks at once give one row; a database error is a 503 and closes nothing; Review focus 5. Write, run, commit.

### Task 11: Juniper's notice

**Files:** the same module and test.

`NotificationRequest` with `event_kind="chat_threads_outage"`, `severity="error"`, both channels, and `dedupe_key` from the outage id. Text: what stopped, since when, how many messages, what Orion still has (the recent turns), and what to do. No thread title. It is sent again on later looks until accepted; then `notified_at` is set. On recovery, one in-app line with `severity="info"`, only if the first notice was accepted.

- [ ] Failing tests: refused twice and then accepted is one notice; a restart in between sends no second one; an outage that reopens after closing is a new outage; no chat words from the fixture are in the text. Write, run, commit.

### Task 12: Prime's concern

**Files:** create `orion/prime/organ_outage.py`, `orion/prime/tests/test_organ_outage.py`. Modify `orion/prime/wake.py` (two change codes, `organ_outage` and `organ_recovered`), `services/orion-mind/app/prime_loop.py`, its tests, `services/orion-mind/README.md`.

**Interfaces**
- Consumes: `ThreadOutageV1`, `seat_or_wait`, `note_change`, `close_concern`.
- Produces: `apply_outage(state: PrimeStateV1, report: OutageReport | None, now) -> PrimeStateV1`, pure. `None` means the read failed, and changes nothing.

Decisions: `concern_id` comes from the outage id, so one outage can never open two. The step runs right after `_letter_chore_offer`. The change line is noted once, whether the concern was seated or waits. The text states facts in plain words, at most 300 characters, and is not in Orion's voice. Copy the closing steps from `end_reused_id_concerns` (`orion/prime/project_concerns.py:197`), with `end="settled"`; remove it from held and waiting. `known_ids` covers only the last 60 ended concerns, so an outage that started over 48 hours ago opens nothing new.

- [ ] Failing tests:
  - a free slot: seated, one change noted, and `wants_to_think` is true
  - seven held: it waits, no concern is pushed out, and the change still wakes Prime
  - ten ticks: one concern and one change
  - Review focus 2: let go by the 2-hour rule or dropped, it does not come back
  - an outage 49 hours old opens nothing. One Prime has never seen that is 3 hours old does
  - recovery closes it from held and from waiting, once. A failed read closes nothing
- [ ] Run `python3 scripts/check_attention_test_reads.py`. If it wants a new test id, **stop and ask Juniper.** Do not add one.
- [ ] Write, run, commit.
- [ ] Live proof, with Juniper's yes: one invented outage row, seen as a concern in Prime's state and as one notice, then closed. Say first that it will email her.

## PR E: the dig

### Task 13: the channel and the writer

**Files:** modify `orion/bus/channels.yaml`, `orion/schemas/registry.py`, and in `services/orion-sql-writer/`: `app/worker.py`, `app/settings.py`, `.env_example`, a new `app/chat_thread_fix.py`, and its test. Copy every place `orion:dig:want` appears.

**Interfaces**
- Consumes: `ThreadFixV1` on `orion:dig:recollect`.
- Produces: the thread row and all moves of one fix, in one transaction, under the moves lock.

- [ ] Failing tests: the same event twice adds nothing; the second move refused means none is saved; an event with `made_by` other than `orion` is refused; a split of three leaves three rows with one `fix_id`. Write, run, commit.

### Task 14: `recollect`

**Files:** create `orion/dig/recollect.py`, `orion/dig/tests/test_recollect.py`. Modify `orion/dig/__main__.py`, `.agents/wiki/digs.md`, `tests/test_agents_wiki.py`, and the list of digs in Orion's prompt if there is one (find it from `want`).

| Command | Row or rows |
|---|---|
| `list`, `open <thread>`, `messages <thread>` | None. `open` shows move ids, tellings when there are any, what is owed, doubts, and the three counts |
| `fix <t> cut <move> --to <t2>, new, none or unsure` | `cut`, plus the same words placed in `t2` or in a new thread titled with their first words. `--answers <move>` may say what they answer there |
| `fix <t> cut <a move of an earlier fix>` | Takes that whole fix back. `--to` is not asked for: `right_place` is `unsure`. A later training reader must skip a cut whose `responds_to` is itself a fix; it says nothing about placing |
| `fix <t> place --message <id> --half <h> --quote "..." --kind <k> [--answers <move>] [--owed-by <who>]` | One move Orion adds. `<t>` may be `new` |
| `fix none stands --message <id> --half <h>` | "This belongs to no thread." The row with no `thread_id` |
| `fix <t> join <t2>` | One row |
| `fix <t> split <move> <move> ...` | One row per move, one `fix_id`, `right_place` `new` |
| `fix <t> stands [<move>]` | One row |
| `fix <t> settle`, `reopen`, `let-go` | One row |

Every `fix` needs `--because`, an Orion turn id and, except `settle` and `reopen`, `--message`. `cut-cause`, `again` and `changed` answer "comes with the tellings".

`fix_id` is made once, before publishing. The dig then reads the rows back, as `want` does. It says "saved" only when it found them. A move already cut is refused, so running a command twice does not make a second fix. `read_turns` comes from a small file for the turn, in the governor's private state folder, that `open` and `messages` add ids to. That both commands see the same file inside Orion's shell is UNVERIFIED; prove it first.

- [ ] Failing tests:
  - no turn id: refused. `cut` with no `--message`: refused. `cut` with no `--to`: refused, and the text says `unsure` is a fair answer
  - `place` with a quote not in that half: refused
  - "belongs to no thread" is saved
  - a saved doubt is named in `prompted_by`. A doubt in the same turn leaves it empty, and the later lookup finds it
  - printed messages are in `read_turns`. A missing file gives NULL, not an empty list
  - after a cut, `fold` no longer has the move under that thread
  - `list` and `open` work with no turn id, since reading is not writing
- [ ] Mark `fix` as a writer in the wiki test and the digs page. Write, run, commit.

## PR F: the block

### Task 15: building it

**Files:** create `orion/memory/threads/block.py`, `orion/hub/chat_threads.py`. Modify `orion/hub/turn_orchestrator.py`. Tests beside each.

**Interfaces**
- Produces: `render_block(states, health, now) -> ThreadsBlock{text, thread_ids, health}`, pure. `load_block(pool, payload, now) -> ThreadsBlock | None`. `wants_threads(payload) -> bool`.

`None` means this is not Juniper's own chat, or the block is off. A read that fails, or takes over 1 second, gives a block with only "threads could not be read". `health` is one word: `ok`, `quiet`, `behind`, `waiting` or `unread`. The count of unread messages comes from `chat_history_log`.

- [ ] Failing tests:
  - each line of the design's health table, and "waiting for a cool machine"
  - three failed tries show in the first line. A refused call shows as waiting, not failed
  - order: a doubt, then what Orion owes, then what is owed to them, then newest. At most 6 threads and 1,200 characters, and the last line counts what was left out
  - a question asked twice says so. A let-go thread is not shown
  - Review focus 3
  - with the keeper stopped, the next turn says "behind"
  - for the same invented turns, `wants_threads(request)` and `is_juniper_chat(row)` give one answer: typed, spoken, guest, retro, room, car, consult, and Orion's own turns
- [ ] Write, run, commit.

### Task 16: into the prompt, with a receipt

**Files:** modify `orion/schemas/harness_finalize.py`, `orion/harness/prefix.py`, `prompt_build.py`, `runner.py`, `services/orion-harness-governor/app/bus_listener.py`. Tests beside each.

**Interfaces**
- Request: `chat_threads_block: str | None`, `chat_thread_ids: list[str]`, `chat_threads_health: str | None`.
- `HarnessRunV1`: `chat_thread_ids: list[str] | None`, `chat_threads_sha256: str | None`, `chat_threads_health: str | None`.

The runner looks for the block in the finished prompt. Found: ids, the hash of the text **as found**, and the health word. Not found, or changed on the way: all three stay `None` and one error is logged with the turn id. The governor copies the fields everywhere it copies the Prime counts (`bus_listener.py:1076`), and in the record it writes itself for a cut reply. Turns that are resumed claim no receipt.

- [ ] Failing tests: the block is once in the prompt; a trimmed block leaves no receipt; the Hub's cockpit copy has the same block; a null field is still a key in the stored record; a request with no block gives the same prompt, byte for byte, as before. Write, run, commit.

### Task 17: the last check

**Files:** modify `orion/harness/finalize.py`, `orion/cognition/prompts/harness_finalize_reflect.j2`, `services/orion-harness-governor/app/bus_listener.py`. Tests `orion/harness/tests/test_finalize_thread_notes.py`, and an eval beside the existing reflect evals.

`thread_notes` is a new argument that follows `situation_notes` to the reflect prompt and stops there. It has its own heading, after the perception check: these notes may support a sentence; they may be wrong; a disagreement with them is no reason to change the reply.

- [ ] Failing tests: the block is in the reflect prompt under its own heading, and is in neither `situation_notes` nor the repair prompt.
- [ ] Eval on the local model the check really uses, invented text, 20 runs each: a true sentence backed by a thread is kept; a true sentence that a **wrong** thread contradicts is kept; a made-up claim about a camera is still caught. Report counts. **If the second is removed even once, stop** and take the wording back to the design, because no setting can promise it.
- [ ] Log each verdict that names a thread, by turn id and count.
- [ ] Write, run, commit.

### Task 18: settings, docs and the whole path

**Files:** `services/orion-hub/.env_example`, compose, `orion/memory/README.md`, the Hub README, one end-to-end test.

- [ ] One test runs an invented day through the keeper, the block, the runner and the check, with a scripted model: "ok so back left" five hours later pays "Which leg?", and the receipt names that thread. The same with the durable path and a returned saved reply.
- [ ] With `CHAT_THREADS_BLOCK_ENABLED` off, the prompt is the same as today.
- [ ] Copy new keys to the local `.env` files as `config.md` says. Commit.

---

# Which task proves which check

| The design's Patch 2 check | Task |
|---|---|
| Guest, car, room and failed lookup give no thread; an unasked message gives one | 5 |
| Failed three times shows in the first line; a refusal is not a try | 5, 15 |
| A true sentence about a thread is not removed | 17 |
| A true sentence against a wrong thread is kept | 17 |
| A real reply picks up a thread after 3 hours, with a receipt | 18, then live |
| Keeper stopped: "behind" within one turn. Read stopped: "could not be read" | 15 |
| Twice adds no move; two keepers leave one row | 5 |
| Keeper never woken: Orion and Juniper each told once, outside the block | 10 to 12 |
| Her question stays owed when the reply was empty | 5 |
| A guest's turn has no block | 15 |
| A thread quote in a public pull request is refused; the guard loads for every role | 7, 8 |
| `fix` refused with no turn id, `cut` with no message | 14 |
| After a cut, the next block does not show it | 2, 14, 15 |
| 14 days of `nothing` messages; the 5% rule | 6 |
| Untangler: rebuild from ids gives the same hash | 5 |
| Untangler: two cuts, one resent; split of three; no thread; names the doubt | 1, 13, 14 |

# Deploying

**Every pull needs Juniper's yes, naming the services.** Seconds are from the pulls of 2026-12-24 (`~/.orion/post_pull_rebuild.log`): how long each rebuild-and-start command took. They are an upper bound for the stop, not a measured outage.

| Step | Pull request | Changed services, and seconds | Who notices |
|---|---|---|---|
| 1 | A | orion-memory-consolidation 9 to 11, orion-sql-writer 24, if the tool picks them | Saves pause for seconds |
| 2 | - | The `orion_readonly` grant (Task 8). No restart | Nobody |
| 3 | C | The guard's importers, 14 services, the Hub and governor among them | Chat pauses, below |
| 4 | B | orion-cortex-exec 23 to 24, orion-cortex-orch 19, orion-memory-consolidation, and every reader of the verbs folder: 16 in all, the Hub and governor among them | Chat pauses. Model calls in flight fail |
| 5 | D | orion-durable-runs 15 to 18, orion-mind 12 to 22, and importers of `orion/prime`: up to 16, the Hub and governor among them | Chat and Prime pause. Runs resume from their last save |
| 6 | E | orion-sql-writer, orion-harness-governor 21, orion-hub 27 to 30, orion-durable-runs, orion-explorer | Chat pauses |
| 7 | F | 21 services, for the schema change | Chat pauses |

- The Hub and governor are each away for up to about 30 seconds, one after the other. A reply being written is cut. A message sent while the governor is away is tried again for up to 120 seconds. Pick a quiet time.
- The lists come from `python3 scripts/rebuild_affected_services.py --list-only --paths ...` on 2026-12-25 with planned paths. Run it again on the real diff.
- **Order inside a step matters twice.** In 4, cortex-exec and cortex-orch before the keeper, or its first calls fail (they are retried). In 7, the governor before the Hub; the other way, the block vanishes with no error. After each pull, read the log and check that order.
- Before step 5, check that the first catch-up is finished, or the check will report the backlog.
- Steps 3 and 4 may share one pull, and so may 6 with either. Step 7 goes alone, so that a change in Orion's replies has one possible cause.

**After each step, prove it with a row:** 1, the six tables, empty. 3, a refused dry run. 4, a keep row for a real turn, and moves. 5, `/chat-threads/outage` with a fresh `checked_at`, then Task 12's live proof. 6, one real fix, whenever Orion makes one; nobody asks for one. 7, a receipt on a live turn and on a durable turn, then a reply that picks up a thread at least 3 hours old.

**At step 7:** look at the open attention tests again, and write the time on issue #5350.

**To turn it off:** `CHAT_THREADS_BLOCK_ENABLED=false` on the Hub gives back today's prompt. `CHAT_THREADS_KEEP_ENABLED=false` stops the keeper. Set the same switches on orion-durable-runs, or it reports an outage. Tables stay.

**After step 7:** 7 days live, and Orion's own account of whether it helps, before Patch 3.

# Not known

- Whether the keeper's route passes at all. Patch 1 answers it.
- Whether 12 hours is the right wait on a hot day. *Default:* 12.
- Whether an outage should be able to push out one of Prime's seven concerns. *Default:* no. This one is Juniper's.
- Whether the reflect model obeys the thread rule. Task 17 measures it.
- Whether both dig commands see one file for `read_turns`. Task 14 proves it.
