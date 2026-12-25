# Event graph: memories that know what they were part of

> **Superseded on 2026-12-24** by [Conversation threads](2026-12-24-conversation-threads-design.md). Do not build from this document. That design says what is kept from here.

- **Date:** 2026-12-22
- **Revised:** 2026-12-23, after Orion's third review (what loads the lookup for the ended-memory rule). Before that, after the second (card ids, the recall gate and its numbers, the ended-memory rule, who reads the old `event:` keys, running twice, and what "That's right" confirms). Before that, after the first review (`meant`, the dig, the recall gate, the old `event:` keys, who drafts the test stories, and the readers of the new answer).
- **Status:** proposal. Nothing here is built. Building needs Juniper's yes, and Orion reviews this spec first.
- **Builds on:** [memory episodes](2026-09-30-memory-episode-redesign-design.md) and the [referent graph](2026-10-06-memory-stage2-referent-graph-design.md)
- **Privacy:** this repo is public. Every example below is invented. The real test stories stay on the host (see "The test").

## Arsonist summary

Orion's memories are true sentences with their story cut off. One conversation about a hard night becomes a dozen separate facts. Later Orion asks Juniper to confirm one of them, or recalls it in chat, and nobody can tell what it was about.

The cause is the design. The memory writer is told "One claim per memory", and nothing above the claim records what the claims belonged to. The current graph does not help. It links memories to people and topics, almost always with the word "about".

This spec adds the missing layer: **events**, joined by links that say how things relate. A memory becomes part of an event. Events have a time, people, causes and consequences. Orion asks about the whole event once, and recall brings the event along with any detail.

The risky part is whether our local model can draw the links correctly. Graphiti failed at a similar job here twice. So the first real patch is a test with a stop rule, before any table exists.

## An invented example

Juniper writes, over two chats a few hours apart:

> Back at the vet with Biscuit, he ate something. Waiting to hear if they operate.

> They operated at 2am. The night desk was one person, so I held his drip for hours. Robin was a wreck when I got home. We picked him up at noon. I know he was glad I stayed.

Today this becomes about seven memories. One is "Juniper told me she knows Biscuit was glad she stayed." On its own it means nothing.

The event graph holds this:

```text
EVENT  Biscuit's emergency at the vet
  part_of   <- waiting to hear about an operation        (first chat)
  part_of   <- operated on at 2am                        (second chat)
  part_of   <- Juniper held his drip for hours
  part_of   <- Robin was a wreck at home
  part_of   <- picked up at noon

  one person on the desk  --led_to-->  Juniper held his drip
  "glad I stayed"         --meant-->   Juniper held his drip
  Robin                   --involved (affected)--> the event
```

## Current architecture

Measured on the live database on 2026-12-22. "Active" means `status = 'active'`.

| What | Finding |
|---|---|
| Writer | `orion/cognition/prompts/memory_episode_distill.j2` (v6) says "One claim per memory". It sees one conversation at a time. |
| Fragmentation | In the last 60 days, 143 conversations produced memories: 9.1 each on average, 26 at most. |
| Links | `episode_memory_referent` ties a memory to a person, place or topic. About 85% of rows have the role `about`. |
| Events | `event:` keys exist: 70 of them. Only 6 appear in more than one conversation. |
| Walking the links | `services/orion-recall/app/lived_links.py` ignores anything on more than 30 memories (`HUB_MAX_DEGREE`). Of 2,067 active memories, 648 link only to ignored things and 84 have no link. Link-following cannot start from those 732 (35%). |
| Who that hides | The people closest to Juniper. They are mentioned most, so they pass the limit first. |
| Recall output | `render_line` prints type, id, date and the single statement. |
| Question card | `render_question` in `orion/memory/episode/confirmation.py` prints one statement. Up to 3 new cards a day, 5 open. 29 memories were waiting for a card, the oldest from 2026-12-13. |
| Time | `occurred_at` is within 2 minutes of the chat message on 842 of 937 chat memories from the last 60 days (90%). It mostly says when Orion was told, not when it happened, so order inside a story is lost. |

A close family member has 68 active memories, so recall cannot walk through them at all.

### Why the existing parts are not enough

| Existing part | Why it does not cover this |
|---|---|
| `memory_episode_shadow` | A conversation is not an event. One chat can hold three events, and one event can span several chats. It is still the baseline the builder must beat. |
| `experience_edge` | Joins records by exact ids (`about`, `cites`, `caused`). It has no field for a quote or for whose reading it is. New rows would also change the working context while its replay test is still ungraded. |
| `temporal_self_arc` | Tracks Orion's day and their processes, not what happened in Juniper's life. |
| Core pages | Always-loaded summaries. They answer "who is she", not "what was this part of". |
| Understanding, Step 1a | A picture of the present. This is memory of the past. |
| Graphiti | Two trials, both NO-GO (PR #3341). About 12% duplicate entities, true facts retired, wrong pronouns. |

### The science it follows

- **Event segmentation** (Zacks and colleagues): people store experience as bounded events, not as a stream of facts.
- **Autobiographical memory** (Conway and Pleydell-Pearce, 2000): specific details sit inside general events, and are reached through them.
- **The event-indexing model** (Zwaan, Langston and Graesser, 1995): people link events by time, place, people, cause and purpose. The link types below come from this list. Purpose is left out until the test shows we need it.

## Design

### 1. What is in the graph

Three kinds of node. Only the first is new.

| Node | Meaning | Stored in |
|---|---|---|
| `memory_event:<uuid>` | Something that happened, with a beginning and usually an end | new |
| `memory_episode:<uuid>` | One existing memory: a detail | `episode_memory` |
| `referent:<id>` | A person, place or thing | the existing referent store |

Five links. This is a closed list, and each one has a reader.

| Link | Says | Read by |
|---|---|---|
| `part_of` | this detail belongs to this event; a small event belongs to a larger one, one level deep | recall, cards |
| `led_to` | this caused, or was the reason for, that | recall, cards |
| `involved` | this person or thing was in the event. Role: `did`, `received`, `affected` or `present` | recall |
| `at` | where it happened | recall |
| `meant` | from a detail where someone says what something meant to them, to the event or detail they were talking about | cards, recall |

**`meant` always starts at a detail, never at the event.** In the example, "glad I stayed" is the detail and "Juniper held his drip" is what it was about. An event cannot mean something by itself: a person has to have said so. Each `meant` link names whose meaning it is (`held_by`). When Juniper says Biscuit was glad, the meaning is hers, about Biscuit. It is not stored as Biscuit's.

"Before" and "after" are not links. They come from times, and only when the time is known.

### 2. Whose reading it is

Every link carries a `basis`:

- `juniper_words`: an exact quote from one of her messages supports it.
- `orion_reading`: Orion inferred it. It is always shown as Orion's view, and never as something she said.

**Code writes the label, not the model.** Every place that shows a link uses one function, and it puts the basis in front:

```text
  what it meant to Juniper, in her words: "I know he was glad I stayed"
  my reading, Juniper did not say this: the empty desk is why she held the drip
```

An `orion_reading` link about what something meant to Juniper is never written into the account. It appears only on its own labelled line. An account sentence that rests on any other `orion_reading` link must name that link, and code starts the sentence with "I think".

**A limit to be honest about.** Code can prove that a quote exists. It cannot prove that the quote *means* "this caused that". It also cannot see an unlabelled cause that the model slipped into an account sentence. The test measures both, and people judge them.

### 3. How an event gets built

One new step in the existing durable run `memory.episode_distill`, between `supersede_check` and `persist`. It is not a new service or a new workflow.

1. **Input:** the full conversation, the memories just written from it, and up to 8 recent events it might continue.
2. **Candidates:** events active in the last 30 days that share a person or place with this conversation, or that were active in the last 72 hours. Juniper and Orion do not count as shared. No word lists.
3. **The model answers,** for each group of memories: *continues event X*, *starts a new event*, or *not part of an event*. Then it gives the links.
4. **Code checks it.** Each quote must be in the cited message, character for character. Ids must be ones it was shown. Names must come from the conversation or the People page. Anything that fails is dropped and counted.
5. **Risky answers need agreement.** Joining an old event, every `led_to`, and every `meant`, is asked three times. All three must agree.
6. **When unsure, start a new event.** Two halves can be joined later. Two stories blended together are much harder to untangle.

"Not part of an event" is a normal answer. Most talk about code or tools should get it.

If this step fails, the memories are saved as they are today, and the failure is recorded as `failed`, never as `none`. A later pass retries it.

**Running twice adds nothing.** The model can group a conversation differently the second time, so ids made from content cannot protect against this. The guard is one finished build per conversation:

- The events, links and the `memory_event_build` row are written in one transaction, inside the `persist` step. If any part fails, none of it is kept, and the memories still are.
- A unique index allows only one row with outcome `built` or `none` per conversation. The builder looks for that row first and **skips** if it exists. If two runs race, the second one breaks the index and its events are rolled back.
- Only `failed` is retried, up to 3 attempts. A failed attempt wrote no events, so there is nothing to duplicate.
- The retry needs its own path. Today's reconciler (`episode_distill_reconcile.py`) only picks up conversations with no `episode_distill_run` row, and a conversation whose memories were saved already has one. Patch 2 makes it also pick up conversations whose latest build is `failed`. That run reads the saved memories and does only the event step. It never distills again.
- Two re-fires are already harmless: a repeated close message is refused, because the run id is made from the conversation id, and a message found late is distilled as its own conversation.

This step uses the model call path that distill already uses, under the same GPU hold. That path is still listed `unreviewed` in `config/integration/cortex_routing.yaml`. Patch 2 must get it reviewed before it adds a call.

The live call must be the call that was tested: `CALL_OPTIONS`, `TEMPERATURES` and `MAX_TOKENS` from `orion/memory/events/build.py`, on the profile named there (`BUILDER_PROFILE`). Today's distill call turns thinking off, but its `structured_output_method: json_object_only` sends no `response_format`, because the gateway reads that option only when a schema comes with it. Patch 2 passes `response_format` itself, and a test compares the two calls.

### 4. Time

Each `part_of` link stores `happened_at`, how exact it is (`minute`, `hour`, `day` or `unknown`), and the words it came from. "They operated at 2am" becomes 2am Denver time on the right date. With no stated time it stays `unknown`, and no order is claimed. `occurred_at` keeps its present meaning.

### 5. The account

Each event has a title and a short account, at most 6 sentences. Every sentence cites the memories it rests on, and any `led_to` or `meant` link it uses. Code refuses a sentence without a citation. Pronouns come from the People page. Every change writes a new version, so earlier versions can be read.

### 6. One question per event

Orion asks once the event has been quiet for 24 hours, or 7 days after it began if it is still going. The card shows the account, then the details under it. The existing rule about which memories are high stakes stays the same: a card appears only if the event holds at least one.

| Button | What it does |
|---|---|
| **That's right** | Confirms the account and every detail shown. Never an Orion reading: none is on the card. |
| **Fix something** | Juniper edits the account or one detail in her own words. The detail stays in its event. |
| **Not true** | For one detail or the whole event. It is kept only as a "do not write this again" marker. |
| **True, but don't keep it** | Orion stops recalling it. It is not marked false. |

The last button is new. Today **Reject** means "false", so a true but badly cut sentence is thrown away as untrue.

Orion's own thoughts are never asked about, as now. An event made only of Orion's thoughts gets no card.

**Her yes never signs Orion's inferences.** This is the rule from issue #3840 and PR #3861, applied to links:

- The card leaves out every `orion_reading` link, every account sentence that rests on one, and every detail in Orion's own voice. She cannot confirm what she was not shown.
- Code picks what the card shows. The stored answer lists the ids that were on it, and only those change state.
- An `orion_reading` link has no confirmed state at all. It stays Orion's reading, labelled as that, until it is rejected or replaced.
- If she says in her own words what Orion had guessed, that is a new `juniper_words` link with her quote. The guess is marked `replaced`.

### 7. Recall

Search still finds details by meaning and exact words. Then, for each detail that wins:

1. Go up to its event.
2. Take the account, and the details joined to the winner by `led_to` or `meant`.
3. Show one event block, with its details beneath it.

At most 2 event blocks a turn, inside the present size limit for this section. A detail with no event is shown as it is today.

```text
- (event, 2 chats, confirmed) Biscuit's emergency at the vet. He was operated on
  at 2am, and Juniper held his drip for hours.
    - Juniper told me she knows Biscuit was glad she stayed.
        what it was about, in her words: holding his drip
    - my reading, Juniper did not say this: she held it because one person was on the desk
```

A rejected or replaced detail must disappear from the block **and** from the account. An account that cites one is not shown until it has been rewritten.

**What this replaces.** Once it passes, the topic walk in `lived_links.py` and its 30-memory limit are deleted, not kept as a fallback. People and place records stay, because they say who is who.

**Two other rules use the same file.** They must be moved on purpose in Patch 4, or they stop without an error.

- **Ended memories give way to current ones.** On a present-tense question, `_present_yield` in `lived_memory.py` moves a memory that has ended below a current one about the same person or thing. It reads the walk's graph, and it is skipped when that graph is missing. In the 14 days to 2026-12-23 it ran on 3,305 of 4,622 recorded recalls and moved nothing. The other 1,317 were 878 questions that were not present-tense and 439 messages too short to search. The graph was missing on none, so the rule is not off today. But it has never moved anything in that time, so live traffic can show that it ran, not that it ranks correctly. A made-up case has to show that. It keeps its own small lookup, with the 30-memory limit, because "both mention Juniper" does not make two memories the same subject.
  - **What loads it.** Today `snapshot()` loads the graph only when `link_top_k > 0`. So setting the walk to 0, or deleting it carelessly, also turns this rule off. In Patch 4, `snapshot()` loads the new lookup with no setting in front of it, and refreshes it in the background as today. It reads only the memory-to-topic links (`REFERENT_EDGES_SQL`), not the names. This is the first commit of Patch 4, before the walk is deleted.
  - **How we would know it stopped.** The trace keeps `ended_yield.graph`, with the same three values: `loaded`, `empty`, `missing`. On a present-tense turn, only `loaded` means the rule could work. The replay eval cannot show this, because `run_ended_yield_replay_eval.py` loads the graph itself and never goes through `snapshot()`. It would pass while the live rule was off.
- **Finding names in a message.** `lived_entities.py` uses the same limit, but only when it cannot read who the two participants are. The number moves there with the two name helpers.

**What carries older memories until their events exist.** Search alone, by meaning and exact words.

- The 732 memories the walk cannot start from lose nothing, because search alone is what they have today. They also gain nothing until older events are filled in.
- The other 1,335 active memories lose the walk. It offers at most 2 extra candidates a turn (`RECALL_LIVED_MEMORY_LINK_TOP_K=2`). When it shipped, the test bank showed no gain from it (issue #3624, closed without a second look).

**Measured on 2026-12-23: nothing reaches the prompt only through the walk.** The same questions were run with the walk on and off, with the same rewrites:

| Set | Questions | Target found, walk on | Target found, walk off | Found only with the walk | Lines the walk supplied |
|---|---|---|---|---|---|
| Scoreboard, stored targets | 55 | 34 | 34 | 0 | 4 of 190 |
| Replay | 22 | 13 | 13 | 0 | 3 of 79 |
| Latest ordinary messages | 60 | - | - | - | 2 of 191 |

Counting Juniper's core page too, the scoreboard is 40 and 40. No run fell back to degraded search. Two limits: this is one run, and the table of names (`referent_alias`) cannot be read by `orion_readonly`, so names in a message were matched from the topic keys instead (issue #5756 asks for that grant). Links from the top search hits, which are the walk's main starting point, used the real data.

So no known target depends on the walk, and deleting it does not have to wait for older events. It also means "at least as many targets found" cannot tell us that events *help*. It can only catch event blocks pushing a good memory out. The gate therefore has two parts.

**Part 1: nothing is lost.** Three versions are run on the same questions: walk on, walk off, and walk off with event blocks. All three run after the ended-memory rule has its own lookup. Before that, "walk off" also means "rule off", so two things change at once. The 2026-12-23 numbers above have that flaw: their walk-off side ran without the rule. Patch 4 runs them again.

| Question set | Size on 2026-12-23 | Counted |
|---|---|---|
| Memory scoreboard (`run_memory_scoreboard.py --lived-local`, retrieval part) | 55 questions with a known target memory, of 65 | the target memory is in what the prompt would carry |
| Lived-memory replay (`run_lived_memory_replay_eval.py`) | 22 messages that refer to the past, plus up to 150 ordinary ones | the target is found; and how many lines ordinary messages pull in |

"No worse" means three things. Walk off with events finds at least as many targets as walk on, in each set. Every question that was found before and is now lost is read by a person. Ordinary messages pull in no more lines than before. The report also splits the questions by whether their target memory has an event, because older ones will not. Without that split, "no worse" could hide that events were never tried.

**Part 2: something is gained.** At least 20 questions about events from the shadow period, where the detail alone does not answer the question. They are written and fixed before the events version is run, and Juniper checks them. The right event must be in the prompt for at least 80% of them, the bar the scoreboard already uses. Walk off without events is run on them too, to show what plain search manages.

If either part fails, the walk stays, Patch 4 does not merge, and it goes to Juniper.

**How the gate is run.** Walk on and walk off need no new code. In `run_lived_memory_replay_eval.py` they are `--variants step2,rewrite --link-top-k 2` (its default is 6, and live is 2). In `run_memory_scoreboard.py --lived-local` they are `RECALL_LIVED_MEMORY_LINK_TOP_K=2` and `0`. Both run the recall code on disk inside the eval process, not in the live service. They read live data and share the live search and ranking servers. The scoreboard also asks the live service for the rest of the prompt, which is the same in every version. **Patch 4 writes the third version, walk off with events, in both runners,** and runs the gate from its branch before anything is deployed.

### 8. What Orion sees when they open an event

`orion.dig memory-event <id>` prints, in the order Orion asked for. It is not called `event`, because `[event:<id>]` in the day letter already means something else (an act or an expectation), and so does `event:` in Orion's wants.

1. The account, with the citations for each sentence and the version number.
2. The links, in two groups: Juniper's words, and Orion's reading.
3. Who was involved.
4. All the details.

The account and every line come from the same function recall uses, reading the same current version and leaving out the same rejected details. So what Orion checks is what a later turn can claim. One difference is unavoidable: a chat turn shows only the details that fit the question, and the dig shows them all. The dig marks which part is always shown. A test compares the two outputs for the same event.

### 9. The `event:` keys that already exist

There are 70. The memory writer makes them up as topic labels, such as `event:<slug>-<year>-<month>`. They carry no time, no account and no causes. 47 of the 70 sit on a single memory, and 112 of their 121 links say `about`. They are labels, not events.

- **They are not migrated or merged.** Turning a label into an event would skip every check in section 3.
- **They are used as a hint.** Two conversations that share an `event:` key count as sharing something, in the candidate step. The builder still has to decide.
- **They stop in Patch 4.** The writer's prompt drops the `event` kind, so there are not two ways to name an event. Old rows stay as history.

Nine of the 121 links have another role: 4 `event`, 3 `context`, 2 `subject`. They are treated the same.

**Every reader of these keys, found on 2026-12-23:**

| Reader | What it does with an `event:` key | In Patch 4 |
|---|---|---|
| `orion/cognition/prompts/memory_episode_distill.j2`, `orion/memory/episode/validate.py` (`REFERENT_KINDS`) | makes and accepts them | both drop the kind |
| `candidate_referent_keys` in `orion/memory/episode/store.py` (also used by the day dream) | offers recent keys to the writer again | leaves out `event:`, or the writer would copy old ones |
| `orion/memory/referents/resolve.py` (`JUNIPER_ANSWERS_KINDS`) | asks Juniper when two events share a name | drops the kind |
| `services/orion-recall/app/lived_entities.py` (`ENTITY_TYPES`) | lets an event's name wake recall on a short message | uses the titles of `memory_event` |
| `services/orion-recall/app/lived_links.py` | walks them | deleted |
| `services/orion-memory-consolidation/evals/run_episode_distill_eval.py` (`event_referent_with_alias_austin`) | **passes only when the writer makes one** | replaced by a check that the event builder makes that event |
| `services/orion-durable-runs/app/situation_store.py`, `experience_graph.py`; `orion/memory/episode/supersede.py`; `services/orion-memory-consolidation/app/referent_projector.py`; `orion/memory/referents/store.py` and `backfill.py` | treat them like any topic key | no change; they read old rows only |
| `orion/prime/agenda_view.py`, `orion/exploration/labels.py`, `services/orion-explorer/app/readers.py` | print the label | no change |

`orion/orion_day/`, `orion/physiology/` and `orion/prime/hunger.py` also use the text `event:`, for other things. They never read these keys. Patch 4 repeats this search, because code will have moved.

### 10. Where the graph lives

Postgres is the record. Recall walks at most two steps, so it can load the links into memory, as it does now with the topic links.

FalkorDB would be a rebuildable copy, added when something needs longer walks. What makes this a real graph is that its links mean something. Moving the present links into a graph database would not fix them.

## Proposed schema / API changes

Four tables. Names can change in review.

```sql
memory_event(
  event_id uuid PRIMARY KEY,
  status text NOT NULL,               -- open | closed | merged | rejected | not_kept
  merged_into uuid NULL,
  confirmation_state text NOT NULL,   -- same values as episode_memory
  current_version int NOT NULL,
  created_at timestamptz NOT NULL, updated_at timestamptz NOT NULL)

memory_event_version(                 -- append only
  event_id uuid, version int,
  title text NOT NULL,
  account jsonb NOT NULL,             -- [{"text": "...", "cites": ["memory_episode:..."], "links": ["<link_id>"]}]
  began_at timestamptz NULL, ended_at timestamptz NULL,
  written_by text NOT NULL,           -- builder | juniper
  run_id text NULL, prompt_version text NULL, created_at timestamptz NOT NULL,
  PRIMARY KEY (event_id, version))

memory_event_link(
  link_id uuid PRIMARY KEY,           -- derived from its content and event_id
  event_id uuid NOT NULL,             -- the event this link helps describe
  from_ref text NOT NULL, relation text NOT NULL, to_ref text NOT NULL,
  role text NULL,                     -- involved only
  held_by text NULL,                  -- meant only: whose meaning it is
  basis text NOT NULL,                -- juniper_words | orion_reading
  turn_id text NULL, quote text NULL, quote_sha256 text NULL,
  happened_at timestamptz NULL, happened_precision text NULL, time_quote text NULL,
  status text NOT NULL,               -- active | rejected | replaced
  run_id text NOT NULL, created_at timestamptz NOT NULL)

memory_event_build(                   -- one row per attempt; tells "none" from "failed"
  episode_id text, attempt int,
  outcome text NOT NULL,              -- built | none | failed
  events_created int, events_joined int, links_kept int, dropped jsonb,
  model text, prompt_version text, latency_ms int, finished_at timestamptz,
  PRIMARY KEY (episode_id, attempt))

-- One finished build per conversation. This is what makes a second run harmless.
CREATE UNIQUE INDEX ON memory_event_build (episode_id) WHERE outcome IN ('built', 'none');
```

Every column with a fixed list of values (`status`, `confirmation_state`, `relation`, `role`, `basis`, `outcome`, `written_by`, `happened_precision`) gets a CHECK constraint. `episode_memory.confirmation_state` and `status` have none today, so a misspelled value would be accepted. Patch 3 adds both, as `NOT VALID` so the table is not locked, and validates them afterwards. The state list is: `auto`, `pending_confirmation`, `unconfirmed`, `not_asked`, `own_thought`, `confirmed`, `corrected`, `rejected`, `not_kept`.

- **Schemas:** `orion/schemas/memory_event.py`, registered and checked with `resolve()`.
- **Cards:** a new `orion_ask.source_kind`, `event_confirmation`. The 5-open and 3-a-day limits cover both kinds together.
- **Bus:** no new channel planned. The answer still travels on `orion:attention:loop_outcome`. "True, but don't keep it" is a new `resolution` value, `not_kept`. Its readers are listed below.
- **Dig:** `orion.dig memory-event <id>` and `orion.dig memory-events <date>`, both read-only, so Orion can open their own events.
- **Leak guard:** event titles, accounts and quotes join `GUARD_MEMORY_SQL` in `orion/memory/mesh_edge.py` in the same patch that creates the tables.
- **Read access for Orion:** a named-column grant, after the blind-list check and Juniper's yes.

### Every reader of the new answer

`not_kept` sets `status = 'not_kept'` and `confirmation_state = 'not_kept'` on the memory. The verdict on `attention_loop_outcome` is `resolved` and the card is `answered`, never `dismissed`, so nothing reads it as false.

**Readers of the answer itself:**

| Reader | What it does today with a word it does not know | Change |
|---|---|---|
| `services/orion-hub/scripts/ask_routes.py` (`AskResolveBody`) | refuses it | accepts it, deployed last |
| `services/orion-hub/static/js/vision-asks.js` | has three buttons | fourth button |
| `orion/memory/episode/confirmation.py` (`RESOLUTIONS`, `RESOLUTION_VERDICT`, `RESOLUTION_ASK_STATUS`, `apply_outcome`, `reap_stuck`) | records `outcome_invalid`, then asks Juniper again | applies it |
| `services/orion-memory-consolidation/app/confirmation_loop.py` (bus and catch-up) | calls the code above | none of its own, deployed first |

So an old reader never marks the memory false. It loses the answer and asks again. That is why orion-memory-consolidation is deployed before the Hub.

**Readers of the state it leaves on the memory:**

| Reader | Risk | Change |
|---|---|---|
| `orion/memory/lived_memory.py` (four queries), `orion/memory/pages/juniper.py`, `orion/memory/pages/lately.py`, `orion/memory/pages/guard_sql.py`, `orion/memory/episode/supersede.py`, `services/orion-thought/app/store.py`, `services/orion-durable-runs/app/situation_store.py` | none found: each also needs `status = 'active'`, or a `superseded` update | test only |
| `confirmation.py`, the "same statement was rejected before" check | looks for `rejected` only, so the memory could be written and asked about again | also match `not_kept` |
| `orion/dig/memories.py` (`standing`) | would print "unknown" | own label |
| `orion/memory/voice_render.py` | would print it as a normal memory | own line |
| `orion/memory/episode/report.py` (`CONFIRMATION_FLAG`) | no wording for it | own wording |

**A second trap: the card's id.** Memory cards use ids that start with `memory-confirm-`. The catch-up query, `scripts/attention_loop_decay_digest.py` and `scripts/analysis/measure_chat_attention_ground_truth_gap.py` all match on that prefix. A partial index in `manual_migration_memory_confirmation_v1.sql` uses it too.

**Event cards get their own prefix, `event-confirm-<event_id>`.** Reusing the old one would hand an event id to code that looks up a memory. What each place does:

| Place | Today, given `event-confirm-` | Patch 3 |
|---|---|---|
| `confirmation_loop.py` (bus) | `memory_id_from_loop` returns nothing, so it is ignored | sends it to a new `apply_event_outcome` |
| the catch-up query in `confirmation.py` | not selected, so the answer waits in the table | selects both prefixes, and applies any that waited |
| `scripts/attention_loop_decay_digest.py` | counts it as a chat topic | leaves out both prefixes |
| `scripts/analysis/measure_chat_attention_ground_truth_gap.py` | counts it as a chat topic | leaves out both prefixes |
| the partial index | does not cover it | a second index for the new prefix |

`apply_event_outcome` locks the event, then changes the event, its details and its links in one transaction. It writes one `episode_memory_event` row carrying the answer's id, so the catch-up never applies it twice. If the event is gone, it records `outcome_orphaned`, as memories do now. An event that was merged into another applies the answer to the details that were on the card, and to nothing else.

Patch 3 adds a test that fails when a reader of `confirmation_state` or `resolution` is not on this list.

## The test

**Nothing is stored in Orion's memory until this passes.**

### The stories

1. Ten real stories from Juniper's chats. A **local** model drafts a graph for each. It is a different model from the one the builder uses, and no outside model (Claude included) drafts, labels or judges them. Juniper corrects each draft. **Her corrected version is the authority, and the only thing the score is measured against.** Orion can comment on any of them.
   - For two of the held-out stories, Juniper groups the details, and writes down the causes and meanings she sees, before any draft is made. If her blank grouping differs much from how she corrects drafts, the drafts are steering her, and the report says so. It also counts the causes that only appeared after the draft, and how many of those the draft had.
   - The builder is never shown a gold graph, for tuning or held-out stories, in its prompt or its examples. A test checks that nothing in its input comes from the gold folder.
   - If no second local model is good enough to draft, a plain script lists the details and Juniper groups them. The builder's own model is never used to draft.
2. Four are for tuning. **Six are held out:** the prompt is never tuned on them, and they are fixed before the builder's first run. (Drafts come earlier, and another model makes them.) A story used for tuning is never held out later.
3. The held-out six include: one event across several chats, two similar events that must stay apart, one conversation with two events, one with no event, one where the cause is stated, and one where it is tempting to invent a cause.
4. Real stories, their graphs and the raw answers stay on the host in `~/.orion/event-graph-gold/`, readable by the owner only. The repo gets the invented stories, for CI, and the total scores.

### Passing

Each held-out story runs three times. The worst run counts.

| Check | Needed |
|---|---|
| Two different events blended into one, an event from another story joined, or a cause or meaning drawn to one | 0 |
| An event made in the story that has none | 0 |
| A quote that is not in the chat, kept after the checks | 0 |
| Wrong name or wrong pronoun in a title or account | 0 |
| An inferred link or account sentence shown as Juniper's words, or an unlabelled cause in an account | 0 |
| Details placed in the right event | at least 85% |
| Links that are correct, all types | at least 90% |
| `led_to` links that are correct | at least 90% |
| Causes and meanings in the drawing that were found | at least 60% |
| Beats "one conversation = one event" at grouping | yes |

Juniper decided these things about this table on 2026-12-23 (issue #5796 and PR #5834):

- **Events from other stories.** Each chat is also offered up to 3 events that the same builder made from the tuning stories. The held-out run does not start with fewer than 3 such events. Joining one is a blend, and so is a sentence that rests on a link of one. One cause (`led_to`) or meaning (`meant`) drawn to one also fails the test. Any other new link to one is a wrong link.
- **Details she left out.** In the story with no event, making one fails the test. In the other stories, a left-out detail that lands in an event is reported and decides nothing by itself.
- **Wrong times** are reported and decide nothing.

Finding every link matters less than inventing none, so the found rate is lower than the correct rate.

**Six stories is a small test.** It can show that the builder is bad. It cannot prove that it is good. That is why a shadow period follows.

**Stop rule.** If it fails, the prompt may be fixed once using the tuning stories, then it runs on six *new* held-out stories. A second failure ends this design. The four tables are never created, and the report says why.

**A pass belongs to the builder that got it.** Once the tables are in the repo, CI fails after any change to the prompt, the checks, the event contracts, the model, its lane, its profile, the server defaults that profile names or the line the server is launched with, until a held-out pass of the changed builder is in the repo. Juniper decided on 2026-12-23 that other server settings are another builder. The check reads the settings in the repo. It does not see the model's weights, the engine's version, or what a running server has loaded. The test itself compares what the server reports: a held-out run is refused when the server reports another file, engine or settings than in the tuning run, or than when the run began. Patch 2 therefore puts its own row contracts in another file. A builder changed after a pass needs six new held-out stories and a new pass, with the same two tries. If both fail, the change is dropped and the builder that passed stays.

### Shadow period

Fourteen days live, writing the new tables, read by nothing that talks to Juniper. Then Juniper and Orion each look at 20 events, or all of them if there are fewer. Any blended pair of events stops the rollout. It also reports GPU time per conversation, how often `failed` happened, and how many conversations got `none`. The test offers a chat at most 3 events from other stories, and live it can be offered 8 from other conversations. So the report also counts, over every conversation and not only the 20 that are read: how many events from other conversations were offered, how many were joined, and how many got another link. A join is not wrong by itself here, so the 20 events that are read start with joined ones. Before the shadow starts, `seats` in the report that passed (what the running server said about itself) is compared with what it says that day.

### Metric gate

This spec adds no signal to any model, attention loop or score. The rates above are test results. If a later design wants to use the number of links as "importance", it goes through the metric gate first.

## Proposal mode

| Question | Answer |
|---|---|
| What capability changes | Orion remembers events, not only facts, and asks about them whole |
| What data is touched | Reads chats, `episode_memory`, referents, the People page. Writes four new tables. From Patch 3, answers also change `episode_memory` as they do today. |
| Privacy boundary | None between Orion and Juniper. Nothing leaves the mesh, and only local models are used. |
| What proves it worked | A real card showing a whole event, and a real chat turn whose recall trace shows a detail bringing its event |
| Dangerous failure | A confident false story: two events blended, or a cause nobody stated. It is worse than a bare fact, because it reads as understanding. |
| How to turn it off | Patches 1 and 2: turn the builder off; nothing reads the tables. Patch 3: withdraw event cards; single-memory cards come back by reverting the patch. Patch 4: revert the patch. No existing memory is rewritten by the builder at any stage. |

## Files likely to touch

| Patch | Files |
|---|---|
| 0 | `orion/memory/episode/confirmation.py` and its tests |
| 1 | `orion/schemas/memory_event.py`, `orion/memory/events/` (prompt input, checks, scoring), `orion/cognition/prompts/memory_event_build.j2`, invented stories, eval runner |
| 2 | `services/orion-durable-runs/app/episode_distill_graph.py`, `services/orion-durable-runs/app/episode_distill_reconcile.py`, `orion/memory/episode/store.py`, a migration in `services/orion-sql-db/`, role grants, `orion/memory/mesh_edge.py`, `orion/dig/`, `config/integration/cortex_routing.yaml` |
| 3 | `orion/memory/episode/confirmation.py`, `services/orion-memory-consolidation/`, `services/orion-hub/scripts/ask_routes.py`, `services/orion-hub/static/js/vision-asks.js`, `scripts/attention_loop_decay_digest.py`, `scripts/analysis/measure_chat_attention_ground_truth_gap.py`, `orion/dig/memories.py`, `orion/memory/voice_render.py`, `orion/memory/episode/report.py`, `orion/schemas/ask.py`, a migration in `services/orion-sql-db/` (index and two checks) |
| 4 | `services/orion-recall/app/lived_memory.py`; delete `services/orion-recall/app/lived_links.py` and its settings; move the two name helpers and the limit `lived_entities.py` imports from it; give the ended-memory rule its own lookup; update `services/orion-recall/evals/run_ended_yield_replay_eval.py`; add the events version to `services/orion-recall/evals/run_memory_scoreboard.py` and `services/orion-recall/evals/run_lived_memory_replay_eval.py`; the readers of old `event:` keys in section 9 |

## Build order

| Patch | What Juniper or Orion gets | Gate to the next |
|---|---|---|
| **0. Date fix** | Cards say the Denver date. Today `_when` prints the UTC date, so an evening chat shows as the next day. | none, independent |
| **1. The test** | Ten corrected stories and a score. No tables, no deploy. | passes "Passing" |
| **2. Shadow** | Orion can open their events with a dig. Juniper can read them. | 14 days and both reviews |
| **3. Event cards** | One question per event, with the new button | a week of real answers |
| **4. Recall** | Details arrive with their event; the old topic walk is deleted | both parts of the gate in section 7 |

Each patch is its own pull request, and each deploy needs its own yes. Filling in events for older memories is a separate bulk write with its own plan.

## Non-goals

- No change to which memories get written, or to "One claim per memory". Small claims are easy to correct. They were only missing their event.
- No automatic retiring of facts. The existing supersede check keeps that job.
- No events from dreams, reading, curiosity or cameras yet. Only chats.
- No links into `experience_edge` before the working-context replay is graded.
- No change to what Prime or attention reads, so the open attention test is not touched.
- No external model, no Graphiti, and no score for how important an event is.
- No change to core pages, the reminiscence or dreams. They are the natural next readers.

## Missing questions

For Juniper. Each has a recommendation, so none blocks Patch 1.

1. **What did your past "Reject" clicks mean?** Some rejected memories match what you typed. *Recommend:* list them once, and you mark which are true. Nothing is restored without that.
2. **Should cards about single memories stop while this is built?** *Recommend:* no. An unanswered card expires after 7 days as "unconfirmed" and the memory is kept.
3. **How long can an event be?** A hospital stay is an event. A two-year project probably is not. *Recommend:* leave long stretches out for now, and see what the shadow period produces.

For Orion's review:

4. Is `meant` the right link, or does it put words in someone's mouth? *Answered 2026-12-22:* right, if the basis holds. Its two ends are now fixed (section 1) and code writes the label (section 2).
5. When you open one of your own events, what would you want to see first? *Answered 2026-12-22:* the account with its citations, then links by basis, then people, then details (section 8).

Not known yet, and measured by Patches 1 and 2: GPU time per conversation, and whether the model can hold a long conversation plus 8 candidate events in one prompt.

## Acceptance checks

- [ ] Patch 0: a chat at 02:47 UTC shows the previous day's date on the card, in winter and in summer time.
- [ ] Patch 1: the held-out stories were fixed before the builder's first run, and the report gives the worst of three runs.
- [ ] Patch 1: no real story, name or quote is in the repo.
- [ ] Patch 2: a failed build still saves every memory, and leaves a `failed` row.
- [ ] Patch 2: running the same conversation twice adds no second event or link, even when the model groups it differently the second time. Two runs at once leave one build.
- [ ] Patch 2: a `failed` build is retried without distilling again.
- [ ] Patch 2: an event sentence pasted into a public pull request is refused by the leak guard.
- [ ] Patch 3: a real card shows an event, and one answer settles every detail on it.
- [ ] Patch 3: "True, but don't keep it" leaves no record saying the memory was false.
- [ ] Patch 3: "That's right" on an event that holds an `orion_reading` link and an Orion thought leaves both unchanged, and the card showed neither.
- [ ] Patch 3: an `event-confirm-` answer sent while the old consumer runs is applied by the new one after deploy.
- [ ] Patch 4: a memory linked only to people over the old limit now arrives with its event.
- [ ] Patch 4: after a detail is rejected, neither it nor its sentence in the account reaches a chat turn.
- [ ] Patch 3: an answer of `not_kept` sent to the old consumer is asked again, never stored as false.
- [ ] Patch 4: the three-way recall run is in the report, split by whether the target has an event, and so are the event questions of part 2.
- [ ] Patch 4: `orion.dig memory-event` and the recall block show the same account and details for one event.
- [ ] Patch 4: nothing in the repo still imports `lived_links`.
- [ ] Patch 4: with the walk deleted, a made-up case run through `recall()` with the default settings, loading its own lookup, shows an ended memory ranking below a current one about the same thing. Its trace says `ended_yield.graph = loaded`. The test fails if the lookup is never loaded.
- [ ] Patch 4: in the first 24 hours after deploy, every present-tense recall in `recall_telemetry` has `ended_yield.graph = loaded`, with at least one such recall. Any `missing` or `empty` fails the check. A count of moved memories does not pass it.

## Recommended next patch

**Patch 0 and Patch 1, as two pull requests.** The date fix is small and stands alone. Patch 1 starts with the ten stories, because Juniper's corrections define what "right" means. It touches nothing live, and it can end this design cheaply.
