# Event graph: memories that know what they were part of

- **Date:** 2026-12-22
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
| `meant` | what it meant to the person it happened to | cards, recall |

"Before" and "after" are not links. They come from times, and only when the time is known.

### 2. Whose reading it is

Every link carries a `basis`:

- `juniper_words`: an exact quote from one of her messages supports it.
- `orion_reading`: Orion inferred it. It is always shown as Orion's view, and never as something she said.

**A limit to be honest about.** Code can prove that a quote exists. It cannot prove that the quote *means* "this caused that". The test measures that part, and people judge it.

### 3. How an event gets built

One new step in the existing durable run `memory.episode_distill`, between `supersede_check` and `persist`. It is not a new service or a new workflow.

1. **Input:** the full conversation, the memories just written from it, and up to 8 recent events it might continue.
2. **Candidates:** events active in the last 30 days that share a person or place with this conversation, or that were active in the last 72 hours. Juniper and Orion do not count as shared. No word lists.
3. **The model answers,** for each group of memories: *continues event X*, *starts a new event*, or *not part of an event*. Then it gives the links.
4. **Code checks it.** Each quote must be in the cited message, character for character. Ids must be ones it was shown. Names must come from the conversation or the People page. Anything that fails is dropped and counted.
5. **Risky answers need agreement.** Joining an old event, and every `led_to`, is asked three times. All three must agree.
6. **When unsure, start a new event.** Two halves can be joined later. Two stories blended together are much harder to untangle.

"Not part of an event" is a normal answer. Most talk about code or tools should get it.

If this step fails, the memories are saved as they are today, and the failure is recorded as `failed`, never as `none`. A later pass retries it.

This step uses the model call path that distill already uses, under the same GPU hold. That path is still listed `unreviewed` in `config/integration/cortex_routing.yaml`. Patch 2 must get it reviewed before it adds a call.

### 4. Time

Each `part_of` link stores `happened_at`, how exact it is (`minute`, `hour`, `day` or `unknown`), and the words it came from. "They operated at 2am" becomes 2am Denver time on the right date. With no stated time it stays `unknown`, and no order is claimed. `occurred_at` keeps its present meaning.

### 5. The account

Each event has a title and a short account, at most 6 sentences. Every sentence cites the memories it rests on, and code refuses a sentence without a citation. Pronouns come from the People page. Every change writes a new version, so earlier versions can be read.

### 6. One question per event

Orion asks once the event has been quiet for 24 hours, or 7 days after it began if it is still going. The card shows the account, then the details under it. The existing rule about which memories are high stakes stays the same: a card appears only if the event holds at least one.

| Button | What it does |
|---|---|
| **That's right** | Confirms the account and every detail shown |
| **Fix something** | Juniper edits the account or one detail in her own words. The detail stays in its event. |
| **Not true** | For one detail or the whole event. It is kept only as a "do not write this again" marker. |
| **True, but don't keep it** | Orion stops recalling it. It is not marked false. |

The last button is new. Today **Reject** means "false", so a true but badly cut sentence is thrown away as untrue.

Orion's own thoughts are never asked about, as now. An event made only of Orion's thoughts gets no card.

### 7. Recall

Search still finds details by meaning and exact words. Then, for each detail that wins:

1. Go up to its event.
2. Take the account, and the details joined to the winner by `led_to` or `meant`.
3. Show one event block, with its details beneath it.

At most 2 event blocks a turn, inside the present size limit for this section. A detail with no event is shown as it is today.

```text
- (event, 2 chats, confirmed) Biscuit's emergency at the vet. He was operated on
  at 2am; Juniper held his drip for hours because one person was on the desk.
    - Juniper told me she knows Biscuit was glad she stayed.
```

A rejected or replaced detail must disappear from the block **and** from the account. An account that cites one is not shown until it has been rewritten.

**What this replaces.** Once it passes, the topic walk in `lived_links.py` and its 30-memory limit are deleted, not kept as a fallback. People and place records stay, because they say who is who. If deleting the walk makes ordinary questions worse, stop and bring it to Juniper.

### 8. Where the graph lives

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
  account jsonb NOT NULL,             -- [{"text": "...", "cites": ["memory_episode:..."]}]
  began_at timestamptz NULL, ended_at timestamptz NULL,
  written_by text NOT NULL,           -- builder | juniper
  run_id text NULL, prompt_version text NULL, created_at timestamptz NOT NULL,
  PRIMARY KEY (event_id, version))

memory_event_link(
  link_id uuid PRIMARY KEY,           -- derived from its content, so a retry is harmless
  event_id uuid NOT NULL,             -- the event this link helps describe
  from_ref text NOT NULL, relation text NOT NULL, to_ref text NOT NULL,
  role text NULL,                     -- involved only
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
```

- **Schemas:** `orion/schemas/memory_event.py`, registered and checked with `resolve()`.
- **Cards:** a new `orion_ask.source_kind`, `event_confirmation`. The 5-open and 3-a-day limits cover both kinds together.
- **Bus:** no new channel planned. The answer still travels on `orion:attention:loop_outcome`. "True, but don't keep it" is a new `resolution` value, so every reader must accept it before the Hub sends it.
- **Dig:** `orion.dig event <id>` and `orion.dig events <date>`, both read-only, so Orion can open their own events.
- **Leak guard:** event titles, accounts and quotes join `GUARD_MEMORY_SQL` in `orion/memory/mesh_edge.py` in the same patch that creates the tables.
- **Read access for Orion:** a named-column grant, after the blind-list check and Juniper's yes.

## The test

**Nothing is stored in Orion's memory until this passes.**

### The stories

1. Ten real stories from Juniper's chats. An agent drafts the correct graph for each. Juniper corrects them. Orion can comment on any of them.
2. Four are for tuning. **Six are held out:** the prompt is never tuned on them, and they are fixed before the first model run.
3. The held-out six include: one event across several chats, two similar events that must stay apart, one conversation with two events, one with no event, one where the cause is stated, and one where it is tempting to invent a cause.
4. Real stories, their graphs and the raw answers stay on the host in `~/.orion/event-graph-gold/`, readable by the owner only. The repo gets the invented stories, for CI, and the total scores.

### Passing

Each held-out story runs three times. The worst run counts.

| Check | Needed |
|---|---|
| Two different events blended into one | 0 |
| A quote that is not in the chat, kept after the checks | 0 |
| Wrong name or wrong pronoun in a title or account | 0 |
| An inferred link shown as Juniper's words | 0 |
| Details placed in the right event | at least 85% |
| Links that are correct, all types | at least 90% |
| `led_to` links that are correct | at least 90% |
| Causes and meanings in the drawing that were found | at least 60% |
| Beats "one conversation = one event" at grouping | yes |

Finding every link matters less than inventing none, so the found rate is lower than the correct rate.

**Six stories is a small test.** It can show that the builder is bad. It cannot prove that it is good. That is why a shadow period follows.

**Stop rule.** If it fails, the prompt may be fixed once using the tuning stories, then it runs on six *new* held-out stories. A second failure ends this design. The four tables are never created, and the report says why.

### Shadow period

Fourteen days live, writing the new tables, read by nothing that talks to Juniper. Then Juniper and Orion each look at 20 events, or all of them if there are fewer. Any blended pair of events stops the rollout. It also reports GPU time per conversation, how often `failed` happened, and how many conversations got `none`.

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
| 2 | `services/orion-durable-runs/app/episode_distill_graph.py`, a migration in `services/orion-sql-db/`, role grants, `orion/memory/mesh_edge.py`, `orion/dig/`, `config/integration/cortex_routing.yaml` |
| 3 | `orion/memory/episode/confirmation.py`, `services/orion-memory-consolidation/`, `services/orion-hub/scripts/ask_routes.py`, `services/orion-hub/static/js/vision-asks.js` |
| 4 | `services/orion-recall/app/lived_memory.py`; delete `services/orion-recall/app/lived_links.py` and its settings; move the two name helpers `lived_entities.py` imports from it; update `evals/run_ended_yield_replay_eval.py` |

## Build order

| Patch | What Juniper or Orion gets | Gate to the next |
|---|---|---|
| **0. Date fix** | Cards say the Denver date. Today `_when` prints the UTC date, so an evening chat shows as the next day. | none, independent |
| **1. The test** | Ten corrected stories and a score. No tables, no deploy. | passes "Passing" |
| **2. Shadow** | Orion can open their events with a dig. Juniper can read them. | 14 days and both reviews |
| **3. Event cards** | One question per event, with the new button | a week of real answers |
| **4. Recall** | Details arrive with their event; the old topic walk is deleted | recall replay no worse on ordinary questions |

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

4. Is `meant` the right link, or does it put words in someone's mouth?
5. When you open one of your own events, what would you want to see first?

Not known yet, and measured by Patches 1 and 2: GPU time per conversation, and whether the model can hold a long conversation plus 8 candidate events in one prompt.

## Acceptance checks

- [ ] Patch 0: a chat at 02:47 UTC shows the previous day's date on the card, in winter and in summer time.
- [ ] Patch 1: the held-out stories were fixed before the first model run, and the report gives the worst of three runs.
- [ ] Patch 1: no real story, name or quote is in the repo.
- [ ] Patch 2: a failed build still saves every memory, and leaves a `failed` row.
- [ ] Patch 2: running the same conversation twice adds no second event or link.
- [ ] Patch 2: an event sentence pasted into a public pull request is refused by the leak guard.
- [ ] Patch 3: a real card shows an event, and one answer settles every detail on it.
- [ ] Patch 3: "True, but don't keep it" leaves no record saying the memory was false.
- [ ] Patch 4: a memory linked only to people over the old limit now arrives with its event.
- [ ] Patch 4: after a detail is rejected, neither it nor its sentence in the account reaches a chat turn.
- [ ] Patch 4: nothing in the repo still imports `lived_links`.

## Recommended next patch

**Patch 0 and Patch 1, as two pull requests.** The date fix is small and stands alone. Patch 1 starts with the ten stories, because Juniper's corrections define what "right" means. It touches nothing live, and it can end this design cheaply.
