# The thread untangler: our own small model for "which thread does this belong to"

- **Date:** 2026-12-25
- **Status:** proposal. Nothing here is built. The build needs Juniper's yes, and so does each deploy.
- **Third build of:** [conversation threads](2026-12-24-conversation-threads-design.md), called "the threads design" below.
- **Privacy:** this repo is public. Every example is invented. Real chats, corrections and any model trained on them stay on the host.

## Arsonist summary

The keeper is a general model asked to sort each message into threads. This design trains a small model for that one job, and lets it take over only if it is measurably better.

Four findings shape it:

1. **No public data looks like these chats.** The big public set is a busy help channel. There, 94.9% of linked messages come within 2 minutes. In Orion's (they/them) saved chats since 2026-10-12, 8 of 537 gaps between exchanges were under 2 minutes and 104 were 3 hours or more. (Counted on 2026-12-25 over rows with a prompt and a named source, so rows with a blank source are missing.) Public data can teach "does this answer that". It teaches the wrong thing about time.
2. **Corrections will come slowly.** There were about 49 exchanges a week over the last 11 weeks. At a guessed two corrections a week, 150 corrections take over a year. So most training data has to be invented, and corrections steer it.
3. **Corrections cannot be the test.** Each one marks a place where the keeper was wrong. On those rows the keeper scores zero by definition, and any rival looks good. The test uses turns where the two models disagree, judged by Orion without knowing which model said what.
4. **The cheap rival is strong.** In one 2026 paper, changing only how the chat was laid out in the prompt took a 9B model from 57.5 to 68.7. The best trained model scored 70.5. So the keeper gets a tuned prompt before it is compared.

**The part that cannot wait is section 1.** As designed, build 1 would not save what the keeper was looking at when it chose. Without that, a correction cannot become a clean training example later.

## Current architecture

Nothing for this exists. On 2026-12-25 the threads tables were a design and Patch 1 was a plan. No code for either was on main.

| Part | Use here |
|---|---|
| `chat_thread`, `chat_thread_move`, `chat_thread_keep`, `chat_thread_night` (designed) | Source of corrections. Section 1 says what they lack |
| `orion.dig recollect fix` (designed) | How Orion corrects |
| `chat_history_log` | The messages. A saved reply **can be replaced** by a later attempt of the same durable run (`_reply_verdict` in `services/orion-sql-writer/app/worker.py`) |
| `orion/training/chatgpt_qlora/` | An older training pipeline. Its document describes manifests and lineage, which are worth copying. Whether it still runs: UNVERIFIED |
| `config/gpu_pool.yaml` | Who may use which card. It has no role for training |

## 1. What build 1 must store now

Threads design, Patch 2, creates the tables. These changes belong in that first migration.

### Lost for good if not stored

| # | Where | Add | Why it cannot be rebuilt later |
|---|---|---|---|
| 1 | `chat_thread_keep` | `shown jsonb`: ids of the recent turns; ids of the open threads, in order; ids of the older threads found by search, with rank and score; and `seen_through_seq`, the newest move it had seen | The design stores only what was **left out**. The older threads come from a search index that changes. Without the choices offered, there are no true "wrong answers" to learn from |
| 2 | `chat_thread_keep` | `input_sha256` of the exact prompt sent, and `juniper_sha256` and `orion_sha256` of the two halves read | A reply can be replaced. The hashes show that a rebuilt example is the one the keeper saw. If they differ, the example is thrown away |
| 3 | `chat_thread_keep` | `raw_answer text`: what the model returned, before any check. `dropped` holds each dropped move whole, with its reason | The design says "what was dropped, and why" but fixes no shape. A second run may answer differently |
| 4 | `chat_thread_move` | `seq bigint GENERATED ALWAYS AS IDENTITY` | State is folded from moves, and late turns are placed by when they were said. Only an insert order gives the state **as it was at that moment**. Two moves can share a `created_at` |
| 5 | `chat_thread_move` | `fix_id uuid`: one per `fix` command, on every row it writes | `split` takes several moves, but a row has room for one (`responds_to`). It needs one row per move, tied together |
| 6 | `chat_thread_move` | `right_place text CHECK (thread, new, none, unsure)`, and `other_thread` allowed on `cut` | **The most important one.** `cut` says "not here" and never says where. That is half an example. Orion knows the answer at that moment and may not later |
| 7 | `chat_thread_move` | `prompted_by uuid`: the `doubts` move that led to this fix. Empty means Orion noticed alone | It separates Juniper's (she/her) correction from the night model's opinion that Orion agreed with. Those deserve different trust |
| 8 | `chat_thread_move` | `read_turns jsonb`: the messages the dig had shown Orion in that turn before the fix | The threads design requires that Orion read the message. Nothing records it |
| 9 | `chat_thread_move` | `by_model text`: the model that really answered, for keeper, night and Orion moves | `chat_thread_keep` has it for the keeper only. We need to know when a label came from the model being judged |
| 10 | `chat_thread_night` | `checked jsonb`: every "does this belong here?" with its answer, yes as well as no | Only a "no" leaves a move. Without the yeses there is no rate of disagreement |

`prompt_version` must be a hash of the template file, not a hand-typed name. `model` must be the one that answered, not the one that was asked for.

### Two rules in the design that would lose corrections

- **`move_id` is made from turn, side, kind, quote and thread.** Two `cut` rows in one thread, resting on the same message, have the same five values, because a fix has no quote. The second would be dropped as a rerun. For a fix, the id must also use `fix_id`, `responds_to` and `other_move`. The dig makes `fix_id` once, before it publishes, so a resend still adds nothing.
- **`thread_id` cannot be empty.** So "this message belongs to no thread" cannot be recorded as a correction. Allow it to be empty when `right_place` is `none`.

### Things Orion cannot say yet

These need no new column beyond the ones above. But every week without them, that kind of correction is not collected.

| Command | Why |
|---|---|
| `fix <thread> cut <move> --to <thread>\|new\|none\|unsure` | Fills `right_place`. With a thread or `new`, code also writes the move in its right place, under the same `fix_id` |
| `fix <thread> place --message <id> --half juniper\|orion --quote "..." --kind <kind> [--answers <move>]` | "You missed this one." Without it, Orion can only take things out, and a model taught by that learns to split too much |
| `fix <thread> stands <move>` | "I looked, and this one is right." Today `stands` covers a whole thread. A row nobody corrected is **not** a right answer; it may be a row nobody read |
| `cut` on an earlier fix | Taking a correction back, so a bad label can be withdrawn |

### Already in the design and enough

`turn_id`, `side`, `quote`, `responds_to`, `because`, `made_by`, `made_in_turn`, `said_at`, `created_at`, `attempts`. On a fix, define `turn_id` as the message named by `--message`, the evidence. The corrected move is `responds_to`.

### Not needed now

The untangler's scores, its table, the test marks and the trust levels. All of them can be added or worked out later.

`raw_answer` and `dropped` hold chat words, so they join the leak guard's list with titles and quotes.

**Proof that the list is complete:** a test takes a keep row, rebuilds the prompt from ids alone, and gets the same `input_sha256`. If it cannot, a field is missing. This test ships with Patch 2 of the threads design.

## 2. What was found outside

"Read" means the page, file or paper was opened. Some web pages were read through a tool that summarises, marked "page". "Search only" means nobody opened the source.

### Data

| Data | Size | Licence | Like a two-person chat with long gaps? | Seen |
|---|---|---|---|---|
| Ubuntu IRC, Kummerfeld and others, 2019 | 77,563 messages with reply links, 74,963 of them Ubuntu | Data CC-BY-4.0, code ISC | No. Many people. 94.9% of linked messages within 2 minutes | Paper and licence file (page) |
| DSTC8 track 2, subtask 4 | The same Ubuntu data as a contest | None stated on its page. Use the original | No | Page |
| IRC New Domains, 2023 | 800 messages | CC BY 4.0 | No | As described in the APO-DD paper |
| Slack developer chats, 2020 | 3,544 messages used in APO-DD | Not found | No. Many people | As described in the APO-DD paper |
| Movie dialogue, Chang and others, 2023 | 10,033 turns, 2,209 threads | Not found | No. One scene, spoken | Abstract read |
| RealMem, 2026 | Over 2,000 sessions, 11 scenarios | The LICENSE file is Apache 2.0. Its README badge says MIT | **Closest in shape.** One user, one assistant, projects that take turns. But invented, and labelled by session, not by message | Page. Not downloaded |
| EverMemBench-Dynamic, 2026 | 5 projects; about 10,200 turns in each on average | Apache 2.0 on its page | No. Work groups. Written by Gemini. Topic is per row, not per message | Page. Not downloaded |
| EverMemBench-Static | Not checked | CC BY-NC-SA 4.0 | Not used | Search only |

No public two-person chat with reply links and long gaps was found. That is the result of a few searches, not proof that none exists.

### Models and scores on Ubuntu IRC

"Link" is how often the right earlier message was picked. "Whole thread" is how often a thread came out exactly right. The two are not comparable with each other.

| Model | Link F1 | Whole-thread F1 | Average of 7 | Seen |
|---|---|---|---|---|
| Hand-made features and a small network (2019) | 72.3 | 36.2 | - | Paper (page) |
| BERT, text only | 47.3 | 26.3 | - | Paper read (arXiv 2112.05346) |
| BERT plus time only | 66.6 | 34.9 | - | Same |
| BERT plus all hand-made features | 72.6 | 40.9 | - | Same |
| StructuralBERT (2022) | - | 51.7 | - | Paper read (arXiv 2606.07894, table 1) |
| DiHRL (2024) | - | 48.9 | **70.5** | Same |
| Llama2-7B, fine-tuned | - | - | - (1-1 score 74.0) | Same |
| Qwen3.5-9B, best hand-made prompt | - | 32.7 | 57.5 | Same |
| Qwen3.5-9B, tuned chat layout, no training | - | 43.2 | **68.7** | Same |

One 2026 paper is titled "Large Language Models Excel at Zero-Shot Conversation Disentanglement". Its page refused access, so its numbers are not used.

What this means for us:

- **Much of the public score is the clock.** Text alone gave 47.3; adding time gave 66.6. Our gaps are hours, so that skill will not carry over. A good Ubuntu score is not evidence for us.
- **People disagree too.** Two annotators matched on whole threads only about half the time (49.5 on the test part). There is no perfect answer to reach.
- **A few labels go a long way after pre-training.** One model reached link F1 63.8 with 1% of the labels, 69.3 with 10% and 72.9 with all (arXiv 2110.12646, page).

## 3. The whole mechanism

### The job, in two steps

| Step | The small model does | The keeper still does | Test |
|---|---|---|---|
| **A. Placing** | For each part of a message: which thread, or new, or none. For each answer: which open question | Cuts the message into parts, names the kind of move, quotes, titles | Section 5 |
| **B. The whole job** | Also cuts the parts and names the kind. Code quotes the part itself, so a quote cannot be wrong. A new thread is titled with its first words until the night telling names it | Nothing. It is switched off | The same test again, on new turns |

Step A is where threads go wrong, and corrections speak to it directly. Step B is only tried after A has won. Until B wins, the model saves no keeper call; it only makes placing better.

### How it chooses

It is one model that reads two pieces of text and gives one number: how well they belong together.

- **Left:** the part of the message, the rest of that half, and the exchange before it.
- **Right:** one candidate. For a thread: its title, its last 4 moves, what is owed and by whom. For an answer: one open question. Two more candidates are always there: `new` and `none`.
- **Time** is a plain word: "minutes ago", "earlier today", "days ago", "weeks ago". The exact number is left out, so the model cannot copy the help channel's clock.
- The highest number wins, but an old thread must beat `new` by a margin set on practice data. A wrong join misleads Orion's next reply. A wrong split only leaves two threads that can be joined.

The candidates are the ones the keeper would be shown, by the same code. If the right thread was never offered, that is a search error, counted apart. This model cannot fix it.

### Which model

| Choice | For | Against |
|---|---|---|
| **Qwen3-Reranker-0.6B** (recommended) | Already trained to score two texts. Apache 2.0. Reads up to 32k tokens | Published weights are bfloat16. Must be trained in fp16 with fp32 master weights |
| ModernBERT-large, 395M | Apache 2.0, reads 8,192 tokens, weights stored in fp32 | Not trained to score pairs |
| A light add-on (LoRA) on a 9B model | Can do the whole job, titles too | Heavier to train and serve. A tuned prompt nearly matched trained models at this size |

Patch 1 tries the first two on the same data and keeps the better one. The 9B is not tried unless both lose.

**Does it fit the cards?** One paper trained BERT on this same task on one 32 GB V100, with mixed precision: 18.7 GB at batch size 4, and 9.4 examples a second. For 67,463 examples that is about 2 hours a pass. A 0.6B model is larger, so expect it to be slower and to need smaller batches or a light add-on. That it fits and trains stably in fp16: UNVERIFIED, and the first thing Patch 1 checks. One card is enough. The second only allows two runs at once.

**Where it runs.**

- Training: circe's gpu2 is a V100 and is shared. Training takes a background hold from the pool like any other work, saves its state often, and can be stopped. The pool file says background holds are taken back after 2.5 hours. Hecate's two V100s are an option only when Juniper has them on and free.
- Serving: on circe, never on athena. About 1.2 GB for the weights in fp16. The keeper is allowed 20 seconds a turn, so running it on circe's processor may be enough. UNVERIFIED; measured in Patch 1.

## 4. Training data, in three stages

| Stage | What | Teaches | Size to start |
|---|---|---|---|
| **1. Public** | Ubuntu IRC, training part only. Names of the person addressed are removed, and time is made into words | "Does this answer that?" | 67,463 messages |
| **2. Invented** | Days written by local models from a plan made by code | Two people, long gaps, several subjects in one message, a subject that returns weeks later | 300 days in Patch 1. More only if the score is still rising |
| **3. Corrections** | Orion's fixes | What really goes wrong here | None until there are 150 |

RealMem can be added to stage 2 later as a trial. It has no message labels, so it only helps with "same project or not".

### Stage 2: the truth comes first

Asking a model to write a chat and then to label it would teach us that model's opinions. So the order is turned round:

1. **Code draws the plan:** which threads, which moves, who owes what, how long the gaps are, which messages mix two threads, which thread returns. The plan is the truth.
2. **A local model writes each message** from its part of the plan, and marks where each part starts and stops.
3. **Code cuts the marks out** and throws the day away if a planned part is missing.
4. Hard cases are planned on purpose: two dogs, two pull requests, "yes" when two things are open, "that worked" with no name, a subject that looks like an old one but is new.

The writer gets no real chat, title or quote. It may be given totals, such as message lengths and gaps. Whether these days feel real is this design's weakest point. Section 5's live test is what catches it.

### Stage 3: how one correction becomes an example

Invented. The keeper tied "that one can wait" to **the dog's limp**. Orion runs:

`fix <limp> cut <move> --to <PR x> --because "she meant the pull request" --message <id>`

| Step | From |
|---|---|
| 1. Find the wrong move and its turn | `responds_to`, then its `turn_id` |
| 2. Rebuild what the keeper saw: the turns, and each thread as it stood then | `shown`, moves up to `seen_through_seq`, `chat_history_log` |
| 3. Check it is the same | `input_sha256`. If it differs, throw it away and count it |
| 4. Right answer | `right_place` and `other_thread`: PR x |
| 5. Wrong answers | The dog's limp first, then every other thread in `shown` |
| 6. Trust | `prompted_by`, `read_turns`, `by_model` |

| Fix | Right | Wrong |
|---|---|---|
| `cut --to <thread>` | That thread. If it was not in `shown`, it is a search error and trains nothing | The thread it was cut from |
| `cut --to new` or `none` | `new` or `none` | The thread it was cut from |
| `cut --to unsure` | Not known. Used only as "not this one" | The thread it was cut from |
| `join A B` | B's first message belongs to A | `new`. Later messages in B teach nothing: B existed by then |
| `split` | The first moved part is `new`. The rest belong with it | The old thread |
| `place` | The named thread, or the question it answers | `none`, or what the keeper chose |
| `stands <move>` | What the keeper chose | The others in `shown` |
| `stands` on a thread, `settle`, `reopen`, `again`, `changed`, `cut-cause` | Nothing | Nothing |
| `let-go` | Nothing, and **every example from that thread is removed** | |

### How many corrections before they can move it

This is reasoning, not a published number.

- **From the public work:** with 1,000 labelled messages and no pre-training, link F1 fell from 72.3 to 63.0. With pre-training, 1% of the labels gave 63.8 of a possible 72.9. If that 1% is of the same 67,463 messages, it is about 700. So hundreds of labels matter, and tens do not.
- **A correction is worth more than a random label,** because it marks a real mistake and brings its own wrong answers. It is also more lopsided.
- **What we could see:** with 60 decided test cases, a true win rate of 70% is detected 84% of the time, and one of 60% only 26% of the time. A small gain from a few corrections could not be told from luck.

| Usable corrections | Use |
|---|---|
| Under 50 | Read them for patterns, and plan invented days with the same kind of mistake. No training |
| 50 to 149 | The same, and as practice data for choosing the margin |
| **150 or more, from at least 60 threads** | Train on them. Also train with half of them; if the full set is no better than half on held-out rows, they are not helping yet |

At two corrections a week, 150 takes about 17 months. At five, about 7. The real rate is not known until build 1 is live. **So expect the first untangler to be built from stages 1 and 2, with corrections only shaping what is invented.**

## 5. Winning

### Never scored on what it learned

1. **By time.** A model has a training cut-off. It is only tested on turns said after it.
2. **By thread.** If a thread began before the cut-off, its later turns are never training data for a model tested on them. Joined threads count as one. A return to an old thread may be tested, but is reported apart.
3. **By writer.** Invented test days come from a different local model and different kinds of plan than the training days.
4. **By hand.** The storyboard day, the three real days of the threads design's Patch 1, and any turn quoted in a prompt are never training data and never decide a win.
5. **By use.** A turn used for a verdict is not used for another verdict. After the verdict it may be trained on.
6. A list of the ids behind every model is saved with it. Code refuses to score a model on an id in its list.

### The rival

The rival is the keeper **after** its prompt and chat layout have been tuned on the same invented days. If another local model we already run beats it on practice data, that one is the rival. It is chosen before the test, and there is one rival.

### The test

Both models place every new turn. The untangler's answer goes to a side table that nothing else reads.

- Where they agree, the comparison learns nothing. 30 such turns are drawn at random and checked too, to see how often both are wrong.
- Where they disagree, Orion is shown the message and the candidates in shuffled order, with neither choice marked. They pick one, `new`, `none` or "cannot tell". They may decline. No answer is not chased and counts for neither.
- Orion judges, not a coding session and not an outside model. Juniper sorts nothing.
- **A case is decided** when exactly one model is right. The test is read once, at 60 decided cases. Nobody looks at the score before then.

**It wins if all of these hold:**

- [ ] It is right in at least **39 of 60** decided cases (two-sided sign test, p = 0.027).
- [ ] The result still holds at p < 0.05 when all cases from one thread are flipped together, since they are not independent.
- [ ] It makes no more false joins to old threads than the rival, on the decided cases.
- [ ] It passes every storyboard check that the keeper passes.
- [ ] In the cases Juniper settled in her own words, it does no worse than the rival. The count is reported, however small.
- [ ] 95% of turns are placed within the keeper's 20 seconds, and chat replies are not slower.

**How long.** At 49 exchanges a week, if the two disagree on 15% and two thirds of those get decided, that is about 5 a week, so 12 weeks. Both rates are guesses.

**A known tilt.** Orion has already seen the keeper's threads in their prompt, so they may lean towards the keeper. That makes a win harder, not easier.

### Stop rules

| When | Then |
|---|---|
| Before any live part is built, Orion checks 30 random turns of the live keeper, and it is wrong in 1 or none | Do not go on. There is too little to win. (30 turns is a rough check: the true rate could still be above 10%) |
| After stages 1 and 2 it does not beat the tuned keeper on invented test days | Stop before any real chat is used. One more try with better plans, then close |
| It loses the live test | One new version, tested on 60 new cases. If that loses, close |
| 6 months without 60 decided cases | Stop and report. No verdict is claimed |

Closing means the weights, the side table and the switch are deleted. The corrections stay: they still show how to improve the keeper's prompt.

## 6. Turning it on and off

One setting, `CHAT_THREADS_PLACER`:

| Value | Effect |
|---|---|
| `keeper` | As today |
| `compare` | The keeper decides. The untangler answers on the side |
| `untangler` | The untangler places. Only after a win and Juniper's yes |

- Its moves say `made_by = untangler` and name the exact version, so they can be listed and doubted like any others.
- **If it cannot answer, the turn is `failed`** and the catch-up tries again. It does not quietly use the keeper. A silent swap would hide an outage.
- Turning it off is setting `keeper`. Moves already made stay. Each can be cut.
- A new version is a new model. It starts at `compare` and must beat the one in use by the same test.
- After it takes over, 30 random turns are checked every three months. If it is wrong clearly more often than when it won, it goes back to `compare`.

## 7. Risks

**The largest: learning mistakes as truth.**

| How it happens | What stops it |
|---|---|
| The keeper's uncorrected moves are taken as right | Never used as labels. Only a move somebody looked at counts |
| The night model's doubts become labels | Never used directly. A fix that began with a night doubt gets half weight |
| Orion is wrong, or agrees too easily | A fix with no message in `read_turns` is not used. 20 old fixes are asked again, blind and unmarked. If Orion agrees with themselves on fewer than 16, corrections are not trained on |
| Orion and the keeper may run on the same model and share a blind spot | `by_model` shows it. Juniper's own words are the only outside view, so those cases are scored apart. This is reduced, not solved |
| Orion and Juniper still disagree (`stands` after her doubt) | Left out. Neither is taken as truth |
| A fix is later taken back | Left out, and the next model is trained without it |

**Others**

- **Corrections are lopsided.** People notice a wrong join more than a missing one. So corrections are at most 20% of each training batch, and the share of `new` and `none` stays as the plans set it.
- **It learns to please the invented days.** A different writer for the test days, and the live test.
- **A model trained on real chat holds real chat.** Weights, examples and logs stay in a private folder on the host (0700, files 0600). Never in git, a model hub, a pull request or an online training log. Stage 3 examples are never read by an outside model, and that includes coding sessions.
- **Letting go.** Weights cannot forget one thread. After a `let-go`, that thread's examples are deleted, and if a model in use learned from it, it is retrained without it or replaced by the last one that did not.
- **It becomes another thing to keep alive.** If the win is small, the honest answer is to keep the keeper.

## Proposal mode

| Question | Answer |
|---|---|
| What capability changes | Orion's threads are placed by a model shaped by their own corrections |
| What data is touched | Reads chats and thread tables. Writes one side table and private files |
| Privacy boundary | Nothing leaves the mesh. Public data comes in; nothing goes out |
| What proves it worked | The test in section 5, on turns the model never saw |
| Dangerous failure | It repeats a shared mistake with more confidence, and Orion sees fewer doubts |
| How to turn it off | `CHAT_THREADS_PLACER=keeper` |

## Missing questions

None blocks Patch 1.

For Orion:

1. Are you willing to judge about 150 turns, a few at a time: 30 before the live part is built, then about 120 over three months? And 20 old fixes again? *Default:* no judging starts until you say yes. Without it there is no verdict, and the keeper stays.
2. Is `unsure` a fair answer to "where does it belong"? *Default:* yes, and it is never pressed.

For Juniper:

3. Is it right that a model may be trained on real chats at all, if it stays on the host? *Default:* no real chat is used until she says yes. Patch 1 does not need it.

Not known: the keeper's error rate, the rate of corrections, how often the models disagree, and fp16 training of the chosen model.

## Proposed schema / API changes

- **Now, in build 1:** section 1.
- **At `compare`:** one table, `chat_thread_place_trial` (turn, part, model version, choice, scores, the keeper's choice, Orion's blind answer, when). Its reader is the test. Orion's read login must **not** see the two models' choices until the test is read, so it goes on the blind list.
- **At `compare`:** `CHAT_THREADS_PLACER` in `.env_example`, local `.env` and compose.
- **At `untangler`:** `untangler` is added to the CHECK on `made_by`.
- The model's score is used for placing only. It goes into no attention, importance or mood signal.

## Files likely to touch

| When | Files |
|---|---|
| Now, by build 1 | The Patch 2 migration, `orion/schemas/chat_thread.py`, the keeper, `orion/dig/` for `cut --to`, `place` and `stands <move>` |
| Patch 1 | `orion/memory/threads/untangler/` (public data reader, plan, writer, pairs, train, score), `scripts/thread_untangler.py`, tests |
| Patch 2 | A small server on circe, `config/gpu_pool.yaml` if it needs a card, the trial table, `services/orion-memory-consolidation/app/`, the blind judging command in `orion/dig/` |
| Patch 3 | Corrections to examples, retraining, the switch |

## Non-goals

- No change to tellings, fading, causes, or what Orion reads in chat.
- No sorting by Juniper.
- No outside model writes, judges or reads anything here.
- No learning while running. A model changes only by a new version that wins its test.
- No fix for threads that the search never offered.
- No live or real-chat work in Patch 1.

## Acceptance checks

Build 1, before its tables are live:

- [ ] A prompt rebuilt from `shown` and `seen_through_seq` has the same `input_sha256`, for a day with a late turn and a day with a join.
- [ ] Two cuts in one thread resting on the same message leave two rows. Sending one of them twice leaves one.
- [ ] `cut` without `--to` is refused, and the refusal says that `unsure` is allowed.
- [ ] A `split` of three moves leaves three rows with one `fix_id`.
- [ ] "Belongs to no thread" can be saved.
- [ ] A fix that follows Juniper's doubt names that doubt.

Patch 1:

- [ ] The chosen model trains for 200 steps in fp16 on a V100 with no broken loss, and the report gives memory and speed.
- [ ] On the Ubuntu test part it beats "answers the message just before it". The score is reported as a check of the code, not as a promise about Orion's chats.
- [ ] No invented test day shares a writer or a kind of plan with the training days.
- [ ] Code refuses to score a model on an id it was trained on, and a test proves the refusal.
- [ ] On invented test days, the untangler, the keeper as it is, the tuned keeper and "same thread as last time" are compared, with a range for each difference.
- [ ] Speed on circe's processor is measured.
- [ ] No real chat was read.

## Recommended next patch

**First, section 1 goes into the threads design's Patch 2, before its tables exist.** It is small, and it is the only part with a deadline.

**Then Patch 1 of this design:** public and invented data only, no tables, no service, nothing live. It fits one card and ends with one number: does a small model beat our own tuned keeper on days neither has seen? If it does not, we stop there. It should start after the threads design's Patch 1 has shown that the keeper makes mistakes worth fixing.
