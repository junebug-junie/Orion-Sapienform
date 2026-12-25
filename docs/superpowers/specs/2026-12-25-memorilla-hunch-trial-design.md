# Does Memorilla find "this reminds me of..." better than ordinary search?

Date: 2026-12-25. Status: harness built and run on a CPU with tiny random models. The real models have not been run.
Parent: [conversation threads](2026-12-24-conversation-threads-design.md), which Juniper approved with "Memorilla as a hunch" as one of three builds.
Commands and booking: [run sheet](../../runbooks/memorilla-hunch-trial.md).

## Arsonist summary

Memorilla reads every past message as one vector each, squeezes them into 16 memory tokens for a question, and gives those to an 8B model. We want something else from it: when Juniper says something new, name up to three past messages it brings back. Orion then reads those messages. The hunch never tells a story.

**The most likely way this fails:** Memorilla was trained to answer questions, not to name messages. It starts from the vectors that Qwen3-Embedding makes. Plain search over those same vectors may already find everything it finds. So that search is one of the baselines, and Memorilla has to beat it.

It joins only if it beats ordinary search by a set margin, on invented days first and then on real old chats.

## Current architecture

**What Orion has now.** Recall (`services/orion-recall/app/lived_memory.py`) searches lived memories, not raw messages. A small model rewrites the message into searches. Recall then looks by meaning (bge-large) and by exact words, merges the lists, and a reranker puts the best first. The trial points the same code at raw messages.

**What Memorilla is**, read from the source at commit `df90345` (Apache-2.0):

| Claim | Checked |
|---|---|
| It has no order or position information | Yes. `memory.py` adds none, and a test shuffles the messages and gets the same memory back. It cannot say what came first |
| Its memory fits only Qwen3-8B | Yes, in practice. The published weights give 4096-wide tokens trained against that model, and `evaluate.py` refuses a different width |
| bfloat16 is hardcoded | Yes, in `memorilla/vllm.py`, for the memory, the decoder and the embedder. The training wrapper in `llm.py` takes it as an argument |
| It needs an 80 GB card | No sign of that for reading. The 80 GB cards were used for the recipes, which include training |
| It fits in 32 GB in float16 | On paper, yes: about 19 GiB at the peak, on one card. **UNVERIFIED** on a card |

**The memory sum.** The parameter counts come from the published configs, and a test matches them to the published file sizes.

| Step | On the card | GiB |
|---|---|---|
| Embed messages | Qwen3-Embedding-4B, float16 | 10.6 |
| Look | memory module, float32 | 3.5 |
| Say | Qwen3-8B in float16, memory module, 2,048 tokens of context | 19.1 |

Each row includes 2.8 GiB for the driver and work space, which is a guess. The big models are loaded one at a time.

**The real risk in float16 is range, not size.** float16 cannot hold a number above 65504, and bfloat16 can. The port watches every layer of both big models and stops at the first bad value. A run that stops this way is void. It is not a loss.

## The test

### What competes

| Name | What it does |
|---|---|
| `recall` | Orion's present search code over the same messages, with its rewrites and reranker |
| `embed_bge` | Plain search with the embedder Orion uses now |
| `embed_qwen` | Plain search with Memorilla's own embedder |
| `say_blind` | The 8B model is asked what this recalls, with **no** memory. Its sentence is matched to messages |
| **`look`** | Memorilla, by where its attention went. This way of reading it is ours, not the authors' |
| **`say`** | Memorilla, as the authors meant it: the 8B model writes one sentence from memory, and the sentence is matched to messages. The sentence is then thrown away |

`look` must beat the first three. `say` must beat all four, or the 8B model was only guessing.

Four parts of live recall are left out, because raw messages have nothing for them to use: links between memories, known names, time windows, and the short-message rule. Its quality bar is off, which can only help it.

### What they are tested on

1. **Invented days, in the repo.** 60 invented threads of three messages, with 40 bits of small talk, mixed over four weeks. Then 140 new messages: 60 go back to a thread without naming it, 60 describe a different situation of the same shape, and 20 should bring back nothing. The first 120 are scored: is a message from the right thread in the first three?
2. **Real old chats, on Juniper's hosts only.** 697 of her messages have 40 characters or more (counted 2026-12-25). The newest 300 are the new messages. Each sees only what is more than six hours older than it. Without that rule the test would mostly reward finding what she said a few minutes ago, which Orion can already see. There is no answer key, so a local model judges every proposal, without knowing which search made it. The score is how many of the three places hold a true reminder.

Real chats are not read until the invented days are won. The code enforces this.

### Is the test itself sound?

- **Port check.** On the authors' own public test, our embeddings must match theirs (middle cosine at least 0.99), and their memory must help the 8B model choose the right answer more often than no memory does. If not, the trial is void, because a loss could be our bug.
- **Judge check.** The judge must score at least 80% on up to 240 invented pairs with known answers. The wrong pairs are ones a search really proposed, so they are hard to reject. If it scores less, it is never shown real chats.
- **Finished judging.** If any real pair is still unjudged, or more than 5% of the new messages are left without a clear answer, the result is void.
- **Rewrites.** The run refuses to start without them, because recall would be weaker than it really is.

### The win rule, fixed before any run

- **Size.** At least 10 points better than **every** rival on invented days, and at least 5 points on real chats.
- **Certainty.** One-sided p under 0.05 against every rival, corrected for having two hunches (Holm). The test flips whole stories, or whole days, because messages from one story are not separate evidence.
- **Both parts,** won by the same hunch.
- **Nothing is tuned.** Three proposals, the way `look` is read, the wording for `say` and the `pv4` checkpoint are all fixed now.

**How much this can see.** By simulation, against one rival that is right half the time: a true gain of 20 points wins 97% of the time, 15 points 79%, and 10 points only 45%. With no gain it wins 1% of the time. The `power` command repeats this, and its code lists what it assumes. Beating several rivals is harder still. So a loss means "not clearly better", not "no better".

### When to stop

| What happens | Result |
|---|---|
| Port check fails, or float16 overflows | `VOID`. Stop the same day and give the card back |
| No hunch wins the invented days | `STOP`. Real chats are never opened |
| It wins invented days and loses real ones | `STOP` |
| It wins both | `BEATS_SEARCH`. That allows a design for the next step, not a switch-on |

After a `STOP` there is no second try on the same days with other settings.

### Cost limit

One booking of 4 hours on hecate, one card, about 36 GB of disk, and at most 2 hours for any one step. On athena, about 3,000 short judge calls at the lowest priority. No outside model and no paid service.

## What the hunch may and may not do

| May | May not |
|---|---|
| Propose at most three ids of past messages | Write or change a story, a thread, a memory or a cause |
| Be wrong, and be thrown away | Reach Juniper or a reply before Orion has read the original messages |
| Say "maybe related" | Say what came first, or why. It has no idea of order |
| Come up with nothing | Put its own sentence anywhere. Only ids leave it |

Orion decides whether a proposal is a real reminder. Their no is the answer, and it is not asked again.

## Missing questions

1. **May her old messages be copied to hecate for the run?** *Default:* yes, in one owner-only folder, deleted afterwards. The run sheet asks at booking.
2. **Is "the same kind of situation again" a reminder Juniper and Orion want, or only the same matter coming back?** *Default:* both count. The two halves can be scored apart from the saved ids.

## Proposed schema / API changes

None. No service, bus channel, table or env key changes.

## Files likely to touch

- `orion/memory/hunch/`: invented days, both baselines, the port, scoring, the judge, the memory sum, tests, and a Dockerfile for the trial's own container.
- `scripts/memorilla_hunch_trial.py` and `scripts/memorilla_hunch_box.sh`.
- `docs/runbooks/memorilla-hunch-trial.md`
- `.github/workflows/memorilla-hunch-trial-tests.yml`

No Memorilla code or weights are in the repo. The port imports a separate clone and refuses it if any file it uses differs from the version that was read.

## Non-goals

- Training or tuning Memorilla, or trying its other checkpoints.
- Wiring anything into a reply, a prompt or the night telling.
- Replacing recall.

## Known weak spots

- **An outside model wrote the invented days.** They are tidier than real talk. That is why a win there only opens the second part.
- **The 20 messages that should bring back nothing are not scored.** Every search always proposes something. Knowing when to stay quiet needs a cut-off, which belongs to the next step.
- **The judge sees only what some search proposed.** It can compare searches. It cannot say how many true reminders all of them missed.
- **Some "wrong" pairs in the judge check may be fair reminders** that the answer key does not know. That makes the check harder to pass, so it can void a sound trial.
- **The judge is a model.** Its mistakes should fall on all searches alike, since it cannot see which one proposed what. That is an assumption.

## Acceptance checks

- [x] The whole path runs on a CPU, in the trial's own container with no network, with tiny random float16 models over all 140 new messages.
- [x] `look` rebuilds the authors' own memory tokens exactly, to rounding.
- [x] A planted winner passes, a planted tie stops, and a broken port reads as void.
- [ ] Port check on hecate. UNVERIFIED.
- [ ] Peak card memory, printed by each hecate step. UNVERIFIED.

## Recommended next patch

None until the run. Book the four hours with Juniper and follow the run sheet.
