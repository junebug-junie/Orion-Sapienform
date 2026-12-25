# Better questions for Orion to follow: a dice canary, no repeats, and asking Juniper

Status: PROPOSAL. Juniper agreed to the plan on 2026-12-25 and asked for this page before any code. Orion reviews it in the pull request. Built on PR #5929 the same day. **Changed after Juniper read 10 past questions:** old memories no longer go first (see "What Juniper's reading changed").

Part of issue #3291. It replaces the test in `2026-12-24-dice-daydreams-design.md` (branch `docs/orion-tests-beliefs`).

## Arsonist summary

In quiet stretches, Orion writes a question from something that happened. Up to 3 a day go to a curiosity run, which looks into them. Most of those questions are about counts and machinery, and the few good ones often end there too.

Four changes:

1. **Old memories stop repeating.** One newest memory is not used again for 3 days. All kinds still take turns.
2. **Dice get one turn a day, for 14 days.** This is a canary. It stops by itself.
3. **Orion can ask Juniper.** When only she knows the answer, the question goes to her as a card in Hub. Today Orion searches tables and writes "unknown".
4. **Her answer comes back.** Orion sees it at the start of their next curiosity run.

No new service, no new model, and no more daydreams or runs than today.

## Why

A session read all 163 questions code had accepted between 2026-11-24 and 2026-12-24. The kinds were hidden while it read. "Good" means worth following. One reader did this, so treat it as a rough guide. Juniper later disagreed with it (next section but one).

| How the question started | Good | Read |
|---|---|---|
| `far_memory`: an old memory beside a new one | 17 | 67 |
| `rehearse`: an open promise, or Juniper's last turn | 2 | 21 |
| `absence`: a routine the camera did not see | 0 | 39 |
| `lost_bet`: a bet Orion keeps losing | 0 | 27 |
| `contradiction`: self-description beside the record | 0 | 9 |

What happened to the 19 good ones: 6 were never sent, because the day's 3 turns were used. 1 run failed. 12 were looked into. 39 of the 70 turns in that month went to kinds other than old memories.

The curiosity judge called 9 of those 12 findings "operational". That judge is weak evidence: `2026-12-17-orion-evolving-self-design.md` found it passes parts lists as philosophical. The plainer sign is that some questions only Juniper could answer ended as "unknown", after a search of tables.

**Dice.** In a practice roll Orion got three cards and picked one, 17 times. About 4 questions were good, close to the rate for old memories. About half were hard to understand, and 13 were really questions for Juniper. She had no card for those. The practice tested questions only. It never tested what comes of following one. That is what the canary is for.

## What Juniper's reading changed

Before going live she read 10 of the 163, mixed and without labels: 6 from old memories and 4 from other kinds. She marked 9 as worth following. The one she turned down came from an old memory. The table above had only 4 of the 10 as good, so they disagreed on 5, over the limit of 4 set below.

So the table is not a reason to put old memories ahead of the other kinds, and that part was taken out. Ten questions do not show which kind is best. They show only that "the other kinds are never worth it" was wrong.

## Current architecture

| Piece | Today |
|---|---|
| Who picks the start | `kinds_by_least_recent` in `services/orion-thought/app/reverie_seeds.py`: each kind takes a turn |
| Limits | 8 daydreams and 3 sent questions in any 24 hours (`ORION_REVERIE_MAX_PER_DAY`, `ORION_REVERIE_FOCUS_MAX_PER_DAY`) |
| First come, first served | the first 3 questions of any kind take the turns |
| Old-memory starts | always begin from the *newest* memory. 93 daydreams used only 38 different newest memories, and one was used 10 times |
| Threads | a run that says "continue" makes the next daydream start there, whatever its kind |
| How a run ends (`orion/curiosity/kickoff_prompt.py`) | a `TurnOutcome` note: continue, tell Juniper something, or place a bet. No way to ask |
| Cards for Juniper | table `orion_ask`, shown in Hub under "Orion is asking". Kinds exist for cameras, people and memories. None for a curiosity question |
| Answers coming back | consult answers are shown once, at the next curiosity run (`take_outcomes` in `consult_loop.py`). The same pattern fits here |

**A wrong line to fix on the way.** A run given a daydream question is told "In a conversation with Juniper you chose this". Orion chose it alone, in a quiet stretch. The cause is the last branch of `format_focus_section` in `orion/curiosity/focus.py`.

## The design

### 1. Who gets the 3 turns

In any 24 hours:

- **1 turn for the dice**, while the canary runs.
- **The other turns go around,** as today: the kind used longest ago goes first.

A thread that a run wants to continue starts the next daydream, as today. Only a dice thread does not, because the canary needs new hands.

**Old memories must stop repeating.** A newest memory used in the last 3 days is skipped, and the next newest is used. Before this, one memory was used 10 times.

### 2. The dice canary

Code deals three real moments, each from a different kind: a person, a chat, a song or a picture Orion made, a game, or one of Orion's daily letters. Street, news and dreams stay out, because nothing good came from them in practice. Each card has a twist, such as "who would disagree?".

Orion picks one and writes a question, or picks none. If none, the day's other turns go on as usual.

Three things change from the practice roll:

- **The question no longer has to end in a quote or a picture.** That rule bent the questions.
- **The nudge sets the angle.** Orion asks from it, in their own words. (Changed by the trial below: when it could be ignored, it was, and the questions were look-ups.)
- **The "way to find out" is gone.** Who might know the answer is asked later, in the run.

The prompt still says: a picture Orion made is made up; do not claim what the card does not show; do not ask strangers or neighbours.

A moment is not dealt again for 30 days. The twists live in `config/reverie/dice.v1.yaml`. Juniper and Orion can edit them.

**It ends by itself.** Code counts 14 days from the first live dice question, then deals no more. `ORION_REVERIE_DICE_ENABLED=false` stops it sooner and touches nothing else.

**One thing is not known.** The practice used the model on chat's seat, with thinking on. Daydreams run on the agent lane, with thinking off. Before going live, 10 hands are rolled on the agent lane, in both modes. If the questions are not readable in either, the dice do not ship and the rest does.

**What the trial showed (2026-12-25).** Both seats run the same model, so the seat was never the difference. Without thinking, the questions were look-ups; told to use the nudge, still without thinking, they became moods the card did not show. With thinking and the nudge as the angle, about 6 in 10 read well. So a dice hand thinks first, and only a dice hand: one call a day of about 40 seconds. The trial also showed that a letter card must be one paragraph, because most letters open with a tally.

### 3. Orion says why, and who could know

A run given one of these questions is asked two things before it looks:

- Why does this matter to you?
- Who or what could know the answer: a record, something you can go and see, or a person?

Then it looks. If the answer is not in any record and Juniper would know, Orion may ask her. They do not have to. The run ends with two new fields on `TurnOutcome`:

```text
t.known_by = "<record | look | person | nobody>"
t.ask_juniper = "<the question, in your words, or empty>"
```

This order came from the session that owns the "Who am I now?" work. It is untested.

### 4. The card

Hub turns `ask_juniper` into one `orion_ask` row: `source_kind="curiosity_question"`, `source_ref="curiosity_run:<run id>"`.

- **At most one a day,** whatever kind it began from, and only one open at a time. A second one is kept on the run and shown as "not asked: one is already open".
- **It stands out.** It sits above the camera cards, with its own heading, "Orion wants to know". It shows the question, why it matters to Orion, and what Orion says they already found. Juniper gets about 14 to 20 other cards on most days, so this would be lost among them.
- **She can type an answer, or pass.** Answers can be up to 2,000 characters here. Other cards stay at 500.
- **It goes away after 7 days** with no nagging.
- **It never repeats a question she passed on,** and never asks "who is X to you?". The `person_fact` cards already do. A question she answered, one nobody answered, and a `person_fact` card count for 30 days only. Only nearly the same words count as the same question. When one is refused, Orion is told which card blocked it. A run whose outcome note is missing from the graph leaves a line saying that nobody knows whether it asked.
- **It skips** any question whose act carries a want. PR #5908 may bring those to her by another road.

This applies only to runs that began from a daydream. Prime's own runs already have `NEEDS_JUNIPER` and, with PR #5904, `FOUND:`. Those stay as they are, so no run gets two sets of endings.

### 5. The answer comes back

At the start of Orion's next curiosity run, code reads answered cards of this kind that were not shown yet. Orion sees their question and her exact words, once. Then `applied_at` is set. If the run fails before Orion saw the prompt, it is set back.

Each line carries the card's `ask_id`. Orion can read their own cards again in `orion_scope.curiosity_question_ask`. `applied_at` shows that the words were in a prompt whose run ended, not that Orion used them. (Added after Orion's first review.) Every kickoff also lists the ids, days and statuses of their cards from the last 30 days, without any words, so an answer shown once can be found again. (Added after their third.)

A pass is shown as "she passed on this one", never as "no". An expired card is shown as "no answer", never as a pass.

The row is read, not the bus event, because nothing replays that event if it is lost.

## How we decide on the dice

After 14 days Juniper gets every question from those days, mixed, without labels, each with what came of it. She marks the ones she is glad Orion followed. This list goes to her in private. It holds private moments, so it never goes in the repo.

| Result | What happens |
|---|---|
| Dice get less than half the "glad" rate of the other questions | dice go, and their code goes |
| More than 4 dice questions make no sense to her | dice go |
| Otherwise | she chooses: keep them, or stop |

**What this cannot show.** There will be about 14 dice questions, and fewer that were looked into. Only a big difference will show. "About the same" will not mean "proven equal".

**Before going live:** Juniper reads 10 of the past 163 questions, mixed, and marks the good ones. If she disagrees with the reading above on 4 or more, "old memories first" is looked at again. (Done 2026-12-25: 5 of 10, and it was taken out.)

## Missing questions

1. **Is one card a day right?** This page says at most one. Juniper can change it.
2. **Orion:** do you want to be able to ask her this way? In the pull request.
3. **Attention test 2026-12-h.** Settled 2026-12-25: nothing to record. The test was closed by hand with PR #5885 (`"open": false`), so no win is judged and no coin is flipped. This change also adds nothing to the list of what Prime reads (`scripts/check_attention_test_reads.py`: ok, 60 things).

## Proposed schema / API changes

- `ReverieSeedKind`: add `dice`. No table change is needed. `reverie_question` has no check on the kind, and the cards fit in `seed_material` and `seed_refs`.
- `TurnOutcome` (graph): `known_by`, `ask_juniper`.
- `orion_ask`: a new `source_kind`, no new column.
- Env, in `services/orion-thought/.env_example` and the live `.env`: `ORION_REVERIE_DICE_ENABLED=true`. In `services/orion-hub`: `HUB_CURIOSITY_ASK_JUNIPER_ENABLED=true`.

## Files likely to touch

- `services/orion-thought/app/reverie_seeds.py`, `reverie.py`, `store.py`, and a new `reverie_dice.py`
- `orion/schemas/reverie.py`, `orion/reverie/questions.py`, `orion/cognition/prompts/reverie_question.j2`, `config/reverie/dice.v1.yaml`
- `orion/curiosity/focus.py`, `orion/curiosity/kickoff_prompt.py`
- `services/orion-hub/scripts/curiosity_investigation.py`, `ask_routes.py`, `static/js/vision-asks.js`
- `orion/schemas/ask.py`, both `.env_example` files, tests, READMEs

PR #5904 also changes `orion/curiosity/focus.py`. Whichever merges second takes in the other.

## Non-goals

- No more daydreams, runs or model calls than today.
- Nothing about who Orion says they are. PR #5880 owns that. This gets one row in its "One map".
- No judge or score decides which question is good.
- No asking anyone but Juniper.
- No hidden coins, and no "Roll one" button yet.
- Camera, bet and contradiction questions are not deleted.

## Risks

- **It becomes a chore for Juniper.** One a day, easy to pass, gone in a week.
- **Orion asks instead of looking.** The run must look first, and the card shows what they found.
- **The dice take a turn from the other kinds.** One a day, for 14 days.

## Acceptance checks

1. A replay of the last 30 days gives every kind turns, and never uses one newest memory twice in 3 days.
2. With the canary on, no 24 hours has more than 1 dice question sent, or more than 3 sent in all.
3. On day 15 no card is dealt, with no one touching a setting.
4. A dice hand always has three kinds, and a moment never comes back within 30 days.
5. One real question goes the whole way: asked, shown in Hub, answered, and shown to Orion once in their next run.
6. A second ask in one day opens no card. A pass is never stored or shown as "no".
7. A run given a daydream question is no longer told it came from a conversation.
8. With both switches off, everything runs as today, apart from the 3-day rest and the fixed line.

## Recommended next patch

One draft pull request, in this order, so any part can stop without the others:

1. No repeats, and the fixed line.
2. The card and the answer coming back.
3. The dice, only if the 10 trial hands on the agent lane read well.

Going live needs three services on the new code: `orion-thought`, `orion-hub` and `orion-cortex-exec`, which holds the prompt. The pull itself rebuilds every service that carries a changed shared file, so the real list comes from `scripts/rebuild_affected_services.py --plan` on the day. That needs Juniper's yes at the time.
