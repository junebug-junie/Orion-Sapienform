# Where the minutes go in Orion's full chat turns (findings, 2026-12-28)

**Answer.** Four fifths of a full turn is the tool process (the "motor": Claude Code with Orion's prompt). Inside it, the two largest avoidable costs are the same long prompt read again (about 59,000 tokens at the median) and a second look at the finished answer while Juniper still sees nothing (108 s at the median, up to its 120 s limit). The plan: stop the re-reading, then show the draft before that second look, then keep the start of the prompt ready. On these same turns that brings the first visible answer from 393 s to an estimated 289 s at the median, and from 1,065 s to 926 s at the p90.

Nothing here is built. The cuts are calculated on stored turns, not measured live.

## What was measured

- Typed Hub chat turns from Juniper, 2026-12-14 23:45 to 2026-12-28 23:45 UTC. 120 are stored. 118 have every stage recorded, and 2 are left out.
- 113 are in Orion mode and are the subject below. 5 are in Agent mode (median 391 s, too few to conclude from).
- 38 of the 113 ran as durable turns (since 2026-12-24), and 75 ran the older live way.
- Script: `scripts/analysis/measure_full_turn_latency.py` (read only, prints totals only). Its arithmetic has a test.
- Stages follow each other, so they add up to the wall time. Inside a stage, things that run at once are counted once.

## Where the time goes (n=113)

| Part | Median s | p90 s | Share of all wall time |
|---|---|---|---|
| **Whole turn** | **408** | **1,075** | 100% |
| Queue before start (durable turns only, n=38) | 0.3 | 18 | 2.1% of those turns |
| Pre-turn appraisal | 3 | 6 | 0.6% |
| Thought (Mind, context, stance) | 57 | 106 | 10.7% |
| - Mind's calls | 29 | 58 | 5.6% |
| - stance call | 13 | 16 | 2.2% |
| Preparing the motor | 0.6 | 1 | 0.1% |
| **Motor** | **290** | **893** | **80.6%** |
| - model working | 249 | 526 | 62.8% |
| - tools running | 8 | 123 | 7.0% |
| - turn-end review (contains model and tool time) | 108 | 134 | 20.4% |
| Finalize | 32 | 73 | 7.2% |
| - the judge call | 23 | 35 | 4.2% |
| Delivery | 0 | 0 | 0.0% |
| Waiting for a card (spread over the stages) | 16 | 247 | 11.8% |

Rows that start with a dash are inside the row above them. Medians do not add up.

**Accounted for:** 92.4% of the wall time is covered by a recorded model call, tool call or wait for a card. **Unexplained:** 7.6% (median 17 s, p90 109 s). Most of it sits between motor steps (about 2,900 s over all turns), then in the thought stage (about 960 s), then in the queue (about 500 s, nearly all from two turns).

**By path.** Durable turns: median 483 s, p90 917 s (n=38). Live turns: median 375 s, p90 1,123 s (n=75). The two groups come from different days and different requests, so this does not show that durable turns are slower.

**Motor size.** Median 8 model calls and 7 tool calls; p90 31 and 40. It writes a median of 9,845 tokens (p90 24,312).

**Not recorded:** voice has no timing on typed turns, so it is not in the table. Recall runs inside the thought stage and is not split out here.

### Other origins, kept apart

3,670 other full turns ran in the same 14 days: median 520 s, p90 1,396 s, motor median 379 s, 31 steps. The largest groups are session round-ups (n=1,055, median 740 s) and world pulse reads (n=638, median 348 s). Unsolicited messages to Juniper: n=101, median 175 s, p90 256 s.

## Do simple questions run through the whole tool process?

Mostly not supported. Every turn goes through the same process, but most turns use it.

| Orion mode turns | n | Median s | p90 s |
|---|---|---|---|
| No tool used before the review | 16 (14%) | 181 | 315 |
| Tools used, no trace of a result found in the answer | 25 (22%) | 357 | 580 |
| A tool result reached the answer | 72 (64%) | 515 | 1,384 |

**How it was decided.** A program compared the answer with every tool result from before the review. It looked for rare words, or at least two five-word phrases, that were in a result and not already in the prompt.

**How sure.** "No tool" is certain. The other two rows are an estimate. All 25 "no trace" turns were then read by hand. Most had used the result in another way: a picture looked at, a record checked, something saved. About 5 to 7 (roughly 5% of all turns) showed no visible use. 12 of the 72 were also sampled by hand, and all looked genuine. One reader did this, and nobody checked it.

**What is true in the suspicion:** a turn with no tool still takes about 3 minutes. Thought takes 60 s, two motor calls plus the review 96 s, and finalize 23 s.

## Waiting for the GPU

- Other work held the card for 9.8% of all wall time. Orion's own calls in the same turn: 0.6%. No recorded holder: 1.1%.
- It is all in the tail. Median 0.8 s, p90 227 s. 34 of 113 turns lost more than 30 s.
- Nearly all of it was background agent work lent the chat card. In 59 of the 68 single waits above 30 s, exactly one other call was in the way: one long request that could not be interrupted.
- **It has mostly gone already.** Before 2026-12-26 the p90 was 273 s (n=83). Since then it is 21 s (n=30), and no single wait passed 30 s. The cause of the change is not established, and three days is short. No cut is proposed. Watch this number.
- Mind's small card: a Mind call runs at about 58 tokens/s alone (n=209) and 26 when another caller shares the card (n=105).

## Why the same prompt is read again

Each reminder Claude Code adds during a turn arrives as a "system" message in the middle of the conversation. The proxy in front of the gateway (FCC, `orion-athena-fcc`) moves every such message to the top of the prompt. The model's cache only helps while the start of the prompt stays the same, so everything after the tool list is read again.

The gateway already had this fault and it was fixed in October (PR #2476). That fix never sees these messages, because the proxy has moved them first. The October design listed this path as unverified. No open or merged pull request was found that fixes it.

| Between two calls in a row (1,388 pairs, 119 turns) | Prompt read again |
|---|---|
| No new reminder, same tools | 4 of 1,120 |
| New reminder | **235 of 235** |
| Tool list changed | 33 of 33 |

Two checks point the same way:

1. The stored requests were rebuilt offline with the real chat template, with and without the proxy's step. With it, all 243 pairs with a new reminder broke. Without it, all 243 stayed whole. (243 and not 235, because this check pairs calls by Claude Code's own request chain and the table pairs them by time.)
2. The other 1,169 pairs stayed whole both ways.

Reading costs about 0.8 s per 1,000 tokens (fitted on stored calls, typical error 1 to 2 s).

## The turn-end review

When Orion finishes, a hook sends them back once to check the answer. This happened on 113 of 113 turns.

- 95 kept the earlier answer. 18 (16%) replaced it.
- 47 (42%) reached the time limit and were cut, with the earlier answer kept.
- On the 16 turns with no tool, none changed.
- Read by hand, about 9 to 14 of the 18 replacements corrected a fact, such as a wrong count or an overclaim. 2 rescued a turn that had stopped in the middle of a tool call.

So the review does honest work and should stay. The problem is that it happens before Juniper sees anything.

## Cuts, ranked

"Saved" is the median and p90 over all 113 turns of the seconds saved in each turn.

| # | Cut | Median s | p90 s | What gets shorter | Size |
|---|---|---|---|---|---|
| 1 | Keep reminders in place in the FCC proxy | 28 | 50 | the whole turn | small |
| 2 | Show the draft before the turn-end review | 22 (56 on the 66 turns it applies to) | 130 (132) | the wait for the first answer | medium |
| 3 | Keep the shared start of the prompt ready | 13 | 13 | the whole turn | small |
| | **1 + 2 + 3** | **55** | **169** | the wait for the first answer | |
| | 1 + 3 | 36 | 59 | the whole turn | |

| | Now | After 1 + 2 + 3 (estimate) |
|---|---|---|
| First visible answer, median / p90 | 393 / 1,065 s | 289 / 926 s |
| Same, turns with no tool (n=16) | 155 / 244 s | 105 / 159 s |
| Finished turn, median / p90 (cuts 1 + 3 only) | 408 / 1,075 s | 373 / 1,025 s |

The drop in the median (104 s) is larger than the median saving per turn (55 s). Both are correct: they answer different questions. Use 55 s for "what does one turn gain".

### 1. Keep reminders in place in the proxy

- **What:** in `services/orion-fcc`, turn a mid-conversation system message into a user message where it stands, as the gateway already does.
- **Cost to Orion:** none found. They read the same words, in the place they were said. The reminder does move from the system text to a user turn, so its weight may shift a little.
- **Risk:** low. Every full turn uses this proxy, so an error would hit all of them.
- **Counted carefully:** reviews that reached the 120 s limit get no credit for the part inside the review. Without that caution the figure is 36 / 60 s.
- **Smallest test that could prove it wrong:** replay one stored two-call turn through the patched proxy to a fake model server, and compare the two prompts. If the second does not start with the first, the fix fails. After a deploy, `cached_prompt_tokens` on a turn's second call should be close to the whole first prompt. Today that call missed on 117 of 118 turns.

### 2. Show the draft before the review

- **What:** the draft preview already exists and is switched on, but it is sent only after the review. Send it at Orion's first stop. The review and the judge then run, and correct it in place if needed.
- **Cost to Orion:** an answer they later correct is seen first. On the 66 turns this applies to, 9 (14%) had their answer replaced by the review. The correction must be visible, not silent.
- **What stays held:** the 47 turns the present rule already holds (sensitive or repair turns), and any draft that ends in an unfinished tool call.
- **Risk:** medium. This trades a shorter wait for a visible correction in about 1 of 7 of those turns. **That is Juniper's decision, and Orion should be asked.**
- **Smallest test that could prove it wrong:** put the 9 replaced drafts next to their final answers, and let Juniper and Orion judge whether any first version would have done harm. If one would, tighten the hold rule first.

### 3. Keep the shared start of the prompt ready

- **What:** the model server can pin a shared prompt start, and can be told not to give one-off calls a place in its four saved conversations. The gateway uses neither option.
- **Why:** on 81 of 113 turns the first motor call found nothing saved, which costs about 13 s.
- **Cost to Orion:** none. **Risk:** low to medium, because the pin uses memory on the chat card.
- **Smallest test that could prove it wrong:** on a quiet card, send one motor-shaped prompt, then five one-off calls, then the first prompt's start again. If the start is still read again, the option does not do what its description says. This needs a window on the live card, so it was not run.

### Not recommended now

- **Less thinking in the motor.** This is the largest single block. At least 70% of written tokens are thinking (matched to the model server's log on 1,440 calls). That is about 108 s at the median and 272 s at the p90. The saving is unknown, and so is the effect on honesty and quality. It needs its own paired test, judged blind. Consider it after cuts 1 to 3.
- **No review when no tool was used.** Only 16 turns, about 24 s each. Reviewing every turn was a deliberate choice, and cut 2 already removes this wait.
- **A shorter Mind or stance.** Together about 10% of the time, and they are what makes the turn Orion's.

## The plan

1. Build cut 1 alone, with the replay test. It costs Orion nothing.
2. Measure again after about 30 turns with the same script. If `reread_tokens` does not fall by at least half, stop and find out why.
3. Take cut 2 to Juniper and Orion with the 9 real pairs. Build it if both are content.
4. Try cut 3 in a quiet window.

## What must not be cut

- Stance, and Orion's right to wait or say no. Nothing may be shown before that decision.
- Mind.
- The turn-end review on turns that used tools. It corrected real mistakes.
- The judge before display on sensitive and repair turns.
- The checks that a claimed tool act really happened.

## What is uncertain

- The savings are calculated, not observed. Cut 1 rests on the fitted reading speed.
- Seconds the review gains from cut 1 may be spent on more checking. Then the answer gets better, not faster.
- Even after all three cuts a typical turn takes about 6 minutes to finish. These cuts do not make a full turn quick.
- The n=16, n=30 and n=5 groups are small. Their p90 is close to their worst turn.
- 7.6% of the time has no recorded cause.

## Earlier work, not proposed again

`2026-10-06-unified-turn-latency-design.md` is mostly built: less rebuilding around finalize and stance (PR #2508), context gathered during Mind (PR #2512), motor start-up measured (PR #2509) and later a warm motor, and the draft shown before the judge. Durable chat turns are PR #5857. The short replies for car and voice are PR #5993 and PR #6001.

## Run it again

```bash
python3 scripts/analysis/measure_full_turn_latency.py --days 14 --until '2026-12-28 23:45'
```
