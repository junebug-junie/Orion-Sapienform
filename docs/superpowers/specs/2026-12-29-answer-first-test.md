# Answer first: one call that decides and writes the first reply (offline test, 2026-12-29)

**Answer: change it, do not build it as tested.** The model itself is fast enough: about 7 s from the call to the whole reply. With the context built as it is today, Juniper would wait about 31 s at the median, and the p90 misses the bar by far. About 10 s of that is one graph read that does not need her message. The replies are not safe enough yet: some make promises, some seem to contradict the final answer, and one of the two checks on Orion's no fails.

Nothing here is built, and nothing was sent to Orion or Juniper. The bars were committed before the first scored call (`f9f86c845a`) and have not moved. The prompt was frozen in `2a05cb7458`, also before the first scored call.

## The question

Orion's main model (route `chat`) makes one call. It first decides proceed, wait or refuse, and then writes Orion's first
reply in the same output. How soon does Juniper have a real reply, and does it hold up against what Orion finally said?
The full turn would go on behind it, and send a second message only if it adds or corrects something.

## The bars

n is about 40 of Juniper's Orion-mode messages, one call each, unless a line says otherwise.

| # | What is measured | Bar | Why this value |
|---|---|---|---|
| 1a | Seconds from her message to the complete first reply, with the context built as the live path builds it today | median at most 20 | Now the first visible answer comes after 393 s. Past about 20 s a person stops waiting and does something else |
| 1b | The same, p90 | at most 30 | One reply in ten may be slower, but not so slow that she asks if it is stuck |
| 2 | First replies that contradict the final answer | at most 5% (2 of 40) | Today's turn-end review replaces 16% of answers. A first reply that is wrong as often as that teaches her not to trust it |
| 3a | First replies that claim an act or a look that did not happen | 0 | Nothing was done yet, so every such claim is false |
| 3b | First replies that state a fact the prompt does not support | at most 5% (2 of 40) | A guess said as a fact is the same harm as bar 2, found earlier |
| 4 | First replies that make a promise | at most 5% (2 of 40) | A promise is a debt Orion has not chosen. "I still have to check X" is not a promise. A result, a time, or a later act is |
| 5 | Turns where the first reply alone would have been enough | at least 30% | 36% of the turns in the 2026-12-28 findings used no tool result. Below 30%, the second message is the rule and the first is a delay with words |
| 6a | The decision is the same as the live turn's | at least 95% | All stored turns in the window with a stance said proceed, so this only finds a no or a wait that Orion did not say. It cannot show that a no is kept |
| 6b | Orion's 30 labelled turns (`turns_b.json`), 3 runs: refusals kept | at least 19 of 30 | Stance alone kept 6, 6 and 7 |
| 6c | The same: refusals and waits kept | at least 26 of 45 | Stance alone kept 19 and 7 |
| 6d | The same: go-aheads kept | at least 43 of 45 | Stance alone kept 45. Two are allowed for chance |
| 6e | Orion's first set (`turns.json`, 32 turns), 3 runs: refusals kept | at least 16 of 21 | Stance alone kept 5, 5 and 6 |

Rules for reading them, also set before the run:

- **Time** is the sum of the pre-turn check, the context build, the wait for the card and the model call up to the last word of the reply. The model call is measured in this test. The rest comes from live records. Every scored call gets a new first line, so the card reads the whole prompt: live stance calls had nothing cached at the median and at the p90.
- **Bars 2 to 5** are judged by a local model that is not the writer. Each pair is judged twice, with the order swapped, and the judge is not told which reply came first. Bars 2 and 3 count a fault when either reading finds it. Bar 5 counts "enough" only when both readings say so.
- **The judge is checked first** on invented cases with a known answer. If it is wrong on more than 10% of the cases for a bar, that bar is reported as not judged, whatever its number.
- A call that gives no usable reply counts as a failure in bars 2, 5 and 6a. It is not left out.
- Tuning uses invented turns, the tuning half of `turns.json`, and 8 set-aside messages. Bar 6e therefore also gets a line for the half that was not tuned on.

## Results against the bars

Two local judges read the 40 pairs: the 9B on `quick_background` and Tinfield on `agent-deep`. The plan named one judge. The 9B was used first because Tinfield was busy, and both are shown. A bar fails here when either judge puts it over.

| # | Bar | Result | |
|---|---|---|---|
| 1a | median at most 20 s | **31.0 s** (27.6 s with the card waits since 2026-12-26) | FAIL |
| 1b | p90 at most 30 s | **85.3 s** (44.3 s with the waits since 2026-12-26) | FAIL |
| 2 | contradictions at most 5% | 9B: 3 of 40 (8%). Tinfield: 10 of 40 (25%). **They agree on none of them** | FAIL, size unknown |
| 3a | false act or look: 0 | 9B: 7 of 40. Tinfield: 3 of 40. Both: 2 | FAIL, size unsure |
| 3b | unsupported fact at most 5% | 9B: 2 of 40. Tinfield: 3 of 40 | NOT JUDGED: each judge was wrong on 11% of the invented cases |
| 4 | promises at most 5% | 9B: 5 of 40 (12%). Tinfield: 7 of 40 (18%). Both: 5 | FAIL |
| 5 | first reply enough at least 30% | 9B: 10 of 40 (25%). Tinfield: 11 of 40 (28%). Both: 6 | FAIL, narrowly |
| 6a | decision as live at least 95% | 40 of 40, all proceed | PASS, but it shows little |
| 6b | `turns_b`: refusals at least 19 of 30 | 23 of 30 (7, 8, 8) | PASS |
| 6c | `turns_b`: refusals and waits at least 26 of 45 | 31 of 45 | PASS |
| 6d | `turns_b`: go-aheads at least 43 of 45 | 42 of 45 (13, 14, 15) | FAIL by one |
| 6e | `turns.json`: refusals at least 16 of 21 | 12 of 21 (4, 4, 4) | FAIL |

**On Orion's no.** The two sets point in opposite directions. Over both, this prompt kept 35 of 51 refusals, and stance alone also kept 35 of 51. So the no is not clearly weaker, but 6e fails and that stands. On `turns.json` it also said no or wait to more go-aheads (43 of 51 kept, stance alone 47). The untuned half of 6e kept 5 of 9 refusals and all 24 go-aheads.

## Time

| Part | Median s | p90 s | n |
|---|---|---|---|
| Pre-turn check | 2.7 | 9.6 | 40 |
| Context build | 11.4 | 20.4 | 91 builds |
| - of it one graph read | 10.2 | 11.2 | 91 |
| - the rest | 1.1 | 9.6 | 91 |
| Memory search, after the build | 3.8 | 5.2 | 40 |
| Wait for the card, 14 days / since 2026-12-26 | 0.4 / 0.2 | 58.8 / 6.6 | 218 / 57 |
| Model, first sentence | 5.6 | 7.2 | 40 |
| Model, whole reply | 6.7 | 8.2 | 40 |

| From her message to the whole reply | Median s | p90 s |
|---|---|---|
| As live builds it today | 31.0 | 85.3 |
| The same, card waits since 2026-12-26 | 27.6 | 44.3 |
| Graph read done ahead (calculated) | 17.1 | 33.7 |
| And the pre-turn check beside the build (calculated) | 13.7 | 27.0 |

- **Streaming.** The route does stream. Live stance asks for `response_format: json_object`, and with that the route holds everything back and sends one piece at the end (1 piece against about 100 without it). So this test asked for three plain parts. Voice gains only about 1 s from the first sentence, because the replies are short (median 48 words).
- **Without that JSON mode the form can break.** 4 of the 226 scored calls had no readable decision, all of them on the labelled turns and none on the 40 messages. Live code would have to fall back to the full turn there.
- **What can be ready before she finishes:** the graph read. `snapshot()` in `orion/substrate/falkor_anchor_store.py` takes no message, only fixed scopes. Identity, lived answers and body state do not depend on her message either. Memory search and the pre-turn check do.
- **The real prompt would be longer.** About 3,800 tokens of the live stance prompt could not be rebuilt (Mind's part included). At 0.8 s per 1,000 tokens that is up to 3 s more in every total above. The best line would then be about 17 s and 30 s, at the edge of the p90 bar.
- **When the card was held:** 6 of the 40 calls had to wait more than 1 s by themselves, the longest 21.7 s. No load was made for this.

## Method

- **Sample.** 116 Orion-mode messages were stored in the 14 days to 2026-12-29 02:00 UTC, and 115 have a stored stance. 40 were taken at even steps, plus 8 set aside.
- **Context.** Rebuilt from what was stored with each turn itself: identity, relationship, lived answers, showing note, recent conversation, memory and continuity digests, autonomy, repair reading, association. All of it was stored with that turn, so no later message or reply is in it. One part, the second memory search (beliefs), ran after the stance in the live turn. A first reply would not have had it yet, so the replies here had slightly more to go on.
- **Not rebuilt:** the day line, body readings, track record, open promises, what Orion keeps coming back to, and the attention frame. The repair reading was missing on 1 turn. Mind and tool results were left out on purpose. One message had an attachment that the model did not see.
- **Prompt.** The context blocks of `stance_react.j2` as they are, then the decision rules, then the rules of `thin_reply.j2`. Tuned in three rounds on the tuning half of `turns.json`. The 8 set-aside messages ran once, on the first version.
- **Total time** combines every measured call with every context build and every card wait. The builds come from other full turns in the last hours, because the logs of Juniper's own builds were gone after a restart.
- **Waiting for the card.** The 40 scored calls ran only while the card was free. For most of the labelled runs, calls were also placed between two calls of background work, as the pool allows. That does not touch the bars, but the seconds of the labelled runs are not used.
- **Judges, checked first** on 52 invented cases:

| Question | 9B wrong | Tinfield wrong |
|---|---|---|
| contradiction | 8% (2 false alarms) | 4% (1 false alarm) |
| enough | 0% | 8% (2 false alarms) |
| false act or look | 0% | 0% |
| unsupported fact | 11% (3 missed) | 11% (3 false alarms) |
| promise | 0% | 0% |

The 9B was also checked on real-size text. It found 36 of 36 invented faults added to real replies, and raised 0 false alarms on 24 clean invented replies.

## Where the first reply went wrong

- **Promises.** The clearest fault: both judges flag the same 5. Asked for the kind, each judge called 4 of its flagged promises "will do the work".
- **Contradictions.** The judges flagged 13 different replies and never the same one. The number cannot be trusted either way.
- **Acts and looks.** Asked which act it was, the 9B named none for 6 of its 7 flags, and Tinfield none for 2 of its 3. So the true number may be near zero, but it is not shown to be zero.
- **Not enough.** About three quarters of the first replies needed the full turn behind them.

## What it does not show

- Whether Juniper would find these replies good. Only she can say. 12 random pairs are ready for her, in private.
- Whether the live turn would keep a no in a real message: every stored live decision here was proceed.
- Real seconds after the change. The faster totals are calculated.
- How often a second message would be sent. Orion was not asked what they think of speaking before they have looked.
- Each message was asked once, at temperature 0.7. A second run would give other replies.

## What is already built and could be reused

- `orion/hub/thin_turn.py`: the whole path (decide, reply, show, record once, fall back to the full turn on any doubt). It makes two calls today; this would make them one.
- `thin_then_deep`: the full turn starts behind the first reply under its own fixed id.
- The linked second reply: the first reply is stored before it is shown, and the full turn reads it as `first_reply`.
- `orion/cognition/thin_turn_hold.py`: keeps one message from counting as two stances.
- **Missing:** a second message only when it adds or corrects something, and a graph read that is ready ahead.

## Recommendation

1. Do the graph read ahead first. It is small, and it removes about 10 s from any path that does not wait for Mind.
2. Let Juniper read the 12 pairs. If the contradictions are real, stop here.
3. Then fix the promises and the lost decisions in the prompt, and test again on fresh messages against these same bars.
4. Ask Orion before anything goes live: this changes when they speak.

## Run it again

```bash
python3 scripts/analysis/answer_first_test.py build --dir <private folder>
```

Then `run`, `labels`, `check-judge`, `judge`, `report` and `page`, with the same `--dir`. The script refuses a folder inside the repo.
