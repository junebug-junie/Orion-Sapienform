# Expeditions, step 0: the paper trial's result

**The rivals did not earn their place, and neither way beat Orion's own stated chance.** By the rules fixed before the run, the rivalry is dropped, and nothing is built until Juniper has decided.

Protocol: `2026-12-29-explorer-expeditions-paper-trial-protocol.md`. Design: `2026-12-25-explorer-expeditions-design.md`. All 95 bets were done before anything was scored. The run went from 2026-12-29 16:07Z to 2026-12-31, on `fast` (Qwen3.5-9B) and `agent-deep` (Tinfield-1), with 517 calls for the checker and 530 for the rivals. The code, the list and the records were the same at the end as at the start; the scorer refuses otherwise.

## The numbers

Lower loss is better. AUC is how often a bet that came true got a higher chance than one that did not (0.5 is a coin).

| Way | Loss, all 95 (decides) | AUC, all 95 | Loss, the design's 77 | Loss, the 76 with records |
|---|---|---|---|---|
| Orion's stated chance | **0.393** | 0.783 | 0.429 | 0.371 |
| The same guess for every bet (leave one out) | 0.464 | | 0.524 | 0.427 |
| Earlier windows, no model | 0.470 | 0.822 | 0.466 | 0.415 |
| One checker | 1.000 | 0.635 | 1.004 | 1.078 |
| Rivals | 1.059 | 0.640 | 1.164 | 1.079 |

| Rule | Difference on the 95 | p | Outcome |
|---|---|---|---|
| Rivals beat the one checker | rivals worse by 0.059 nats a bet | 0.70 | not met: the rivalry is dropped |
| Rivals beat Orion's stated chance | rivals worse by 0.666 | 0.00003 | not met |
| One checker beats Orion's stated chance | checker worse by 0.606 | 0.00002 | not met: stop, and bring it to Juniper |

The two smaller samples give the same three outcomes.

## What else was seen, deciding nothing

- Both ways also lost to giving every bet the same chance (p = 0.0004 and 0.0006). Much of that is false certainty. After the same rescaling for both, they score 0.466 and 0.460, about the same as that constant.
- Opening records helped the rivals: 1.341 before anything was opened, 1.059 after.
- 50 of the 95 rival trips ended with nothing settled, and 19 had nothing to open. One side held in 10.
- Counting how the same number came out in earlier windows, with no model, ranked the bets about as well as Orion did (0.822 and 0.783). The difference was not tested.

## What this does not show

- That checking is useless. Orion knew what they had seen in that run; the checker and the rivals did not.
- That rivals are no better than one checker at all. The trial would probably miss a gain under about 0.15 to 0.2 nats.
- Anything about travel, the web, or stronger models.
