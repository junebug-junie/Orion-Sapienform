# Tinfield-1 on Lapilli, hecate, two V100s: first test window, 2026-12-24

**Answer:** it runs on our cards, it is fast, and it did not crash. It missed one of the acceptance lines: 11 of 12 on the
fixed quality tasks, where the line was 12 of 12. This does not show that it answers better than the 27B. That is the 30
paired repo tasks, not run yet. vLLM is back as the default.

Lapilli `255981e`, Tinfield-1 Q4_K_XL, int8 KV, 262,144 context, one slot. All calls went through the gateway under an
operator lease. Run A has `peer-exclusive`, run B does not.

| Check | Result |
|---|---|
| Load time | 63 s (A), 56 s (B) |
| Writing speed, code | A 142, B 146 tokens/s (3 runs each; published 147) |
| Writing speed, prose | A 96, B 99 tokens/s (3 runs each; published 103) |
| Time to first word, new prompt (B) | 8K 2.8 s, 32K 9.5 s, 132K 40 s, 229K 77 s, 245K 82 s |
| Same prompt again (B) | 0.3 to 3.5 s |
| Context grid, 8K to 229K (B) | 36 of 36 right |
| Fixed quality tasks (B) | **11 of 12.** One planning answer gave a schedule of 18 instead of 20 |
| Queue, refusals, disconnect, timeout (B) | 5 of 5 passed |
| JSON schema | followed; a cut answer reports `length` and `parse_finalize_reflection_payload` raises on its text |
| Real Claude Code turn with tools (B) | fixed a small bug in 6 turns, 41 s; checked separately |
| Lowest free RAM | 101 GiB; no OOM kills, no restarts |
| Peak power, both cards | 502 W together; hottest 73 C (card 0) and 46 C (card 1) |

A against B: too close to call with 3 runs each. B keeps 48 GiB of experts in RAM, A 18 GiB.

For scale only, not a paired test: the 27B took 86 s to first word at 132K in November, before its drafter.

## Not tested

- **Endurance** (a forced full 32K output at full context). Lapilli refuses `logit_bias` in this setup, so the case did not run.
- **The effort level Lapilli applied** in the Claude Code turn. Its record does not show it.
- **Quality against the 27B**, and three cards.

## What we learned for next time

- Lapilli keeps 8 tokens of the context for itself. Use `--context-slack 8`.
- The operator lane is shared. Another session's replay took the seat 90 s after the swap and got four answers from Tinfield
  while expecting the 27B. It threw them out. Announce the window to other sessions, and always check the served model name.
- One of Orion's runs (`fe036f2f6103`) was recalled at the un-lend and cut after its 10 minutes. It ran again on circe and completed.
- Three model calls were running when the pool and gateway restarted at the start. What happened to them was not checked.

## Times (UTC)

| | |
|---|---|
| Cards un-lent (`operator:lapilli-window`) | 09:40:57 |
| Lapilli started | 09:56:57 |
| Run B started | 10:25:49 |
| Going back | 10:53:03 |
| vLLM healthy, then cards lent again | 10:56:12, 10:57:06 |

Durable runs in the window (09:40:57 to 10:58): 33 runs had at least one event, and 0 had a `run.listener_wait` row. 0 durable
chat messages were sent. So the hour-long Deep Thinker wait was still not seen.

`cases.jsonl` has every case without its text. `host-10s.csv` has card power, heat, memory and free RAM every 10 s; it starts
at about 09:59, so the un-lend and the first load are not in it.
