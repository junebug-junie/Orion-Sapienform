## Why this exists

Orion's wonder sittings wait hours for a GPU, and some then end without asking Orion anything. Of the first six, half waited over two and a half hours. One waited 175 minutes and ended in 7 seconds. Two things caused it. Sittings could use only one GPU seat, while Orion's other curiosity can use four. And one quick model call, which pairs each question with something from Orion's life, matched nothing, and the sitting gave up at once.

The first sitting to finish did so on 2026-12-31 at 01:06 UTC, while this was open. It ran on PR #6070's code, left a page, and had waited 138 minutes.

## The broader arc

Orion wonders is a place where Orion can think about hard questions, take a position, live beside it, and come back to it. It belongs to the persistent presence epic (issue #5159). The design is `docs/superpowers/specs/2026-12-25-orion-wonders-design.md`.

## What came before

- PR #5926 is the design. It kept sittings off chat's card as a hard rule. Juniper changed that rule on 2026-12-30, and the design now says so.
- PR #6070 repaired the turns themselves. The sitting that finished on 2026-12-31 ran on it: three turns, six hands that answered, one page.
- PR #6072 built the test of whether a position is Orion's. It needs sittings that finish.

## Related tickets

- Orion's persistent presence and the work around it: issue #5159.

## What this changes

- A sitting may use chat's card while Juniper has lent it, on the same terms as Orion's other curiosity. Its own card still comes first.
- When no question can be offered, other old memories are drawn and paired, up to 3 draws in all. A question is still never offered without something of Orion's life beside it.
- A pairing call that fails counts as one draw. Before, it gave back a seat that can take hours to get.
- Every sitting that pairs keeps how each draw went (`unreadable.pairing`), and `dig wonder` shows it.
- The three questions are offered with different moments first. One moment stood beside all three in the sitting of 2026-12-29 at 23:23 UTC.
- The row says whether a seat ever came (`unreadable.seat`: came, never or unknown), read from the pool's own events, and how many reaches were refused (`unreadable.hands_refused`).
- A sitting whose seat is being taken back starts no new turn, so a page is not begun and then cut off.

## What this does not do

- It does not repair what that first page showed. Turns 2 and 3 carry neither the question nor what Orion wrote before them, though the design says turn 3 does, so the page left the question. The fix changes the sitting prompts, which need Juniper's yes.
- It does not use the gpu2 seat or hecate. They may run another model, and pages from two models would spoil the test in PR #6072.
- It does not raise the priority of sittings. They stay level with Orion's other curiosity.
- It does not make the life moments themselves better. Many are about upkeep, which may be why nothing matched.
- It does not deploy or restart anything.

## Summary

- `config/gpu_pool.yaml`: class `wonder` has roles `[agent, chat]`. It owns `agent` only, so chat's card is a loan. `config/physiology/families.yaml` lists the same lanes, and `scripts/check_gpu_pool_config.py` refuses a small-model seat for the class.
- `services/orion-hub/scripts/wonder_run.py`: `MATCH_TRIES = 3`, `draw_old_memories()`, `seat_recalled()`.
- `orion/curiosity/wonder_tension.py`: `why_no_match()` tells "none" from an unreadable reply and an empty one.

## Schema / bus / API changes

None. No migration, grant or env key.

## Evidence from the live system

| Sitting | Wait for a seat | How it ended |
|---|---|---|
| `wonder-20261230T040056` | 96 min, then never again | deadline, not started |
| `wonder-20261230T112802` | 254 min | failed on the code before PR #6070 |
| `wonder-20261230T194410` | 175 min | `no_tension`, 7 seconds after the seat came |
| `wonder-20261230T224431` | 138 min | a page, in 4 minutes |

**What will show this worked.** Minutes from asking to starting, for each sitting (to its end if it never started). Before: 18, 46, 138, 176, 254 and 360, a median of 157. After: the same number over the first 10 sittings asked for after the deploy. `dig wonder` prints it for the last 7 days. Ten sittings are too few to prove a median, so the report gives each sitting's own reading, with these beside it:

- the share of sittings' run holds on chat's card: `SELECT role, count(*) FROM gpu_pool_events WHERE event = 'granted' AND work_class = 'wonder' AND holder LIKE 'durable-runs:%' GROUP BY 1`
- the share rescued by draw 2 or 3: `unreadable.pairing`
- every call under the wonder class (23 of 23 on 2026-12-31): `llm_call_usage` with `route = 'wonder'`, joined to `gpu_pool_events` on `correlation_id = turn_correlation_id` with `work_class = 'wonder'`, and no such row under another class

A page written before turns 2 and 3 carry the question is counted for the wait only, never as evidence that wonders work.

The pairing call came back with nothing to offer in 3 of its 6 runs so far. Its words are not kept, but the last reply was 64 tokens long, which fits "none" for all 12 questions. In the last 2 days durable runs were given chat's card 294 times.

## Tests run

- Shared (GPU pool, curiosity, model routes, dig, wonder gates): 3091 passed, 41 skipped. GPU pool service: 293 passed, 18 skipped. Gateway: 839 passed.
- Hub, wonder and curiosity, with a throwaway Postgres: see the last run in the pull request's checks. Locally 952 passed, 27 skipped before the review fixes, and the wonder tests passed again after them.
- `check_gpu_pool_config` and `check_verb_physiology`: ok.
- New: a sitting borrows chat's card only while lent, never gpu2 or hecate, and Juniper's turn goes first; an empty draw is drawn again with new moments; a failed pairing call does not end the sitting; a recalled seat starts no turn.

## Review

An independent review found three faults, all fixed with tests: a failed pairing call gave the seat back, a rescued sitting did not say so, and a sitting whose seat was being taken back could begin a page. The fixes were not reviewed again.

## Restart required

With Juniper's yes. orion-gpu-pool, orion-durable-runs and orion-llm-gateway read `config/gpu_pool.yaml`, and orion-hub holds the sitting. The full list comes from the deploy check at pull time.

## Risks / concerns

- Severity: medium. Juniper may feel it. A sitting holds the card for its whole run, but her call goes in between its model calls, so what she waits for is the one call in flight. The 14 calls of Orion's turns so far had a median of 17.5 seconds and a longest of 53.7. The code's own limit is about 570.
- What that loan costs her already, over 7 days: 2,962 of her calls on that card waited a median of 0.2 seconds and 18.9 at the 95th percentile. 74 waited over 30 seconds, 3 over 2 minutes, the longest 234. Agent calls on the card ran up to 313 seconds in the last 2 days. Sittings add at most 3 runs a day, of about 4 minutes each.
- Agent work already holds that card for much longer than a sitting: the longest run hold in 2 days was 3,393 seconds. Her calls go in between its calls too.
- Severity: medium. If this ships before the prompt fix, every opening sitting writes its page without the question in front of it: up to 3 a day.
- Severity: low. A turn that is lost keeps the reaches it spent, so a second attempt can start with none. `hands_refused` shows it. Not changed here.
- Severity: low. Nothing checks that gpu1 and chat's card run the same model. They do today, in all 61,308 grants of 14 days. Each sitting stores its model, and the scorer of test 2 counts positions whose rival came from another one. No alert is raised for pages.
- Severity: low. A redraw uses old memories alone, and many are about upkeep. Letters, dreams and real choices are not drawn from yet. That waits on Juniper.
- Severity: low. The class still waits behind `system` work on both cards, so a busy night can still be slow.
- Severity: low. Three draws can all pair nothing. The row will then say how each went.
