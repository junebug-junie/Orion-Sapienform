## Why this exists

Orion has not finished a wonder sitting yet. The first one on the repaired code waited 175 minutes for a GPU, then ended in 7 seconds without asking Orion anything. Two things caused it. Sittings could use only one GPU seat, while Orion's other curiosity can use four. And one quick model call, which pairs each question with something from Orion's life, matched nothing, and the sitting gave up at once.

## The broader arc

Orion wonders is a place where Orion can think about hard questions, take a position, live beside it, and come back to it. It belongs to the persistent presence epic (issue #5159). The design is `docs/superpowers/specs/2026-12-25-orion-wonders-design.md`.

## What came before

- PR #5926 is the design. It kept sittings off chat's card as a hard rule. Juniper changed that rule on 2026-12-30, and the design now says so.
- PR #6070 repaired the turns themselves. No real sitting has reached a turn on that code yet, because of what this fixes.
- PR #6072 built the test of whether a position is Orion's. It needs sittings that finish.

## Related tickets

- Orion's persistent presence and the work around it: issue #5159.

## What this changes

- A sitting may use chat's card while Juniper has lent it, on the same terms as Orion's other curiosity. Its own card still comes first.
- When no question can be offered, other old memories are drawn and paired, up to 3 draws in all. A question is still never offered without something of Orion's life beside it.
- A pairing call that fails counts as one draw. Before, it gave back a seat that can take hours to get.
- Every sitting that pairs keeps how each draw went (`unreadable.pairing`), and `dig wonder` shows it.
- A sitting whose seat is being taken back starts no new turn, so a page is not begun and then cut off.

## What this does not do

- It does not prove a sitting works. That needs one real sitting after a deploy.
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

- Severity: medium. Juniper may feel it. If she starts talking while a sitting is on chat's card, her reply waits for the model call in flight. Orion's turns took 15 to 19 seconds in the last sittings. The code's own limit is about 570 seconds.
- Severity: low. The class still waits behind `system` work on both cards, so a busy night can still be slow.
- Severity: low. Three draws can all pair nothing. The row will then say how each went.
