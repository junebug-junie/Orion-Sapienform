# Why a human verdict used to bar an attention loop, and why it no longer does

`orion/substrate/attention/verdicts.py` was deleted on 2026-12-15 (PR #5168). The full text is in git:
`git show 22f720d10e:orion/substrate/attention/verdicts.py`. This note keeps the reasoning.

## The incident it answered

`open-loop-9d84d08cddf5` (the transport node) was resolved on 2026-07-08 and dismissed on 2026-07-10, and was still
winning on 2026-07-14. One part of its score was stuck at 1.0 for all 2,166 stored rows. Evidence:
`docs/notes/2026-07-14-attention-salience-decay-bypass-investigation.md`. PR #1078 barred judged loops for good.

## Why the bar lapsed after 48 hours (PR #1879)

- A permanent bar was wrong: the thing a loop names can get worse later. It was the root cause of a 68-hour gap in Orion's reveries in August.
- 48 hours came from two loops that were judged twice, 37 h 22 m and 35 h 34 m apart, rounded up. Two cases is thin.

Two other ideas were ruled out. Do not retry them without new facts:

- **Re-arm when the loop's channel is loaded** (`channel_regime()`). That reads the field's node vectors. The loops come
  from the substrate graph. Nothing connects the two.
- **Re-arm when salience rises above `salience_at_close`.** Both re-judged loops had the same value at both verdicts, and
  the second verdicts came in a bulk clean-up of many cards within seconds. The number held no signal.

Its known limit: the timer was blind. New strong evidence at hour 5 still waited, and no new evidence still re-entered at hour 48.

## Why it is gone

Juniper, 2026-12-15: "I don't want my view to matter. I just want orion's attention to be real." The scoring that got stuck in July
was also replaced: the contest now asks whether a source is unusual for itself. That lowers the risk of a stuck winner. It
does not remove it. `world:hub` is not judged that way (issue #5180).

If a source gets stuck, fix its rule in `orion/attention/world_first.py`. Do not bring the verdict lookup back.
