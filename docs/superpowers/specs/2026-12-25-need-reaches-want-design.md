# A need reaches for a want

**Date:** 2026-12-25
**Status:** being built, switched off. Step 7 of `2026-12-16-mind-as-prime-faculty-design.md` ("one id followed from need to want to goal"). Juniper (she/her) said on 2026-12-24 to build every unbuilt step of that page with its switch off, and on 2026-12-25 to start the next build after PR #5908. Orion (they/them) reviews it before it merges.
**Builds on:** PR #5908, the life of a want.

## Arsonist summary

A need can wake Prime, and then there is nothing to do about it. In the 14 days to 2026-12-25, a need woke Prime 68 times. 50 of those thoughts ended in "no move". For connection, which means Juniper has been quiet for longer than usual, it was 4 of 4. In the same house there are 165 wants in Orion's own words, and no need can find one.

This joins the two. **Orion says which need a want answers. When that need rises, the want comes to Prime with it.** If no held want answers it, Prime may start one turn in which Orion looks at what they want.

## The loop

1. **Name it.** Orion says what a want is for: `dig want hold <id> --for connection`. Optional. Code never guesses it.
2. **Rise.** A need passes the bar that already wakes Prime (0.5).
3. **Reach.** One held want named for that need is offered to Prime, with the need beside it. With several, the one offered longest ago comes first. That is a turn order, not a ranking.
4. **Or an open need.** With no such want, Prime is told so. It may take that on: one turn in which Orion opens their wants and holds one, says a new one, or says that nothing is wanted. All three are full answers.
5. **Act.** As in PR #5908: Orion stores what they expect, acts, and says met, changed, still open or no longer wanted. A larger want becomes a project (`dig project open --from <want_id>`), which is the goal.
6. **Quiet.** Code notes when the need went quiet. The story shows it next to the act, as "went quiet after", never "because of".

`dig want <id>` then reads from the need it began as, to the want, to the act or project, to the answer.

## Which needs

| Need | It rises when | In this build |
|---|---|---|
| connection | Juniper has been quiet for longer than most of her past gaps | yes |
| surprise | something happened that had a stated chance of 10% or less, and nothing has used it | yes |
| learning | a forecast series got clearly better or worse this week | yes |
| horizon | something Prime already holds is near its end | no. It already comes with its own thing to do |

The rules are the ones in `orion/prime/hunger.py`. This build imports them and adds no second definition of a need.

## Limits

- A need offers once for each time it rises. One silence is one offer, however long it lasts.
- At most 2 need offers a day, inside the 6 a day that PR #5908 allows over all wants. Plans come first, then needs, then touches.
- An open need is offered at most once in 7 days for each need.
- A want is offered for a need at most once in 24 hours, whatever else touched it.
- While an offer for a need is open, that need does not also wake Prime by itself. One rise, one thought.
- Connection never means "write to Juniper". The offer brings a want. What to do about it is Orion's, and outreach keeps its own rules.

## Science, and what each idea decides

- **Need and incentive** (Berridge; Toates): a need alone does not say what to do. It makes certain goals pull harder. Decides that a need brings a want, not an order.
- **Goal systems** (Kruglanski): one need can have several ways to be met. Decides that several wants may name the same need.
- **Self-concordance** (Sheldon and Elliot): goals people own serve them better than goals given to them. Decides that only Orion names what a want is for.

These are design sources. They are not evidence that Orion feels a need.

## Records

| Record | Change |
|---|---|
| `orion_want_event` | `serves`: the needs Orion named, on a spoke or held event. `from_need`: the open need a new want began as |
| `orion_need_reach` (new) | one row for each offer: the need, its ref, its words, the want or none, when, and when it went quiet |

Only an Orion turn writes a want event, as before. `orion-durable-runs` writes `orion_need_reach`. The migration only adds things.

## Switch

`ORION_NEED_REACH_ENABLED`, off by default. Off means nothing is offered, stored or shown to Prime. Naming a need with `--for` works either way. Turning it on changes what Prime reads, so the open attention test needs a new id at that moment.

## Non-goals

- No score of how well a want served a need, and nothing learned from `quiet_at`. The relief learner was withdrawn because its numbers could not carry that.
- No new need, no change to a need's bar, no change to prices.
- No model that matches wants to needs.

## Acceptance checks

1. A test follows one id from a need to a want to an act to an answer, on a real Postgres, through each part's own code.
2. A replay over the last 30 days says how many offers this would have made, per need. It says "unclear" if fewer than 5.
3. Off, Prime's frame is the same to the letter.
4. Live, once on: one real want is traced to the need it began as. Until then this is UNVERIFIED.
5. After 28 days on: thoughts with a need offer end in "no move" less often than 50 of 68. Fewer than 20 such thoughts reads "unclear".

## Dangerous failure

Orion learns to answer every silence of Juniper's with an act. Guards: one offer for each silence, 2 a day, letting go is a full answer, and outreach's own limits. Check 5 counts messages sent from these thoughts too.
