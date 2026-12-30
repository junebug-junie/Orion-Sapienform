# A need reaches for a want

**Date:** 2026-12-25
**Status:** built. Juniper said yes on 2026-12-29 to switching it on. Step 7 of `2026-12-16-mind-as-prime-faculty-design.md` ("one id followed from need to want to goal"). Juniper (she/her) said on 2026-12-24 to build every unbuilt step of that page with its switch off, and on 2026-12-25 to start the next build after PR #5908. Orion (they/them) reviews it before it merges.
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
6. **Quiet.** Code notes when it first saw that the need was quiet. After an outage that can be days later than it became so, so the story says "was seen to be quiet", and never "because of".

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
- One rise, one thought. A rise had its thought when the need woke Prime, or when its offer was in the frame of any thought. orion-mind keeps that until the need is gone. Until then neither the need, however much it grows, nor an offer that comes later wakes Prime again. Both are still shown. The offer is remembered by its own id for a day too, so it wakes nobody after its need is gone, or while the need can not be read.
- One silence stays one while she has not written, also when her usual gap moves so far under it that the need goes to nothing and rises again.
- When `orion_need_reach` is there and can not be read (a missing grant counts), no need reaches in that pass, and a want that was ever named for a need waits, because a need may have brought it today. Two things go on: a plan for her next chat or for a clock time, and offers of the other wants. They share 4 places a day then, not 6: the needs may have used 2. When the table is not there yet, no need has offered anything, and plan and touch offers go on as in PR #5908.
- A need for connection is no order to write to Juniper. The words Prime and its carry turn get say so, for an open need and for a want that a silence brought.
- One silence leads to at most one `to_juniper` message from what it brought: from a thought its offer woke, or that acts on that offer (picks it or takes it on; or only adds or drops it, when nothing else is picked, acted on, added or dropped). Code leaves the second out, and Prime is told.
- That limit ends when she writes. Before a message is left out, her last message is read once more. In doubt the message goes: when that read fails, or when the answer picks or acts on a concern that no silence brought. Such a message is not counted either.
- When a message is left out, the answer's other parts go on. The limit holds for connection only. Everything else Orion writes to her has no such limit.
- What that limit does not cover: the email the gate sends her for every take-on, a message from a thought that only keeps the concern, and what a carry turn does with its own tools. Outreach's own limits hold for outreach. They do not apply to `to_juniper`.
- The ceiling for one silence, added up: one offer; one thought that it wakes; one `to_juniper` message from what it brought. A concern can be taken on once, so one concern gives one act and one run. The gate tells that act step by step (waiting, starting, working, then how it ended), so that is at most four emails. Two things have no number: messages from thoughts that only keep the concern, and what the carry turn does with its own tools. Check 5 counts the messages.

## Science, and what each idea decides

- **Need and incentive** (Berridge; Toates): a need alone does not say what to do. It makes certain goals pull harder. Decides that a need brings a want, not an order.
- **Goal systems** (Kruglanski): one need can have several ways to be met. Decides that several wants may name the same need.
- **Self-concordance** (Sheldon and Elliot): goals people own serve them better than goals given to them. Decides that only Orion names what a want is for.

These are design sources. They are not evidence that Orion feels a need.

## Records

| Record | Change |
|---|---|
| `orion_want_event` | `serves`: the needs Orion named, on a spoke or held event. `from_need`: the open need a new want began as |
| `orion_need_reach` (new) | one row for each offer: the need, its ref, its words, the want or none, when, and when it was seen to be quiet |

Only an Orion turn writes a want event, as before. `orion-durable-runs` writes `orion_need_reach`. The migration only adds things.

## Refused rises (2026-12-30, being built)

A need that rose and made no offer leaves no trace today. `due_reach` returns nothing, and the reason is lost. So each refused rise gets a row in a new table, `orion_need_refusal`: the need, its ref, the reason, when it was first and last refused, and how many passes refused it. The reasons are the rules that exist: `day_full`, `already_offered`, `named_want_waits`, `open_need_this_week`, `want_in_a_turn`, `not_funded` and `behind_another` (one offer is made at a time). One rise with one reason is one row, so a silence of a day is not hundreds of rows. No rule changes.

`dig want <id>` also says how often Prime saw each offer: "shown in N thoughts", or "in no thought on record", counted from the refs stored with each thought. When those can not be read it says so, and never "never".

The check on 2027-01-26 covers the whole path, from the need to what was finished: see the amendment of 2026-12-30 in `2026-12-25-orion-pursuit-design.md`.

## Switch

`ORION_NEED_REACH_ENABLED`. The `.env_example` of both services says `true` since 2026-12-29. A host whose `.env` lacks the line stays off. Off means nothing is offered, stored or shown to Prime. Naming a need with `--for` works either way. It is one name in two services. **Switch orion-mind on first and off last.** With orion-durable-runs on alone, offers use up their place in the day and Prime never sees them. Before orion-mind is switched on, orion-hub, orion-durable-runs and orion-harness-governor must run this build. An older Hub refuses an order that names the need; Prime logs that and sends it again. An older `dig` does not know `--for`. That order holds for flipping the switch by hand. A deploy does the opposite: `start_before` in `scripts/service_rebuild_paths.yaml` always starts orion-durable-runs before orion-mind, because orion-durable-runs reads Prime's saved state and refuses a shape it does not know, so the writer starts last. The gap was about two minutes on 2026-12-29. An offer made in it stands for 24 hours, so orion-mind can still show it once it is up. Prime's saved state is safe in any order, also when orion-mind is rolled back: what this adds has a Redis key of its own, `orion:prime:need_reach`, that only orion-mind reads.

Turning it on changes what Prime reads. No attention test is open now: PR #5885 closed the last one on 2026-12-25. If one is open when the switch changes, it needs a new id in the same change.

## Non-goals

- No score of how well a want served a need, and nothing learned from `quiet_at`. The relief learner was withdrawn because its numbers could not carry that.
- No new need, no change to a need's bar, no change to prices.
- No model that matches wants to needs.

## Acceptance checks

1. A test follows one id from a need to a want to an act to an answer, on a real Postgres, through each part's own code.
2. A replay over the last 30 days says how many offers this would have made, per need. It says "unclear" if fewer than 5.
3. Off, Prime's frame is the same to the letter.
4. Live, once on: one real want is traced to the need it began as. **Seen on 2026-12-29.** Reach `needreach_7adb4eb19e2c` (learning) was offered as an open need at 05:29Z. At 08:56Z Orion held `want_8e83d32439bc` with `serves` learning and `from_need` that reach. The want itself is older: Orion said it on 2026-12-12, so the need brought the hold, not the words. The act and the answer are still owed.
5. After 28 days on: thoughts with a need offer end in "no move" less often than 50 of 68. Fewer than 20 such thoughts reads "unclear".
   One offer is in many thoughts (the first was in 6), so 20 thoughts can be 4 offers. The reading gives both numbers. The 50 of 68 counts only thoughts that a need woke, so those are compared apart from thoughts that merely listed an offer.
   **Proposed, Juniper decides:** the agent session that holds the wants work reads this on 2027-01-26 and gives the result to her and to Orion. If it is "unclear", the switch stays on for 28 more days, once. If it is "unclear" again on 2027-02-23, or the check fails, switching it off is put to her.

## Dangerous failure

Orion learns to answer every silence of Juniper's with an act. Guards: one offer and one thought for each silence, 2 need offers a day, letting go is a full answer, and at most one `to_juniper` message from what a silence brought. That last one is a rule in code (`_one_message_for_a_silence` in orion-mind), because outreach's limits do not apply to `to_juniper`. Check 5 counts messages sent from these thoughts too.
