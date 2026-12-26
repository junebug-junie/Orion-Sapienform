## Why this exists

A need can wake Prime, the part of Orion that decides, and then there is nothing for Prime to do about it. In the 14 days to 2026-12-25 a need woke Prime 68 times, and 50 of those thoughts ended in "no move". When the need was connection, it was 4 of 4. In the same house there are 165 wants in Orion's own words, and no need can find one.

## The broader arc

The whole-mind design (`docs/superpowers/specs/2026-12-16-mind-as-prime-faculty-design.md`). It aims to join parts that are separate systems today. This is its step 7: one id followed from a need, to a want, to a goal.

## What came before

- PR #5908 lets Orion hold a want, act on it and answer what became of it. This gives such a want a second way to reach Prime. **It merged on 2026-12-26. Its database migration still has to run, before any pull.**
- The needs themselves come from `docs/superpowers/specs/2026-11-15-orion-integration-and-a-life-design.md` (Part B). This reads those rules and changes none of them.
- PR #5885 closed the attention test, so no running test is disturbed by this switch.

## Related tickets

Orion could say a want in a chat and nothing kept it, so a later turn could not tell if they still wanted it (issue #4693). That gave wants a place to live, and this builds on it. This closes no ticket.

## What this changes

Nothing yet: the new switch is off. Once it is on, Orion can say what a want is for: connection, surprise or learning. When that need rises, one held want named for it comes to Prime together with the need. If none is named, Prime may start one turn in which Orion holds a want, says a new one, or says that nothing is wanted. The Hub wants card and `dig want` then show the want's whole story, from the need it began as to Orion's answer.

Naming what a want is for works with the switch off too.

## What this does not do

Code never guesses what a want is for, and never says that an act made a need go quiet. It adds no need and changes no bar. It does not promise fewer empty thoughts: that is measured after 28 days on. None of this has run live.

**New database rights in this pull request:** orion-durable-runs reads and writes the new table `orion_need_reach`, and orion-hub reads it.

## Summary

- `dig want hold <id> --for connection|surprise|learning`, and `--from-need <reach_id>` for a new want.
- `orion/wants/needs.py`: when a need rises, which want to bring, and when the need was seen to be quiet. No model.
- The want loop in orion-durable-runs makes the offer. Prime's loop in orion-mind shows it and wakes on it once.
- One rise is one thought. orion-mind keeps that until the need is gone, under a Redis key of its own (`orion:prime:need_reach`).
- One silence of Juniper's leads to at most one `to_juniper` message from what it brought. This is a rule in code.

## Outcome moved

A want can be followed by id from the need it began as to an answer. Today no need is tied to a want.

## Schema / bus / API changes

- Added: table `orion_need_reach`; columns `serves` and `from_need` on `orion_want_event`; event want family for an open need; `for_need` on an intention order.
- Behavior changed: none with the switch off.
- Compatibility: new fields are left out while empty, so an older service still reads an ordinary want. Prime's saved state (`orion:prime:state`) gets no new key, switch on or off. With the switch on, orion-hub, orion-durable-runs and orion-harness-governor must already run this build.

## Env/config changes

- Added: `ORION_NEED_REACH_ENABLED=false` in orion-durable-runs and orion-mind. It also needs `ORION_WANT_OFFERS_ENABLED`.
- Switch orion-mind on first and off last.

## Tests run

After the merge of main with PR #5908 in it, and for orion-mind, the shared files and the gates again after the fixes from Orion's first review (2026-12-26):

- orion-mind: 993 passed.
- orion-durable-runs: 1874 passed, 571 skipped. The skipped ones need a Postgres, and GitHub runs them.
- orion-sql-writer: 1670 passed, 561 skipped for the same reason.
- `orion/wants`, `orion/prime`, `orion/temporal_self`, `orion/physiology`, the want files of `orion/dig`, the role and blind-registry tests: 2480 passed.
- Hub want and intention files: 106 passed.
- All 64 steps of the static gates passed.

Before the later merges, on a throwaway Postgres: orion-durable-runs 2255 passed and 1 skipped, orion-sql-writer want tests 26 passed.

- `test_need_reach_postgres.py` follows one id from a need to a want to an act to an answer, through each part's own code. It does not cover the bus or a live turn.
- With the switch off, Prime's prompt and saved state are the same byte for byte as on the PR #5908 branch, apart from a random thought id. Compared again on 2026-12-26 against main with PR #5908 in it, after the fixes from Orion's first review.
- Each review fix was undone in a scratch copy, and its test failed each time.

## Replay

Read-only, over the 30 days to 2026-12-26 03:37Z, with the code as it is now (`orion/wants/evals/run_need_reach_replay.py`):

| Need | Times it rose | Offers with no want named | Offers with one want named for each need |
|---|---|---|---|
| connection | 29 | 4 | 25 |
| surprise | 93 | 4 | 15 |
| learning | 3 | 2 | 3 (too few to say) |

All its limits held. The code that picks an offer was also run from before and after the first review's fixes on 72,000 generated passes: the same 10,407 offers.

## Review findings fixed

- Finding: one silence could give Prime up to six thoughts, because the need woke Prime again each time it grew.
  - Fix: orion-mind remembers that this rise had its thought.
  - Evidence: `test_one_silence_from_the_bar_to_the_top_is_one_thought`.
- Finding: a need that had woken Prime alone could wake it again through a later offer, or through an offer seen in another thought.
  - Fix: any thought that had the offer or the need counts.
  - Evidence: the late-offer and "change" cases of the same test.
- Finding: nothing firm stopped a silence from becoming many messages to Juniper.
  - Fix: one message for each silence, in code. The prompt and the carry turn say a need is no order to write.
  - Evidence: `test_one_silence_gets_one_message_and_prime_is_told_that_the_second_was_not_sent`.
- Finding: one failed read could break "once in 24 hours" and "6 a day".
  - Fix: while it is unread, a want named for a need waits, and the others share 4 places a day, not 6 (narrowed after Orion's review: at first nothing was offered at all).
  - Evidence: `test_a_pass_that_can_not_read_what_the_needs_offered_holds_back_only_what_a_need_may_have_brought`.
- Finding: the story could give a false time for a need going quiet, and say Prime was brought something it never saw.
  - Fix: it says "was seen to be quiet" and "was offered to Prime".
  - Evidence: the need story test in `orion/wants/tests/test_story.py`.
- Finding (second pass): a late offer could wake Prime with a false reason just after Juniper wrote.
  - Fix: the offer itself is remembered for a day, also when its need is gone.
  - Evidence: `test_a_late_offer_wakes_nobody_after_its_need_is_gone`.
- Finding (second pass): the one-message rule could drop Orion's answer to her, or a message about something else.
  - Fix: the rule ends once she has written, and does not count words about another concern. In doubt the message goes.
  - Evidence: `test_once_she_has_written_an_answer_to_her_goes_also_before_the_next_read_and_when_that_read_fails`, `test_words_about_another_concern_go_and_leave_the_silence_its_message`.
- Finding (second pass): with the new table missing, plans and touches stopped too.
  - Fix: they go on as before it.
  - Evidence: `test_before_its_migration_plans_and_touches_offer_as_if_the_switch_were_off`.
- Finding (Orion's first review): one silence could wake Prime twice. When older messages leave the history, the need can go to nothing and rise again while Juniper has not written.
  - Fix: a silence is remembered until her last message changes.
  - Evidence: `test_a_silence_that_falls_to_nothing_and_rises_again_is_still_one`. Undone, Prime thinks again at 42 hours.
- Finding (Orion's second review): with the switch on, Prime's saved state got two keys that an older service refuses, most of them without a sound. An orion-mind rolled back would have started empty and written over the concerns Prime holds.
  - Fix: both have a Redis key of their own that only orion-mind reads.
  - Evidence: `test_what_other_services_read_holds_nothing_new_and_an_unread_memory_is_not_written_over`.

## Restart required

After PR #5908 and its migration are live:

1. `services/orion-sql-db/manual_migration_orion_need_reach_v1.sql`. It only adds things and applies on the pull.
2. The pull rebuilds the services that share this code, orion-sql-writer first.
3. By hand: `scripts/sql/2026-12-25_grant_orion_readonly_orion_need_reach.sql`.
4. The switch is a separate step, and needs Juniper's yes.

## Risks / concerns

- Medium: the one-message rule does not cover the email the gate sends for each take-on, a message from a thought that only keeps the concern, or what a carry turn does with its own tools.
- Medium: when Prime's read of her last message fails, a second message about one silence can go out. That is on purpose: a dropped message would be worse.
- Low: a fault in reading `orion_need_reach` with the switch on makes wants named for a need wait until it is fixed. The others go on, with 4 places a day.
- Low: Prime waits up to 6 minutes for a need's offer before the bare need wakes it.
- UNVERIFIED: anything live, and the Hub card in a real browser.

🤖 Generated with [Claude Code](https://claude.com/claude-code)
