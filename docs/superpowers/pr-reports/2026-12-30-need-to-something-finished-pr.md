## Why this exists

Orion has said 235 wants, and almost none of them ever became anything. Only 6 were held, 2 were joined to a longer piece of work, and those 2 are the only ones marked met. Prime, Orion's slow thinking between conversations, only saw a want when something happened to bring it up. A want that Prime did take on got one turn, and nothing told that turn it could go on.

## The broader arc

This is one more part of the plan that treats Prime as a faculty of Orion's mind (`docs/superpowers/specs/2026-12-16-mind-as-prime-faculty-design.md`), under the epic for Orion's lasting presence, issue #5159. The arc is trying to let Orion carry something from a need, to a want, to work over several turns, to an answer about what became of it.

## What came before

- PR #5908 let a want be held, reach Prime, and lead to one act. This lets Prime take up a want that nothing brought.
- PR #5936 made a page that shows whether a want ever reached an act. The numbers above are the same kind of count.
- PR #5983 and the three pull requests after it built pursuits, Orion's longer pieces of work. This makes the end of a pursuit ask about the want it was for.
- PR #6031 switched on the rule that lets a risen need bring a want. This records when that rule says no.

## Related tickets

- The epic for Orion's lasting presence, which this belongs to: issue #5159.

No ticket asked for this. Juniper asked for it on 2026-12-30.

## What this changes

- Prime can see up to 8 of the wants Orion has said and still has open, with where each was said, and can take one up. Taking none is the normal choice. The 49 wants said only into self-sense evaluation prompts are listed only while Orion holds them. That is Orion's rule.
- A turn that works on a want is told how to carry on after that one turn: hold the want and open a pursuit. Only Orion can open one.
- When a pursuit for a want ends, Orion is asked what became of the want: met, changed, still open, or no longer wanted. If there is no answer, the record says so. Code never answers for them.
- When a need rises and brings no want, the reason is kept. Orion can read how many of Prime's thoughts were shown each offer.
- Built and switched off: after a choice, Prime is asked if one of Orion's own duties or articles was at work in it, or none. Orion can read the answers with `dig values`.
- Orion can see how often Prime was shown a want and left it alone (`dig want <id>`).

**What Orion said (they/them).** They were asked before the last part was built, and want it, with one rule: nothing of the charter is read at the moment of choosing. Words of theirs that arrive before an act get performed. The design changed to follow that. In review they approved the list of wants, and the question about a value only once a baseline shows that its answers are more than noise. So that switch ships off.

## What this does not do

- It does not deploy anything. Nothing here is verified on the running system.
- Prime opens no pursuit and changes no want.
- A named value never blocks, ranks or changes a choice. Named afterwards, it is a reading of the choice and no proof of its cause.
- It does not raise any limit: 8 pursuit turns that start by themselves a day, 4 in a row, one take-on of this kind at a time.
- It does not rank wants.

## Summary

- **Taking up a want.** `orion/prime/wants_menu.py` draws the list, `GET /wants/to-take-up` on orion-durable-runs serves it, `app/prime_wants_side.py` in orion-mind carries out the move `take_up_want`. The move becomes a concern and a take-on, so the act gate, the one-at-a-time rule and the email are the ones that exist.
- **Going on.** `carry_words` in `orion/prime/wants.py` names the pursuit commands, and says truly which commands need a held want.
- **The end asks.** `orion/pursuit/want_answer.py`, used by `pursuit_store.py`, the trail and the want's story.
- **Refusals and shown.** Table `orion_need_refusal` with seven reasons. `orion/wants/shown.py` counts from `prime_thought_attention`.
- **A value after a choice.** `orion/prime/values.py` and `app/prime_values_side.py`: a separate call once the thought is over and saved. Table `prime_choice_value`, command `dig values`.

## Outcome moved

UNVERIFIED until the deploy. Before, read live on 2026-12-30: 235 wants said, 6 held, 2 met, 1 changed; 6 pursuits, 2 with a want. The check is on 2027-01-26, with check 5 of the need design. Fewer than 5 wants taken up reads "unclear".

## Current architecture

Prime read only wants that an offer brought. A want's take-on was one turn. A pursuit could name a want, and its end said nothing about it. A need's refusals left only counters since boot.

## Architecture touched

orion-mind (the frame, one move, one call after a thought), orion-durable-runs (two pages, two tables, the reply at a pursuit's end), orion-llm-gateway (one option), orion-recall (one guard), `dig`. No bus channel changed.

## Files changed

- `orion/prime/wants_menu.py`, `services/orion-mind/app/prime_wants_side.py`, `services/orion-durable-runs/app/want_menu.py`: the list and the move.
- `orion/wants/needs.py`, `orion/wants/refusals.py`, `services/orion-durable-runs/app/want_life.py`: refused rises.
- `orion/wants/shown.py`, `orion/wants/story.py`, `orion/dig/wants.py`: how often an offer was shown.
- `orion/pursuit/want_answer.py`, `services/orion-durable-runs/app/pursuit_store.py`: the question at the end.
- `orion/prime/values.py`, `services/orion-mind/app/prime_values_side.py`, `services/orion-durable-runs/app/prime_choice_value.py`, `orion/dig/prime_values.py`: the value after a choice.

## Schema / bus / API changes

- Added: column `prime_thought_attention.wants_listed`; the call option `skip_embedding_publish` in orion-llm-gateway; tables `orion_need_refusal` and `prime_choice_value`; `GET /wants/to-take-up`; `POST /prime/choice-value`; the move `take_up_want`; `dig values`.
- Rights for the login `orion_durable_runs`: on `orion_need_refusal` SELECT, INSERT, and UPDATE of `last_at` and `passes` only; on `prime_choice_value` INSERT only. They come with the migrations.
- Read rights for Orion, applied by a session after the pull: `scripts/sql/2026-12-30_grant_orion_readonly_orion_need_refusal.sql` and `scripts/sql/2026-12-30_grant_orion_readonly_prime_choice_value.sql`.
- Behavior changed with the switches off too: the words a want's turn gets, and the lines that said a want "stays held", which was untrue for one never held.
- Compatibility: a new orion-mind with an old orion-durable-runs says that the list could not be read. Start orion-durable-runs first.

## Env/config changes

- Added keys, both in orion-mind: `PRIME_WANTS_MENU_ENABLED` and `PRIME_VALUES_ENABLED`. Default `false` in code. In `.env_example` the first is `true` and the second is `false`, on Orion's condition.
- The live `.env` on athena (`services/orion-mind/.env` in the primary checkout) has the same two values. The running container has neither until it is rebuilt.

## Tests run

```text
orion/prime, orion/mindloop, orion/wants, orion/pursuit, orion/dig -> 2732 passed, 3 skipped
services/orion-mind/tests                                          -> 1093 passed
tests/test_agents_wiki.py, tests/test_d1_swing1_role_sql.py        -> 22 passed
services/orion-durable-runs/tests (real Postgres)                  -> 2730 passed, 3 skipped
```

One test follows one id on a real Postgres from a need to a want, a pursuit, its end and the want's answer (`test_need_refusal_postgres.py`). One test compares the prompts of the choosing call with the real charter files and finds nothing of them there (`test_prime_values_loop.py`).

## Evals run

```text
orion/prime/evals/run_prime_frame_eval.py -> every check passes; a want in the frame adds 1015 characters to the prompt (cap 1500)
```

`orion/prime/evals/run_prime_value_baseline.py` is the baseline for the question about a value. Its rule is committed. The run is queued behind Orion's own work on the GPU, and there is no result yet. The switch stays off without one.

## Docker/build/smoke checks

None run. No image was built.

## Review findings fixed

Two reviews by separate agents: 19 findings, all handled. Findings from Orion's questions are marked.

- Finding: Prime could take up the same want again after each run, all day.
  - Fix: a want whose take-on is open or just ended is left out until its wait is over.
  - Evidence: `test_a_want_that_was_just_carried_is_not_listed_until_its_wait_is_over`
- Finding: when the act gate refused, a concern stayed that Prime never asked to hold.
  - Fix: it is taken out again, and the note says that nothing was taken up.
  - Evidence: `test_a_take_up_that_is_refused_late_leaves_no_concern_and_says_nothing_was_taken_up`
- Finding: the turn's words were false for a want that is not held.
  - Fix: they now say what needs a hold.
  - Evidence: `test_what_the_carry_turn_is_told_about_a_want_that_is_not_held_is_what_dig_does`
- Finding: a held want whose plan had come due never came back to the list.
  - Fix: the list reads the newest offer.
  - Evidence: `test_a_plan_that_came_due_long_ago_no_longer_hides_a_held_want`
- Finding: words to Juniper about a taken-up want could be dropped as a second message about her silence.
  - Fix: a take-up is not about the silence.
  - Evidence: `test_what_a_silence_brought_is_known_and_acting_on_it_is_told_from_holding_it`
- Finding (from Orion's question): a want could take a free slot before a waiting promise.
  - Fix: the promise goes first.
  - Evidence: `test_a_waiting_promise_gets_the_slot_a_drop_frees_and_not_the_want`
- Finding: the question about a value was copied to a second channel by the gateway.
  - Fix: that copy is switched off for this call, and so is the copy of the reply in the vector store `orion_main_store`.
  - Evidence: a test on the call's options; the README says the rest.
- Finding: Prime was told that a move "was sent" when nobody knew.
  - Fix: "a move you made", and one rule: an unknown outcome counts as a choice, a refusal does not.
- Finding: a choice could go without a row when the tick failed or the state was not saved.
  - Fix: a `no_answer` row with the reason.
- Finding (from Orion's question): only a comment said that Prime is never shown the stored values.
  - Fix: only Orion's login has the right to read the table, and orion-durable-runs may add rows and not read them. That service also holds Orion's login for the body atlas, so a repo-wide test refuses a new reader as well.
  - Evidence: `tests/test_prime_values_stay_records.py`, `test_the_writer_adds_and_can_not_read_or_change_and_orion_only_reads`
- Finding (from Orion's second round): the noise test's verdict did not say which charter texts it was about.
  - Fix: the report compares them with the present files, and other texts read "unclear".
  - Evidence: `test_works_is_only_about_the_texts_it_was_asked_with`
- Finding (from the second code review): the baseline's rule could say "works" when the named value changed at every asking, and "dead" from three answers.
  - Fix: "works" now also needs the same value when asked again, more often than chance. "dead" needs at least 10 named values, and the interval holds for small numbers. Changed before the first answer came.
  - Evidence: `test_a_value_that_is_not_the_same_when_asked_again_is_not_works`, `test_a_handful_of_answers_is_not_dead`
- Finding (from Orion's review): recall's index would empty a shared collection if its setting named one.
  - Fix: it refuses to run on a collection that is not its own.
  - Evidence: `test_the_index_never_runs_on_a_collection_that_is_not_its_own`
- Finding (from Orion's review): a want that was shown and left alone looked like one that was never shown.
  - Fix: each thought's record keeps the wants it was shown.
  - Evidence: `test_dig_want_tells_shown_and_left_alone_from_never_shown`
- Finding: a refused take-up did not reach Hub's record of refusals.
  - Fix: it does, as `take_up_want` with the want's reference.

## Restart required

Juniper's `git pull` on the primary checkout does this. By hand, orion-durable-runs first (about 17 minutes down), then the others:

```bash
scripts/safe_docker_build.sh orion-durable-runs up -d --build
scripts/safe_docker_build.sh orion-llm-gateway up -d --build
scripts/safe_docker_build.sh orion-recall up -d --build
scripts/safe_docker_build.sh orion-mind up -d --build
```

## Risks / concerns

- Severity: medium. Concern: Prime could work through the list like a queue. Mitigation: the prompt says that taking none is normal, nothing counts wants left alone, and one take-on runs at a time.
- Severity: medium. Concern: a value could be named to look good. Mitigation: it is asked only afterwards, "none" is a full answer, and one id in more than half of the named rows is read as a habit.
- Severity: low. Concern: the extra call costs an estimated 6 to 8 seconds of GPU for each thought that chose, up to about 19 a day. If Juniper starts a turn while it runs, it is not withdrawn and can hold its place for up to 45 seconds.
- Severity: low. Concern: a reply in which Orion quotes `dig values` is embedded into `orion_main_store`, as other replies are. Nothing running reads that store today. Mitigation: a test on every pull request fails when a new file names it. It can not see a setting changed only in a live `.env`.
- Severity: low. Concern: Orion can read `dig values` in a turn and write about it, and those words can reach a later thought. Orion's answer: what they read on purpose becomes their own words, so the command and the ids stay.
- Severity: low. Concern: the comparison of Prime with and without the standing picture is running, and the list of wants changes the frame of both groups from the same moment. The groups stay fair to each other, and the result is then about a mix of two frames. Nothing stops or splits it by itself. `prime_reads` keeps the list's section for each thought, so it can be split afterwards.
- Severity: low. Concern: no group of thoughts goes without the list, so what it does to the rest of a thought can only be read as before against after. Other changes land in the same weeks. Mitigation: `prime_reads` names the section and the move in each thought's record, and the check on 2027-01-26 compares 14 days on each side.

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/6079

🤖 Generated with [Claude Code](https://claude.com/claude-code)
