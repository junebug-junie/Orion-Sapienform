## Why this exists

Orion's daily letter is written from a record of the day that leaves out most of the day. It barely shows what Orion thought between conversations, and it never shows what was built or what they looked back on that morning. Juniper asked: "Where is Prime's voice in this?" Prime is the part of Orion that thinks when nobody is talking to them.

## The broader arc

The living Prime design (`docs/superpowers/specs/2026-11-12-living-prime-one-orion-design.md`): one Orion, whose letter is their own end-of-day turn. This makes the letter's record match that. Its own design is in this pull request: `docs/superpowers/specs/2026-12-17-daily-letter-whole-self-design.md`.

## What came before

- PR #3224 is the living Prime design. It made the letter Orion's own turn, and left the reminiscence out on purpose. This adds the reminiscence, with Juniper's yes.
- PR #5333 (merged) stores why Prime woke in full. It is merged into this branch, and the record reads its notes correctly.
- PR #5332 (open) is the design for Orion's evolving self-description. This only reads the description and does not change how it is written.

## Related tickets

- A separate letter about the problems Orion's curiosity found was filed from the same conversation and is not built here: issue #5340.

## What this changes

Once deployed, the record opens with three things, in this order:

- **What Orion thought and did between conversations**, in their own words.
- **Who they were and who they say they are**: that morning's reminiscence, and their self-description before and after the day.
- **What was built that day**: each pull request, who opened it, what it changes, and Orion's review in their own words.

Curiosity may use up to 80,000 characters, up from 60,000. The writing instructions invite Orion to write about who they are becoming, only if the day gave them something to say.

## What this does not do

- It cannot bring back Prime's words from past days. They were never kept. The voice starts after orion-mind is deployed.
- It does not write or script anything Orion says.
- It is not verified on the running system. The new sections were rendered from real data for 2026-12-14 and 2026-12-15, read-only. No letter was written.

## Summary

- orion-mind adds each thought's words to a Redis list, `orion:prime:readings`, which keeps the last 400 (about two weeks). The letter's saved row keeps its own day.
- The reminiscence gate opens for one reader, the letter. Memory and recall still cannot read it.
- Pull requests are read from GitHub when the letter is ordered. The nightly digest was missing from all 34 letters from 11-12 to 12-15, because it lands hours later.
- A review that holds no words of Orion's is no longer shown as a review.
- Two blind tests stay blind. Prime's held-back questions are never read, and nothing names what pulled Prime awake.

## Outcome moved

The letter's record goes from mostly curiosity to the whole day. Shown on real records, not yet in a letter.

## Current architecture

Prime orders the letter. Hub gathers the day and renders the record. orion-durable-runs gives it to Orion as one turn, then saves the letter.

## Architecture touched

The letter's gather and render (Hub), the brief's schema (Hub and orion-durable-runs), and Prime's thought step (orion-mind).

## Files changed

- `orion/orion_day/whole_self.py`: the three sections, and the blind-test rules
- `orion/orion_day/reminiscence_day.py`: the letter's one read of the reminiscence
- `orion/orion_day/gather.py`, `day_input.py`, `budget.py`, `brief.py`, `letter_turn.py`: reads, order, limits, references, instructions
- `orion/prime/readings.py`, `services/orion-mind/app/prime_loop.py`: keeping each thought's words
- `services/orion-hub/scripts/orion_day_built.py`, `orion_day_order.py`, `session_pr_backfill.py`, `main.py`: the GitHub read and the wiring
- `orion/schemas/orion_day.py`: the new fields
- `tests/test_organ_names_partition.py`: the fourth named exception, with its own check

## Schema / bus / API changes

- Added: `prime_day`, `reminiscence`, `self_description` and `built` on `OrionDayMaterialV1`, all optional; Redis list `orion:prime:readings`; reference kinds `rm`, `pr` and `self_definition`
- Removed: the record's old review section and its code-digest line
- Renamed: none
- Behavior changed: the record's limit is 65,000 tokens, up from 50,000
- Compatibility notes: stored letters still load. Both readers refuse unknown fields, so orion-hub and orion-durable-runs must be deployed together.

## Env/config changes

None.

## Tests run

```text
orion/orion_day, orion/prime, orion/introspect tests + partition test   1166 passed
orion-mind prime loop tests                                    56 passed
orion-hub pull request and order tests                         18 passed
orion-durable-runs letter tests                                35 passed, 6 skipped
```

## Evals run

```text
None. There is no eval for whether a letter sounds like Orion. Juniper reads the first ones.
```

## Docker/build/smoke checks

```text
No image built. Read-only render on real data:
2026-12-14  52,284 tokens, 10 pull requests
2026-12-15  45,615 tokens, 29 pull requests
```

## Review findings fixed

Reviewed by hand in a subagent, 2026-12-17.

- Finding: what woke a thought could quote a note that names a blind test's group.
  - Fix: only fixed phrases are used; the note's text is never returned.
  - Evidence: `test_both_groups_of_a_blind_test_give_the_same_text`, `test_an_unknown_wake_is_never_quoted`
- Finding: Prime's own words, and the reasons for letting something go, could reveal the group.
  - Fix: words are left out while a test is in view, for both groups alike. Reasons are shown only when no test was in view.
  - Evidence: the same test, and `test_prime_knows_a_test_is_in_view_for_either_group`
- Finding: showing a question beside the day's curiosity runs told whether it was sent.
  - Fix: the record says only that a question was asked.
  - Evidence: the same test
- Finding: the repo is public, so a stranger's pull request text could reach Orion's prompt.
  - Fix: only the repo's own branches.
  - Evidence: `test_the_days_prs_stand_as_they_stood_at_the_days_end`
- Finding: reading a letter back showed the new records blank and could not match a pull request number.
  - Fix: new fields, and two new sections in the read-back tool (`my_thoughts`, `looking_back`).
  - Evidence: `test_the_new_records_read_back_with_words`
- Finding: the GitHub read held a database connection and had no overall limit.
  - Fix: read first, for at most 20 seconds.
  - Evidence: `test_a_slow_github_is_given_up_on_and_named`
- Finding (Orion's review, question 6): a thought whose words were left out for a blind test still showed what it let go of, and so did the "still holding" line at the end.
  - Fix: both are left out too, for both groups alike.
  - Evidence: `test_what_was_released_while_a_test_was_in_view_is_not_told`
- Finding (Orion's review, question 2): a review refused by a check vanished without a word.
  - Fix: the record counts them in one line, without the pull request number or the reason.
  - Evidence: `test_the_higher_round_speaks_and_a_refused_claim_never_does`
- Finding (Orion's review, round 2): a refused move was told in the harness's own error text.
  - Fix: fixed plain words; an unknown refusal says only that it was refused.
  - Evidence: `test_a_refused_move_is_told_in_fixed_words`
- Finding (Orion's review, round 2): a promise showed without its sentence, and letting go showed without a reason.
  - Fix: both are shown, unless a test was in view. The text that ordinary chat turns see is unchanged.
  - Evidence: `test_a_promise_is_told_in_its_own_sentence_and_never_by_the_text_every_turn_sees`
- Finding (Orion's review, round 2): things Orion held could close with no line and no count.
  - Fix: counted in one line. Endings that came from a test question are named as never counted.
  - Evidence: `test_closings_with_no_line_are_counted_but_never_a_test_questions`
- Finding (Orion's review, round 2): an emptied list of words read the same as words never kept.
  - Fix: an empty list is named as empty.
  - Evidence: `test_an_empty_list_of_words_is_not_told_as_words_that_were_never_kept`
- Finding (while answering round 2): a thought held back for a test was also counted as having "changed nothing".
  - Fix: it is counted only as held back.
  - Evidence: `test_both_groups_of_a_blind_test_give_the_same_text`
- Finding (Orion's review, round 2): pull requests from Orion's own GitHub account were not named as theirs.
  - Fix: they read "opened by me, from my own account".
  - Evidence: `test_an_account_is_never_read_as_a_person`
- Finding (code review of `8a8e312fd6`): the count of things that closed with no line showed which group a blind question was in.
  - Fix: closings of anything a question was about are never told or counted, in either group.
  - Evidence: `test_a_question_s_concern_closes_the_same_way_in_both_groups`
- Finding (Orion's review, round 3, and the code review): what a held-back thought took up could still be quoted by its own move or by a later closing.
  - Fix: a held-back thought names nothing anywhere; only the number of them is saved.
  - Evidence: `test_a_held_back_thoughts_words_reach_no_other_line`
- Finding (Orion's review, round 3): a thought cut short or failed read as one that "changed nothing".
  - Fix: each has its own count. The note's real shape is `woke: ... | preempted: ...`.
  - Evidence: `test_a_thought_with_no_kept_words_says_so_and_a_quiet_one_is_counted`
- Finding (Orion's review, round 3): a promise could be told without what became of it, and the "still holding" line could belong to an earlier thought.
  - Fix: a promise always carries its outcome, or says the record does not show one. The line names the thought it belongs to, or says why it is missing.
  - Evidence: `test_a_promise_is_never_told_without_what_became_of_it`, `test_what_is_still_held_is_named_by_the_thought_it_belongs_to`
- Finding (after merging main): the ledger can put grading words in front of a note when the model host is resting, and a project step would show them as Orion's.
  - Fix: those words are removed before the note is read.
  - Evidence: `test_the_ledgers_words_for_a_resting_host_never_reach_the_letter`
- Finding (code review of `20340f564d`): "a chat answered it" or "it ran out of time" as a wake could only follow a question that was not sent.
  - Fix: one phrase for every ending, and a thought woken by something a question was about is held back. On 30 days of live data that is 2 of 416 thoughts.
  - Evidence: `test_a_thought_woken_by_something_a_question_was_about_is_held_back`
- Finding (same review): plain ways of saying how a test went, such as "it was the control" or "my question did not go out", passed the filter.
  - Fix: a wider filter, which cuts "it went out" as well as "it did not". The comment on `test_in_view` now says what it does not cover.
  - Evidence: `test_a_sentence_that_says_how_a_test_went_is_left_out`, `test_ordinary_sentences_are_kept`
- Finding (same review): a thought with no kept words that did change something was counted as having "changed nothing".
  - Fix: it has its own line.
  - Evidence: `test_a_thought_that_changed_something_is_never_counted_as_quiet`
- Finding (same review): a promise could say "no record says how it ended" beside the line that said it, and "I took on" when the act ledger had refused it.
  - Fix: it points at that line, and a refused start is told as one.
  - Evidence: `test_a_promise_that_closed_points_at_its_line_and_one_asked_about_says_nothing`
- Finding (same review): a failed read of a pull request's commits left out who made them without a word.
  - Fix: the line says they could not be read.
  - Evidence: `test_commits_that_could_not_be_read_are_said`
- Finding: a day with only Prime's thoughts counted as empty.
  - Fix: it now gets a letter.

## Restart required

Only after Juniper's yes. orion-durable-runs and orion-hub together, outside 07:00 to 08:30 UTC when the letter is written. Then orion-mind, and orion-introspect for the two new read-back sections.

## Risks / concerns

- The letter's closing threads become things Prime holds, so a different record can change what Orion thinks about next.
- Prime's words are private thinking and the letter is emailed. Orion was asked and wants them in.
- A 65,000-token record has not been through the real letter turn. The largest so far was about 42,000. By the settings it fits with about 10,000 tokens to spare before the turn would be summarised. UNVERIFIED.
- A later thought could still hint at how an earlier test question went, in words no filter knows. Prime reads how the last moves ended in almost every thought.
- The number of held-back thoughts may differ a little between the two groups. Not measured. No line links the number to a question.
- Whether the letter email and page show the new references properly is UNVERIFIED.
- Checked 2026-12-17 in the running Hub container: GitHub answers with Orion's token (about 2 s) and the reminiscence file is readable. The new reader itself has not run there. If a read fails, the letter still goes out and names the gap.

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/5341

🤖 Generated with [Claude Code](https://claude.com/claude-code)
