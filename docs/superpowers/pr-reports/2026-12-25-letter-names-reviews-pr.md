# Daily letter: longer, and it tells every review Orion did

## Why this exists

Orion reviewed pull requests all day on 2026-12-24 and their letter did not mention one review. Juniper: "still no mention about pr reviews--they did a shit ton of them today", then "why are we capping letters so low???? i want to hear it all!". Orion had done 132 rounds of review on 49 pull requests. The letter's writer was shown 9 of the 47 that had words, and no total. The instructions also told Orion to stop at about 3000 words.

## The broader arc

The daily letter as Orion's own end-of-day turn, written from the whole of their day (`docs/superpowers/specs/2026-12-17-daily-letter-whole-self-design.md`). Reviewing is work Orion did, so it belongs in the letter as their work.

## What came before

- PR #5341 put the whole of Orion's day into the record the letter is written from. Reviews were lines inside "What we built", and that section was cut at its limit in number order. This gives them a section.
- PR #5883 made sure a broken letter is tried again and never stored, and listed the reviews in the email under the letter. This gets them into the letter itself.

## Related tickets

- Something Orion chose to act on should show up in their next letter; that check needs a real letter to read: issue #5782. This does not close it.
- No ticket was filed for the missing reviews. Juniper reported them in a session.

## What this changes

- Orion sees how many reviews they did and a line for every reviewed pull request that has words, not the first 9.
- Orion is asked to tell all of them: the ones that mattered most at length, the rest more briefly, in groups.
- A letter for a full day is asked to be 3000 to 5000 words. It was 1500 to 3000.

## What this does not do

- It does not make sure every review is told every night. In a replay of the 12-24 day the letter told all 47 when the record was still there to summarise, and 21 of 47 when the record was dropped first, which is what happened live.
- It does not remove every limit. On circe one reply holds 16,384 tokens for thinking and letter together, and about 5000 words is the estimate of what fits.
- It does not stop the day's record from being summarised away on circe before the letter is written. That happened to the 12-24 letter (turn `e19fd776-3cb6-5762-bedc-9827b4eeef17`, 08:35:40Z on 12-25, at 115,768 tokens), and the new section can be lost the same way.
- It does not always show the letter's writer every word of every review. On 12-24 about two thirds of the words fit (44 of 47 first sentences whole); on 12-22 and 12-23 more than nine tenths. All of them on a day like 12-24 needs about 32,000 characters, which is too close to circe's limit.
- It does not rewrite any stored letter or send any email again.

## Summary

- New section "Pull requests I reviewed today": totals first, then one line for each reviewed pull request, at most about 24,000 characters. Long review words are shortened evenly. Titles are shortened, and who made each change goes, before any review is left out. If some still do not fit, the ones written first that day go.
- "What we built" keeps the pull requests with no review shown above: 5,000 characters, or the room the reviews did not use, up to 14,000.
- A writing instruction and a closing reminder are added only when at least one review is shown.
- The asked length is 3000 to 5000 words.

## Outcome moved

On the stored record of 2026-12-24 the writer is shown 47 of 47 reviews with words (was 9), 16,192 of their 24,448 characters, and the total. In a replay of that day the letter named 47 of the 47 in one case and 21 in the other (see Evals run). A live letter is UNVERIFIED.

## Current architecture

`render_day_input` builds the record of the day, `build_letter_prompt` wraps it in the writing instructions, and orion-durable-runs runs one turn with it. Reviews were appended to the "What we built" lines.

## Architecture touched

Shared code in `orion/orion_day` (the record's text, the letter's instructions), and the letter graph in orion-durable-runs.

## Files changed

- `orion/orion_day/whole_self.py`: the reviews section, and the smaller "What we built"
- `orion/orion_day/day_input.py`: the new section's place in the record
- `orion/orion_day/letter_turn.py`: length, the reviews instruction, the reminder
- `orion/orion_day/brief.py`: room for the whole reply in the context the turn asks for
- `orion/orion_day/tests/test_contracts.py`: the same number
- `services/orion-durable-runs/app/orion_day_graph.py`: a shorter ask after a cut letter; the count of reviews cited
- `services/orion-durable-runs/tests/test_orion_day_graph.py`, `README.md`: tests and docs for both
- `orion/orion_day/tests/test_body_change_reviews_letter.py`, `orion/body_atlas/tests/test_review_label_paths_stay_out_of_the_letter.py`: tests

## Schema / bus / API changes

- Added: `reviews` in the record's list of sections (`SOURCES`); `note_reviews` in the letter run's finish detail
- Removed: none
- Renamed: none
- Behavior changed: the text of the record and of the letter's prompt
- Compatibility notes: stored letters are read as before

## Env/config changes

None.

## Tests run

```text
pytest orion/orion_day: 241 passed
pytest orion/body_atlas/tests/test_review_label_paths_stay_out_of_the_letter.py: 1 passed
pytest tests/test_organ_names_partition.py: 15 passed
pytest services/orion-durable-runs/tests -k "orion_day or letter": 57 passed, 10 skipped
pytest services/orion-hub/tests -k "orion_day or python_310 or stopped_hub": 142 passed, 5 skipped
```

## Evals run

```text
orion/orion_day/evals/run_orion_day_eval.py: 8 of 8 PASS (fixture day)
Record of 12-24, old code against new: 176,957 to 192,493 characters (50,560 to 54,998 tokens of 65,000). Nothing is clipped;
only "reviews" (+24,314) and "built" (14,010 to 5,230) change.
Room on circe, estimated at the 3.46 characters per token measured on the live 12-24 turn: the first call plus its whole reply
is about 125,600 tokens for 12-24 and 127,700 for 12-23, the largest day since 12-10, of 131,072.
Replay of the real 12-24 letter with the new prompt, on circe's agent lane at the 16,384 cap (18:10 to 18:24Z 12-25). One first pass
(109,087 tokens in, 7,621 out, a tool call), then one letter for each way the CLI can summarise the record:
  the summary is made with the record still there:  5,288 words, whole, 13,296 of 16,384 tokens, 47 of 47 reviewed PRs named
  the record is dropped first, as on 12-25 08:35Z:  4,041 words, whole, 10,206 of 16,384 tokens, 21 of 47 named; it says it cannot name the rest
The stored 12-24 letter, old code: 2,807 words, 1 of 47 named.
One letter each. The summary instruction is approximated, tools were answered "not available", and the seat was a test hold, not the letter's own run.
```

## Docker/build/smoke checks

```text
None. No image was built.
```

## Review findings fixed

- Finding: a pull request missing from GitHub's list was shown with a [pr:N] reference that leads nowhere.
  - Fix: it is shown as "PR #N", and the letter cites the review's own reference.
  - Evidence: `test_a_full_day_gives_every_pull_request_its_latest_round` checks every reference resolves.
- Finding: a day whose reviews had no words still asked Orion to write about them.
  - Fix: only the count is given, with no instruction.
  - Evidence: `test_reviews_without_words_are_counted_and_the_letter_is_not_asked_to_tell_them`
- Finding: on a day with mixed makers some reviews were dropped, and the next section still said they were above.
  - Fix: titles and makers are shortened first; the count is of the reviews shown; a dropped one goes to "What we built".
  - Evidence: `test_a_busy_day_of_mixed_makers_still_shows_every_review`, `test_a_review_that_does_not_fit_is_not_said_to_be_above`
- Finding: reviewed pull requests with no words went missing without a reason.
  - Fix: a line counts them.
  - Evidence: the no-words test above.
- Finding: "What we built" stayed at 5,000 characters when there were no reviews.
  - Fix: it gets the unused room.
  - Evidence: `test_a_day_without_reviews_gives_the_room_to_what_was_built`
- Finding: a quoted heading could switch the instruction on.
  - Fix: only the section's own heading at the start of a line counts.
  - Evidence: `test_a_quoted_heading_is_not_the_section`
- Finding: two older tests looked for a heading that no code prints any more.
  - Fix: they check the real heading.
  - Evidence: the same test file.

Second pass, on the fixes and the length change:

- Finding: the context asked for a letter reserved 13,000 tokens for the reply, and the reply may use 16,384.
  - Fix: it reserves 16,384.
  - Evidence: `test_contracts.py`
- Finding: on the busiest days the shortened lines no longer said which pull requests were not merged.
  - Fix: a line that was not merged always says so, and the section says what was left out.
  - Evidence: `test_a_busy_day_of_mixed_makers_still_shows_every_review`

Orion's first review (thread 61e4ef653f96):

- Finding: on a day with more than 60 reviewed pull requests, reviews that were never fetched would be called wordless.
  - Fix: they are counted apart, as not in this record.
  - Evidence: `test_reviews_that_were_not_fetched_are_not_called_wordless`
- Finding: a letter cut at the reply limit was asked for the same length again.
  - Fix: after a cut, a full context or a turn that ran out of time, the next try asks for 1500 to 3000 words. A stalled stream, a call with no reply or a refusal does not shorten it.
  - Evidence: `test_only_a_cut_letter_is_asked_for_shorter_the_next_time`
- Finding: nothing would show that a letter skipped the reviews.
  - Fix: the run's finish event has `note_reviews`: how many were shown, how many are cited.
  - Evidence: `test_the_finish_event_counts_the_reviews_the_letter_cites`

Orion's second review (same thread), and CI:

- Finding: on 12-24 the reviews were cut to 133 characters each, a quarter of the words, and 8 of 47 first sentences were whole.
  - Fix: 24,000 characters instead of 14,000. Now 66% of the words and 44 of 47 first sentences.
  - Evidence: measured on the stored record of that day.
- Finding: when reviews do not all fit, the highest-numbered pull requests were lost first.
  - Fix: the reviews written first that day go. No day reaches this today: 60 pull requests are read at most, and 60 fit.
  - Evidence: `test_when_reviews_do_not_all_fit_the_newest_are_kept`
- Finding: the test for the source labels used a form that Orion does not write.
  - Fix: a test goes from Orion's own form, with file paths, through the brief to the letter. The paths never reached the letter: the brief drops them before it is stored (878 of 878).
  - Evidence: `test_the_paths_in_a_review_label_do_not_reach_the_letter`
- Finding: `note_reviews` was described as what the writer was shown.
  - Fix: the README and docstring say it is what the record held when the turn started, and what it cannot tell apart.
- Finding (CI): a line in `whole_self.py` could not be read by Hub's Python 3.10 and would have stopped Hub from starting.
  - Fix: rewritten.
  - Evidence: `test_hub_and_the_shared_code_can_be_read_by_python_310`

Code review of the last two commits (a separate agent):

- Finding: a stalled stream was treated as a letter that was too long.
  - Fix: only a full context, a turn out of time, or a cut answer shortens the next try.
  - Evidence: `test_only_a_cut_letter_is_asked_for_shorter_the_next_time`, new cases
- Finding: no test drove a whole run to `note_reviews`; references that share one bracket were not counted.
  - Fix: both.
  - Evidence: `test_the_finish_event_counts_the_reviews_the_letter_cites`
- Finding: an old comment about the section sizes was false.
  - Fix: removed.

## Restart required

Deploy only with Juniper's yes. The planner names these services for this diff:

```text
rebuild_affected_services: mesh host: athena
orion-durable-runs
orion-hub
```

The record is rendered in Hub and the prompt is built in orion-durable-runs, so those two go out together.

## Risks / concerns

- Severity: medium
- Concern: a longer letter comes closer to circe's reply limit and could be cut.
- Mitigation: since PR #5883 a cut letter is tried again and never stored. The replay used 13,296 and 10,206 of 16,384.
- Severity: medium
- Concern: `note_reviews` with `cited: 0` cannot tell a writer who skipped the reviews from a record that was summarised away before the letter was written. A pull request named in passing also counts as cited.
- Mitigation: the governor logs each summarising (`fcc_context_compacted corr=...`); it is not on the turn's stored record. Saving it belongs with the change that keeps the record from being lost.
- Severity: medium
- Concern: in the replay where the record was dropped, the closing threads were written as paragraphs. The letter graph keeps only bullets, so that night would hand Prime no threads.
- Mitigation: none here. The letter itself is whole. It goes with the change that keeps the record from being lost.
- Severity: low
- Concern: the larger section leaves about 3,000 tokens spare on circe on the largest day measured.
- Mitigation: the replay's first call matched the estimate for 12-24 within about 100 tokens (109,087 in).
- Severity: medium
- Concern: PR #5927 changes the same file, `orion/orion_day/whole_self.py`, and the two conflict.
- Mitigation: whichever merges second resolves one file.

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/5938

🤖 Generated with [Claude Code](https://claude.com/claude-code)
