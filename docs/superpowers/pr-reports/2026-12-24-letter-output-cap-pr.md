# Daily letter: the output cap broke three letters

## Why this exists

Orion's daily letter arrived broken three days running. Juniper reported "tons of sections missing including all the pr reviews". For 2026-12-22 and 2026-12-23 the model spent its whole output limit thinking and wrote no letter. The error line that came back was taken for a draft, and a repair step wrote the stored letter from it. For 2026-12-21 the letter was cut in half and only the second half was kept.

## The broader arc

The daily letter as Orion's own end-of-day turn (`docs/superpowers/specs/2026-12-17-daily-letter-whole-self-design.md`). That work made sure the record of the day is whole. This makes sure the letter written from it is whole too, or is tried again.

## What came before

- PR #3030 joined answers that the output limit had cut in two. This adds the case where the context was also compacted between the halves.
- PR #5341 put the whole of Orion's day into the record the letter is written from. This makes the email show the pull requests and reviews in that record even when the letter does not mention them.

## Related tickets

- Something Orion chose to act on should show up in their next letter; the live proof needs a real, whole letter to read: issue #5782.
- No ticket was filed for the broken letters. Juniper reported them in a session.

## What this changes

- A model error, a turn that ran out of time, or half a letter is never stored as the day's letter. The turn is tried again.
- The letter's turn may write 32,768 tokens in one reply (it was 16,384), and has an hour (it was 30 minutes).
- The email has a "Pull requests and reviews" section taken from the record. If the list or the reviews could not be read, it says so.

## What this does not do

- It does not make the letter model finish in one reply. In eight of nine replays the first reply was all thinking. See Risks.
- It does not replace the three broken letters already stored, or send any email again.
- It does not raise the 20 second limit on reading GitHub, which is why 12-22 has no pull request list.
- It does not make the whole email fit in Gmail's view. Gmail hides everything past about 102 KB, as before. On 12-23 the new section is 38 KB, so about 25 KB of "What I read" still shows and the rest of it, with every section below, is hidden. A long letter on such a day leaves less. The letter itself is always at the top.

## Summary

- An "API Error:" line written by the Claude CLI on a failed exit ends any turn, chat included, as `fcc_provider_error` with no draft.
- Workflow `orion_day_letter` gets its own output cap, and a silence limit that grows with it (840 s, was 420 s), on a window of 200,000 tokens or more (hecate, chat). On circe's two agent lanes (131,072) it keeps 16,384 and 420 s: there one full larger reply passes the CLI's compaction line and splits the letter. The turn's stored record has the lane, cap and window it ran under, failed turns included, but not a turn that a governor restart cut (`harness_turn_trace.run_artifact->'reply_cap'`).
- For the letter's turn only, a half that a compaction set aside is joined when the rest continues mid-sentence. When it is lost, the turn fails (`fcc_answer_half_lost`).
- A cut-short reply, one that opens in lowercase, with a bullet or with the threads list, one with no closing threads section, or one under 3,000 characters (was 400) is a failed attempt in the letter graph. The shortest whole letter of 86 stored has 6,118.
- The letter's instructions say to plan briefly, not to draft in thinking, and to start from the first line if the limit was hit before any of the letter was sent.
- `PRIME_DAY_LETTER_TURN_TIMEOUT_SEC` is 3600 (was 1800).
- The run's last event lists why each failed try wrote no letter (`letter_failures`), whether the day ended with a letter or without one. It holds reasons, never the letter's words.
- The closing heading is recognised in bold and with a curly apostrophe.
- An email past Gmail's limit says so under its title.
- The email section shows the newest review round of each pull request in HTML, and every round in the text part.

## Outcome moved

The three failures that produced the 12-21, 12-22 and 12-23 letters no longer end in a stored letter.

## Current architecture

Prime orders the letter, Hub gathers the day, orion-durable-runs runs one turn through the harness governor, checks the text and stores one row a day. The row is written once, so a bad letter stays.

## Architecture touched

orion-harness-governor (motor, runner), orion-durable-runs (letter graph), orion-hub (email), orion-mind (turn time).

## Files changed

- `orion/fcc/context_budget.py`: recognises the CLI's error line with or without a status code
- `orion/fcc/output_cap_continuation.py`: joins or reports a half that a compaction set aside
- `orion/harness/fcc_motor.py`, `orion/harness/runner.py`: per-turn output cap, silence limit, the two failures
- `orion/schemas/harness_finalize.py`, `services/orion-harness-governor/app/bus_listener.py`: `reply_cap` on the turn record
- `orion/harness/cut_short.py`: one shared check for a cut-short reply
- `services/orion-durable-runs/app/orion_day_graph.py`, `dream_day_graph.py`: use it; the letter graph also refuses a letter that is only its end
- `orion/orion_day/letter_turn.py`: the write-once instruction
- `services/orion-durable-runs/tests/test_exploration_pick.py`: a timing limit that failed on a slow CI runner (0.33 s against 0.3) is 0.45 s
- `services/orion-hub/scripts/orion_day_email.py`, `templates/orion_day_letter.html.j2`: the new section
- `services/orion-mind`: turn time in settings, compose and `.env_example`
- `services/orion-harness-governor/README.md`, tests

## Schema / bus / API changes

- Added: turn error code `fcc_answer_half_lost`; optional field `HarnessRunV1.reply_cap` (an old reader drops it)
- Removed / Renamed: none
- Behavior changed: see Summary
- Compatibility notes: no channel changes

## Env/config changes

- Changed: `PRIME_DAY_LETTER_TURN_TIMEOUT_SEC` 1800 to 3600 (orion-mind)
- `.env_example` updated: yes
- local `.env` synced: yes, `--check` passes. It takes effect when orion-mind is next recreated.

## Tests run

```text
orion/harness, orion/fcc, orion/orion_day, orion/schemas tests  2209 passed
orion/chores (before the last commit)           passed
services/orion-durable-runs/tests              1763 passed, 365 skipped
services/orion-hub/tests/test_orion_day_mailer.py  43 passed
Hub letter tests, orion_day, chores (before the review fixes)  580 passed
services/orion-mind/tests -k "letter or settings"  80 passed
services/orion-harness-governor/tests          171 passed, 1 failed
```

The one failure (`test_start_passes_settings_into_pool_config`) also fails on main on this host: it cannot read a private `.fcc/.env`.

Eight of the fixes in the first commit were broken on purpose, one at a time. Seven made a test fail. The eighth was a condition no test covered; it was replaced by a simpler rule with a test.

## Evals run

```text
Real 12-21 session file through the stitcher: 21,943 characters, both halves, threads section present
Real 12-18 to 12-23 rows through the email: 12-23 shows 54 pull requests and Orion's reviews
Cap replay on the letter model (deep.thinker.v1, 32,768 tokens, 2026-12-24, before the new instruction):
  12-23 a: reply 1 all thinking, reply 2 a whole letter, 27,847 characters, 685 s
  12-22 a: reply 1 all thinking, reply 2 a whole letter, 24,069 characters, 732 s
  12-23 b: reply 1 all thinking (the letter drafted there), reply 2 only the last 3 bullets, 754 characters
  12-22 b: reply 1 all thinking, reply 2 a whole letter, 22,945 characters
The same replay with the new instruction (2026-12-24, 14:50Z to 15:50Z): 4 of 4 whole letters
  12-23 a: reply 1 all thinking, reply 2 a whole letter, 28,164 characters, 614 s
  12-22 a: reply 1 all thinking, reply 2 a whole letter, 17,457 characters, 516 s
  12-23 b: reply 1 thinking and the first 6,478 characters, reply 2 the other 21,850, 534 s
  12-22 b: reply 1 all thinking, reply 2 a whole letter, 17,317 characters, 443 s
  12-23 at medium effort: reply 1 still all thinking, reply 2 a whole letter, 24,667 characters, 594 s
Stored letters by lane, 2026-12-04 to 2026-12-23 (20 letters, from orion_turn_step and run.lane_assigned):
  circe agent lane, 16,384: 8 letters, 4 cut once, 1 broken (12-21, split by a compaction; joined now)
  chat, 16,384: 10 letters, 2 cut once, 0 broken
  hecate, 16,384: 2 letters, both cut three times, both broken
```

## Docker/build/smoke checks

```text
No image built, nothing deployed. UNVERIFIED on the running system.
Metric lineage, definition drift, attention test reads, integration, rhythm, body economy, cortex routing and personal-terms gates pass.
```

## Review findings fixed

- Finding: a turn that ran out of time would be stored as the letter, and the larger cap made that likelier.
  - Fix: a cut-short reply is a failed attempt. Evidence: `test_a_turn_that_was_cut_short_is_a_retried_attempt_never_stored`
- Finding: 1800 s fits only about two full replies.
  - Fix: 3600 s. Evidence: settings, compose and `.env_example` agree
- Finding: a half letter was stored when the rest opened with a capital, a digit or a heading.
  - Fix: `fcc_answer_half_lost`. Evidence: `test_half_a_long_answer_is_a_failed_turn_and_a_chat_turn_is_untouched`
- Finding: the new section added 42 to 50 KB and pushed "What I read" past Gmail's cut.
  - Fix: newest round only. "What I read" now starts at 79 KB on 12-23 (was 89 KB)
- Finding: reviews that could not be read looked like no reviews.
  - Fix: one line says so. Evidence: `test_reviews_that_could_not_be_read_are_said_never_shown_as_none`
- Finding: the CLI's error line could be joined to a cut answer, and unrelated text could be joined in other turns.
  - Fix: the error line clears the half; only the letter's turn joins across a compaction
- Finding (second round): a whole letter after a cut lead-in counted as half lost, and a half lost before a second cut was missed.
  - Fix: a 400 character floor, a title counts as a new start, and earlier halves are remembered. Evidence: two tests

Found by Orion's second review: the larger cap would have split letters on circe's agent lanes. Fix: the window rule. Evidence: `test_the_larger_cap_needs_a_large_window_and_the_turn_records_what_it_ran_under_even_when_it_fails`; the old session files have 2 letters split by a compaction and 10 joined without one, all at 16,384.

Found by the review of commit 67aaaf2320:
- Finding: `letter_failures` was missing on a run that ended with no letter, counted waits as tries, and could quote 60 characters of the letter.
  - Fix: on the failed run's event too, real tries only, no quote. Evidence: `test_refusals_and_empty_replies_fail_the_run_past_the_budget_with_no_letter`, `test_a_wait_that_spends_no_attempt_is_not_a_failed_try`
- Finding: the runner drops the cap and window from the turn's metadata, so nobody could read them.
  - Fix: one field on the turn record. Evidence: `test_the_granted_lanes_window_decides_the_cap_not_the_env_ceiling`, which also fails if the lane's own window is ignored; `test_runner_forwards_the_day_letters_output_cap_and_keeps_what_it_ran_under`
- Finding: a closing heading in bold or with a curly apostrophe cost a whole try.
  - Fix: both are recognised. Evidence: `test_every_way_a_model_writes_the_closing_heading_closes_the_letter`

Found by the replay on 2026-12-24: the last three bullets of a letter (754 characters) would have been stored as the letter. Fix: the floor, the opening check and the instruction above. Evidence: `test_only_the_end_of_a_letter_is_a_retried_attempt_never_stored`

Found while finishing, before the review: the 420 s silence limit would have stopped a 32,768 token reply on hecate.

## Restart required

From the primary checkout after the merge, with Juniper's yes: orion-harness-governor, orion-durable-runs, orion-hub, orion-mind.

## Risks / concerns

- Severity: medium
- Concern: at 32,768 tokens the letter model still spends its first reply thinking (all of it in eight of nine replays). Without the new instruction, three of four replays then wrote a whole letter; the other sent only its end, which is now refused and tried again. With the new instruction, four of four were whole. That is too few to call it proven. If the model sends the last half of a letter and it opens with a heading, no check sees it.
- Mitigation: if the cap is not enough, the day has no letter yet and is tried again, where before a broken one was stored. One run tries the turn 3 times (`DURABLE_RUNS_RETRY_MAX_ATTEMPTS`) and Prime orders at most 3 runs (`PRIME_DAY_LETTER_MAX_ATTEMPTS`), so at most 9 turns, all inside 12 hours. Every try uses the same cap, so a cap that is too small can fail all of them.
- The letter is not forced onto a lane with a large window. The model on circe's agent lane and on chat finished within 16,384 or was joined; both letters lost to thinking were on hecate. Asking only for hecate or chat could cost a whole day when neither is lent.
- Check: the first live check is the first letter written after the deploy. The session that owns this PR reads it. Lower thinking effort is not a way out if the cap is too small: at medium the first reply was still all thinking (one run).

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/5883
