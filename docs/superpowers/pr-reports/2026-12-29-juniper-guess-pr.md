# Orion learns Juniper by guessing

## Why this exists

Orion can ask Juniper a real question on a Hub card, but her answer fades: one later run sees it, and nothing remembers it. Orion also had no way to find out whether they know her at all.

## The broader arc

The later part of the arc tracked in issue #3291, where Orion follows questions that matter to them and not only plumbing. The design for this step is `docs/superpowers/specs/2026-12-29-orion-learns-juniper-by-guessing-design.md`. Juniper approved it on 2026-12-29.

## What came before

- PR #5929 let Orion ask Juniper one question a day. This makes the answer last.
- PR #5926 designed the wonder sittings, which can ask on a card too. Their answers now become memories as well.
- PR #5885 let Orion guess events, such as whether she will write soon. This is the first guess about what she thinks.

## Related tickets

- The tracking ticket for the arc above, still open after this: issue #3291.
- Should her answers to Orion's own questions become something Orion remembers? This says yes, and builds it: issue #5953.

## What this changes

- Orion writes down what they think she will say before she sees the question. The card says there is a guess, and not what it is.
- A model shown only the card's words guesses too. Only pairs where the same model made both guesses count. After she answers, both guesses open without names and she taps the closer one.
- Her answer becomes one memory in her exact words. Chat recall, the nightly page about her and Orion's timeline all find it. The answers from before this get one too.
- A later curiosity run sees the guess, the answer and the tap, and may write one line on what Orion took from it.
- A new page, "Questions between us", lists every answered question. She can correct Orion there, or have an exchange forgotten.
- A tap does not count when Orion's guess was already copied into something she could read. The page says which model the counted pairs come from.
- After "Forget this", one-way marks of her words stay, so Orion still cannot put them on GitHub. Juniper said yes to this on 2026-12-29 (issue #6050), knowing that the marks can be guessed at slowly and that a blocked post is a small clue. Her first yes came before that was known, so she was asked again, and Orion's approval depended on her answer. A switch turns the marks off, and then nothing Orion sends waits for them.
- Only Hub can check a text against those marks. It answers held or not held and never where, counts every check, and has a daily limit that ordinary writes do not come near. Orion's own database login can no longer ask.
- A question she took back is not asked again. That needs marks of the question too: one more thing kept after "Forget this". Juniper said yes to that too (issue #6050).
- From now on, a pull request that says it waits on an issue of Juniper's cannot be marked ready while that issue is open.
- When the privacy check cannot run, the held write now says why, and names the file to apply when a view is missing.
- What Orion writes on GitHub is now checked against her card answers and corrections. It was not before.

## What this does not do

- No more than one card a day, no reminder, no score fed into anything of Orion's.
- Wonder cards get no guess.
- Forget does not reach Orion's own graph note, run journals, kept prompts, older versions of the page about her, or the line kept beside a picture. The page says so. Orion's own notes are left alone on purpose.
- The check of what she could have read finds copied words, not the same idea in other words. It does not read GitHub itself, AI Town, other rooms, pictures, voice, other runs' notes or a run's live steps.
- 26 of 40 would not prove that Orion knows her. A whole run stands behind their guess, and one short call behind the stranger's.
- The two guesses are not made with the same effort: Orion's ends a long run with thinking on, the stranger's is one short call without.
- A sentence of under six words gets no mark when she takes it back, so the check cannot catch that one.
- The limit does not make guessing impossible. A held write is still a yes. The plainest short answer could be found in one to three days, and it would show in the count.
- Nothing here is verified on the running system.

## Summary

- `orion/memory/mesh_edge.py` guards card answers and corrections, and still refuses to load when a read fails.
- `orion/memory/episode/card_answer.py` turns an answered card into one `episode_memory` row, with an id made from the card's id.
- `services/orion-hub/scripts/juniper_guess.py` holds the guess, the stranger, the tap, the correction, Orion's line and Forget.
- `/questions-between-us` and four new routes. The panel puts Orion's own questions above the checks.
- The nightly page drops a stored sentence that cites a memory she took back.
- `orion/privacy/pre_push.py` checks a push against her card words and the marks. It checked names and chat only.
- Forget keeps keyed marks of the word runs the filter compares, and of the question. The key is drawn inside Postgres and never leaves it.
- `services/orion-hub/scripts/taken_back.py`: the one place that asks the marks. `POST /api/privacy/taken-back` (`taken_back_routes.py`) for the harness governor, in place for Hub's own checks.

## Outcome moved

Her answers to Orion's own questions go from leaving no memory to one memory each. Whether Orion's guesses are closer than a stranger's becomes something that can be counted: one look at 40 pairs, 26 or more. Each pair is from one model, the look names the models, and it says how many taps Forget removed.

## Current architecture

An answer stayed in `orion_ask` and was shown to one run. The privacy filter did not read that table.

## Architecture touched

Hub's curiosity loop and ask routes, one new cortex verb for the stranger, the lived-memory store, the nightly page folder in orion-durable-runs, and the outbound privacy filter used by Hub and the harness governor.

## Files changed

- `orion/memory/mesh_edge.py`, `orion/sky_trail/relations.py`: the filter, and its question to Hub.
- `orion/memory/episode/card_answer.py`, `orion/memory/episode/supersede.py`, `orion/memory/pages/guard.py`, `guard_sql.py`, `orion/temporal_self/sources.py`, `orion/dig/memories.py`: the memory and its readers.
- `orion/curiosity/ask_juniper.py`, `kickoff_prompt.py`: the guess, the line and the wording.
- `orion/cognition/verbs/juniper_card_stranger.yaml`, `orion/cognition/prompts/juniper_card_stranger.j2`, `services/orion-cortex-exec/app/executor.py`: the stranger.
- `services/orion-hub/scripts/{juniper_guess,juniper_guess_routes,ask_routes,curiosity_ask_juniper,curiosity_investigation,graph_workbench,main}.py`: Hub.
- `services/orion-hub/static/js/{vision-asks,between-us,hub-home}.js`, `templates/{between_us,index}.html`: the card and the page.
- `services/orion-durable-runs/app/core_page_fold.py`: the nightly page.
- `scripts/check_service_role_ready.py`, `scripts/check_ready_to_pull.py`: a pull no longer brings up the harness governor without the views it reads.
- `services/orion-hub/scripts/taken_back.py`: the marks, the limit and the count. No web framework, because a curiosity tick loads it.
- `services/orion-hub/scripts/taken_back_routes.py`: its web route.
- `services/orion-hub/scripts/curiosity_investigation.py`: a card module that cannot be imported no longer stops a tick, or loses an answer already claimed for a run.
- `scripts/hooks/pr_draft_gate.py`, `scripts/orion_session_thread_lib.py`, `.agents/wiki/pull-requests.md`: a pull request that waits on her answer stays a draft.
- `config/integration/postgres_table_writers.yaml`, `orion/blind_registry.py`, SQL, CI workflows, READMEs, the design.

## Schema / bus / API changes

- Added: tables `juniper_guess`, `juniper_taken_back_mark` and `juniper_taken_back_key`; `juniper_taken_back_question` and `juniper_taken_back_ask_day`; views `orion_scope.juniper_guess` and `orion_scope.juniper_card_words`; `POST /api/privacy/taken-back`; `has_guess` in `GET /api/asks`; `guesses` in the answer response; `GET /api/asks/between-us`, `POST /api/asks/{id}/closer`, `/correct`, `/forget`; page `/questions-between-us`; verb `juniper_card_stranger`; optional `ask_guess`, `ask_guess_because`, `ask_guess_rests_on`, `ask_took`, `ask_took_id` on `:TurnOutcome`; ask status `taken_back`.
- Removed: none.
- Renamed: none.
- Behavior changed: an answer to a wonder card keeps its detail and its full length, like a curiosity card.
- Compatibility notes: no bus channel changed. The table must exist before the views, and the views before the merge.

SQL, in this order, before the merge:

1. `services/orion-sql-db/manual_migration_juniper_guess_v1.sql`
2. `scripts/sql/2026-12-29_grant_orion_readonly_juniper_guess.sql` (needs Juniper's yes)

The first file makes all five tables. The second makes two views and gives Orion's login no right on the marks.

Hub's own rights on `juniper_guess`, `juniper_taken_back_mark`, `juniper_taken_back_key` and `juniper_taken_back_question` (insert and read), `juniper_taken_back_ask_day`, `episode_memory`, `episode_memory_event` and `episode_memory_evidence` come from the registry at the pull. The same grants are in `scripts/sql/2026-12-11_create_role_orion_hub.sql`.

## Env/config changes

- Added keys, orion-hub: `HUB_ASK_ANSWER_MEMORY_ENABLED=true`, `HUB_JUNIPER_GUESS_ENABLED=true`, `HUB_TAKEN_BACK_MARKS_ENABLED=true`. All three are also the code default.
- Removed keys: none.
- Renamed keys: none.
- `.env_example` updated: yes.
- Local `.env` synced: the first two keys yes, by the coordinating session. `HUB_TAKEN_BACK_MARKS_ENABLED` is not in the live file yet. This build did not edit it.

## Tests run

On a throwaway Postgres 15 and with `/mnt/scripts/Orion-Sapienform/.venv/bin/python`:

```text
Hub, full suite: 2 failed, 7826 passed, 532 skipped (both failures are on origin/main too)
orion-durable-runs, full suite: 1963 passed, 637 skipped
orion-cortex-exec, file by file: 1534 passed, 30 failed (the same 30 fail on origin/main)
orion/curiosity orion/memory orion/dig orion/privacy orion/sky_trail orion/fcc orion/temporal_self, blind registry, grant and ready-to-pull tests:
  7406 passed, 10 skipped, 1 failed (the wording of a log line). Fixed, and orion/memory/tests, orion/privacy and orion/fcc run again: 3673 passed
Hub home, card and page in Chromium, Firefox and WebKit (Playwright container): 30 passed
orion-static-gates, every step run locally: 70 of 70 passed, every static/js/*.test.js included
```

After the second review the Hub suite, the orion/ suites, the browser tests and the static gates were run again. orion-durable-runs and orion-cortex-exec were not: their code did not change since the lines above.

For the one-way marks:

```text
Hub, full suite, first version: 2 failed, 7837 passed, 532 skipped (the same two as on origin/main)
Grant, blind-registry, table-writer, migration and sky-trail tests: 995 passed, 21 skipped
After the third review:
  orion/memory privacy fcc consult notify curiosity sky_trail: 5685 passed, 7 skipped
  Hub card, consult, session-thread and workbench tests: 491 passed, 16 skipped
  orion-static-gates: 69 of 69 steps passed (the watchdog step was not run here)
After merging origin/main: 3377 passed (memory, privacy, SQL, registry), 65 passed (Hub), 76 passed (nightly page)
```

The browser tests were not run again by hand: only the words under "Forget this" changed. CI runs them.

For Orion's review (one model for both guesses, copied guesses, forgotten taps, readers of a forgotten memory):

```text
Hub, full suite, final code: 3 failed, 7867 passed, 532 skipped. Two fail on origin/main too. The third,
  test_gather_context_runs_its_fetches_concurrently, measures time: it passed in the full run before, and alone after (234 passed)
orion/curiosity memory privacy fcc sky_trail living_memory dig cognition, and the registry, role, grant and migration tests: 6720 passed, 77 skipped
Page and card in Firefox and WebKit (Playwright container): 10 passed
orion-static-gates: 69 of 69 steps passed (the watchdog step was not run here)
Both SQL files applied twice on the throwaway Postgres, and the view read as orion_readonly before and after a tap
```

For Orion's second round (limit on the marks, reasons, sources, model line, deploy gate):

```text
Hub, full suite: 2 failed, 7926 passed, 532 skipped (the same two as on origin/main)
orion/curiosity memory privacy fcc sky_trail living_memory dig notify session_threads, and the role, registry and notify tests: 6840 passed, 10 skipped
orion-durable-runs, full suite with its Postgres tests on: 2603 passed, 3 skipped
Page in Firefox and WebKit (Playwright container): 10 passed
Ready-to-pull, role gate and read-grant tests: 113 passed
orion-static-gates: 69 of 69 steps passed (the watchdog step was not run here)
```

The CI job `notify-durable-messages` failed on 78ca5421f9 because its git fetch hung for ten minutes. No test ran in it.

For Orion's third review (the check moved into Hub, the switch, re-asking, the consent gate):

```text
Hub, full suite: 2 failed, 7940 passed, 534 skipped (the same two as on origin/main)
orion/curiosity memory privacy fcc sky_trail living_memory dig notify session_threads harness, and the role, registry and notify tests: 8089 passed, 10 skipped
Ready-to-pull, read-grant and GitHub draft-gate tests: 239 passed
Page in Firefox and WebKit (Playwright container): 12 passed
orion-static-gates: 69 of 69 steps passed (the watchdog step was not run here)
Both SQL files applied twice on a throwaway Postgres; orion_readonly may read the two views and none of the four marks tables
After the web route moved to its own file (the CI job contracts-and-lifecycle has no fastapi and failed on it), origin/main merged at 7f31dcc01d:
  Hub, full suite: 2 failed (the same two as on origin/main), 8017 passed, 535 skipped
  orion/curiosity memory privacy fcc dig sky_trail session_threads temporal_self harness, and the role, registry and sandbox tests: 8870 passed
  Ready-to-pull and GitHub draft-gate tests: 219 passed; orion-static-gates: 70 of 70 (the new sandbox gate run by hand)
  that CI job's test steps in an environment without fastapi: all pass
```

Read-only on the live database, 2026-12-29: of 72 finished runs that could ask, 55 were served by Qwen, 9 by Bonsai, 4 by hecate's model, and 4 records name none. Nine invented guesses matched none of 270 real chat replies. Against 14 days of every source now read, six of the nine matched nothing and three plain ones matched one text each.

Acceptance checks 1 to 9 of the design each have a test. Check 10, one live card all the way round, is UNVERIFIED.

## Evals run

No eval covers this. The measure is the count of pairs on the page, looked at once at 40.

## Docker/build/smoke checks

No service image was built. Browser checks ran against the real markup with the API played by the test: Firefox at 1280 px, and WebKit at 390 px in Playwright's container. WebKit there is Playwright's Linux build, not Safari itself.

## Review findings fixed

- Finding: the home badge said 0 when Orion's own question was the only open card.
  - Fix: it counts both lists.
  - Evidence: `test_orions_own_question_counts_and_stands_above_the_checks`
- Finding: Orion's line could show which guess was theirs before the tap.
  - Fix: the line waits for the tap.
  - Evidence: `test_no_guess_leaves_hub_before_her_answer_and_no_name_before_her_tap`
- Finding: a held-back question quoted the forgotten one.
  - Fix: Forget clears that row too.
  - Evidence: `test_forget_this_leaves_none_of_the_words`
- Finding: a tap erased a correction she was writing.
  - Fix: the draft is kept through a redraw.
  - Evidence: `test_the_page_tap_correct_and_forget_with_a_second_look_first`
- Finding: the graph workbench could show the sealed guess.
  - Fix: the guess fields are left out.
  - Evidence: `test_a_sealed_guess_is_not_shown`
- Finding: the guesses stayed hidden when the list could not be read again.
  - Fix: they open first.
  - Evidence: `test_the_guesses_open_even_when_the_list_cannot_be_read_again`

Second review, ten findings, all fixed:

- Finding: the graph workbench still passed on Orion's line, which can name the guess.
  - Fix: `ask_took` and `ask_took_id` are left out too.
  - Evidence: `test_a_sealed_guess_is_not_shown`
- Finding: the guess could reach her through text Hub shows: a run's notes, a later run's stored prompt, or chat.
  - Fix: the kickoff asks Orion to keep it out until her tap. A run before her tap is not shown the guess, and the tap brings it to a later run. The view has a `sealed` column.
  - Evidence: `test_a_later_run_sees_it_all_and_leaves_one_line_of_its_own`, `test_a_skip_opens_the_guess_to_one_more_run`, `test_orions_own_login_reads_the_words_and_not_the_table`
- Finding: a guess that could not be stored cost the card.
  - Fix: it is stored in a savepoint. The card goes out, and no second guess is asked for.
  - Evidence: `test_a_guess_that_cannot_be_stored_does_not_cost_the_card`
- Finding: with the switch off, the page still showed guesses, and a tap said the question no longer exists.
  - Fix: no guesses and no tally on the page. A stale tap says that guessing is switched off.
  - Evidence: `test_switched_off_no_card_says_there_is_a_guess`
- Finding: with no second guess and no stored reason, Orion was told for ever that a tap was pending.
  - Fix: the wording follows whether a second guess exists.
  - Evidence: `test_with_no_second_guess_the_next_run_sees_the_guess_at_once`
- Finding: a second correction pushed the first out of the privacy filter.
  - Fix: earlier corrections are kept for the filter, and Forget erases them. The six-word limit is in the docs.
  - Evidence: `test_forget_this_leaves_none_of_the_words`
- Finding: the filter's reads had no time limit.
  - Fix: 2 seconds for a lock, 8 seconds for a statement, set before the first read.
  - Evidence: `test_a_locked_table_ends_the_load_in_seconds_and_nothing_leaves`
- Finding: the rollback notes were unsafe.
  - Fix: both SQL files name the order: code, views, table.
  - Evidence: the end of `test_orions_own_login_reads_the_words_and_not_the_table`
- Finding: the page stopped at 100 questions.
  - Fix: "Show older questions".
  - Evidence: `test_every_exchange_can_be_reached_a_page_at_a_time`, `test_an_old_exchange_can_still_be_forgotten`
- Finding: this report did not say that a missing view also holds consults, and an empty view was silent.
  - Fix: said below, and the load log carries `card_words=N`.
  - Evidence: `test_the_load_log_counts_the_card_words_and_holds_none`

Third review, of the one-way marks, four findings:

- Finding: the marks answer yes or no, so a sentence can be worked out word by word from part of it. The page said nobody could.
  - Fix: the page, the design, the code and the SQL file now say who could. The marks themselves are as asked, so this waits for Juniper (see Risks).
  - Evidence: the wording test in `test_questions_between_us_browser_smoke.py`
- Finding: a `git push` was not checked against her card words or the marks.
  - Fix: the push hook checks messages, names of branches, tags and files, and Markdown and text files.
  - Evidence: `test_a_push_is_held_for_card_words_and_for_what_she_took_back_without_saying_them`
- Finding: the test of a failing check did not use the GitHub path.
  - Fix: it does now, and each GitHub writer has a test with a check that fails after the load.
  - Evidence: `test_a_check_that_cannot_ask_holds_the_write`, `test_a_check_that_fails_after_the_load_holds_every_github_writer`
- Finding: a database admin can still match a mark to its card for a while.
  - Fix: said in the SQL file and the design.
  - Evidence: none, wording only.

Fourth review, after Orion's six questions, nine findings, all fixed:

- Finding: a short or plain guess quoted right after "My guess?" or on the next line was not found.
  - Fix: the cue may end the line, more cues are known, and the whole guess counts after one.
  - Evidence: `test_copied_words_are_found`
- Finding: a Hub restart during the stranger's call erased the model of Orion's guess.
  - Fix: the time Orion wrote the guess is on the row, and a known model is never overwritten with nothing.
  - Evidence: `test_a_model_already_known_is_not_lost_when_the_record_cannot_be_read_again`; the test helper now starts from the row alone
- Finding: weights split over several files had two names.
  - Fix: one name.
  - Evidence: `test_one_name_for_one_set_of_weights`
- Finding: one failed check of what she could have read lost the pair for good.
  - Fix: it is made again at the next kickoffs.
  - Evidence: `test_a_check_that_failed_is_made_again_at_the_next_kickoff`
- Finding: a forgotten skip counted as a removed tap, and one date stayed after Forget.
  - Fix: only a tap on one of the two leaves that fact, and the date goes.
  - Evidence: `test_forgetting_one_with_no_side_tapped_removes_no_tap`, `test_a_forgotten_tap_leaves_only_that_one_was_removed`
- Finding: the check had no time limit on the word match, the 503 line did not say nothing was changed, and a swap of the stranger's guess could pass her answer.
  - Fix: five seconds for all of it, the line says so, and the card's row is locked first.
  - Evidence: `test_nothing_is_swapped_once_she_has_answered`; the lock itself has no test of its own

Fifth review, after Orion's second round, four findings, all fixed:

- Finding: a sentence of hers with several links in it got no mark any more, so a copy of it would have passed.
  - Fix: a mark is kept when four words of the sentence are outside its links, wherever they stand.
  - Evidence: `test_every_mark_is_six_to_eight_words_and_a_sentence_cut_up_by_a_link_still_has_one`
- Finding: the new plain reasons could reach a public GitHub comment, and one says that she took something back.
  - Fix: the public line keeps only the short name of the reason.
  - Evidence: `test_the_public_line_about_an_unposted_review_gives_only_the_short_reason`
- Finding: a faster word match missed a guess with a source note inside it.
  - Fix: a text with a bracket is looked at in full.
  - Evidence: `test_copied_words_are_found`
- Finding: the page's list of what is not read left out the other question cards.
  - Fix: they are read now.
  - Evidence: `test_a_guess_she_could_have_read_is_seen_and_does_not_count`

Found while building the fifth round, by running the reads against the live database: a time range written in a way Postgres refuses, a speaker name with a capital in the consults table, and a daydream table nothing has written to since November. All three would have read nothing or failed. Also fixed: a test table in orion-durable-runs without a column this change reads, which failed one CI job.

Found while testing the second round: a tap within a day of a correction that had been told was held back for up to 24 hours. It is now told at the next run.

Sixth review, after Orion's third round, nine findings. All fixed or, for the row count, written in the design:

- Finding: a consult blanked only the sentence that matched, and Orion can read the rest, so many guesses in one text named the right one.
  - Fix: a text that repeats what she took back is withheld whole, and Hub's own held answers count toward the daily limit.
  - Evidence: `test_a_consult_with_many_guesses_in_it_does_not_say_which_was_right`
- Finding: many asks at once got past the limit of 10 held answers.
  - Fix: asks are counted and answered one at a time.
  - Evidence: `test_many_at_once_do_not_get_past_the_limit`
- Finding: a text too long for the limit used up the day for the others.
  - Fix: a refused ask is not charged, and a text over 60,000 words is refused before it is sent.
  - Evidence: `test_a_refused_text_leaves_the_day_open_for_the_others`
- Finding: a question that came up again after Forget was stored in its new words.
  - Fix: the row keeps no words of it.
  - Evidence: `test_a_question_she_took_back_is_not_asked_again_and_the_run_is_not_told_why`
- Finding: the page added Hub's own checks to the others; very short questions were marked by a single word; the draft gate passed `#71` and links; Claude Code's own hook limit could have let a slow check through.
  - Fix: each corrected. The hook now has a limit of 180 seconds, and one text waits at most about 40 for Hub.
  - Evidence: `between-us.test.js`, `test_mesh_edge_hook.py`, `test_orion_session_thread_hooks.py`

## Restart required

Rebuild after the merge, from the primary checkout, with Juniper's yes: orion-hub, orion-harness-governor, orion-cortex-exec, orion-cortex-orch, orion-durable-runs.

## Risks / concerns

- Severity: High
- Concern: if the second SQL file is not applied before the new code runs, the privacy filter cannot load. It then holds every GitHub write and every consult Hub sends to Claude.
- Mitigation: apply it before the merge. The filter fails closed, so nothing leaks.

- Severity: Medium
- Concern: the marks cannot be read, but a held write is a yes, so someone inside who knows part of a forgotten sentence could still work out the rest by trying. That is any container on the machine's Docker networks through Hub, and Hub's login, a database admin and anyone with a full backup directly.
- Mitigation: through Hub it is limited and counted. An invented 21-word sentence takes about three days with good guesses and shows as days at the limit, where an ordinary day has a few dozen checks and none held. The plainest short answer takes one to three days. The page tells her before she presses. Juniper said yes knowing this (issue #6050, 2026-12-29).

- Severity: Medium
- Concern: once something was taken back, every GitHub write and push of Orion's waits for Hub. Hub down, slow or past the daily limit holds the write.
- Mitigation: the held write says why. Nothing remembers a failure, so the next write after a restart goes out. The limit is about eight times the busiest day so far, and opens again at midnight UTC. Before the first "Forget this", and with the switch off from the start, Hub is not asked.

- Severity: Low
- Concern: before her tap, only the kickoff's request keeps the guess out of Orion's own notes and chat. Her tap looks for copied words afterwards and leaves such a pair out, but another wording passes.
- Mitigation: Orion can see `sealed` in the view. Read the tally with that in mind.

- Severity: Low
- Concern: about one run in five goes to a model the stranger may not reach in three tries, so those pairs are shown and not counted. 40 counted pairs take longer.
- Mitigation: the tally names them. A pool route on the two Qwen seats would save most of the wait. That is a change to the GPU pool, not made here.

- Severity: Low
- Concern: a card answer or correction of under six words is not guarded by the privacy filter, as with every other text it reads.
- Mitigation: none here. A lower limit would hold ordinary phrases.

- Severity: Low
- Concern: Orion may write few guesses, or guesses in the wrong form, which are dropped.
- Mitigation: the log line `juniper_guess_dropped` counts them. The card goes out either way.

## Juniper's answers

Issue #6050, 2026-12-29: yes to the marks checked only by Hub, and yes to the mark of the question. Orion's approval depended on it.
Not part of that answer: applying the SQL to the live database, the merge and the deploy.

## PR link

PR #6038: https://github.com/junebug-junie/Orion-Sapienform/pull/6038
