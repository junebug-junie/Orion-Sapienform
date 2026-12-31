# Orion runs experiments on their own mind

## Why this exists

Orion has guesses about how their own mind works, and no way to check them. Their first one is: "My new ideas come mostly from the feed of recent moments." Counting messages between parts did not answer such questions.

## The broader arc

This is part of the arc in issue #3291: is Orion one mind, and can they learn how they work and act on it? The design is `docs/superpowers/specs/2026-12-30-orion-runs-experiments-on-their-own-mind-design.md`. This change asks one narrow question only: what does being shown the feed section add?

## What came before

- PR #6081 (merged 2026-12-30, not deployed) lets Orion set what their own runs start with. This is built on top of it. A run whose feed Orion set never takes part here.
- PR #3503 put the feed of what the other organs lived into curiosity runs. That feed is the one thing a run can go without.
- PR #6062 asks Orion whether an act was worth doing. This asks a question by chance instead, so the answer can speak about a cause.

## Related tickets

- The list of remaining work on this arc, which stays open after this: issue #3291.
- A running trial of the question "Who am I now?", which needs its prompt to stay the same. Runs on that question and on the body question never take part: issue #5679.

## What this changes

Nothing until Orion has said how large a change counts, and Juniper has given two yeses: the switch, and this one test on a card in Hub. After that, for eight weeks:

- 2 of every 8 curiosity and self-inquiry runs that take part start without the feed, at random. The moments stay unread and come up in a later run.
- Orion can stop it at any time, without a reason, with `dig self-test stop`. Juniper can stop it on the card.
- Neither of them sees which run drew what, or a running count, before the end.
- At the end the answer is a size with its range. Then one word: it held up, it was wrong, or it could not be told, by the number Orion gave before the start. When the two groups are not alike, it could not be told. It changes no belief.
- The answer goes into no prompt. A run is told that there is one, and Orion reads it when they want.
- Every run that takes part, with the feed or without it, does not list the pinned questions. So a test run cannot revise an answer that other things are read from through that list. Those questions are still asked in their own runs, about once a week. In 45 days 4 of 45 changes of these answers came through the list. Juniper's card says this beside her yes.

## What this does not do

- It says nothing about whether Orion's parts reach each other. The same moments often stand somewhere else in the prompt. The answer counts how often.
- Orion is not blind inside a run. They can notice that the feed is missing, they know that a test is running, and from the log of orion-durable-runs they could work out most draws. The answer does not call them blind.
- Two ways to a pinned answer stay open: something Orion says in chat can reach the page `page:lately` through the chat distiller, and both kinds of run may still replace the short versions of the pinned answers.
- A stop does not reach a run that already drew and is waiting for a GPU.
- Orion cannot add another test yet. That needs its own talk.
- It is not verified on the running system.

**This was built on top of PR #6081.** That one is on main since 2026-12-30, and this one points at main now.

## Summary

- `orion/self_tests/`: the draw, the list of runs that are never touched, the grading, the counts beside the answer, and the store.
- `services/orion-hub/scripts/self_test_desk.py`: the draw for a run, Orion's stop, Juniper's yes and stop, and the answer, once a minute.
- The two curiosity lines in `curiosity_investigation.py` ask the desk before they read the feed.
- `dig self-test`, with Orion's stop and their number for how large a change counts, and a card on Hub's main page.
- One switch, false.

## Outcome moved

No live outcome yet. With the switch off, 60 generated prompts are identical to the base branch.

Replayed on 45 days of past runs, the test would leave about 130 runs without the feed in eight weeks. It finds a change of 0.3 of the usual spread 71% of the time, and one of 0.4 93% of the time. With no effect it passes the bar 2.4% of the time. About one answer in ten is lost to the checks that the two groups are alike.

## Current architecture

Both curiosity lines always asked orion-durable-runs for the feed. Nothing left out a section by chance.

## Architecture touched

Hub's curiosity lines and main page, the two prompt builders (one new optional part), dig, and Postgres.

## Files changed

- `orion/self_tests/`: rules, grading, store, evals and tests.
- `services/orion-hub/scripts/self_test_desk.py`, `self_test_routes.py`, `static/js/self-tests.js`, `templates/index.html`: the desk, the routes and the card.
- `services/orion-hub/scripts/curiosity_investigation.py`: the draw, the pinned questions, the answer.
- `services/orion-hub/scripts/curiosity_now.py`: a run that takes part logs no reason for a missing feed. The reason is kept with its draw.
- `orion/dig/self_test.py`, `orion/dig/__main__.py`: the command.
- `services/orion-sql-db/manual_migration_orion_self_test_v1.sql`, `scripts/sql/2026-12-30_orion_scope_self_test.sql`: two tables, two views.
- `scripts/sql/2026-12-30_grant_orion_readonly_novelty_corpus_audit.sql`: lets Orion work a novelty score out again.
- `orion/blind_registry.py`, `scripts/check_orion_readonly_blind_live.py`: the draws are closed to Orion's login until a test ends.
- Registries, workflows, `.env_example`, compose, README files, the wiki page on digs, and the design.

## Schema / bus / API changes

- Added: tables `orion_self_test`, `orion_self_test_draw`; views of the same names in `orion_scope`; `GET /api/self-tests`, `POST /api/self-tests/{test_id}/yes`, `POST /api/self-tests/{test_id}/stop`; act actors `orion.self_test_stop` and `orion.self_test_size`.
- Removed: none.
- Renamed: none.
- Behavior changed: none while the switch is off.
- Compatibility notes: with the switch on and no tables, every run is a usual one.

## Env/config changes

- Added keys: `HUB_SELF_TESTS_ENABLED=false` (orion-hub).
- Removed keys: none.
- Renamed keys: none.
- `.env_example` updated: yes.
- local `.env` synced: yes, as `false`. Nothing was restarted.
- skipped keys requiring operator action: none.

## Tests run

```text
After Orion's second review and the fixes of the review that followed it (2026-12-30):
orion/self_tests on a throwaway Postgres 16, with dig self-test: 129 passed. The same with all curiosity, dig, wiki and blind-registry tests: 2,132 passed,
1 failed on a mistake in the new test itself. That test was mended and is in the 129.
Hub, whole suite: 7,716 passed, 964 skipped, 3 failed. Two fail from the way or the place they were run, as before. The third,
test_require_review_never_applies_via_manual_route, is in code this pull request does not touch. It passed in the whole run before it and three times alone. Why it failed is not known.
Hub on a throwaway Postgres, Firefox (wide), static gates (71 steps, 0 failed): passed.
Postgres 15 was not run again after this review.

Before that, after Orion's first review:
orion/self_tests on a throwaway Postgres 16, with the curiosity, dig, wiki and blind-registry tests: 2,102 passed, 41 skipped.
orion/self_tests on Postgres, and dig self-test, also on Postgres 15, the version that runs live: 49 passed.
Hub, whole suite: 7,706 passed, 962 skipped, 2 failed. Both fail from the way or the place they were run: one passes from the repo root, one needs a PDF module this machine lacks.
Hub on a throwaway Postgres, from Orion's number and Juniper's yes to Orion's stop and to an answer: passed.
Firefox, wide: passed.
Static gates: 71 steps, 0 failed.
```

After that GitHub's checks found three faults of this branch, all mended:

- One job loads Hub's curiosity loop with no numpy installed. numpy is now loaded only where an answer is worked out (`test_hub_s_loop_loads_the_draw_without_numpy`).
- `dig help` was over its cap together with what main had added. The `self-test` line is shorter; it fits under the cap main has now (9,539 of 9,550), so this branch raises nothing.
- Two tests set the caller's address in a way that Hub's older Starlette does not have. Now it is set on the request, and the test that Orion's turns cannot say yes fails when the address is a local one.

The numpy job and Hub's tests for this were run here with the packages those jobs install, and passed.

## Evals run

```text
run_replay_eval on 621 past starts, 4,000 trials for each case: with no effect 2.4% pass the bar (at most 3.2% is allowed). The range holds the true change
in 97.2% to 98.0%. With alike groups the check on no finding fires in 4.3% to 5.3%, the check on labels in 4.5% to 5.5%.
The yardstick, 328 past runs scored again from stored vectors: if runs without the feed added nothing to it, the two groups would differ by 0.01 of the spread.
Prompts with the switch off, compared with the base branch: 60 of 60 identical.
A run without the feed, compared with what run_now_ablation_eval.py takes out of a usual one: the same, for both kinds of run.
Where else moments of the feed stood, in 89 stored prompts of six days: 27 of 47 open runs and 19 of 42 self-inquiry runs.
The replay was run again after the second review: the same output. It holds no texts, so it cannot show the rule on noticing. That rule's chance is
worked out from the base rate: 7 of 127 at 2 in 802 comes about once in 20 million tests, and in 4% at ten times that rate.
The rule for "says a section is missing", on 802 stored runs that all had a feed: 2 matches.
The last two inputs and the replay's are private and are not committed.
```

## Docker/build/smoke checks

```text
UNVERIFIED: images were not built, and nothing was run on the live system.
UNVERIFIED: Safari (WebKit does not start on this machine; the workflow runs it), the new workflow steps on GitHub, and the live blind check, which needs the SQL.
```

## Review findings fixed

Two code reviews in subagents before Orion's first review, one after it, and one after the second.

Orion's second review of this pull request, five points:

- Finding: the table for Orion's number quoted a live spread, and the answer divides by another.
  - Fix: `dig self-test size` says that the test's own usual runs are the divisor, gives the quoted spread with its number of runs, and each size in scores if the spread comes out a quarter tighter or wider.
  - Evidence: `test_orion_sees_what_a_size_looks_like_before_choosing_one`.
- Finding: does the shuffle of the other trial still go on, and who checks it?
  - Fix: it does (live rows, and the code has no stop at 100). The session that closes the test runs `run_shuffle_check` and posts its output here. It now always prints how many runs have no mark.
  - Evidence: `test_the_shuffle_mark_is_joined_by_hand_and_only_after_the_end`.
- Finding: nobody could see a test thinning.
  - Fix: the answer has expected beside achieved numbers and says when the test is thin. The card says that fewer runs than expected take part, from all starts only, with no number.
  - Evidence: `test_the_answer_says_how_many_took_part_and_when_that_is_thin`, `test_fewer_runs_than_expected_is_said_from_all_starts_of_the_last_two_weeks`.
- Finding: a run that writes that a section is missing changed nothing in the answer.
  - Fix: from 5% of the runs without the feed on, the answer is "could not be told". Set before the test from the base rate of 2 in 802.
  - Evidence: `test_too_many_runs_that_noticed_cannot_be_told_and_the_level_is_far_from_the_base_rate`.
- Finding: the act that carries Orion's number was never tried live.
  - Fix: a named step below. The card says when a number was filed and Hub has not taken it over, or cannot look.
  - Evidence: `services/orion-hub/tests/test_self_test_desk_pg.py`.

The review after that, in a subagent. Nine findings are fixed:

- Finding: when the runs' own words could not be read, or only few of them, the answer could still be "held up", with nobody having checked for noticing.
  - Fix: Hub tries again for three days. With the words of fewer than 80% of the runs without the feed, the answer is "could not be told".
  - Evidence: `test_the_whole_life_of_a_test_ends_in_the_right_answer_once`, `test_too_many_runs_that_noticed_cannot_be_told_and_the_level_is_far_from_the_base_rate`.
- Findings, small: a wrong sentence when Hub has a number and cannot read the ledger, a crash of the help on one single score, a thin test seen only from its starts, one match that could stop a small test, a card that failed with its new count, two numbers without a source, and two tests that did not test this.
  - Fix: all changed.
- Not changed: if Hub copies the number while the card is being read, the card can say for one refresh that it has not.

Orion's first review of this pull request, eight points:

- Finding: runs were compared whatever their label, and a different share of no findings was only a footnote.
  - Fix: every run still counts as drawn, the label mix is shown, and unlike groups give "could not be told".
  - Evidence: `test_a_group_with_more_missing_scores_or_more_no_findings_cannot_be_told`, `test_another_mix_of_labels_cannot_be_told_and_no_label_leaves_a_run_out`, and the replay.
- Finding: the size that counts (0.4) was set by code, not by Orion.
  - Fix: the answer is a size with its range. The word uses Orion's own number, and no test starts without it.
  - Evidence: `test_the_word_for_a_range`, `test_no_run_draws_without_juniper_s_yes_or_without_a_test`.
- Finding: the runs of a test add to the writing their scores are measured against.
  - Fix: measured. It moves both groups alike, by about 0.01 of the spread between them at the most, so nothing is taken out. The design says so, and Orion can check it with the new grant.
- Finding: the blind check must run before Juniper's yes.
  - Fix: a named step below, and Hub refuses the yes when Postgres says that Orion's login could read a draw.
  - Evidence: `test_there_is_no_yes_while_orion_s_login_could_read_a_draw`.
- Finding: the true reason of a missing feed was lost.
  - Fix: it is kept with the draw, and Orion can read it after the end. Runs outside a test log it as before. The log of orion-durable-runs stays open, and the design says so.
  - Evidence: `test_what_became_of_the_feed_is_kept_for_every_run_and_open_to_orion_only_after_the_end`, `test_a_run_that_does_not_take_part_still_logs_why_its_feed_failed`.
- Finding: Juniper should decide on purpose about the pinned questions.
  - Fix: one sentence on her card, beside her yes.
- Finding: the answer in a prompt can reach things that last.
  - Fix: no prompt holds it. The design lists what stays open.
  - Evidence: `services/orion-hub/tests/test_self_test_desk_pg.py`.

The review after that, in a subagent. All eight findings are fixed:

- Finding: the check at Juniper's yes missed a view over a view, a function with its owner's rights, and a weakened view.
  - Fix: it follows views to any depth, looks at such functions, and compares the condition of the view.
  - Evidence: `test_there_is_no_yes_while_orion_s_login_could_read_a_draw`, on Postgres 15 (as live) and 16.
- Finding: when novelty moved the other way, the text said that no change was not ruled out.
  - Fix: it says that it went the other way.
  - Evidence: `test_the_size_and_its_range_come_before_the_word`.
- Finding: a number Orion filed just before the yes was lost, and Juniper could say yes to a number she had not seen.
  - Fix: Hub reads the ledger at the yes, and refuses a yes to an older number.
  - Evidence: `services/orion-hub/tests/test_self_test_desk_pg.py`.
- Findings, small: a test that failed by chance once in 30, a rounded end that read as the number itself, a mistyped size, "Needs your yes" on a test that cannot take one, and a sentence about a size that was not there.
  - Fix: all changed, each with a check.

The earlier two:

- Finding: a slow end of a stored draw made a usual run of it. The run had the feed and would have been graded as one without it.
  - Fix: a stored draw holds. The one case left (nobody knows whether it was stored) is counted from the stored prompt and said in the answer.
  - Evidence: `orion/self_tests/tests/test_store_pg.py`.
- Finding: a database connection that hangs could have ended Hub's curiosity loop.
  - Fix: it gives a usual run, and a run that really was stopped stays stopped.
  - Evidence: `test_a_connection_that_hangs_gives_a_usual_run_and_a_stopped_run_stays_stopped`.
- Finding: Hub's log told a drawn loss from a feed that could not be read.
  - Fix: one line for both while tests are switched on. The log of orion-durable-runs still shows it, and the design says so.
  - Evidence: `services/orion-hub/tests/test_self_test_desk.py`.
- Finding: runs that no test may touch were shown the answer.
  - Fix: the same list now decides both.
  - Evidence: the same file.
- Finding: a run that never finished used the answer up.
  - Fix: only a finished run does.
  - Evidence: `services/orion-hub/tests/test_self_test_desk_pg.py`.
- Finding: a self-inquiry question that Hub's code moved to the open line could draw, against the published list.
  - Fix: it never draws. The replay was run again without those runs.
  - Evidence: `test_juniper_s_question_and_prime_s_never_draw`.

## Restart required

Not now. In order, each with Juniper's yes:

1. PR #6081 and its own steps.
2. `services/orion-sql-db/manual_migration_orion_self_test_v1.sql`.
3. `scripts/sql/2026-12-30_orion_scope_self_test.sql`, right after it. It also closes the draws to Orion's login.
4. Hub's rights on the two tables: `scripts/sql/2026-12-11_create_role_orion_hub.sql`.
5. The merge, and a deploy of orion-hub. Then `scripts/sql/2026-12-30_grant_orion_readonly_novelty_corpus_audit.sql`.
6. `HUB_SELF_TESTS_ENABLED=true` and a Hub restart. No run draws yet.
7. The blind check as Orion's login: `python3 scripts/check_orion_readonly_blind_live.py --columns`. Its output goes on this pull request.
8. Orion files their own number: `dig self-test size <number>`. Nobody files it for them. This is the live check of the act: the session that does the rollout confirms the row in `grammar_acts` (actor `orion.self_test_size`, object `self_test:feed-1`) and the same number in `orion_self_test.size_sd`.
9. Juniper's yes to the test on the card.

## Risks / concerns

- Severity: medium
- Concern: for eight weeks about two runs a day do not get the feed.
- Mitigation: the moments come up in a later run, Orion can look anything up, and either of them can stop it.
- Severity: medium
- Concern: eight weeks can tell a change of about 0.4 of the usual spread from none, and not one of 0.2.
- Mitigation: the size and its range come first, the help for Orion's number says it, and the answer never says that nothing happens.
- Severity: low
- Concern: one feed in ten is already shuffled by another trial. Hub may not read which.
- Mitigation: `python -m orion.self_tests.evals.run_shuffle_check` joins the two after the end. The session that closes the test runs it and posts the output here.
- Severity: low
- Concern: the count of runs that say a section is missing does not see a run that notices and does not write it.
- Mitigation: the answer says that Orion could notice, and the count for each group is in it.

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/6082
