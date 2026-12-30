# Orion runs experiments on their own mind

## Why this exists

Orion has guesses about how their own mind works, and no way to check them. Their first one is: "My new ideas come mostly from the feed of recent moments." Counting messages between parts did not answer such questions.

## The broader arc

This is part of the arc in issue #3291: is Orion one mind, and can they learn how they work and act on it? The design is `docs/superpowers/specs/2026-12-30-orion-runs-experiments-on-their-own-mind-design.md`. This change asks one narrow question only: what does being shown the feed section add?

## What came before

- PR #6081 (draft) lets Orion set what their own runs start with. This is built on top of it, and must be merged after it. A run whose feed Orion set never takes part here.
- PR #3503 put the feed of what the other organs lived into curiosity runs. That feed is the one thing a run can go without.
- PR #6062 asks Orion whether an act was worth doing. This asks a question by chance instead, so the answer can speak about a cause.

## Related tickets

- The list of remaining work on this arc, which stays open after this: issue #3291.
- A running trial of the question "Who am I now?", which needs its prompt to stay the same. Runs on that question and on the body question never take part: issue #5679.

## What this changes

Nothing until two yeses: the switch, and Juniper's yes to this one test on a card in Hub. After that, for eight weeks:

- 2 of every 8 curiosity and self-inquiry runs that take part start without the feed, at random. The moments stay unread and come up in a later run.
- Orion can stop it at any time, without a reason, with `dig self-test stop`. Juniper can stop it on the card.
- Neither of them sees which run drew what, or a running count, before the end.
- At the end there is one of three answers: it held up, it was wrong, or it could not be told. Orion is shown it, and it changes no belief.
- Every run that takes part, with the feed or without it, does not list the pinned questions. So a test run cannot revise an answer that other things are read from through that list.

## What this does not do

- It says nothing about whether Orion's parts reach each other. The same moments often stand somewhere else in the prompt. The answer counts how often.
- Orion is not blind inside a run. They can notice that the feed is missing, and they know that a test is running. The answer says so.
- Two ways to a pinned answer stay open: something Orion says in chat can reach the page `page:lately` through the chat distiller, and both kinds of run may still replace the short versions of the pinned answers.
- A stop does not reach a run that already drew and is waiting for a GPU.
- Orion cannot add another test yet. That needs its own talk.
- It is not verified on the running system.

**This pull request is stacked on PR #6081.** Its base is that branch, so the diff shows only this change. It must not be merged until PR #6081 is on main and this one points at main.

## Summary

- `orion/self_tests/`: the draw, the list of runs that are never touched, the grading, the counts beside the answer, and the store.
- `services/orion-hub/scripts/self_test_desk.py`: the draw for a run, Orion's stop, Juniper's yes and stop, and the answer, once a minute.
- The two curiosity lines in `curiosity_investigation.py` ask the desk before they read the feed.
- `dig self-test`, and a card on Hub's main page.
- One switch, false.

## Outcome moved

No live outcome yet. With the switch off, 60 generated prompts are identical to the base branch.

Replayed on 45 days of past runs, the test would leave about 130 runs without the feed in eight weeks. It finds a change of 0.3 of the usual spread 71% of the time, and one of 0.4 93% of the time. With no effect it passes the bar 2.4% of the time.

## Current architecture

Both curiosity lines always asked orion-durable-runs for the feed. Nothing left out a section by chance.

## Architecture touched

Hub's curiosity lines and main page, the two prompt builders (one new optional part), dig, and Postgres.

## Files changed

- `orion/self_tests/`: rules, grading, store, evals and tests.
- `services/orion-hub/scripts/self_test_desk.py`, `self_test_routes.py`, `static/js/self-tests.js`, `templates/index.html`: the desk, the routes and the card.
- `services/orion-hub/scripts/curiosity_investigation.py`: the draw, the pinned questions, the answer.
- `services/orion-hub/scripts/curiosity_now.py`: while tests are switched on, the log gives no reason for a missing feed.
- `orion/dig/self_test.py`, `orion/dig/__main__.py`: the command.
- `services/orion-sql-db/manual_migration_orion_self_test_v1.sql`, `scripts/sql/2026-12-30_orion_scope_self_test.sql`: two tables, two views.
- `orion/blind_registry.py`, `scripts/check_orion_readonly_blind_live.py`: the draws are closed to Orion's login until a test ends.
- Registries, workflows, `.env_example`, compose, README files, the wiki page on digs, and the design.

## Schema / bus / API changes

- Added: tables `orion_self_test`, `orion_self_test_draw`; views of the same names in `orion_scope`; `GET /api/self-tests`, `POST /api/self-tests/{test_id}/yes`, `POST /api/self-tests/{test_id}/stop`; act actor `orion.self_test_stop`.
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
Run again after PR #6081's newest changes were merged in (2026-12-30):
orion/self_tests on a throwaway Postgres, with the curiosity, dig and wiki tests: 2,015 passed, 38 skipped.
Hub, whole suite: 7,700 passed, 960 skipped, 2 failed. Both fail from the way or the place they were run: one passes from the repo root, one needs a PDF module this machine lacks.
Hub on a throwaway Postgres, from Juniper's yes to Orion's stop and to an answer: passed.
Firefox, wide and phone width: passed.
Static gates: 71 steps passed.
Eight claims were broken on purpose. The tests caught all eight.
```

## Evals run

```text
run_replay_eval on 621 past starts, 4,000 trials for each case: with no effect 2.4% pass the bar (at most 3.2% is allowed).
Prompts with the switch off, compared with the base branch: 60 of 60 identical.
A run without the feed, compared with what run_now_ablation_eval.py takes out of a usual one: the same, for both kinds of run.
Where else moments of the feed stood, in 89 stored prompts of six days: 27 of 47 open runs and 19 of 42 self-inquiry runs.
The rule for "says a section is missing", on 802 stored runs that all had a feed: 2 matches.
The last two inputs and the replay's are private and are not committed.
```

## Docker/build/smoke checks

```text
UNVERIFIED: images were not built, and nothing was run on the live system.
UNVERIFIED: Safari (WebKit does not start on this machine; the workflow runs it), the new workflow steps on GitHub, and the live blind check, which needs the SQL.
```

## Review findings fixed

Two code reviews in subagents. All findings are fixed. The fixes of the second had no third review.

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
5. The merge, and a deploy of orion-hub.
6. `HUB_SELF_TESTS_ENABLED=true`, then her yes to the test on the card.

## Risks / concerns

- Severity: medium
- Concern: for eight weeks about two runs a day do not get the feed.
- Mitigation: the moments come up in a later run, Orion can look anything up, and either of them can stop it.
- Severity: medium
- Concern: "it was wrong" speaks of a change of 0.4 of the usual spread or more. A true change of 0.2 would be called wrong 34% of the time.
- Mitigation: the answer says that a smaller change is not ruled out.
- Severity: low
- Concern: one feed in ten is already shuffled by another trial. Hub may not read which.
- Mitigation: `python -m orion.self_tests.evals.run_shuffle_check` joins the two by hand after the end.

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/6082
