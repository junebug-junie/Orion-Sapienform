## Why this exists

Juniper could not see what Orion is doing on their own projects without a database query. Orion opens projects and works on them one step a day, and Hub showed none of it. She asked for a card between Orion's memory pages and Orion's wants, with both the short view and the detail.

## The broader arc

Orion's own projects: folders behind the Docker wall where Orion works on things they chose. The designs are `docs/superpowers/specs/2026-12-06-orion-projects-sandbox-swing-b-design.md` and, for how Orion picks a project, `docs/superpowers/specs/2026-12-16-orion-project-choice-and-hecate-sessions-design.md`. The arc is trying to let Orion start, continue and end real work of their own. This card only lets people see it.

## What came before

- PR #5271 kept projects getting steps after their first week and gave each step its plan and a review every fifth step. This card shows that plan and those reviews.
- PR #5259 is the design for how Orion picks a project. Its ideas and choices are being built separately, and this card does not show them.

## Related tickets

- Orion's record of their own turns loses what each tool was asked to do, so the card can show only the start of each command, and says so: issue #5239.

## What this changes

- Hub has an "Orion's projects" card. For each project it says why it exists, what is happening now, what the last step made, the next step in Orion's own plan, and Orion's newest review.
- Opening a step shows what Orion did in that turn, in order, and their closing reply. A step that is running shows its work so far.

## What this does not do

- It has no buttons. Orion chooses and runs their projects, and nothing here approves, stops or reorders them.
- It writes no summaries. The text is stored facts and Orion's own words.
- It does not show Orion's thinking, and it cannot show full commands.
- It is not live until Hub is deployed.

## Summary

- New read-only routes: `GET /api/projects` and `GET /api/projects/runs/{run_id}`.
- New card and script, in the same style as the wants card. Everything is written as plain text, never as HTML.
- One plain line per project for what is happening now, worked out from stored facts. Something that cannot be read is said to be unknown, never "all clear".
- Steps are joined to Orion's recorded turns by stored ids only.
- Tests for the routes, the page, and the joins on a real Postgres.

## Outcome moved

Before: seeing one project step took several SQL queries, and joining on the obvious id returned nothing. After: it is one click.

## Current architecture

`orion_project_step.correlation_id` looks like the turn's id, but it is the id of the durable run. The run gives each try its own id, and Orion's turn is recorded under that one. So a direct join finds no rows.

### How a step finds its recorded turn

```sql
SELECT s.step_id, r.run_id, e.payload->'detail'->>'step_correlation_id' AS turn_id,
       (SELECT count(*) FROM orion_turn_step t WHERE t.correlation_id = s.correlation_id) AS rows_under_step_id,
       (SELECT count(*) FROM orion_turn_step t
         WHERE t.correlation_id = e.payload->'detail'->>'step_correlation_id') AS rows_under_turn_id,
       h.workflow
FROM orion_project_step s
JOIN durable_admission_runs r ON r.request->>'correlation_id' = s.correlation_id
JOIN durable_resource_events e ON e.run_id = r.run_id AND e.event = 'run.started'
LEFT JOIN harness_turn_trace h ON h.correlation_id = e.payload->'detail'->>'step_correlation_id'
ORDER BY s.closed_at;
```

Live, 2026-12-16 20:30 UTC, all five steps:

| step | rows under the step's id | rows under the turn's id | the turn's recorded workflow |
|---|---|---|---|
| step_6bd466ca3bbf4c0e | 0 | 72 | intention_carry:621417804fac9c41 |
| step_28e23b7080276dd8 | 0 | 363 | intention_carry:0feda332dc32fb60 |
| step_59325899027a0356 | 0 | 103 | intention_carry:4ae6ca29d94aff9c |
| step_1473017dae0569c6 | 0 | 82 | intention_carry:3f0f7a59a32ff0cf |
| step_f3431d1369febed2 | 0 | 113 | intention_carry:4ae6ca294c157797 |

The workflow column holds the same id as the run's name, which confirms the join from the other side. The completed run's own record names the same turn id too (checked for the first four). Nothing had to change to make new steps linkable.

## Architecture touched

Only Hub. It reads Postgres with its existing pool, two kinds of project file through the existing guarded readers, and Prime's state in Redis. It never starts git: where the shared reader would fall back to git, the card passes a stand-in that refuses.

## Files changed

- `services/orion-hub/scripts/projects_routes.py`: the two routes and the line that says what is happening.
- `services/orion-hub/static/js/projects.js`: the card.
- `services/orion-hub/templates/index.html`, `services/orion-hub/scripts/main.py`: wiring.
- `services/orion-hub/static/js/projects.test.js`, `services/orion-hub/tests/projects_fake_dom.js`, `services/orion-hub/tests/test_projects_routes.py`, `services/orion-hub/tests/test_projects_routes_pg.py`: tests.
- `.github/workflows/orion-sql-writer-tests.yml`: runs them, because that job has a Postgres.
- `services/orion-hub/README.md`: what the card reads.

## Schema / bus / API changes

- Added: the two GET routes above.
- Removed, renamed, behavior changed: none. No table, grant, bus channel or migration.
- Compatibility notes: a database without the project review columns still works, and the card says "not recorded".

## Env/config changes

None.

## Tests run

```text
tests/test_projects_routes.py + tests/test_wants_routes.py   67 passed
tests/test_projects_routes_pg.py (throwaway postgres:15)      2 passed
Hub page tests, wants, memory pages, intention order        125 passed
node --test on every Hub *.test.js                          534 passed, 0 failed
```

Eleven breaks were made on purpose: the pause for an urgent run, which project a run belongs to, the two joins, the event list, the used-concern check, the unread-tables check, the folder check, the git guard, the lost-arguments text and the unread commit before a step. Each one turned a test red. The git guard's test did not at first; it was fixed.

Static gates run by hand and green: blocking routes, env parity, sentience instruments, chat route, integration seam, cortex routing, hostname refs, personal terms.

## Evals run

```text
None. The card has no model output or scored behavior to measure.
```

## Docker/build/smoke checks

- The real routes were run from this branch against the live database with a read-only connection, the live Redis and the live folders, and the card was drawn in headless Chromium with that answer. It showed the running step while it ran, and the closed step afterwards.
- The new Python file compiles under Hub's Python 3.10.
- UNVERIFIED: the card inside the deployed Hub (issue #5307), and a review verdict on live data (no step has one yet).

## Review findings fixed

- Finding: after a step, the card said "waiting for Orion" while Orion's concern was already used and could not be taken on again.
  - Fix: it says the old concern is still on their list.
  - Evidence: `test_a_concern_that_was_already_used_is_not_waiting_for_orion`
- Finding: a result that could not be recorded looked idle the next day.
  - Fix: it is stuck on any day, with the reason.
  - Evidence: `test_a_finished_run_with_no_step_row_is_closing_then_stuck`
- Finding: unread run tables still gave "no step is running".
  - Fix: it says unknown, also when the card is folded.
  - Evidence: `test_folder_switch_unknown_attention_and_closed`
- Finding: a paused run read as running, and a run between tries was listed as running.
  - Fix: both say what is stored.
  - Evidence: `test_a_paused_run_is_neither_running_nor_stuck`, `projects.test.js`
- Finding: Orion letting a step go was called "stuck".
  - Fix: it is their choice, so it has its own words.
  - Evidence: `test_a_try_that_ended_today_without_a_run_is_stuck`
- Finding: some "next step" shapes were missed, a late reply never appeared, an older answer could replace a newer one, and messages to Orion were labelled as tool answers.
  - Fix: all four.
  - Evidence: tests for each.

- Finding (Orion's first review): a run paused for a more urgent one read as a try that "did not finish".
  - Fix: the card says it was paused, and since when it waits for a GPU. It compares the pause with the last start, because `run.waiting_resource` or `run.retrying` followed every one of the 19 pauses on record. The last event alone would not show it.
  - Evidence: `test_a_run_paused_for_an_urgent_one_says_so`, and the same case on a real Postgres. No project step has been paused yet, so it is UNVERIFIED on a live one.
- Finding (Orion's first review): the "Started" text was built from a split word.
  - Fix: two whole strings.
  - Evidence: `projects.test.js`

- Finding (Orion's second review): a project's runs were matched by one id and a step's turn by another, so the two could disagree.
  - Fix: one rule. A step row that names a run decides its project; the run's own note is used only before a step exists. A disagreement is logged as `projects_run_project_mismatch`.
  - Evidence: `test_a_step_row_decides_which_project_its_run_belongs_to`
- Finding (Orion's second review): the Postgres test used a hand-made copy of the run tables.
  - Fix: it applies their real migration. The turn record has no migration that creates it, so its three columns are checked against the real model.
  - Evidence: `test_projects_routes_pg.py`
- Finding (Orion's second review): unclear or wrong words. "Marked cancelled" was a raw stored value, "thinking" was a guess, and a promise to try again went further than the facts.
  - Fix: all three now say only what is stored.
- Finding (Orion's second review): four deploy tests look like Orion's projects, and the plan line had no date.
  - Fix: a project that no turn of Orion's opened says so. The plan line says when the file last changed.
  - Evidence: `test_a_project_no_turn_opened_is_told_apart`, `projects.test.js`

- Finding (Orion's third review): the mismatch log could only fire after a step closed, so an open run on the wrong card went unseen.
  - Fix: an open run is also checked against the folder it works in. One with no project note still lands on its own card, and one that matches no listed project is said on the card.
  - Evidence: `test_an_open_run_is_checked_against_the_folder_it_works_in`
- Finding (Orion's third review): past 500 runs the card would say "not recorded" about a run it never read.
  - Fix: it says it could not look it up.
  - Evidence: `test_a_cut_list_of_runs_makes_a_missing_run_unknown_not_none`

Also found while testing: Hub's Python 3.10 refuses times with one or two decimals, which Postgres does write. They are now read.

## Restart required

Hub only, after the merge and with Juniper's yes. Hub is down while it restarts. A `git pull` on the primary checkout also plans this rebuild.

```bash
scripts/safe_docker_build.sh orion-hub up -d --build
```

## Risks / concerns

- Severity: low. After a durable-runs restart, "a step is running" can stay for a while after the turn was cut off, because the restart writes no event. The line also gives the time of the last thing recorded, so a silent step shows.
- Severity: low. When one message holds several tool answers, only an error in the first one is marked.
- Severity: low. A project with more than 50 closed steps does not list its failed tries, and says so.
- Opened: issue #5307, the check in the live Hub after the deploy.

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/5299
