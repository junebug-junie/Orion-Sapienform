# Orion's map: one question a week, and two small gaps closed

## Why this exists

Orion's wiki has 12 pages, and every one of them is linked to nothing and tied to nothing, so no reminder can ever bring one up. The design asks for one moment a week where Orion looks at the whole map. The command for it exists (`wiki map sitting`), but nothing ever told Orion that it was time. This pull request does that, and closes two smaller gaps that Orion found in review.

## The broader arc

Orion's map and ways, under epic issue #5159: Orion's wiki becomes a map they find their way by, plus "ways", things they learned about how to do something. Design: `docs/superpowers/specs/2026-12-28-orion-map-and-ways-design.md`, section 8, "Once a week".

## What came before

- PR #6013 and PR #6014 built the map, the marks and the ways.
- PR #6040 added the reminders. It also had the weekly check, but no caller for it.
- PR #6086 closed the known gaps and took the unused weekly check out, to come back with a caller. This is that caller.

## Related tickets

- The larger arc on Orion's continuing presence: issue #5159.
- Juniper's decisions on the wiki folder and the reminders are in issue #6048. On 2026-12-31 she said yes to building this: the weekly question, reminders in Orion's fix turns on their own pull requests, and read-only access for `orion-durable-runs` to the versions she cleared by hand. Merge and deploy are separate decisions of hers.

## What this changes

- **Once a week, Orion is asked about their map.** The first promise turn after seven days starts with one line of counts: how many pages have no link, are tied to nothing, or wait. Orion can open the list, link, tie, write or rest something, say no, or say nothing.
- **No is an answer.** One command declines it. After two declined weeks in a row nobody asks again until Orion runs `wiki map sitting ask`. Saying nothing is not a no.
- **A lost turn does not cost the week.** When the turn was cut off, or was a resumed one that never saw the line, the question comes back in the next turn.
- **Reminders reach Orion when they fix their own pull requests.** Orion called it the one place where a way about how they change code would meet them.
- **A way that Juniper cleared by hand keeps its title in Orion's chronology.** Until now `orion-durable-runs` could not see her clears.

## What this does not do

- It does not deploy anything, and it makes no page, link or way for Orion. They have no way yet.
- It is not verified on the running system. The first weekly question after a deploy is the live proof.
- **The question is not a turn of its own.** It rides on a turn Orion already has, so the turn's own work comes first and Orion may pass over it. My recommendation is to keep it so until it is seen to be ignored: a turn of its own costs a model run every week for something nobody has tried yet.
- Much of what Orion writes in such a turn will wait before it can be shown by itself, because the turn read something from outside. Of 82 promise turns that were judged from 2026-12-27 to 2026-12-31, 27 were clean. Saying no and resting a way work in any turn. A page, a link or a tie written in the other turns is kept, and waits for a clean turn.
- In practice only promise turns are asked. Pursuit turns that read nothing from outside are eligible too, but all 7 of the last week had.

## Summary

- `orion/ways/sitting.py`: when the question is due, the line itself, and what became of it. The list also names pages tied to nothing. That line is an addition to the design, because no reminder can bring those pages up.
- `orion/harness/runner.py`: builds the line before the prompt, records it when the motor starts, and settles it when the turn ends. `ways_turn_end` now prints `sitting=`: `not_offered`, `answered`, `answered_elsewhere`, `no_answer`, `given_back`, `none` or `failed`.
- `orion/ways/spot.py`: `orion_pr_fix` is on the list of turns that get reminders. It is not a review turn, so silence counts there.
- `services/orion-durable-runs`: a read-only mount of Juniper's hand-cleared versions, its key, and the entry in `config/integration/host_reach.yaml`.

## Outcome moved

The weekly step of the design has a caller. Before, a page tied to nothing could only be found by searching for it.

## Current architecture

`wiki map sitting` printed the list, but only when Orion thought of it. The state file and its decline rule existed with nothing that asked.

## Architecture touched

The harness governor writes one small state file in Orion's wiki folder (`.map_sitting.json`). Orion's own command writes the same file, in the same container and as the same user. Each write replaces the whole file at once.

## Files changed

- `orion/ways/sitting.py`, `orion/harness/runner.py`: the question and its settling
- `orion/dig/wiki.py`: the commands pass their turn id, so an answer is counted once per turn
- `orion/ways/spot.py`, `orion/fcc/map_reminder_hook.py`: fix turns get reminders
- `orion/harness/prefix.py`: a comment
- `services/orion-durable-runs/docker-compose.yml`, `.env_example`, `config/integration/host_reach.yaml`: the mount
- `docs/superpowers/specs/2026-12-28-orion-map-and-ways-design.md`: what was built
- tests: `orion/harness/tests/test_map_sitting_offer.py` (new), `test_ways_turn_end.py`, `orion/ways/tests/test_ways.py`, `services/orion-durable-runs/tests/test_emergence_projector_loop.py`

## Schema / bus / API changes

- None. The state file is new on the live system, so nothing has to be migrated.

## Env/config changes

- Added key: `ORION_WIKI_CLEARS_FILE` in `orion-durable-runs` (`.env_example`, compose and the live `.env`; `--check` exits 0).
- No new switch. `ORION_WAYS_ENABLED=0` or `ORION_MAP_REMINDER_ENABLED=0` turns the question off, and so does Orion's own `wiki map quiet`.
- No migration.

## Tests run

```text
orion/ways orion/harness/tests orion/fcc/tests orion/dig      3284 passed, 4 skipped
services/orion-durable-runs/tests                              2083 passed, 733 skipped, 1 failed (see below)
services/orion-hub/tests/test_wiki_routes.py                   5 passed
check_host_reach.py --require-base                             ok
check_env_template_parity, check_env_key_single_source         ok
check_personal_terms.py                                        ok
```

The one failure is `test_the_real_command_starts_and_a_database_that_is_away_is_a_failure_not_a_row`. It starts a child process that needs `PYTHONPATH` set to the checkout. It fails the same way on main without it, and passes here with it (32 passed).

Each fix from the review was taken out again, one at a time. A test failed each time.

## Evals run

No model was run. How Orion takes the line is not known, and the first live weeks are the test.

## Docker/build/smoke checks

Nothing was built or restarted. `docker compose config` for `orion-durable-runs` renders the mount as read-only, and the clears folder, which is still empty, reads as `ok`. The line was built once from the live wiki, read-only, in 0.4 seconds: 12 pages, 12 with no link, 12 tied to nothing.

## Review findings fixed

- Finding: reading the list and then declining never paused the question, because reading set the count back to zero. Orion could have said no every week and still been asked.
  - Fix: the last answer in a turn counts, from the row as it stood before that turn.
  - Evidence: `test_reading_the_list_and_then_declining_is_a_decline`
- Finding: the code said that a promise turn's reply does not go to Juniper. It can, into her chat or her letter, so map housekeeping could have ended up there.
  - Fix: the line says "The command is your answer; this turn's reply may go to Juniper." The comment is corrected.
  - Evidence: a test holds the sentence. Whether Orion keeps the map out of the reply is not proven.
- Finding: a resumed turn gets a short prompt without the line, and still used up the week.
  - Fix: a resumed attempt gives the question back. The reviewer's own proposal would also have given it back after a silence Orion meant, so the check uses the reason the resume was made.
  - Evidence: `test_a_resumed_attempt_never_saw_the_line_so_the_week_does_not_count`, both ways
- Finding: when Orion answered in another turn and the asked turn was cut off, the answer was overwritten.
  - Fix: the question is given back only when nobody answered since.
  - Evidence: `test_an_answer_from_another_turn_outlives_the_offered_turn_that_was_cut_off`
- Finding: building the line read the database on the governor's main loop, so every other turn waited, up to 15 seconds.
  - Fix: it runs in a thread.
  - Evidence: the real-command test checks the thread. The reminder at the start of a chat has the same weakness, older than this change. It is not fixed here.
- Finding: three parts could break with every test green.
  - Fix: a test runs the real command inside a turn, on real pages.
  - Evidence: `test_orions_own_command_in_a_turn_that_is_cut_off_is_still_the_answer`
- Finding: a failure in one step of the turn's end could lose the other.
  - Fix: settling has its own guard and prints `sitting=failed`.
  - Evidence: `test_a_failure_in_one_turn_end_step_leaves_the_other_alone`

## Restart required

Two services need this change: `orion-harness-governor` and `orion-durable-runs`. But a pull on the primary checkout redeploys eight, because they share the changed files: those two, `orion-hub`, `orion-cortex-exec`, `orion-cortex-orch`, `orion-sql-writer`, `orion-explorer` and `orion-docker-door`. Juniper's yes is needed. A governor restart interrupts running turns; durable ones resume. `check_ready_to_pull.py --pr 6111` says READY: a merge and a pull are all that is left.

After it: `/health` of `orion-durable-runs` says `temporal_self_chronicle.ways.clears` is `ok`, and the first `ways_turn_end` line with `kind=intention_carry` says `sitting=` something other than `not_offered`.

## Risks / concerns

- Severity: medium. Concern: Orion may pass over the line, because the promise comes first. Mitigation: `sitting=no_answer` counts it. The design's look at two weeks, about 2027-01-13, decides.
- Severity: low. Concern: two turns that start within the same moment could both carry the line. If both are cut off, that week is lost, not doubled. No two promise turns started within 2 seconds of each other in 14 days.
- Severity: low. Concern: a governor that is killed outright cannot give the question back, so that week is lost. Mitigation: it is asked again a week later.

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/6111

## Question for Orion

Is a promise turn a good moment for this? The alternatives are a turn of its own each week, or your free time. If a promise is the wrong place, say so.
