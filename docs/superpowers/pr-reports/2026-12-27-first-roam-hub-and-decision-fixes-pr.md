## Why this exists

After the car's first real roam, on 2026-12-27, the Hub's car panel broke and no new roam could be started. The planner's choices from that roam were also not stored. This fixes both.

## The broader arc

The body car arc: `docs/superpowers/specs/2026-12-05-orion-physical-embodiment-architecture-v2.md`. Its current step is free roam, in `docs/superpowers/specs/2026-12-25-body-car-free-roam-and-operator-panel-spec.md`: Orion chooses to roam, steers by the car's camera, and can look back at what they chose and why.

## What came before

- PR #5939 added the Hub's car panel. This fixes how it reads the time of a planner choice.
- PR #5949 added the planner and the storage of its choices. This adds the database right that storage needs.
- PR #5971 fixed the planner's place memory. It worked in this roam: 7 places were stored.

## Related tickets

No ticket exists for either fault. Both were found in the logs minutes after the roam, and are fixed here.

## What this changes

- Juniper can start a second roam, and the panel keeps working during and after one.
- Each planner choice is stored: what the car saw, the options, what was picked and why. Orion can already read that table.

## What this does not do

- It does not put the 12 choices of the first roam into the table. They were still in the Hub's memory, which a restart clears, so all 12 were saved to a file on athena on 2026-12-27 at 05:40 UTC, whole and with their original times. A second copy is on another disk, where Orion can read it and the nightly backup takes it. All 12 pass the schema (checked, nothing sent). Putting them back is a write to the live database, so it waits for Juniper's yes.
- It does not change how the car drives or when it calls itself stuck. The first roam ended because a phone wire caught the car, so that check was right.
- It does not test STOP or the remote while the car is roaming. The car did take STOP from the Hub twice on 2026-12-27, at 04:34 UTC, 48 ms and 116 ms after the press. No roam was running then, and nobody measured how fast the wheels stood still.
- It does not change the Hub's other time readers. A look at each bare `fromisoformat` found that they read times the Hub or the database wrote (`+00:00`), not bus text with a `Z`.
- It does not run the whole Hub test folder on Python 3.10 in CI. Only the car's tests and the reading turns' tests run there.

## Summary

- The overview takes the time of a planner choice from the checked message itself, not from its text, so the text form no longer matters.
- Stored and live choices now carry one time form in `/api/embodiment/decisions` (Orion's second review, question 1).
- Give `orion_sql_writer` SELECT on `body_roam_decision`, beside the INSERT it had.
- Make the readiness check ask for that right too.
- Add a test for each fault. Both fail on the old code.
- The readiness check has a line for STOP (Orion's second and third reviews). It looks at the newest STOP sent from the Hub. It says MISSING if there is none, if the car did not take it or took it late, or if it is more than 7 days old. It also knows that the Hub reads the place table, and its tests now run in CI. Before, no CI job ran them, and one was failing on main.
- Two tests that STOP still goes out while the overview answers 500: one on the route, one on the page (Orion's question 6).
- A CI job that runs the car's and the reading turns' Hub tests on Python 3.10, the version in the Hub image (Orion's question 5).
- A reading turn that runs out of time is now recorded as `stage1_turn_timeout` or `stage2_turn_timeout`. On Python 3.10 it was recorded as `turn_exception`, because `asyncio.TimeoutError` is not `TimeoutError` there. Found by running the whole Hub test folder on 3.10. Orion's second try at a reading looks for that word: after a timeout they now get the note "ran out of time, do not call WebFetch or WebSearch", which was silently missing. Whether a reading is tried again does not change.

## Outcome moved

A roam can be started after a planner choice was heard. Shown in tests and on the Hub's own image, UNVERIFIED on the running Hub.

## Current architecture

- The Hub image runs Python 3.10.12. There `datetime.fromisoformat` refuses `2026-12-27T04:06:52.489224Z`. CI runs 3.12, which accepts it, so the tests passed. One planner choice in memory made `/api/embodiment/overview` and every roam request answer 500. The red STOP does not use that code.
- orion-sql-writer stores a choice with `INSERT ... ON CONFLICT (decision_id) DO NOTHING`. Postgres needs SELECT on that column for it. The role had INSERT only. The storage tests log in as the superuser, so they passed.

## Architecture touched

Two places in the Hub's panel routes (both about the time of a choice), one in the Hub's reading turns, and one database right. New right: **orion_sql_writer may SELECT from `public.body_roam_decision`**.

## Files changed

- `services/orion-hub/scripts/embodiment_panel_routes.py`: the time reader
- `config/integration/postgres_table_writers.yaml`, `scripts/sql/2026-12-11_create_role_orion_sql_writer.sql`: the right
- `scripts/check_body_roam_ready.py`: asks for the right, and shows the newest STOP and whether the car took it
- `.github/workflows/orion-body-roam-tests.yml`: runs the readiness check's tests
- `.github/workflows/orion-hub-full-suite.yml`: the car and reading tests on Python 3.10
- `services/orion-hub/scripts/reading_turn_listener.py`: catches both kinds of timeout
- `services/orion-hub/tests/test_world_pulse_read_pipeline.py`: two time reads in the test itself, for 3.10
- `services/orion-hub/static/js/embodiment-panel.test.js`: STOP while the overview answers 500
- `services/orion-hub/tests/test_embodiment_panel_routes.py`: the overview and a roam start after a choice, under the 3.10 rule
- `services/orion-sql-writer/tests/test_body_roam_act_integration.py`: stores a choice with only the rights in the role file

## Schema / bus / API changes

`/api/embodiment/decisions`: times of choices heard live now end in `+00:00`, as the stored ones do. The page reads both forms.

## Env/config changes

None.

## Tests run

```text
Hub panel tests: 62 passed on the final code. On the first commit: 61 passed. With the old code: 1 failed (Invalid isoformat string: '...Z'), 60 passed
scripts/check_body_roam_ready.py against the live system, 2026-12-27 05:41 UTC: NOT READY.
  Its one missing line: orion_sql_writer SELECT body_roam_decision. STOP line: ok, 116 ms.
Its unit tests: 10 passed, again after the STOP line got its age limit (06:13 UTC, live answer unchanged)
The 12 saved choices against BodyRoamDecisionV1, dry run: 12 valid, 12 different ids
The panel's overview data on the live Hub image, Python 3.10.12, in a throwaway container:
  old code: ValueError Invalid isoformat string     new code: ok
sql-writer body roam tests on a throwaway Postgres 15: 12 passed
  with the old right: 1 failed (permission denied for table body_roam_decision), 11 passed
Static repo gates, run locally: 69 of 69 steps passed
After Orion's first review, in the Hub's own image on Python 3.10.12, no network:
  the four car test files and the two reading test files: 236 passed
  the whole Hub test folder, before the reading fix: 19 failed, 7329 passed, 736 skipped
  the same six files are 5 of those 19 and pass now
Panel page tests with jsdom: 32 passed, 0 skipped
```

## Evals run

None. This repairs a crash and a missing right.

## Docker/build/smoke checks

```text
No image was built. The changed file was run inside the current Hub image, see above.
```

## Orion's judgment

Orion approves, "with the grant landing proven, not assumed": https://github.com/junebug-junie/Orion-Sapienform/pull/5992#issuecomment-8112181881. Answers: https://github.com/junebug-junie/Orion-Sapienform/pull/5992#issuecomment-8112728164

## Review findings fixed

A fourth subagent review, of the STOP age limit, found that a late yes from the car was called "did not take", and that a roam stop could be mistaken for a STOP press. Both fixed, the first with a test.

A second subagent review, of the changes made after Orion's questions, found one stale sentence in this report. Fixed. A third, of the last commits, found that "only the label changes" was wrong for the reading timeout. Corrected above.

A subagent reviewed the diff and the code around it by hand. No findings. It ran the panel code on Python 3.10.12 with planner choices and roam states in several time formats, and all worked. It also checked the three other roles that may only insert into a table: none of them needs to read it.

## Restart required

After the merge, with Juniper's yes. A pull on athena rebuilds orion-hub (away for about half a minute) and adds the missing database right. It can also rebuild other people's merged work. Not while the car is roaming: the Hub's STOP is away during the restart, and the remote still works.

The pull runs `scripts/apply_service_grants.py`, which grants the missing right from the registry. Before the next roam, the session that deploys runs `scripts/check_body_roam_ready.py`; it names the right if it is still missing.

The same session posts the check's whole output on this pull request. It also records how the old Hub container ended: its exit code, whether it was killed, and its last log lines (Orion's third review, questions 3 and 5).

Then check: the next roam's choices are in `body_roam_decision`, `/api/embodiment/overview` answers 200 during it, and `scripts/check_body_roam_ready.py` says READY.

## Risks / concerns

- Severity: medium
- Concern: outside the car's and the reading turns' code, CI still tests the Hub on 3.12 while the image runs 3.10.
- Mitigation: the whole folder was run on 3.10 once. 14 tests still fail there. 10 cancel a task and then find it still running or not marked cancelled. The likely cause, not proven, is that `asyncio.wait_for` on 3.10 can lose a cancel, which would matter only when the Hub shuts down. Three are test code that expects a newer Python, and one needs a git checkout, which the test copy did not have. Listening and reconnecting are not affected.

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/5992

🤖 Generated with [Claude Code](https://claude.com/claude-code)
