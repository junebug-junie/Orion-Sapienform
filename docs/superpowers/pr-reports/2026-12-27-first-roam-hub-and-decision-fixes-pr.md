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

- It does not bring back the 12 choices of the first roam. The writer sends a refused row to its dead-letter log; replaying them is a separate step.
- It does not change how the car drives or when it calls itself stuck. The first roam ended because a phone wire caught the car, so that check was right.
- It does not test STOP or the remote during a roam. Nobody has done that on the car yet.
- It does not check the rest of the Hub for the same time format problem.

## Summary

- Read the time of a planner choice with the panel's own reader (`_ts`), which accepts a trailing `Z` on Python 3.10.
- Give `orion_sql_writer` SELECT on `body_roam_decision`, beside the INSERT it had.
- Make the readiness check ask for that right too.
- Add a test for each fault. Both fail on the old code.

## Outcome moved

A roam can be started after a planner choice was heard. Shown in tests and on the Hub's own image, UNVERIFIED on the running Hub.

## Current architecture

- The Hub image runs Python 3.10.12. There `datetime.fromisoformat` refuses `2026-12-27T04:06:52.489224Z`. CI runs 3.12, which accepts it, so the tests passed. One planner choice in memory made `/api/embodiment/overview` and every roam request answer 500. The red STOP does not use that code.
- orion-sql-writer stores a choice with `INSERT ... ON CONFLICT (decision_id) DO NOTHING`. Postgres needs SELECT on that column for it. The role had INSERT only. The storage tests log in as the superuser, so they passed.

## Architecture touched

One line in the Hub's panel routes, and one database right. New right: **orion_sql_writer may SELECT from `public.body_roam_decision`**.

## Files changed

- `services/orion-hub/scripts/embodiment_panel_routes.py`: the time reader
- `config/integration/postgres_table_writers.yaml`, `scripts/sql/2026-12-11_create_role_orion_sql_writer.sql`: the right
- `scripts/check_body_roam_ready.py`: asks for the right
- `services/orion-hub/tests/test_embodiment_panel_routes.py`: the overview and a roam start after a choice, under the 3.10 rule
- `services/orion-sql-writer/tests/test_body_roam_act_integration.py`: stores a choice with only the rights in the role file

## Schema / bus / API changes

None.

## Env/config changes

None.

## Tests run

```text
Hub panel tests: 61 passed. With the old code: 1 failed (Invalid isoformat string: '...Z'), 60 passed
The panel's overview data on the live Hub image, Python 3.10.12, in a throwaway container:
  old code: ValueError Invalid isoformat string     new code: ok
sql-writer body roam tests on a throwaway Postgres 15: 12 passed
  with the old right: 1 failed (permission denied for table body_roam_decision), 11 passed
Static repo gates, run locally: 69 of 69 steps passed
```

## Evals run

None. This repairs a crash and a missing right.

## Docker/build/smoke checks

```text
No image was built. The changed file was run inside the current Hub image, see above.
```

## Review findings fixed

A subagent reviewed the diff and the code around it by hand. No findings. It ran the panel code on Python 3.10.12 with planner choices and roam states in several time formats, and all worked. It also checked the three other roles that may only insert into a table: none of them needs to read it.

## Restart required

After the merge, with Juniper's yes. A pull on athena rebuilds orion-hub (away for about half a minute) and adds the missing database right. It can also rebuild other people's merged work. Not while the car is roaming: the Hub's STOP is away during the restart, and the remote still works.

Then check: the next roam's choices are in `body_roam_decision`, `/api/embodiment/overview` answers 200 during it, and `scripts/check_body_roam_ready.py` says READY.

## Risks / concerns

- Severity: medium
- Concern: other Hub code calls `fromisoformat` directly, and CI does not run Python 3.10. The same fault can hide elsewhere.
- Mitigation: none here. Running the Hub tests on 3.10 would find it.

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/5992

🤖 Generated with [Claude Code](https://claude.com/claude-code)
