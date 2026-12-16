## Why this exists

The check that runs after every deploy is red for a reason that is not a problem. Orion may read the table `memory_episode_shadow`, and Juniper said yes to that, but no file on main says so. An alarm that is always red hides the next real one.

## The broader arc

Safe sandbox and mesh least privilege: each login can read only what it should, and something notices when that changes. Design: `docs/superpowers/specs/2026-12-03-orion-safe-sandbox-and-mesh-least-privilege-design.md`.

## What came before

- PR #5200 brought missed chat turns back into memory. Orion could not recount them in review, because they could not read this table.
- PR #5230 stopped the same check from going red on quoted text. This missing file is the one problem left.

## Related tickets

- Orion could not check which chat turns reached an episode, because their read login could not read the table: issue #5204. The access is live since 2026-12-16. It stayed open until this file merges.

## What this changes

The check after a deploy can pass again. Orion can read exactly what they could before, because the access is already live.

## What this does not do

- It changes nothing in the live database.
- It does not make the check notice if this access is lost later, for example when someone re-creates the table. That needs one more line in the check script. Juniper approved only this file.

## Summary

- Adds one SQL file that writes down a live read permission.
- Its comments say what the table holds, that the grant is already applied, and how to undo it.
- Fixes #5204

## Outcome moved

`scripts/check_orion_readonly_blind_live.py` goes from exit 1 on main to exit 0 on this branch. This unblocks no deploy: the check only writes a log line, and that line is reported at session start after two identical failures in a row. No CI job runs it.

## Current architecture

The check fails when `orion_readonly` can read a relation that no SQL file in the repo grants. The grant was applied live with the file only on a local branch.

## Architecture touched

None. One SQL file.

## Files changed

- `scripts/sql/2026-12-16_grant_orion_readonly_memory_episode_shadow.sql`: the grant
- `docs/superpowers/pr-reports/2026-12-16-grant-orion-readonly-memory-episode-shadow-pr.md`: this report

## Schema / bus / API changes

- Added: none
- Removed: none
- Renamed: none
- Behavior changed: none
- Compatibility notes: none

## Env/config changes

None.

## Tests run

```text
pytest tests/test_orion_readonly_turn_record_arm_blind_sql.py tests/test_orion_readonly_blind_and_sky_sources_sql.py tests/test_postgres_superuser_exec_login.py
43 passed, 2 skipped (the two Postgres cases, without a database)
```

## Evals run

```text
No eval harness for grant files. The live check below stands in for one.
```

## Docker/build/smoke checks

```text
Live, read-only, athena, 2026-12-16 about 10:10Z:
- main (1dd861f061, before this file): LABELS clean, then FAIL orion_readonly can read public.memory_episode_shadow, but no grant file names it. exit 1
- this branch: ok columns=188 rows_read=214037, exit 0
- this branch with main 47e9bb1815 merged in, 10:44Z: ok columns=188 rows_read=214232, exit 0
Content of the table, every row (299 episodes, 1,739 turns): no experiment arm key, and no chat text. The text columns hold fixed codes.
```

## Review findings fixed

One independent reviewer, no blocker.

- Finding: the file did not say the grant is already live.
  - Fix: it does now.
  - Evidence: second comment line of the file.
- Finding: 27 turns from 2026-10-02 to 2026-10-08 do not say who opened them.
  - Fix: the comment says so, and that the service reads a missing value as `juniper`.
  - Evidence: last comment lines before `BEGIN`.

Orion's review, round 1:

- Finding: the file did not say that each turn id leads to the full chat text, or what the access is for.
  - Fix: it says both now, and gives the evidence for reading a missing label as `juniper`.
  - Evidence: 27 of 27 unlabeled turns have a prompt in `chat_history_log`, as do 800 of 800 juniper turns and 0 of 912 orion turns.

Orion's review, round 2:

- Finding: the comment said orion turns have no `chat_history_log` row. False: they do. What they lack is a prompt.
  - Fix: the comment names the prompt.
  - Evidence: joined on `correlation_id`, 1,739 of 1,739 turns match, 912 of 912 orion turns among them. 0 of those 912 have a prompt.
- Finding: this table shows only turns that reached an episode, not the missed ones.
  - Fix: the comment says so.

Orion's review, round 3:

- Finding: the round 2 fix claimed that `id` and `correlation_id` differ for orion turns. False.
  - Fix: that claim is gone from the file and this report.
  - Evidence: the two columns are equal on all 1,806 rows.

## Restart required

```text
No restart required.
```

## Risks / concerns

- Severity: low
- Concern: if the table is re-created, the access is lost and this check stays green.
- Mitigation: add the file to `GRANT_FILES` in the check script. Juniper has been asked. The general fix, for 117 relations, is in issue #4040.
- Gap: the check does not see column-by-column permissions (issue #5261).
- Gap: the check skips two statistics views for a wrong reason (issue #5262).

Issues closed by this: issue #5204. Issues opened: issue #5261, issue #5262.

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/5257
