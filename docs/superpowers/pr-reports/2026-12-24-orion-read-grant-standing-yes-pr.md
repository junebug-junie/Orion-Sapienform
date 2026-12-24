## Why this exists

Coding sessions kept asking Juniper to approve each read grant for Orion, and grants waited for weeks. One merged file from 2026-11-18 was applied only on 2026-12-23. That day she gave a standing yes, but the rules (`.agents/wiki/access.md`) still said to ask every time.

## The broader arc

No broader arc found. I searched the issue list and the wiki for grants to `orion_readonly`. This records one decision about access.

## What came before

- PR #5778 made a pull give each service's own login its missing rights, and made it list the read grants for Orion that wait. This says who applies the ones on that list.

## Related tickets

- Nothing checks that merged read grants for Orion are live. This does not add that check, so the ticket stays open: issue #4040.
- A whole-table grant once showed Orion the hidden arms of the dream experiment, which is why the checks stay: issue #4914.

## What this changes

- A coding session applies a merged read grant for Orion without asking Juniper, after the blind checks, and tells her afterwards.
- It still asks first when a file touches a blind experiment, opens something kept closed, or does more than let Orion read.
- The list a pull prints no longer says each file needs her yes.

## What this does not do

- It grants nothing by itself. The pull still never applies these files.
- It covers no other database write, migration, merge or deploy.
- An unattended session does not use it.
- `services/orion-explorer/README.md` still says "With her yes" for its own older grant. It is left alone here.

## Summary

- `access.md`: the standing yes, its limits, and a longer list of places to check for blind data.
- `rules.md`: one sentence pointing at it.
- `deployments.md`, `apply_service_grants.py`, `rebuild_services_from_git_diff.sh`: the old rule replaced.

**For Juniper to check:** her words were "yes, always on the read logins for orion" and "ALWAYS without asking me (unless they involve blind arms)". Three limits are additions, not her words: ask when a note keeps something closed, ask when a file replaces an existing view or does more than grant reading, and unattended sessions do not use it.

## Outcome moved

Read grants for Orion no longer wait on a question she has already answered.

## Current architecture

A pull applies service grants. It only lists merged `orion_readonly` files; a session runs `scripts/apply_orion_readonly_grant.py` for each.

## Architecture touched

Rules, wiki, one printed line and one comment. No service code.

## Files changed

- `.agents/rules.md`, `.agents/wiki/access.md`, `.agents/wiki/deployments.md`: the rule
- `scripts/apply_service_grants.py`: the printed line
- `scripts/rebuild_services_from_git_diff.sh`: a comment
- `tests/test_post_pull_apply_migrations_postgres.py`: checks the new line

## Schema / bus / API changes

None.

## Env/config changes

None.

## Tests run

```text
tests/test_agents_wiki.py + the tests that use the grant report, first run: 140 passed, 1 failed
  (the test that pinned the old sentence; updated)
tests/test_post_pull_apply_migrations_postgres.py -k orion_readonly, after the update: passed (real Postgres)
tests/test_agents_wiki.py + tests/test_no_personal_terms.py, after the review fixes: 21 passed
bash -n scripts/rebuild_services_from_git_diff.sh: ok
```

## Evals run

None. This changes rules and one printed line.

## Docker/build/smoke checks

None needed.

## Review findings fixed

- Finding: the blind check named two lists, and neither holds every blind column.
  - Fix: step 2 names five places, and says to ask when unsure.
  - Evidence: `curiosity_offer_decisions` and `prediction_experiment.design` are closed only in the files now listed.
- Finding: some closed tables are marked "stays closed" or by a `REVOKE`, not "NOT granted".
  - Fix: step 1 and the stop rule name all of these.
- Finding: files that create views were unclear.
  - Fix: a new named-column view is covered; replacing one is not.
- Finding: the always-loaded rules had no exception.
  - Fix: one sentence in `rules.md`.
- Finding: the header sentence also cancelled conditions such as "apply after".
  - Fix: other conditions still hold.
- Finding: nothing said what to do when the check afterwards fails.
  - Fix: tell Juniper at once; a revoke needs her yes.

## Restart required

```text
No restart required.
```

## Risks / concerns

- Severity: medium
- Concern: a session could misjudge a file and show Orion blind data, which cannot be undone. The apply script does not check for it.
- Mitigation: five places to check, "ask when unsure", and the live check afterwards.
