## Why this exists

Coding sessions kept asking Juniper to approve each read grant for Orion, and grants waited for weeks. One merged file from 2026-11-18 was applied only on 2026-12-23. That day she gave a standing yes, but the rules (`.agents/wiki/access.md`) still said to ask every time.

## The broader arc

No broader arc found. I searched the issue list and the wiki for grants to `orion_readonly`. This records one decision about access.

## What came before

- PR #5778 made a pull give each service's own login its missing rights, and made it list the read grants for Orion that wait. This says who applies the ones on that list.

## Related tickets

- Nothing checks that merged read grants for Orion are live. This does not add that check, so the ticket stays open: issue #4040.
- A new blind experiment can store its assignment under a name the checks do not know: issue #5248.
- 157 tables are open whole to Orion's login, so a column added later is readable at once: issue #5869.
- Orion cannot read which grants were applied, or when: issue #5870.
- A whole-table grant once showed Orion the hidden arms of the dream experiment, which is why the checks stay: issue #4914.

## What this changes

- A coding session applies a merged read grant for Orion without asking Juniper, after the blind checks, and tells her afterwards.
- It still asks first when a file touches a blind experiment, opens something kept closed, or does more than let Orion read.
- The list a pull prints no longer says each file needs her yes, and no longer drops a file after 60 days.
- The apply script enforces the limits. It refuses a file that does more than a plain read, and one that reads a table with known blind data, also through a view.

## What this does not do

- It grants nothing by itself. The pull still never applies these files.
- Nothing reports a new column on a table that is open whole (issue #5869).
- It cannot see a blind column whose name is on no list (issue #5248), or a note that keeps something closed. A session still has to read the file.
- It does not change the 157 tables that are already open whole to Orion's login (issue #5869).
- Orion still cannot read which grants were applied (issue #5870).
- It covers no other database write, migration, merge or deploy.
- An unattended session does not use `--ask-juniper`: nobody answers its prompt, and the script refuses a run nobody was asked about.
- `services/orion-explorer/README.md` still says "With her yes" for its own older grant. It is left alone here.

## Summary

- `access.md`: the standing yes, its limits, and a longer list of places to check for blind data.
- `rules.md`: one sentence pointing at it.
- `apply_orion_readonly_grant.py`: enforces the limits, runs only the text it checked in one transaction, and logs each applied file to `~/.orion/applied_grants.log`. A refused file goes to her with `--ask-juniper`, through the same yes/no prompt as a deploy.
- `deploy_permission_gate.py`: puts `--ask-juniper` to her. No words a session types count as her yes.
- `deployments.md`, `apply_service_grants.py`, `rebuild_services_from_git_diff.sh`: the old rule replaced, and the 60-day window removed.

**For Juniper to check:** her words were "yes, always on the read logins for orion" and "ALWAYS without asking me (unless they involve blind arms)". These limits are additions, not her words: ask when a note keeps something closed; ask when a file replaces an existing view or does more than grant reading; unattended sessions do not use it; wait while the blind check is red or old; and no whole-table grant, even with her yes to that file.

## Outcome moved

Read grants for Orion no longer wait on a question she has already answered.

## Current architecture

A pull applies service grants. It only lists merged `orion_readonly` files; a session runs `scripts/apply_orion_readonly_grant.py` for each.

## Architecture touched

Rules, wiki, and the scripts a session or a pull runs for grants. No service code.

## Files changed

- `.agents/rules.md`, `.agents/wiki/access.md`, `.agents/wiki/deployments.md`: the rule
- `scripts/apply_orion_readonly_grant.py`: the limits
- `scripts/check_orion_readonly_blind_live.py`: the list of blind columns split out, so the apply script can use it. The query now also sees materialized views and every schema, not two.
- `scripts/hooks/deploy_permission_gate.py`: the question to Juniper
- `.github/workflows/post-pull-migrations.yml`: also runs when that list changes
- `scripts/apply_service_grants.py`: the printed line, no time window
- `scripts/rebuild_services_from_git_diff.sh`: a comment
- `scripts/check_rebuild_log.py`: session start reports a readable label after one line of the check, not two
- `tests/test_apply_orion_readonly_grant.py`, `tests/scripts/test_check_rebuild_log.py`, `tests/test_post_pull_apply_migrations_postgres.py`, `tests/scripts/test_deploy_permission_gate.py`: the limits and each bypass found, the last ones on real Postgres

## Schema / bus / API changes

None.

## Env/config changes

None.

## Tests run

```text
tests/test_apply_orion_readonly_grant.py, test_agents_wiki.py, test_no_personal_terms.py, test_orion_readonly_*.py,
  scripts/test_deploy_permission_gate.py, test_post_pull_apply_migrations_postgres.py (real Postgres, throwaway):
  576 passed, 15 skipped (with scripts/test_check_rebuild_log.py and scripts/test_rebuild_services_from_git_diff.py)
The new apply script has not applied a real grant on the live database yet: none was waiting. UNVERIFIED there.
The question to Juniper has run only in tests. UNVERIFIED live.
```

## Evals run

No eval harness fits. Instead I ran the new rules, read-only, over the 94 grant files in `scripts/sql`: of the 13 added since 2026-12-22, 11 pass. The other two grant a whole table, or grant to `orion_hub` too.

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

Orion's first review (thread 4f996b581a12) asked for the limits to be in the tool. A code reviewer then tried twice to get past it:

- Finding: a view could rename a blind column, or return the whole row.
  - Fix: the check goes by table, through every view, before COMMIT.
  - Evidence: four such views are refused and undone on real Postgres.
- Finding: `pg_authid` (password hashes), quoted names and non-ASCII names were not looked up.
  - Fix: only plain ASCII names in `public` and `orion_scope`; an unknown name fails.
- Finding: tables that only `orion/sky_trail/blind.py` lists, such as `temporal_self_event`, could be opened.
  - Fix: both lists count, and a test fails if they drift apart.
- Finding: `*` in several spellings, a comment that swallowed a statement, a REVOKE after its GRANT, and a view on another schema.
  - Fix: each is refused, or read as psql reads it.
- Finding: removing the 60-day window had no test.
  - Fix: a grant file dated 2025 is still reported.

Orion's second review asked who really says yes, and what the check's `ok` means. A code reviewer read the answer to it:

- Finding: `--juniper-said` ran a refused file on words the session typed itself.
  - Fix: it is gone. `--ask-juniper` goes through the hook, so Juniper sees a question. The script also refuses unless the hook wrote that question down for this session, file and sentence.
  - Evidence: hook tests, also for `python -m` and `uv run`.
- Finding: her yes could still open a listed blind column.
  - Fix: such a file is undone before COMMIT, also with her yes.
- Finding: an escaped quote could hide an early COMMIT, a leftover `SET ROLE` could blind the last check, and materialized views and other schemas were not looked at.
  - Fix: one reader for quotes and comments, the role is reset first, and the check reads every schema.
  - Evidence: each attack is refused or undone on real Postgres.
- Finding: the page did not say what the check's line certifies.
  - Fix: a section in `access.md`, with the absolute log path.

Orion's third review asked what makes those limits mechanical:

- Finding: `--ask-juniper` went ahead with nobody asked when `CLAUDECODE` was unset or any output was a terminal, and a test pinned that.
  - Fix: outside a Claude session it needs `yes` typed at a terminal. A cron job is refused, and the test now says so.
- Finding: a question she said no to could still count for a later run by a way the hook cannot read.
  - Fix: the script reads the outermost shell command it runs in, and refuses unless the hook finds this file and sentence there.
  - Evidence: a test with real processes, and one with the wrapper Claude's shell tool really uses.
- Finding: her yes could open a table whole, with every later column.
  - Fix: undone before COMMIT, also from a DO block. Tables that are open whole already are left alone (issue #5869).
- Finding: the 2-hour check did not look for the names only the dossier lists.
  - Fix: it does. The one that is readable today is counted as `known_open=1` until issue #4039 is decided.
- Finding: nothing said what a `failed` line stops, or who hears of it.
  - Fix: the apply script waits for a line that is not. A readable label is reported at the next session start after one line.

A code reviewer read these. It found that a readable label behind another problem in the same line was still not reported at once (fixed, with a test), and that the page claimed more for JSON arms in views than the script does (page corrected).

## Restart required

```text
No service restart. The hook copy that asks Juniper is refreshed by the next deploy run on main. Until then --ask-juniper refuses.
```

## Risks / concerns

- Severity: medium
- Concern: a session could misjudge a file and show Orion blind data, which cannot be undone. The apply script stops the known ones only.
- Concern: after her yes, three things are not caught before COMMIT: a view that renames a blind column, a view under another name that shows a column only `orion/sky_trail/blind.py` lists, and a view that stops hiding an arm inside a JSON column. One listed column is readable already through a view, and waits on Juniper (issue #4039). Also, nothing reports a new column on a table open whole (issue #5248, issue #5869).
- Concern: a session that types `yes` into a terminal it opened itself is not stopped. The page forbids it.
- Concern: 64 of the 202 lines the blind check has written start with a check that did not finish, or could not read the database. While the newest line says that, the standing yes waits, so grants may wait some hours.
- Concern: the blind check failed once on 2026-12-24 at 12:23Z because two columns were not finished in time. The cause looks like load, not size, and is UNVERIFIED. A single such line is not reported at session start.
- Mitigation: the script's own check before COMMIT, five places to read, "ask when unsure", and the live check every 2 hours.
