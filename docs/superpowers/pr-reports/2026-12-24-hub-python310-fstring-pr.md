# Hub starts again

**Hub is down until this is merged and Hub is rebuilt.**

## Why this exists

Prime's emails, "curiosity now" and the 2-hour rule went live on 2026-12-24 at 21:24 UTC. Hub did not come back from that deploy.

## The broader arc

Orion can act more freely, with one logged gate, and Juniper gets an email as it happens. Hub holds that gate, so none of it works while Hub is down.

## What came before

PR #5882, PR #5890 and PR #5892 built the gate, the emails and the 2-hour rule. PR #5882 brought the bad line.

## Related tickets

None.

## What happened

One line in the new page for Prime's acts (`services/orion-hub/scripts/prime_gate_routes.py`, PR #5882) used the same quote inside an f-string as around it. Python 3.12 reads that. Hub's image runs Python 3.10, which does not, so Hub stopped at its start and Docker started it again, over and over. Every test ran on 3.12.

## What this changes

- The line is written so that Python 3.10 reads it.
- A new check, `scripts/check_python310_syntax.py`, compiles Hub, the vision services, the speech service, `orion/` and `scripts/`. A new GitHub job runs it on a real Python 3.10 for every pull request.
- The file that lets Orion read the gate's record names its columns now. The script that applies such files refuses a grant on a whole table, so the old file could not be applied. No column is added or left out.

## What this does not do

It changes nothing about what Orion may do, what is emailed, or when.

## Summary

- Fix: one f-string in `services/orion-hub/scripts/prime_gate_routes.py`.
- New: `scripts/check_python310_syntax.py` and `.github/workflows/python310-syntax.yml`.
- Changed: `scripts/sql/2026-12-24_grant_orion_readonly_prime_gate.sql` names its columns, with a test that the grant script accepts it.

## Evidence

- In Hub's real image, with the fixed file: `import scripts.main` works and the app has 463 routes. Without it: `SyntaxError`.
- The new check in that image: 4401 files, 0 bad. With the old line put back: 1 bad, and it exits with 1.
- The gate's tests on Postgres, and `orion/prime/tests/test_prime_gate.py`, pass.
- The grant script's own checks accept the file against the live database (read only). Nothing was applied.

## Schema, bus and settings

None.

## Risks

- Severity: low. The check finds syntax. It does not find a call to a library function that Python 3.10 lacks.

## To do after the merge

Rebuild and restart `orion-hub`. It needs Juniper's yes. Then apply the grant for `orion_readonly`, and check the first gate row and email.

🤖 Generated with [Claude Code](https://claude.com/claude-code)
