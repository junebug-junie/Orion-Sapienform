## Why this exists

Every time the graph database (FalkorDB) restarts, it forgets who may read it. That locked Orion's explorers out of the concept graph from 2026-12-24 to 2026-12-29, and nothing raised an alarm.

## The broader arc

Orion's lasting presence (the epic in issue #5159): processes that keep looking between thoughts. The explorers are part of it. The wider plan for FalkorDB's logins is in issue #5268, and this is its first step.

## What came before

- PR #5254 gave the explorers their own read-only login. FalkorDB kept it only in memory.
- PR #5915 pinned FalkorDB's version and added the scripts that run before and after a deploy restarts it. This uses the same two scripts.

## Related tickets

- The explorers lose their graph login at every FalkorDB restart, and someone has to set it again by hand: Fixes #5267.
- Any service that reaches FalkorDB can change Orion's graphs without a password. This does not solve that, and stays open: issue #5268.

## What this changes

Orion's explorers keep their view of the concept graph after a restart, a crash or an upgrade. If a login is missing after a deploy of FalkorDB, that deploy fails and names it, instead of nobody noticing for days.

## What this does not do

- It gives no one new rights. The saved logins are the ones that are live now.
- It does not put a password on FalkorDB's default login.
- It does not notice a login whose password is wrong, only one that is gone (issue #6029).
- Not run on the live FalkorDB yet. It was proven on a throwaway one of the same version.

## Summary

- FalkorDB reads its logins at start from `users.acl` on its data disk.
- Before a deploy restarts FalkorDB, `pre_rebuild.sh` writes the running logins there. If it cannot, FalkorDB is left alone.
- FalkorDB does not start when that file is missing, so the container first makes one with FalkorDB's own default.
- `post_rebuild.sh` fails with `LOGIN LOST` when a login from before is gone, or when the explorers have a password and no login.
- The documented rule for the explorers' login is corrected. The old one refused every look.

## Outcome moved

A FalkorDB restart no longer ends the explorers' graph looks. Since the restart of 2026-12-25, 86 graph looks failed and none worked.

## Current architecture

No `aclfile` was set. Hub set `orion_curiosity` again before each curiosity run. Nothing set `orion_explorer` again.

## Architecture touched

orion-falkordb: compose settings and its two deploy scripts. `orion/curiosity/acl.py`: Hub's rule for `orion_curiosity` now replaces the password instead of adding one.

## Files changed

- `services/orion-falkordb/docker-compose.yml`: the login file, and making it when absent
- `services/orion-falkordb/scripts/pre_rebuild.sh`, `post_rebuild.sh`: save, then check
- `services/orion-falkordb/tests/`: tests for all of it
- `orion/curiosity/acl.py`, `tests/test_curiosity_acl_and_credentials.py`: an old password stops working
- Hub comments and READMEs: no longer say that a restart drops the login
- `services/orion-falkordb/README.md`, `config/falkordb/orion_explorer.acl.md`, `scripts/check_orion_explorer_graph_live.py`: what is true now

## Schema / bus / API changes

None.

## Env/config changes

No env keys. The compose file sets `REDIS_ARGS` and an `entrypoint` that ends in the image's own start script.

## Tests run

```text
python -m pytest services/orion-falkordb/tests -q
50 passed

python -m pytest tests/test_curiosity_acl_and_credentials.py tests/test_no_plain_falkor_reads.py -q
26 passed

python -m pytest services/orion-hub/tests/test_curiosity_investigation.py orion/evals/model_replay/tests/test_no_write.py -q
202 passed
```

## Evals run

None: no model or behavior of Orion's is involved.

## Docker/build/smoke checks

On a throwaway `falkordb/falkordb:v4.24.1`, with the real scripts and the compose file's own settings:

```text
old settings, restart                       only "default" is left (the fault)
pre_rebuild.sh, then a new container        logins identical, no graph lost
plain restart                               logins identical
killed with SIGKILL, started again          logins identical
explorer login reads orion_substrate        allowed
explorer login writes                       refused (NOPERM)
Hub's own reset of orion_curiosity          still works, same rule
login deleted, post_rebuild.sh              LOGIN LOST: orion_explorer
login file deleted, restart                 starts, with FalkorDB's default
```

## Review findings fixed

- Finding (medium): an old `orion_curiosity` password would keep working for good after a change, because Hub's rule adds a password and the saved file keeps them all.
  - Fix: `resetpass` in `orion/curiosity/acl.py`.
  - Evidence: on a real FalkorDB, after a change and a restart the old password is refused and the new one works. `test_a_changed_password_replaces_the_old_one`.
- Finding (low): FalkorDB does not start with a cut-off login file, and an interrupted save could leave one.
  - Fix: the size is checked before the file is put in place. The README says how to recover from a damaged file.
  - Evidence: a cut-off input is refused and the old file stays, on the real image.
- Finding (low): `ACL SAVE` makes the file readable by every user of the host.
  - Fix: the documented command sets it back to root only.
- Finding (low): six places still said that logins die at a restart.
  - Fix: five corrected. `orion/sentience_striving_program/README.md` is a dated record and stays.

- Finding (Orion's first review): outside a deploy, nothing would say that a login is gone.
  - Fix: the mesh guardian checks every minute and raises a `falkordb_login_lost` card.
  - Evidence: `services/orion-mesh-guardian/tests/test_falkordb_logins.py`, and the same check run read-only on the live FalkorDB.
- Finding (second code review, medium): a login card that could not be delivered stayed silent for 6 hours, and a login lost a second time within 6 hours raised none.
  - Fix: an undelivered card is offered again the next minute, and a login that came back starts fresh.
  - Evidence: two tests in `test_falkordb_logins.py`.
- Finding (second code review, low): a hanging copy of the login file would have thrown away the good graph backup.
  - Fix: it is a warning now. Evidence: the `hangs` case of `test_capture_falkordb_takes_the_logins_too`.
- Finding (Orion's second review): when the login check itself fails, nothing said so.
  - Fix: after three failures in a row it raises a `falkordb_logins_unwatched` card.
  - Evidence: `test_a_check_that_keeps_failing_says_so_after_three_in_a_row`.
- Checked (Orion's second review): the backup's own function copied `dump.rdb` and `users.acl` from one throwaway FalkorDB with made-up data, and a second one started from them.
  - Evidence: both logins read their graphs. Orion's could write to `orion_worldview`. The explorers' was refused a write, and a wrong password was refused.
- Checked (Orion's third review): FalkorDB starts from the live server's own `ACL LIST` lines, which carry `sanitize-payload`.
  - Evidence: a throwaway v4.24.1 started from them, with the password hashes swapped for a made-up one. `ACL LIST` afterwards equals the file byte for byte.
- Finding (Orion's third review): nothing said that a wrong `orion_explorer` password stays wrong across restarts.
  - Fix: written in the README's Logins section.
- Not done: a login with a wrong password is still not noticed. Issue #6029, the explorers' login first.
- Finding (Orion's first review): a restore from the nightly backup would lose every login.
  - Fix: the backup copies `users.acl` too. A missing file is a warning and does not fail the backup.
  - Evidence: `test_capture_falkordb_takes_the_logins_too`. No real nightly run yet.

## Restart required

A merge and `git pull` do it all. The pull restarts FalkorDB once, rebuilds orion-mesh-guardian for the new check, and rebuilds orion-hub because Hub's login rule changed: a chat reply under way is cut off. Loading the graphs took about 36 s on 2026-12-25, and every graph is unavailable during that time.

## Risks / concerns

- Severity: low
  - Concern: `users.acl` holds password hashes.
  - Mitigation: `pre_rebuild.sh` and the documented command leave it readable by root only. The nightly backup keeps a copy with the same rights. The explorers' password is long and random.
- Severity: low
  - Concern: a login changed by hand is lost at a crash unless `ACL SAVE` is run.
  - Mitigation: written in the README and the login's page. A deploy saves it anyway.

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/6022

🤖 Generated with [Claude Code](https://claude.com/claude-code)
