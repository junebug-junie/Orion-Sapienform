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
- It does not watch for a login that disappears between deploys.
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

orion-falkordb only: compose settings and its two deploy scripts. No client changes.

## Files changed

- `services/orion-falkordb/docker-compose.yml`: the login file, and making it when absent
- `services/orion-falkordb/scripts/pre_rebuild.sh`, `post_rebuild.sh`: save, then check
- `services/orion-falkordb/tests/`: tests for all of it
- `services/orion-falkordb/README.md`, `config/falkordb/orion_explorer.acl.md`, `scripts/check_orion_explorer_graph_live.py`: what is true now

## Schema / bus / API changes

None.

## Env/config changes

No env keys. The compose file sets `REDIS_ARGS` and an `entrypoint` that ends in the image's own start script.

## Tests run

```text
python -m pytest services/orion-falkordb/tests -q
50 passed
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

Review is running.

## Restart required

A merge and `git pull` do it all. The pull restarts FalkorDB once. Loading the graphs took about 36 s on 2026-12-25, and every graph is unavailable during that time.

## Risks / concerns

- Severity: low
  - Concern: `users.acl` holds password hashes, and the nightly copy of the data folder may include it.
  - Mitigation: only root can read the file. The explorers' password is long and random.
- Severity: low
  - Concern: a login changed by hand is lost at a crash unless `ACL SAVE` is run.
  - Mitigation: written in the README and the login's page. A deploy saves it anyway.

## PR link

To follow.

🤖 Generated with [Claude Code](https://claude.com/claude-code)
