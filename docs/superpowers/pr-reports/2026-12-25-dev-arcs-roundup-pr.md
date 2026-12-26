## Why this exists

Many coding sessions run at once, and specs, pull requests, and branches pile up. Juniper can list merged PRs, list sessions, and see Orion's own projects, but nothing puts one spec, its PRs, and the sessions on those branches into one daily picture. She asked for a roundup of recent spec docs and PRs, in flight and completed, a dig Claude and Orion can use, and a card to the right of Orion's projects.

## The broader arc

The design is `docs/superpowers/specs/2026-12-25-dev-arcs-roundup-design.md`. The arc is a daily map of the coding work in play: one spec is one arc, with that spec's PRs and sessions under it, and a short status of how far along each arc is. No model writes the summary.

## What came before

- PR #5299 put Orion's own projects on a Hub card. This adds the Work in play card to the right of that card.
- PR #4192 built the read-only session map. This reads that map's snapshot and sessions list for the daily page.
- PR #3473 lets coding sessions write to Orion and join PRs to spec files. This reuses the same spec-path rule to group the daily page.
- PR #5761 made Hub's home page a row of tiles. This inserts the Work in play tile between Orion's projects and Orion's wants.

## Related tickets

No related ticket found. I searched the issue list for "work in play", "arcs roundup", and "spec docs PRs sessions daily".

## What this changes

- Hub writes one saved page per Denver day. The top names the main arcs and how far along each is. Each arc is one spec, with its PRs and sessions under it.
- Hub shows that page on a Work in play card to the right of Orion's projects.
- Claude and Orion can read the same page with `python -P -m orion.dig arcs`.
- A failed GitHub or session-map read is marked UNREAD. A session whose live state is unknown is printed as unknown.

## What this does not do

- It does not merge, comment, open, or resume sessions. The card and the dig only read.
- It does not store a session's last prompt or transcript.
- It is not live until the table exists, Orion's read grant is applied, and Hub is rebuilt. Those steps are UNVERIFIED on the running system.

## Summary

- New table `orion_dev_arc_roundup`, one row per Denver day, written by Hub at 06:00 America/Denver or on Hub start if today's row is missing.
- Grouping, gather, and plain-line render live in `orion/dev_arcs/`. Status words: `spec only`, `draft`, `open`, `partly landed`, `landed`, plus `session running`.
- Hub routes `GET /api/arcs` and `GET /api/arcs/{day}`, loopback and Tailscale only. The card re-reads the stored page every 60s and does not ask GitHub.
- `dig arcs [<day>]` reads the same row as `orion_readonly`.
- Named-column SELECT grant for Orion. The grant file is written, not applied by this PR.

## Outcome moved

Before: seeing which specs, PRs, and sessions belong together took several lists. After: one daily page, on Hub and in `dig arcs`. Live proof is UNVERIFIED until deploy.

## Current architecture

`dig history` lists merged PRs. Hub's Sessions tab lists sessions. Orion's projects card shows Orion's own work. Nothing joined a spec to its PRs and sessions, and nothing saved that join once a day.

## Architecture touched

Hub writes Postgres on a clock, as session threads do. Dig reads with `ReadOnlyPsql`. No bus channel, no schema-registry event, no cortex call, no model call.

## Files changed

- `orion/dev_arcs/`: gather GitHub and the session map, group under specs, render plain lines, SQL for the stored page.
- `services/orion-hub/scripts/arcs_roundup_loop.py`, `arcs_routes.py`, `main.py`: daily write and GET routes.
- `services/orion-hub/static/js/arcs.js`, `templates/index.html`, `hub-home.js`: the card and tile.
- `orion/dig/arcs.py`, `__main__.py`, `brief.py`: the dig command and the one-line pointer.
- `services/orion-sql-db/manual_migration_orion_dev_arc_roundup_v1.sql`: additive table.
- `scripts/sql/2026-12-25_grant_orion_readonly_orion_dev_arc_roundup.sql`: named-column SELECT for Orion.
- Tests, wiki, Hub README, abilities catalog, dig-kit CI.

## Schema / bus / API changes

- Added: table `orion_dev_arc_roundup`; `GET /api/arcs`; `GET /api/arcs/{day}`; dig command `arcs`.
- Removed: none.
- Renamed: none.
- Behavior changed: Hub home tile order is asks, chores, people, pages, projects, arcs, wants.
- Compatibility notes: a missing table makes the card say the table is not set up yet. A failed GitHub or universe read is UNREAD, never a zero.

## Env/config changes

- Added keys: `HUB_ARCS_ROUNDUP_ENABLED`, `HUB_ARCS_ROUNDUP_TZ`, `HUB_ARCS_ROUNDUP_HOUR`
- Removed keys: none
- Renamed keys: none
- `.env_example` updated: yes, `services/orion-hub/.env_example`
- local `.env` synced with `python3 scripts/sync_local_env_from_example.py --all-keys <service>`, and `--check` exits 0: `--check` exited 0. Live Hub `.env` already has the three keys.
- skipped keys requiring operator action: none

## Tests run

```text
orion/dev_arcs/tests + orion/dig/tests/test_arcs_cmd.py + test_dig.py + test_paint.py + tests/test_agents_wiki.py
  114 passed
services/orion-hub/tests/test_arcs_roundup_loop.py + test_arcs_routes.py + test_hub_home_layout.py
  23 passed
node --test static/js/arcs.test.js static/js/hub-home.test.js
  19 passed
python3 scripts/sync_local_env_from_example.py --check
  exit 0
python3 scripts/check_env_template_parity.py
  PASS
python3 scripts/check_migration_required_by.py --base origin/main
  OK
python3 scripts/check_postgres_table_writers.py --require-base
  ok
python scripts/check_settings_defaults.py orion-hub --example-drift
  OK
```

## Evals run

```text
None. The page has no model output or scored behavior to measure.
```

## Docker/build/smoke checks

```text
UNVERIFIED: Hub was not rebuilt, the table was not created on the live database, and the grant was not applied. The live card and live `dig arcs` were not run.
```

## Review findings fixed

- Finding: a failed GitHub read stored PR-shaped status such as `spec only` and `no PR yet`.
  - Fix: when GitHub is UNREAD, status is null, PR lists are empty, and the page prints `PRs UNREAD`.
  - Evidence: `test_github_unread_payload_does_not_store_pr_shaped_status`, `test_github_unread_never_prints_zero_prs`
- Finding: rollback (`HUB_ARCS_ROUNDUP_ENABLED=false`) did not tell the card the daily write was off.
  - Fix: routes return `write_enabled`; the card says the daily write is off.
  - Evidence: `arcs.test.js` ("card status says the daily write is off when write_enabled is false"), `test_get_arcs_returns_write_enabled_from_settings`
- Finding: an UNREAD card could still paint the tile as `0`.
  - Fix: the arcs tile shows `–` when the status is unread or not loaded.
  - Evidence: `hub-home.test.js`, `arcs.test.js` ("an UNREAD empty page never says 0 arcs in play or paints the tile as 0")
- Finding: a session whose live state was `unknown` was stored and printed as `ended`.
  - Fix: grouping keeps `running_unknown`; the page and the card print `unknown`.
  - Evidence: `test_unknown_live_state_is_kept_and_is_not_session_running`, `test_unknown_session_is_not_printed_as_ended`, `arcs.test.js`

## Restart required

```bash
# after merge, from the primary main checkout, with Juniper's yes
# the pull applies the additive table, then rebuilds orion-hub; Hub is down for the rebuild, about a minute
ORION_DEPLOY_ASK="rebuild orion-hub for the daily work-in-play page" scripts/rebuild_services_from_git_diff.sh
# after the table is live, apply Orion's read grant (standing yes for a merged read grant):
python3 scripts/apply_orion_readonly_grant.py scripts/sql/2026-12-25_grant_orion_readonly_orion_dev_arc_roundup.sql
```

## Risks / concerns

- Severity: medium
- Concern: the live page, card, and `dig arcs` are UNVERIFIED. Until the table and grant are live, the card says the table is not set up, and `dig arcs` cannot read.
- Mitigation: the pull applies the additive migration; the grant is applied after merge; then Hub is rebuilt with Juniper's yes.

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/5981
