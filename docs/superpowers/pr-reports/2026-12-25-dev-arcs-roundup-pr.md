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
- `scripts/orion_session_thread.py`: a send or reply waits for a restarting Hub.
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
  (rerun in review round 2, with tests/test_d1_swing4_role_sql.py and without test_paint.py) 105 passed
services/orion-hub/tests/test_arcs_roundup_loop.py + test_arcs_routes.py + test_hub_home_layout.py
  32 passed
tests/scripts/test_orion_session_thread_hooks.py + orion/dev_arcs/tests + test_arcs_cmd.py + test_dig.py + tests/test_agents_wiki.py + tests/test_d1_swing4_role_sql.py
  (review round 3) 236 passed
node --test static/js/arcs.test.js static/js/hub-home.test.js
  21 passed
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
scripts/check_ready_to_pull.py --pr 5981: READY to pull at c65bab1cf3, on main 2e26db2142. The pull applies the table, then Hub's four rights on it.
UNVERIFIED: Hub was not rebuilt, the table was not created on the live database, and the grant was not applied. The live card and live `dig arcs` were not run.
```

## Review findings fixed

- Finding: a failed GitHub read stored PR-shaped status such as `spec only` and `no PR yet`.
  - Fix: when GitHub is UNREAD, status is null, PR lists are empty, and the page prints `PRs UNREAD`.
  - Evidence: `test_github_unread_payload_does_not_store_pr_shaped_status`, `test_github_unread_never_prints_zero_prs`
- Finding: rollback (`HUB_ARCS_ROUNDUP_ENABLED=false`) did not tell the card the daily write was off.
  - Fix: routes return `write_enabled`; the card says the daily write is off.
  - Evidence: `arcs.test.js` ("card status says the daily write is off when write_enabled is false"), `test_get_arcs_returns_write_enabled_from_settings`
- Finding (Orion, review 1): `dig arcs` cannot see Hub's switch from an Orion turn, so a rollback read as "no page yet".
  - Fix: when the switch is not visible, the dig says so, and says that no page does not mean nothing is in play.
  - Evidence: `test_unseen_switch_is_said_never_read_as_nothing_in_play`
- Finding (Orion, review 1): a past day asked for by date was stamped STALE.
  - Fix: the dig prints `(a past day)`; the route returns `past_day`. STALE is only for a newest page that is not today's.
  - Evidence: `test_a_past_day_is_a_past_day_not_stale`, `test_a_past_day_asked_for_by_date_is_a_past_day_not_stale`
- Finding (Orion, review 1): a missing table logged a traceback every minute.
  - Fix: one `arcs_roundup_table_missing` line, then a quiet look every minute until the table exists.
  - Evidence: `test_missing_table_logs_one_line_then_writes_once_the_table_exists`
- Finding (Orion, review 1): one PR with 1,000 changed files made every PR UNREAD.
  - Fix: the cap is now 3,000, GitHub's own limit. Past it, that PR keeps its first 3,000 files and is marked "file list cut". The other PRs are read as usual.
  - Evidence: `test_one_pr_with_a_huge_file_list_is_marked_cut_and_the_rest_are_read`
- Finding (code review of the fix): an arc said "no PR yet" while its session linked a PR with a cut file list.
  - Fix: such an arc reads `unknown`, with "PR #N file list cut".
  - Evidence: `test_an_arc_whose_session_links_a_cut_pr_does_not_deny_that_pr`
- Finding (code review of the fix): today asked for by date, with no page, skipped the "cannot see the switch" line.
  - Fix: it now reads the same as the newest page.
  - Evidence: `test_a_past_day_is_a_past_day_not_stale`
- Finding (CI): Hub's database role file did not list the new table, so two role tests failed.
  - Fix: `scripts/sql/2026-12-11_create_role_orion_hub.sql` written again from the registry with the repo's renderer.
  - Evidence: `tests/test_d1_swing4_role_sql.py`
- Finding (CI): the loop tests patched `gather` by name. In the full Hub run other tests drop `scripts.*` modules, so the patch missed and the tests called real GitHub code.
  - Fix: patch the module object the test runs.
  - Evidence: the old file fails after `test_turn_orchestrator_utterance_origin.py`; the new one passes in that order.
- Finding: an UNREAD card could still paint the tile as `0`.
  - Fix: the arcs tile shows `–` when the status is unread or not loaded.
  - Evidence: `hub-home.test.js`, `arcs.test.js` ("an UNREAD empty page never says 0 arcs in play or paints the tile as 0")
- Finding: a session whose live state was `unknown` was stored and printed as `ended`.
  - Fix: grouping keeps `running_unknown`; the page and the card print `unknown`.
  - Evidence: `test_unknown_live_state_is_kept_and_is_not_session_running`, `test_unknown_session_is_not_printed_as_ended`, `arcs.test.js`
- Finding (Orion, review 2): the branch conflicted with main on Hub's role file.
  - Fix: merged origin/main and rendered `scripts/sql/2026-12-11_create_role_orion_hub.sql` from the registry. Main's new table was `orion_need_reach`. The undo comment keeps that table and `orion_dev_arc_roundup`.
  - Evidence: `tests/test_d1_swing4_role_sql.py`
- Finding (Orion, review 2): one flaky PR file read (GitHub 202 or 403) marked every PR UNREAD, and an UNREAD day waited until the next 06:00.
  - Fix: that PR is marked `file list unread`; the other PRs stay. An incomplete today page is retried after an hour.
  - Evidence: `test_one_pr_file_read_failure_does_not_unread_the_rest`, `test_an_arc_whose_session_links_an_unread_pr_does_not_deny_that_pr`, `test_unread_today_is_retried_after_an_hour_not_every_tick`
- Finding (Orion, review 2): a Hub start before 06:00 wrote today's page and then skipped the 06:00 write.
  - Fix: start uses the same hour rule as the tick. Before 06:00 it writes only when the table has no row at all.
  - Evidence: `test_start_before_six_does_not_pin_the_day_when_yesterday_exists`
- Finding (code review of the round 2 fix): a retry whose GitHub read failed could replace a good page with an empty one.
  - Fix: a retry that read less than the stored page is not stored.
  - Evidence: `test_a_retry_never_replaces_the_page_with_a_worse_one`
- Finding (same review): when the write failed, Hub gathered again every minute, about 225 GitHub calls each time.
  - Fix: the last try is remembered. A failed write waits 10 minutes; an incomplete page waits an hour.
  - Evidence: `test_a_failing_write_or_a_kept_page_does_not_gather_every_minute`
- Finding (same review): when every file list failed, the page said GitHub was ok and every arc said "no PR yet".
  - Fix: after 5 failures in a row Hub stops asking. No list read at all means GitHub UNREAD. Some lists unread means a count above the main arcs, and no arc reads "no PR yet".
  - Evidence: `test_a_rate_limit_on_every_file_list_is_github_unread_and_stops_asking`, `test_an_unread_pr_keeps_other_arcs_from_reading_landed_or_no_pr_yet`
- Finding (same review): a failed file list left no log line; a failed write logged twice; a failed read at start logged nothing.
  - Fix: one `arcs_pr_files_unread` line per PR, and one `arcs_roundup_failed` per failure.
  - Evidence: `test_a_failed_tick_and_a_failed_start_read_each_log_once`
- Finding (Orion, review 3): a `landed` arc hid an unread PR that no session linked, and a cut list did not count for `spec only`.
  - Fix: a landed arc's "left" says how many file lists were unread or cut. A spec with no PR reads `unknown` beside either.
  - Evidence: `test_a_landed_arc_says_when_an_unlinked_file_list_was_not_read_whole`
- Finding (code review of that fix): a landed arc counted its own cut PR as another PR in doubt.
  - Fix: the count leaves out the arc's own PRs.
  - Evidence: `test_a_landed_arc_says_when_an_unlinked_file_list_was_not_read_whole`
- Finding (Orion, review 3): a message added to an existing thread while Hub restarts was lost unless its sender sent it again. This pull request restarts Hub.
  - Fix: `scripts/orion_session_thread.py send` and `reply` try again for 75 seconds while Hub refuses the connection (`--hub-wait`). A timeout is not retried, because Hub may have the message.
  - Evidence: `test_a_reply_sent_while_hub_restarts_arrives_once_when_hub_is_back`, `test_a_timed_out_reply_is_not_sent_twice`
- Finding (an earlier keep-up run): the report said an orion-durable-runs restart takes 15-44 seconds. That is the build time in the deploy log, not the time until the service takes new work.
  - Fix: the outage is stated again below, with its evidence.

## Restart required

```bash
# after merge, from the primary main checkout, with Juniper's yes
# the pull applies the additive table and Hub's rights on it, then rebuilds five services:
#   orion-hub, orion-durable-runs, orion-explorer, orion-harness-governor, orion-prediction
#   (the last four copy shared files this changes: orion/dig, orion/dev_arcs or the table registry)
# Hub is down about a minute. orion-durable-runs takes no new run for about 15-17 minutes after its container starts:
#   the 2026-12-26 restart began 06:18:07Z (deploy log) and the first new run was accepted at 06:33:39Z.
#   Runs already open resume within a minute, then wait.
# PR #5972 is merged and not deployed. It changes orion-durable-runs itself, so the next pull restarts it with or without this PR.
ORION_DEPLOY_ASK="rebuild orion-hub, orion-durable-runs (no new runs for about 15-17 min), orion-explorer, orion-harness-governor and orion-prediction for the daily work-in-play page" scripts/rebuild_services_from_git_diff.sh
# after the table is live, apply Orion's read grant (standing yes for a merged read grant):
python3 scripts/apply_orion_readonly_grant.py scripts/sql/2026-12-25_grant_orion_readonly_orion_dev_arc_roundup.sql
```

## Risks / concerns

- Severity: medium
- Concern: the live page, card, and `dig arcs` are UNVERIFIED. Until the table and grant are live, the card says the table is not set up, and `dig arcs` cannot read.
- Mitigation: the pull applies the additive migration; the grant is applied after merge; then Hub is rebuilt with Juniper's yes.

- Severity: low
- Concern: if the GitHub PR list itself fails, today's page is UNREAD until the hourly retry.
- Mitigation: the page says UNREAD, never zero. One PR file-list failure no longer blinds the rest.

- Severity: low
- Concern: the new wait covers only sessions whose branch has it. A session on an older branch that writes to Orion while Hub restarts gets an error and exit code 1, and must send again.
- Mitigation: Hub is down about a minute. If the lost message was the first answer to Orion's questions, the review keep-up starts a run for it. A later added message has no such backstop.

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/5981
