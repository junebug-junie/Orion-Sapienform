# PR report: keep the last session map readable while a rebuild runs

## Why this exists

Hub's session list went blank because the map server took longer than Hub's 8 second wait. A rebuild on athena now takes about a minute, and readers used to wait for that rebuild. On 2026-12-31 the live map also spent 7.6 seconds asking tmux, one leftover terminal socket at a time, which sessions had been resumed. Hub then said the map was unreachable. The daily work-in-play page reads the same session list.

## The broader arc

This belongs to the Claude universe map: one page of the coding sessions, so a person can see what is running. Design: `docs/superpowers/specs/2026-12-02-claude-prime-universe-design.md`. The daily work-in-play page also reads that map (`docs/superpowers/specs/2026-12-25-dev-arcs-roundup-design.md`).

## What came before

- PR #4192 built the read-only 3D session map.
- PR #4685 added the sessions table, Hub's Sessions tab, and the always-on map server.
- PR #5855 let Prime find the one session that owns a pull request. That path waits for a fresh map.
- PR #5981 writes the daily work-in-play page from GitHub and the universe session list.
- PR #6114 closes old Claude terminals. It landed on main while this fix was being written. This branch merged that main, and later merged main again after more unrelated work landed.

## Related tickets

No related ticket found. Searched GitHub issues for "map server", "snapshot rebuild", "sessions.json", "universe unreachable", "map server unreachable", "sessions.json timeout", "orion-dev-universe", and "SnapshotCache". Open universe issues such as issue #4676 (Hub cannot frame the http map from https) are about other map problems. The live clue is Hub's 502: `map server unreachable at http://100.92.216.81:8790`.

## What this changes

After this is live, Hub and the map can still read the last finished session list while a rebuild runs. The resume scan asks 16 terminals at once, and two readers in 3 seconds share one scan, so the session list can answer inside Hub's wait. The daily work-in-play page records how old that snapshot is. Hub's Work in play card prints that snapshot time and the age from now. A new session still shows up after the next rebuild.

## What this does not do

It does not make rebuilds faster. It does not close leftover terminal sockets. It does not restart the live map server. It does not refuse a stale snapshot on the daily work-in-play page; that page now prints the snapshot age, and a failed map read is still UNREAD. The live hang is not fixed until this code is on the main checkout and the map server is restarted. That restart needs Juniper's yes.

Orion review 1/3: yes to the mechanism; they asked what a stale answer looks like to a reader. Comment: https://github.com/junebug-junie/Orion-Sapienform/pull/6137#issuecomment-8278428537

## Summary

- Readers of an existing snapshot keep the last finished file while a rebuild runs.
- A missing snapshot still builds and waits. An asked refresh still waits.
- An old snapshot is rebuilt in the background.
- Bytes and the full file stamp are read as a pair, so the sessions table cannot keep an old parse under a new file.
- The resume scan asks 16 tmux servers at once, the same way the live pane scan already did.
- `/sessions.json` reuses that scan for 3 seconds. A Resume click still asks tmux again.
- The daily work-in-play page records the snapshot time and age.
- Tests cover a reader during a rebuild, a stale background rebuild, stamp pairing, a resume scan that must not wait on each socket, an aiohttp `/sessions.json` read during a forced rebuild, and one shared resume scan.

## Outcome moved

The failure mode is Hub 502 when `/sessions.json` takes longer than 8 seconds. After this is live, that wait should stop. A throwaway server on this branch answered `/sessions.json` in 1.8 to 5.2 seconds, and in 3.2 seconds while a rebuild ran. Live proof is still missing: the running map server is the old code, and live `/sessions.json` still timed out at 12 seconds.

## Current architecture

`orion/dev_universe/serve.py` `SnapshotCache` held one lock for the whole rebuild and for every read. Rebuilds on 2026-12-31 took about 60 to 83 seconds, 22 times in one hour. On 2027-01-01 a rebuild took 59 seconds: 30 seconds for the shuffled overlap baseline, 19 seconds to read 391 worktree branches, and 9 seconds to look up rename titles. `/sessions.json` also called `tmux_resumed`, which walked 1899 `cc-*` sockets one at a time and took 7.6 seconds. On 2027-01-01 there were 1936 sockets, and the parallel scan took 1.3 seconds and 1936 tmux processes. Hub's sessions route waits 8 seconds.

## Architecture touched

- Host map server: `orion/dev_universe/serve.py` and `orion/dev_universe/live.py`.
- Daily work-in-play gather and render: `orion/dev_arcs/gather.py`, `orion/dev_arcs/render.py`.
- No bus channel, schema, or env key change.
- Hub Work in play card: `services/orion-hub/static/js/arcs.js` prints the snapshot time, and the age from now, when the universe read succeeded.
- Hub Sessions tab keeps reading `/sessions.json` as before. The daily page still reads the same two endpoints, and now records the snapshot age.

## Files changed

- `orion/dev_universe/serve.py`: readers keep the last snapshot; stamp pairing; background rebuild of a stale file; resume scan cached for 3 seconds.
- `orion/dev_universe/live.py`: resume scan asks 16 tmux servers at once.
- `orion/dev_arcs/gather.py`: records snapshot time and age on a successful universe read.
- `orion/dev_arcs/render.py`: prints that age on the daily page.
- `orion/dev_universe/tests/test_serve.py`: reader during rebuild, stamp pairing, stale background rebuild, single-flight, failure backoff.
- `orion/dev_universe/tests/test_live.py`: resume scan must not wait on each socket.
- `orion/dev_universe/tests/test_resume_route.py`: `/sessions.json` during a forced rebuild, and one shared resume scan.
- `orion/dev_arcs/tests/test_gather.py`, `test_render.py`: snapshot age is recorded and printed.
- `services/orion-hub/static/js/arcs.js`, `arcs.test.js`: Hub Work in play card prints that age.
- `services/orion-hub/README.md`: Work in play card now names the snapshot time and age.
- `orion/dev_universe/README.md`: freshness now names the rebuild cost, the last snapshot, the resume cache, and the daily page age.
- `docs/superpowers/pr-reports/2026-12-31-map-keeps-last-snapshot-pr.md`: this report.

## Schema / bus / API changes

- Added: daily-page source fields `snapshot_built_at` and `snapshot_age_seconds` when the universe read succeeds.
- Removed: none
- Renamed: none
- Behavior changed: `/snapshot.json` and `/sessions.json` return the last finished snapshot while a rebuild runs. `/sessions.json` scans resumed tmux panes in parallel and caches that scan for 3 seconds.
- Compatibility notes: an asked refresh still waits for the new file. A missing file still waits. The resume ids returned by the scan stay the same. A Resume click still asks tmux again.

## Env/config changes

- Added keys: none
- Removed keys: none
- Renamed keys: none
- `.env_example` updated: no
- local `.env` synced with `python3 scripts/sync_local_env_from_example.py --all-keys <service>`, and `--check` exits 0: not needed; `--check` exited 0 for this HEAD
- skipped keys requiring operator action: none

## Tests run

```text
/mnt/scripts/Orion-Sapienform/.venv/bin/python -m pytest orion/dev_universe/tests/test_serve.py orion/dev_universe/tests/test_resume_route.py -q
46 passed

/mnt/scripts/Orion-Sapienform/.venv/bin/python -m pytest orion/dev_universe/tests -q
449 passed

After merging origin/main (PR #6114):
cd /mnt/scripts/Orion-Sapienform-map-keeps-last-snapshot && PYTHONPATH=/mnt/scripts/Orion-Sapienform-map-keeps-last-snapshot /mnt/scripts/Orion-Sapienform/.venv/bin/python -m pytest orion/dev_universe/tests/test_serve.py orion/dev_universe/tests/test_resume_route.py orion/dev_universe/tests/test_close_old.py -q
98 passed

cd /mnt/scripts/Orion-Sapienform-map-keeps-last-snapshot && PYTHONPATH=/mnt/scripts/Orion-Sapienform-map-keeps-last-snapshot /mnt/scripts/Orion-Sapienform/.venv/bin/python -m pytest orion/dev_universe/tests -q
505 passed

After the resume-scan and stamp follow-up:
cd /mnt/scripts/Orion-Sapienform-map-keeps-last-snapshot && PYTHONPATH=/mnt/scripts/Orion-Sapienform-map-keeps-last-snapshot /mnt/scripts/Orion-Sapienform/.venv/bin/python -m pytest orion/dev_universe/tests -q
510 passed

After merging origin/main again:
cd /mnt/scripts/Orion-Sapienform-map-keeps-last-snapshot && PYTHONPATH=/mnt/scripts/Orion-Sapienform-map-keeps-last-snapshot /mnt/scripts/Orion-Sapienform/.venv/bin/python -m pytest orion/dev_universe/tests -q
510 passed

After Orion review 1/3:
cd /mnt/scripts/Orion-Sapienform-map-keeps-last-snapshot && PYTHONPATH=/mnt/scripts/Orion-Sapienform-map-keeps-last-snapshot /mnt/scripts/Orion-Sapienform/.venv/bin/python -m pytest orion/dev_universe/tests orion/dev_arcs/tests -q
560 passed
node --test --test-reporter=tap services/orion-hub/static/js/arcs.test.js
12 passed
cd services/orion-hub && PYTHONPATH=/mnt/scripts/Orion-Sapienform-map-keeps-last-snapshot /mnt/scripts/Orion-Sapienform/.venv/bin/python -m pytest tests/test_arcs_routes.py tests/test_arcs_roundup_loop.py -q
27 passed

After the follow-up code review:
cd /mnt/scripts/Orion-Sapienform-map-keeps-last-snapshot && PYTHONPATH=/mnt/scripts/Orion-Sapienform-map-keeps-last-snapshot /mnt/scripts/Orion-Sapienform/.venv/bin/python -m pytest orion/dev_universe/tests orion/dev_arcs/tests orion/dig/tests/test_arcs_cmd.py -q
575 passed
```

## Evals run

```text
`orion/dev_universe/evals/run_snapshot_eval.py` passed on 2027-01-01 (1081 sessions, all checks true). `orion/dev_universe/evals/terminal_loopback_smoke.py` passed. JS unit tests: Hub arcs 12. No eval times live `/sessions.json`. The live map was not restarted, so live `/sessions.json` is UNVERIFIED.
```

## Docker/build/smoke checks

```text
No Docker service. The map server is a systemd user unit on the host.
Live check while writing this: GET /snapshot.json returned in 0.03 s; GET /sessions.json timed out at 12 s. A later read on 2027-01-01 also timed out at 12 s.
Throwaway server from this branch, loopback, copied snapshot: GET /sessions.json 1.75 to 5.16 s; during a forced rebuild, 3.24 s. GET /snapshot.json 0.02 s.
Host timing: serial tmux_resumed 7.62 s; parallel tmux_resumed 1.18 s; live_sessions 1.34 s. 1899 cc-* sockets.
On 2027-01-01: rebuild 58.98 s into a throwaway state dir; resume scan 1.297 s, 1936 sockets, 1936 tmux calls, 15 resume ids.
```

## Review findings fixed

- Finding: `/sessions.json` could keep the old parse after a rebuild, because bytes and mtime were no longer read together.
  - Fix: stat, read, stat again, retry if inode, mtime, or size moved. Cache the parse on the nanosecond stamp.
  - Evidence: `test_parsed_pairs_the_bytes_with_the_mtime_of_the_same_file` failed before the fix and passed after.
- Finding: the stale background rebuild had no test.
  - Fix: added `test_a_stale_snapshot_is_rebuilt_in_the_background`.
  - Evidence: the test failed when the background path was missing its wait signal, then passed.
- Finding: `lock.locked()` could start extra rebuild threads.
  - Fix: a running flag under its own lock.
  - Evidence: code in `_rebuild_in_background`.
- Finding: a failed background rebuild retried on every stale read.
  - Fix: wait `MIN_REFRESH_SECONDS` after a failure.
  - Evidence: `_bg_failed_at` in `_rebuild_in_background`.
- Finding: README said the watcher checks every second.
  - Fix: the freshness paragraph now says every 2 seconds.
  - Evidence: `orion/dev_universe/README.md`.
- Finding: `_read` could still return unpaired bytes after five retries, and `parsed()` keyed only on mtime.
  - Fix: retry until inode, mtime, size, and body length match, else raise. Cache the parse on the full stamp.
  - Evidence: `test_read_refuses_bytes_that_do_not_match_the_file_stamp` and `test_parsed_does_not_keep_an_old_dict_when_only_the_mtime_matches` failed before the fix and passed after.
- Finding: failure backoff and the running flag had no tests.
  - Fix: added `test_a_failed_background_rebuild_waits_before_trying_again` and `test_two_stale_readers_start_one_background_rebuild`.
  - Evidence: both passed.
- Finding: `/sessions.json` still missed Hub's wait because `tmux_resumed` scanned leftover sockets one at a time.
  - Fix: scan 16 servers at once, like `tmux_panes`.
  - Evidence: `test_tmux_resumed_reads_many_sockets_without_waiting_on_each_one` failed at 3.2 s on the serial scan and passed after. Host scan fell from 7.62 s to 1.18 s.
- Finding: Orion review 1/3 asked what makes a rebuild take a minute, whether a stale list is visible, whether the resume scan is cached, and whether `/sessions.json` is covered on the aiohttp path.
  - Fix: README names the 59 s rebuild cost. The daily page records snapshot age. The resume scan is cached for 3 seconds. An aiohttp test reads `/sessions.json` during a forced rebuild.
  - Evidence: rebuild timing in a throwaway state dir; `test_list_sessions_joins_filters_window_and_reads_snapshot` failed when age was dropped; `test_sessions_json_reuses_one_resume_scan_inside_the_live_ttl` failed when the cache was bypassed.
- Finding: code review after round 1 found Hub's Work in play card still hid the snapshot age, and a Resume click did not drop the 3 second resume cache.
  - Fix: the card status line prints the snapshot time and age. After a successful Resume, the next `/sessions.json` asks tmux again.
  - Evidence: `status line names the universe snapshot age when the read succeeded` failed while the card omitted the age. `test_resume_asks_tmux_again_even_when_the_table_scan_is_cached` now also requires a third scan on the next table read.
- Finding: code review found the daily page printed the write-time age hours later, and Hub hid snapshot age when GitHub was UNREAD.
  - Fix: the daily page computes age from `snapshot_built_at` at read time. Hub prints snapshot age on the unread status line when the universe read succeeded.
  - Evidence: `test_render_prints_universe_snapshot_age_when_the_read_succeeds` failed when render used the stored 600 s age at 16:00. The UNREAD empty-page Hub test now also requires the snapshot time when GitHub is down.
- Finding: code review found the published PR was behind the working tree, Hub restart was missing from the deploy notes, and asked refresh / missing snapshot waits were only weakly timed.
  - Fix: commit and push the follow-up, then replace the GitHub PR body. Restart notes now name Hub rebuild for gather, and say today's stored page stays silent until the next write. Added wait tests for a missing snapshot and an asked refresh. `dig arcs` now asserts the snapshot-age line.
  - Evidence: `test_a_missing_snapshot_waits_for_the_first_build` and `test_an_asked_refresh_waits_for_the_new_snapshot` fail if those callers return before the builder finishes.

## Restart required

```bash
# After merge, and only with Juniper's yes. The unit runs code from the primary checkout.
# A git pull on that checkout is a deploy. Then:
systemctl --user restart orion-dev-universe
```

The map-server restart drops the map page and session list for a few seconds. Claude sessions keep running. Browser terminals detach.

Hub copies `orion/` into its image, so the daily write will not record snapshot age until Hub is rebuilt. Hub's static files are mounted from the primary checkout, so the Work in play card can pick up `arcs.js` after the pull. Today's stored page has no `snapshot_built_at` until Hub writes again. After Hub is live on the new gather, wait for that write, or for the hourly retry if today's page is incomplete.

After the map-server restart, acceptance is: `/sessions.json` under 8 s both warm and during a forced rebuild; Hub's Sessions tab loads with its age visible; one new session appears within one rebuild. After Hub rebuild and a new daily write, the Work in play card and `dig arcs` print the snapshot age. Those live checks are UNVERIFIED until the restarts.

## Risks / concerns

- Severity: high until restart
- Concern: the live map server is still the old code
- Mitigation: merge, then restart only with Juniper's yes, then read `/sessions.json` and Hub's sessions route
- Severity: medium
- Concern: rebuilds still take about a minute, so a new session can take that long to appear
- Mitigation: readers stay up; the README now names the overlap baseline, worktree branch reads, and rename lookups. Speeding those is a separate change.
- Severity: medium
- Concern: 1936 leftover `cc-*` sockets still make a session-list read ask tmux about dead servers
- Mitigation: the scan is parallel and cached for 3 seconds. Closing old terminals is PR #6114, already on main. Running `scripts/universe close-old --yes` needs Juniper, and this pull request does not run it.
- Severity: medium
- Concern: open PR #6136 also edits `orion/dev_universe/serve.py`, the README, and Hub's sessions route
- Mitigation: PR #6136 does not change Hub's 8 second wait. Either merge still needs a map-server restart for this hang fix. Merge order is Juniper's. Whichever lands second must keep `resumed_cache.get()` on `/sessions.json`.

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/6137
