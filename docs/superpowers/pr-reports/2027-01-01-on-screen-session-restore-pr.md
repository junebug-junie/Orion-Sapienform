## Why this exists

When the internet drops, the laptop windows die and the Claude sessions keep running on athena. Finding those sessions again means walking hundreds of waiting terminals. This saves the short set that had a window, and lists that set by when Juniper last typed.

## The broader arc

The Claude universe (`docs/superpowers/specs/2026-12-02-claude-prime-universe-design.md`): how one person works with many Claude Code sessions at once, by seeing what each one is doing before controlling any of them.

## What came before

- PR #4192 built the read-only map of sessions. This writes one more host file from that same live list of terminals.
- PR #4685 added the sessions table and Hub Sessions tab, sorted by last activity. Activity includes the agent's own work, so this puts last typed on that table.
- PR #6077 added `scripts/universe touched`, which reads the last submitted prompt from Claude Code's own history. This uses that same ledger for the restore list and the table.
- PR #6092 wrote Juniper's terminal commands on the wiki. This adds the restore commands there.
- PR #6114 added `close-old` and a faster `claude-reopen`. This keeps that command and adds `on-screen` beside it.

## Related tickets

No ticket asked for this. Juniper asked for it directly. I searched the issues for on-screen restore, last typed, dropped terminals, and Claude universe sessions, and found none about recovering the windows that were open. Issue #4676 is about Hub framing the map over https, which this does not change. Closed issue #4751 was a short 502 after a map-server restart; the live Hub 502 measured here is a different, still-open timeout, and this pull request does not fix it.

## What this changes

- `scripts/universe on-screen` lists the terminals that had a window, newest last-typed first. `restore` opens one from that numbered list. `restore --all` opens one laptop window per saved session that is still running.
- While at least one window is attached, the map server writes that set about every 15 seconds. An empty set freezes the last names, so a drop does not erase them. After some windows come back, closing one drops that name and keeps the ones that have not come back yet.
- The sessions table and Hub Sessions tab show **Last typed**, and a filter **on screen, still running**.
- These commands run on athena. They do not touch Orion's runtime, memory or voice.

None of this is live yet. The running map server still has no `last_typed_at`. Hub still refuses `live=on-screen`. The saved file on disk is from a manual save at 7:51 PM Mountain on 2026-12-31.

## What this does not do

- It does not keep the sessions alive. They already survive a drop. This only finds the ones that were on screen.
- It cannot see a prompt that was typed but not sent.
- It does not open laptop windows until someone runs `restore --all`. That launch on the real laptop is UNVERIFIED.
- Closing every window on purpose leaves the last saved set. Restore can ignore that list.
- An ended session on the table can still count a command-line launch prompt as last typed, because the process is gone and its start words cannot be read.
- It does not restart the map server or Hub. It does not fix Hub's live 502 on the Sessions tab.
- Orion reviewed this as review 1/3 and approved it, with the condition that a ledger that could not be read must never look like a session where nobody typed. That condition is now in the table and on the restore list. Comment: https://github.com/junebug-junie/Orion-Sapienform/pull/6136#issuecomment-8277645130
- Orion review 3/3 approved it with no further questions, and said that unread-ledger condition is now met. None of this is live yet. Comment: https://github.com/junebug-junie/Orion-Sapienform/pull/6136#issuecomment-8284606051
- It does not raise `gather.py`'s `limit=1000` on `/sessions.json`. That cap is older than this change. Running rows that fall off the cut still never reach Orion's arcs page.

## Summary

- New `orion/dev_universe/on_screen.py`: save, freeze, restore list, laptop windows.
- The map watch loop writes `~/.orion/dev-universe/on-screen.json` every 15 seconds.
- `scripts/universe on-screen [save|restore] [--all]`.
- Sessions table and Hub: last typed, and `live=on-screen`.

## Outcome moved

After a drop, recovering the windows that were open goes from hunting the full waiting list to one numbered list of that saved set. On athena at 10:19 PM Mountain on 2026-12-31, `scripts/universe on-screen` listed 13 saved terminals from the manual save. One of those, `cc-who-spoke-2192`, was already gone. Auto-save on the live map server is UNVERIFIED until that server is restarted.

Hub Sessions is expected to stay 502 after that restart unless `tmux_resumed` or Hub's 8 second timeout gets its own fix. On 2027-01-01 at 6:41 AM Mountain, live `GET /sessions.json?limit=1` on the old map code timed out at 90 seconds, and Hub `/api/dev-universe/sessions?limit=1` returned 502 in 8.06 seconds. "Hub Sessions proven" means that Hub call returns 200 with a `sessions` list inside 8 seconds. That check is UNVERIFIED on this branch, because the running map still serves old code.

## Current architecture

Each Claude session lives in its own `cc-*` tmux server. carbon-x1 has no tmux; it SSHs to athena. After a drop, `session_attached` goes to 0, so the sessions that were on screen look like every other waiting session. `claude-reopen` lists hundreds. The sessions table sorted by last activity, which is not when a person last typed.

## Architecture touched

Host tooling in `orion/dev_universe`, the map server watch loop, the sessions table, Hub's Sessions tab and its sessions route. No bus channel, database, or env key. The map server and Hub must restart after merge for the new table and auto-save to run.

## Files changed

- `orion/dev_universe/on_screen.py`: save, freeze, restore list, laptop windows
- `orion/dev_universe/serve.py`: watch loop saves the on-screen set; sessions payload gets history and the save folder
- `orion/dev_universe/sessions_table.py`: last typed, sort, `live=on-screen`
- `orion/dev_universe/control/cli.py`, `scripts/universe`: the `on-screen` command
- `orion/dev_universe/static/sessions.html`, `sessions.js`: Last typed column and was-on-screen filter
- `services/orion-hub/scripts/dev_universe_routes.py`: Hub accepts `live=on-screen`
- `services/orion-hub/templates/index.html`, `static/js/dev-sessions.js`: same column and filter
- `orion/dev_universe/README.md`, `.agents/wiki/terminals.md`: how to use it
- tests beside the universe table, restore route, on-screen save, and Hub tab

## Schema / bus / API changes

- Added: host file `~/.orion/dev-universe/on-screen.json` (`saved_at`, `sessions`, `frozen`). `/sessions.json` rows gain `last_typed_at`. The payload gains `on_screen`. Query `live=on-screen`.
- Removed: none
- Renamed: the table column Last active becomes Last typed
- Behavior changed: a typed session sorts by last typed; a session with no typed prompt sorts by last activity
- Compatibility notes: old Hub still refuses `live=on-screen` until Hub is rebuilt. Old map server ignores the new filter and still has no last typed.

## Env/config changes

- Added keys: none
- Removed keys: none
- Renamed keys: none
- `.env_example` updated: no
- local `.env` synced: `python3 scripts/sync_local_env_from_example.py --check` recorded ok for this HEAD. This branch added 0 keys.
- skipped keys requiring operator action: none

## Tests run

```text
cd /mnt/scripts/Orion-Sapienform-on-screen-session-restore
git diff --check
python3 scripts/sync_local_env_from_example.py --check
python3 scripts/check_env_template_parity.py
PYTHONPATH=. /mnt/scripts/Orion-Sapienform/.venv/bin/python -m pytest -q -p no:cacheprovider orion/dev_universe/tests
PYTHONPATH=. /mnt/scripts/Orion-Sapienform/.venv/bin/python -m pytest -q -p no:cacheprovider services/orion-hub/tests/test_dev_sessions_hub_tab.py
node --test orion/dev_universe/static/sessions-core.test.js
node --test orion/dev_universe/static/universe-core.test.js

523 passed in 52.01s
15 passed in 0.74s
sessions-core: 5 passed
universe-core: 22 passed
env template parity: PASS
```

## Evals run

```text
PYTHONPATH=. /mnt/scripts/Orion-Sapienform/.venv/bin/python orion/dev_universe/evals/terminal_loopback_smoke.py
# ok true, snapshot sessions 1060

PYTHONPATH=. /mnt/scripts/Orion-Sapienform/.venv/bin/python orion/dev_universe/evals/run_snapshot_eval.py
# all checks true: sessions 1060, titled_share 0.811, worktree_share 0.913
```

No eval scores the restore list itself. The live list was run on athena instead.

## Docker/build/smoke checks

No container is involved. Live map and Hub were only read:

```text
curl http://100.92.216.81:8790/sessions.json?limit=1
# 2027-01-01 13:41Z: timed out at 90 s; old map code, no last_typed_at

curl http://127.0.0.1:8080/api/dev-universe/sessions?limit=1
# 502 in 8.06 s: Hub timeout is 8 s

curl http://127.0.0.1:8080/api/dev-universe/sessions?live=on-screen&limit=1
# 422: live Hub still allows only running|ended

scripts/universe on-screen
# 13 terminals from the manual save at 2027-01-01T02:51:26Z
```

UNVERIFIED: watch-loop auto-save on the live map server; Hub Last typed and was-on-screen after rebuild; `restore --all` on carbon-x1.

## Review findings fixed

A first code review found these, all fixed:

- Finding: Hub Sessions filter `was on screen` was rejected. Hub still allowed only `running` or `ended`.
  - Fix: Hub Query pattern allows `on-screen`, and a TestClient request is accepted.
  - Evidence: `test_hub_accepts_the_was_on_screen_filter`
- Finding: after a drop, opening one window could shrink the saved set.
  - Fix: while frozen, a partial reattach keeps the other saved names that still run.
  - Evidence: `test_a_partial_reattach_keeps_the_other_saved_names_that_still_run`
- Finding: `on-screen save` said it saved when nothing was attached and an old save existed.
  - Fix: print that the last set was left as it was.
  - Evidence: `test_cli_save_says_when_no_window_is_attached`
- Finding: sessions table Last typed counted command-line launch prompts on live rows.
  - Fix: pass each live process's start words into the ledger skip.
  - Evidence: `test_last_typed_skips_a_command_line_launch_prompt`
- Finding: laptop window launch set DISPLAY but not WAYLAND_DISPLAY.
  - Fix: set `WAYLAND_DISPLAY` as well.
  - Evidence: `test_restore_all_opens_one_laptop_window_per_living_session`
- Finding: `--all` without `restore` was ignored, and `restore --all` was untested through the CLI.
  - Fix: refuse `--all` unless the action is restore; CLI test opens living names only.
  - Evidence: `test_cli_restore_all_opens_only_living_saved_sessions`
- Finding: the wiki did not say to run the commands on athena.
  - Fix: `terminals.md` and the README say so.

A second review found that keeping every still-running saved name also kept a window she closed on purpose. A freeze flag was added: an empty set freezes; an intentional close while others stay open drops that name.

- Finding: intentional close kept the closed name.
  - Fix: keep unattached previous names only after a freeze.
  - Evidence: `test_closing_one_window_on_purpose_drops_that_name`

The branch was then rebased onto origin/main after PR #6114 merged. Conflicts in `cli.py`, `terminals.md` and `scripts/universe` kept both `close-old` and `on-screen`.

A third review of that rebase found two save bugs. Both are fixed.

- Finding: `load()` treated a frozen `attached: 0` as missing, so it became 1. Every later empty tick rewrote the file and moved `saved_at`.
  - Fix: keep a real 0. Default to 1 only when the key is missing.
  - Evidence: `test_a_second_empty_tick_leaves_saved_at_unchanged`. Breaking the load line made that test fail.
- Finding: after a drop, reopening some windows and then closing one kept the closed name, because freeze stayed on until every saved window was attached again.
  - Fix: while frozen, keep an unattached saved name only if it has not been attached since the freeze.
  - Evidence: `test_closing_one_window_after_a_partial_restore_drops_that_name`. Breaking that keep line made that test fail.
- Finding: the CLI save test mocked `tick`, `/sessions.json?live=on-screen` had no route test, and Cursor last typed had no test.
  - Fix: CLI save now writes through the real `tick`. Added the route test and a Cursor transcript fixture.
  - Evidence: `test_cli_save_and_list_need_no_control_plane`, `test_sessions_json_filters_to_the_saved_on_screen_set`, `test_cursor_last_typed_uses_the_later_typed_prompt`
- Finding: if every window detached between the two save scans, `tick` could return nothing and the CLI crashed. A save error in the watch loop was logged as a snapshot rebuild failure.
  - Fix: a missing save prints the keep-old line. Save errors are named as on-screen save failures.
  - Evidence: `test_cli_save_survives_every_window_detaching_between_the_two_scans`

Orion review 1/3 asked five questions. The public comment is https://github.com/junebug-junie/Orion-Sapienform/pull/6136#issuecomment-8277645130

- Finding: a failed read of the prompt ledger looked like every session had never been typed in.
  - Fix: the payload carries `typed_ledger: UNREAD`. The table says unread. The sort falls back to last activity.
  - Evidence: `test_an_unreadable_prompt_ledger_is_unread_not_never_typed`. Breaking the UNREAD return made that test fail.
- Finding: `live=on-screen` with no save file returned an empty table and did not say that no save exists.
  - Fix: the payload carries `on_screen_saved`. The table and Hub say "No on-screen set is saved."
  - Evidence: `test_no_on_screen_save_is_marked_missing`, `test_sessions_json_says_when_no_on_screen_set_is_saved`
- Finding: last typed had not been timed on the same 1000-row call Orion measured.
  - Fix: timed on this host against the live snapshot. Live map, old code, `limit=1000&headless=show`: 16.51 s. Branch payload cold: 0.841 s. Last typed added 0.274 s over the same payload with no ledger. The full branch call is still about 11 s because `tmux_resumed` took 8.6 s. That is the existing Hub 8 s timeout, not the new column. The deployed map still runs old code, so a live HTTP time of this branch is UNVERIFIED.
- Finding: sorting only by last typed put every never-typed row below every typed row, so the 1000-row cut dropped headless runs.
  - Fix: a session with no typed prompt sorts on last activity.
  - Evidence: `test_last_typed_comes_from_the_prompt_ledger_not_transcript_activity`. After the fix, the live 1000-row cut dropped 79 running rows and 0 headless rows, the same shape as the old last-activity cut.
- Finding: `on_screen` names travel on the unpaired `/sessions.json` path.
  - Fix: none. `/sessions.json` is already open like `/snapshot.json`, and running rows already carry `live.tmux`. Hub is always unpaired and reads this same payload.

A later code review of those fixes found two leftover ledger bugs. Both are fixed.

- Finding: the payload read the ledger twice, so `typed_ledger` could say ok while the rows had no times.
  - Fix: the payload uses the same read that filled the rows.
  - Evidence: `test_payload_ledger_flag_comes_from_the_same_read_as_the_rows`
- Finding: a cached ok could hide a later unreadable ledger if the mtime did not change.
  - Fix: the cache key includes file size, and a failed read drops the cached ok.
  - Evidence: `test_a_cached_ok_does_not_hide_a_later_unreadable_ledger`

Orion review 2/3 asked four questions. The public comment is https://github.com/junebug-junie/Orion-Sapienform/pull/6136#issuecomment-8282126610

- Finding: the restore list still printed "never typed" when the prompt ledger could not be read.
  - Fix: the restore report carries `typed_ledger: UNREAD`. The list says unread. A later code review found a timed-out saved server listed as gone; that row now says not answering and stays eligible for restore.
  - Evidence: `test_restore_list_says_unread_when_the_ledger_cannot_be_read`, `test_restore_list_says_unread_when_the_ledger_has_no_readable_line`, `test_a_timed_out_saved_server_is_not_listed_as_gone`. Putting the unread render branch behind `if False` made the unread test fail.
- Finding: the table filter "was on screen" dropped saved names whose sessions had ended, while the restore list still showed them as gone.
  - Fix: the filter is labelled "on screen, still running". The README says gone names stay on the restore list.
  - Evidence: `test_filters_by_words_source_and_running` now also checks that an ended saved name is absent from the filter.
- Finding: live `/sessions.json` is far slower than Hub's 8 second timeout, and the 15 second on-screen save had not been timed beside that endpoint.
  - Fix: the Restart and Outcome sections now say Hub Sessions is expected to stay 502 after deploy. A live tmux scan on this host took 1.19 s; `tick` took 1.21 s. That save is not free, and it shares the map executor. A live HTTP time of this branch with the save running is UNVERIFIED.
- Finding: `gather.py` asks `/sessions.json` for `limit=1000`, so running rows past that cut never reach Orion's arcs page.
  - Fix: none in this pull request. The 1000 cap is older than this change. Raising it is a separate map contract. The arcs page still does not print how many rows fell off.

Orion review 3/3 had no questions and approved the change. The public comment is https://github.com/junebug-junie/Orion-Sapienform/pull/6136#issuecomment-8284606051

## Restart required

After merge, with Juniper's yes. The pull rebuilds Hub. The map server is a user unit and is restarted from the primary checkout:

```bash
orion/dev_universe/systemd/install.sh
```

That script restarts `orion-dev-universe` (the map, port 8790) and `orion-dev-universe-control` (the control plane, port 8791). The map is down for the restart. Hub Sessions is expected to stay 502 after that restart unless the map answers inside Hub's 8 second timeout. Live old-code reads on 2027-01-01 took longer than 8 seconds, and one timed out at 90 seconds.

Do not run that restart, and do not pull the primary checkout, without her yes.

## Risks / concerns

- Severity: medium
- Concern: Hub Sessions already returns 502 live. On 2027-01-01 at 6:41 AM Mountain, `/sessions.json?limit=1` timed out at 90 seconds and Hub returned 502 in 8.06 seconds. This pull request does not change that timeout. Last typed added 0.274 seconds in process. The watch-loop save takes about 1.2 seconds every 15 seconds on the same executor.
- Mitigation: the restore list is a local command and does not need Hub. After deploy, Hub Sessions is proven only when `/api/dev-universe/sessions?limit=1` returns 200 inside 8 seconds.

- Severity: medium
- Concern: `restore --all` on the real laptop is UNVERIFIED. It opens windows.
- Mitigation: tests check the command shape, including WAYLAND_DISPLAY. A real launch waits for her yes.

- Severity: low
- Concern: an ended table row can still treat `claude "the brief"` as last typed, because the process is gone.
- Mitigation: the restore list reads live processes, so the drop list is not affected. Live table rows skip those launch prompts.

- Severity: low
- Concern: closing every window on purpose leaves the last saved set.
- Mitigation: the empty set freezes rather than clearing. She can ignore the list.

- Severity: low
- Concern: auto-save, Last typed, and the Hub filter are not on the running system.
- Mitigation: after her yes to the restart, check that `on-screen.json` is rewritten, Hub accepts `live=on-screen`, and the table shows Last typed.

- Severity: low
- Concern: `orion/dev_arcs/gather.py` still asks `/sessions.json` for 1000 rows. Running sessions past that cut never reach Orion's arcs page, and the page does not say how many fell off.
- Mitigation: left for a separate change. This pull request does not raise `MAX_LIMIT`.

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/6136
