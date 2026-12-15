# Session roster: Cursor sessions, human titles, sessions table with Resume, Hub tab, always-on server

Fixes #4193

## Summary

- The Claude universe map now also shows **Cursor agent sessions** (teal galaxies, labelled "Cursor ·"), parsed from `~/.cursor/projects/*/agent-transcripts/`.
- Every session has a **human title**: Claude's `/rename` title, then Claude Code's own generated title, then the first prompt. Headless runs (`claude -p`) are named by the PR they worked on. Cursor uses the cursor-agent chat name, then the first prompt.
- New **sessions table** at `/sessions` (data at `/sessions.json`). It has the newest 100 sessions with metadata, filters, and an action per row: **Open** for a running cc-* tmux session, **Resume** for an ended one, and **Copy command** always. Resume starts `claude --resume` or `cursor-agent --resume` in a new cc-* tmux, behind the same pairing lock as the browser terminal.
- New **Hub "Sessions" tab**. Hub reads `/sessions.json` on its own server, because https Hub cannot fetch http. Open and Resume open the map server's own page in a new tab. Hub never proxies the terminal, pairing, token or resume routes, and a test checks that.
- The server can now **run permanently** as a systemd user unit. The branch adds the unit and an installer, and does not install them. **Freshness:** SessionStart and SessionEnd hooks, plus a folder watcher, list a new session within about 8 s.

## Outcome moved

Before this patch Juniper could see only Claude sessions, as a 3D picture. Many showed only a prompt snippet or an id, and an ended session had no way back in from the browser. Now one table lists 330 sessions over the last 14 days (191 Claude, 139 Cursor), and every one has a readable title. An ended session is one click from a live terminal.

## Current architecture

`orion/dev_universe/serve.py` is an aiohttp map server on athena (`100.92.216.81:8790`), started by hand. It serves a 3D map (`/`), `/snapshot.json`, `/live.json`, and a paired browser terminal (`/term`) that attaches to running cc-* tmux sessions. `snapshot.py` parsed Claude Code jsonl transcripts only. The snapshot was rebuilt when it aged out (TTL), so a new session could take minutes to show.

## Architecture touched

- **Map server** (`orion/dev_universe/`):
  - A new Cursor parser.
  - Title precedence.
  - The sessions table module and page.
  - The resume launcher.
  - `POST /resume` and `GET /sessions/token`.
  - A freshness watcher.
  - A systemd unit and installer.
- **Claude Code hooks** (`.claude/settings.json`): SessionStart and SessionEnd touch `~/.orion/dev-universe/poke`.
- **Hub** (`services/orion-hub`): a new env key `HUB_DEV_UNIVERSE_URL`, the route `GET /api/dev-universe/sessions`, and the Sessions tab.
- **Cortex routing registry:** a `decided` entry for `orion/dev_universe/resume.py`. It starts Juniper's own interactive `claude --resume`, and sends no prompt from code.

## Files changed

- `orion/dev_universe/cursor_sessions.py` (new): Cursor transcript parser, store.db chat names (read-only, `immutable=1` for WAL files), slug to folder.
- `orion/dev_universe/snapshot.py`: `source`, `display_title`, `title_source`, `custom_title`, `ai_title`, `cli_resumable`, `scripted_prompt` fields; `apply_titles`; GitHub title cache; branch lookup cache; PARSER_VERSION 7.
- `orion/dev_universe/sessions_table.py` (new): rows, live state, resume plan and refusal reasons, filters, payload.
- `orion/dev_universe/resume.py` (new): cc-* naming, tmux argv (login bash, argv list), systemd scope, env scrub.
- `orion/dev_universe/live.py`: `tmux_resumed` finds sessions resumed into cc-* tmux.
- `orion/dev_universe/serve.py`: `/sessions`, `/sessions.json`, `/sessions/token`, `POST /resume`, FreshnessWatch, snapshot cache fixes.
- `orion/dev_universe/static/sessions.html`, `sessions.js`, `sessions-core.js` (+ test): the table page.
- `orion/dev_universe/static/universe.js`, `universe-core.js`, `universe.html`: Cursor colours and legend, display titles, link to the table, reload on a new snapshot.
- `orion/dev_universe/systemd/orion-dev-universe.service`, `install.sh` (new): the user unit and installer.
- `scripts/hooks/dev_universe_poke.py` (new), `.claude/settings.json`: the poke hook.
- `orion/dev_universe/evals/run_snapshot_eval.py`: title and source metrics; `sessions_browser_smoke.cjs` (new).
- `orion/dev_universe/tests/test_cursor_sessions.py`, `test_sessions_table.py`, `test_resume_route.py` (new); `test_snapshot.py`.
- `services/orion-hub/scripts/dev_universe_routes.py` (new), `scripts/main.py`, `app/settings.py`, `.env_example`, `docker-compose.yml`, `templates/index.html`, `static/js/app.js`, `static/js/dev-sessions.js` (+ test), `tests/test_dev_sessions_hub_tab.py` (new).
- `config/integration/cortex_routing.yaml`: decided entry for resume.py.
- `.github/workflows/dev-universe-tests.yml`: runs the new node test; triggers on the poke hook.
- `orion/dev_universe/README.md`, `docs/superpowers/specs/2026-12-02-claude-prime-universe-design.md`: docs and a Patch 1 as-built note.

## Schema / bus / API changes

- Added:
  - HTTP `GET /sessions`, `GET /sessions.json` (schema `orion.dev_universe.sessions.v1`), `GET /sessions/token`, and `POST /resume` on the map server.
  - Hub `GET /api/dev-universe/sessions`.
  - Snapshot session fields: `source`, `display_title`, `title_source`, `custom_title`, `ai_title`, `cli_resumable`, `scripted_prompt`.
  - The galaxy `source` field, and `snapshot_built_at` in `/live.json`.
- Removed: none.
- Renamed: none.
- Behavior changed: galaxy labels use `display_title`; the snapshot includes Cursor sessions.
- Compatibility notes:
  - All fields are additive.
  - `session_brief.py` looks rows up by id only.
  - `orion/dev_economics` does not read the snapshot.
  - No bus channel or schema registry change.

## Env/config changes

- Added keys: `HUB_DEV_UNIVERSE_URL` (orion-hub), default `http://100.92.216.81:8790`.
- Removed keys: none.
- Renamed keys: none.
- `.env_example` updated: yes, `services/orion-hub/.env_example`, plus the same default in docker-compose and settings.
- local `.env` synced with `python scripts/sync_local_env_from_example.py`: yes. `--all-keys orion-hub` was run (backup `~/.orion/env-backups/orion-hub.env.20261208T041017Z`), and `--check` is ok for this HEAD.
- skipped keys requiring operator action: none.

## Tests run

```text
PYTHONPATH=. python -m pytest -q orion/dev_universe/tests              -> 155 passed
node --test orion/dev_universe/static/sessions-core.test.js \
            orion/dev_universe/static/universe-core.test.js \
            services/orion-hub/static/js/dev-sessions.test.js            -> 26 pass, 0 fail
PYTHONPATH=. python -m pytest -q orion/dev_universe/tests (after Orion's round 1)  -> 161 passed
cd services/orion-hub && python -m pytest -q tests/test_dev_sessions_hub_tab.py tests/test_hub_surface_nav.py tests/test_hub_panel_reachability.py -> 19 passed
node --test (three files, after round 1)  -> 27 pass, 0 fail
sessions_browser_smoke.cjs on 127.0.0.1:8799 after round 1 -> ok (100 rows titled; paired: 1 Resume, 9 Open)
cd services/orion-hub && python -m pytest -q tests/test_dev_sessions_hub_tab.py   -> 10 passed
  (includes: no Hub route reaches /term, /term/ws, /pair, /sessions/token or /resume, scanned over every route;
   the route module's only upstream path is /sessions.json; LAN client gets 403)
cd services/orion-hub && python -m pytest -q tests/test_hub_surface_nav.py tests/test_hub_panel_reachability.py -> 8 passed
python -m pytest -q tests/scripts/test_session_agent_board_hooks.py tests/scripts/test_cursor_bridge.py -> 33 passed
python3 scripts/check_cortex_routing.py      -> ok (25 direct model callers, all registered)
python scripts/check_integration_seam.py      -> OK
python3 scripts/check_env_template_parity.py  -> PASS
systemd-analyze --user verify orion/dev_universe/systemd/orion-dev-universe.service -> clean
git diff --check                              -> clean
```

## Evals run

```text
PYTHONPATH=. python orion/dev_universe/evals/run_snapshot_eval.py   (live, athena, 14-day window)
  sessions 330 (claude 191, cursor 139), galaxies 272
  display_titled_share 1.0, id_only_title_share 0.003 (1 session)
  title sources: claude rename 33, claude_title 71, first_prompt 31, headless_pr 53, headless_prompt 2, id 1;
                 cursor first_prompt 139 (every Cursor chat name on athena is the default "New Agent")
  checks: all 7 true (sessions_present, titled_share_ge_0_8, worktree_share_ge_0_5, github_ok,
          bad_lines_lt_50, display_titled_share_eq_1, id_only_titles_le_0_05)
  overlap_baseline: skipped -- predates this branch (also skipped with Claude sessions only); issue #4675
```

## Docker/build/smoke checks

```text
Live smokes against a scratch map server on 127.0.0.1:8799 built from this branch (real ~/.claude and ~/.cursor):
- /sessions.json: 330 sessions, 0 empty titles, github ok, live ok.
- sessions_browser_smoke.cjs: pass. 100 rows, all titled, both sources, source filter, Copy, and pairing turns on 11 Resume and 8 Open buttons. It never clicks Resume.
- universe_browser_smoke.cjs: pass. 330 sessions, 272 galaxies; screenshots show teal Cursor galaxies, the legend and the table link.
- Freshness: poke to new snapshot in 3.3 to 7.3 s. A real interactive claude, started in a new cc-* tmux with this branch's SessionStart hook, was listed as live and openable 7.8 s after start.
- /sessions/token: 403 unpaired, 200 paired.
- POST /resume refused, as designed:
  - a running session: 409 "Already running";
  - a session whose worktree is gone: 409;
  - a wrong Origin: 403;
  - a Cursor app chat: 409.
- Real resume of a throwaway claude -p session via resume.launch, run after the review fixes:
  - tmux cc-resume-probe-e6c5 was started inside a tmux-spawn systemd scope;
  - the pane ran "claude --resume ce43c409-...";
  - PYTHONPATH was absent and nvm's node was on PATH.
  - The probe was killed afterwards.
- Real ~/.cursor/chats: all 16 store.db files read (7 before the WAL fix).
Hub was not rebuilt (deploys happen after merge). The Hub tab is covered by unit tests only.
```

## Review findings fixed

The code review ran in a subagent, by hand, because no /code-review skill is installed. It found no blockers and 4 major findings. All are fixed.

- Finding: Resume was allowed when the live list could not be read (state "unknown"), so a running session could be started twice.
  - Fix: Resume is refused when the state is unknown, and the row says why. Copy command stays.
  - Evidence: `test_unreadable_live_list_says_unknown_not_ended_and_refuses_resume`.
- Finding: a resumed session inherited the map server's systemd environment: `PYTHONPATH` pointing at the main checkout, and no nvm `node`.
  - Fix: `resume.child_env` drops the unit's keys. The pane runs `bash -lic 'exec "$@"' _ claude --resume <id>`, which gives Juniper's login PATH and keeps the argv a list.
  - Evidence: `test_child_env_drops_the_map_servers_own_keys`, plus the live probe above (no PYTHONPATH, nvm on PATH).
- Finding: Hub listens on 0.0.0.0:8080, so its new route would have shown session prompts and folders to the LAN. The map server refuses to do that.
  - Fix: the route answers only loopback (where tailscale serve forwards Hub's https) and Tailscale addresses. Others get 403.
  - Evidence: `test_proxy_answers_only_loopback_and_tailnet_clients`.
- Finding: 9 of 16 real Cursor store.db files are WAL mode with no `-shm` file and failed to open read-only.
  - Fix: retry with `immutable=1`.
  - Evidence: `test_wal_mode_store_without_shm_file_is_still_read`; live 16 of 16 read.
- Finding (minor): the scope fallback could start tmux inside the unit's own cgroup, so the next unit restart would kill it, or report an error for a session that did start.
  - Fix: no fallback under systemd (`INVOCATION_ID`). Fallback happens only on a bus error and only if the session did not start. A non-zero exit with a running session counts as started.
  - Evidence: `test_launch_never_falls_back_outside_a_scope_under_the_unit`, `test_launch_does_not_retry_when_the_first_try_started_the_session`.
- Finding (minor): a Cursor chat running outside tmux showed as "ended", so Resume could start a second writer on it.
  - Fix: a Cursor transcript written in the last 3 minutes reads "unknown", and Resume is refused.
  - Evidence: `test_recently_written_cursor_chat_is_unknown_not_ended`.
- Finding (minor): `SnapshotCache.parsed` could pair old bytes with a new mtime.
  - Fix: bytes and mtime are read under one lock.
  - Evidence: the suite still passes.
- Finding (minor): a failed watcher rebuild dropped the change.
  - Fix: `pending` clears only after a good build.
  - Evidence: the suite still passes.
- Finding (minor): the linger warning did not say that resumed sessions also stop at logout.
  - Fix: the installer now says so.
  - Evidence: the installer warning text.
- Finding (minor): Copy did nothing on plain-http Hub.
  - Fix: a textarea fallback.
  - Evidence: `node --check`. UNVERIFIED in a browser.
- Finding (minor): the Cursor slug was mapped to the wrong folder when a folder name holds "-".
  - Fix: the slug is resolved against real folders.
  - Evidence: a new case in `test_slug_and_time_parsing`.
- Nits fixed:
  - Hub reports non-JSON upstream errors (`test_proxy_reports_a_non_json_upstream_answer`).
  - Table PR and issue links must be https github.com (`safeUrl` test).
  - The map's resume line is shell-quoted.
  - Refused resumes are logged to attach.jsonl.

## Orion's review (round 1) fixed

- Headless runs (`claude -p`, entrypoint `sdk-cli`, mostly Orion's PR keep-up) are marked with `headless: true`, a `kind_label` and an amber badge. They are hidden by default, with a filter to show them. They get no one-click Resume: their `--disallowedTools` denies are not in the transcript, so a resume would widen their tool rights. Copy command stays, with that note. Live 06:21Z: 110 of 337 sessions are headless; none are resumable.
- `resume_launch`, `resume_failed` and `resume_refused` all log the remote address, Origin and user agent.
- An unpaired reader, and Hub, get headless prompts and titles cut to 80 characters (live: max 80). The README privacy section now lists all three open routes and says the pairing key now also starts agents. Issue #4199 has a comment on the wider reach.
- With no chance floor, the overlap panel now says "No chance floor computed (...; issue #4675)" and that one shared file can be a coincidence. The README matches.
- The cortex routing entry now has `ref: "#4685"` and `decided_by` "juniper, by merging PR #4685". **Juniper's merge of this PR is the decision for that entry.** `test_resume_never_passes_a_prompt` fails if a later patch adds a prompt to Resume.
- Every Resume row says the session stops at logout while linger is off (read at server start). Linger is a needs-juniper ask: issue #4697.
- Freshness cost, measured 06:11Z on athena:
  - A warm rebuild takes 1.7 to 1.8 s. A cold rebuild into an empty cache, with a GitHub fetch, takes 25.6 s.
  - GitHub was fetched once across 4 rebuilds. The `github.json` cache lasts one TTL, 120 s by default.
  - Rebuilds are capped at one per 4 s (`WATCH_MIN_REBUILD_SECONDS`).
  - The watched signature moved once in 300 s of normal use.
- The poke hook reads stdin for at most 0.2 s, so an open stdin no longer holds it. A test runs it with a foreign, read-only HOME and an open stdin: it exits 0 in under 2 s and writes nothing.

## Orion's review (round 2) fixed

- There is one headless predicate, `snapshot.is_headless`: entrypoint `sdk-cli`, or a scripted prompt with no typed prompt. It picks the "headless:" title, and the sessions table uses the same function for the flag, the badge, prompt clipping and the Resume refusal. A test covers a session with no entrypoint and a scripted prompt.
- Live join on athena (08:08Z). Keep-up runs do not record session ids, so their `~/.orion/review_keepup/*.job.json` prompts were matched to transcripts.
  - 190 job files hold 75 distinct prompts, and all 75 were found in transcripts: 216 transcripts in all.
  - 114 of them are in the snapshot. All 114 are flagged headless: 0 misses.
  - 0 rows are titled "headless:" without the flag, and 0 headless rows are resumable.
  - The other 102 are dropped by the existing filter for sessions with no typed prompt, no edits and no PR. They only replied on an Orion thread, so they never reach the table.
- Cursor CLI resume could not be run before merge, because the CLI needs Juniper's login. It is post-merge check 6.

## Needs Juniper

- `cursor-agent login` (opens a browser), then post-merge check 6.
- `sudo loginctl enable-linger athena`: without it, the unit and every resumed session stop when athena's last login ends. Issue #4697.
- Merging this PR is also the decision for the `orion/dev_universe/resume.py` entry in `config/integration/cortex_routing.yaml`.

## Post-merge live checks (UNVERIFIED until deploy)

1. `systemctl --user is-active orion-dev-universe` prints `active` after `orion/dev_universe/systemd/install.sh --replace`, and `ss -ltnp 'sport = :8790'` shows the unit's python.
2. `docker exec orion-hub python -c "import httpx; r = httpx.get('http://100.92.216.81:8790/sessions.json?limit=1'); print(r.status_code, r.json()['counts'])"` prints 200 and counts (the Hub container reaches the map server).
3. `curl -s -o /dev/null -w '%{http_code}' https://athena.tail348bbe.ts.net/api/dev-universe/sessions?limit=1` from a tailnet device prints 200. Hub's log line for that request shows the client IP Hub saw (expected `127.0.0.1`, from tailscale serve).
4. `curl -s -o /dev/null -w '%{http_code}' http://<athena LAN IP>:8080/api/dev-universe/sessions` from a LAN device that is not on the tailnet prints 403.
5. The Hub Sessions tab renders rows. Copy works on http Hub.
6. Cursor CLI resume, once (Orion r2). Blocked before merge: on 2026-12-08 08:03Z, `cursor-agent -p --mode ask "say hi"` on athena answered "Authentication required. Please run 'agent login' first", although `cursor-agent status` said logged in. Logging in opens a browser, so Juniper runs `cursor-agent login` first. Then, in a scratch folder whose path contains "Orion-Sapienform" (the snapshot only reads those projects), run `cursor-agent -p "say ok"`, then rebuild and check that its row has `cli_resumable: true` and Resume opens it with `cursor-agent --resume <id>`. The id format is already proven on disk: all 16 cursor-agent chat ids under `~/.cursor/chats/*/<id>/store.db` equal a transcript folder name under `agent-transcripts/<id>/`. None is in the 14-day window, so the button has never been clicked.

## Restart required

```bash
# After merge, from the primary main checkout (git pull first). Replaces the hand-started server on :8790 with the unit:
orion/dev_universe/systemd/install.sh --replace
# Linger is "no" for athena: without it the unit and resumed sessions stop when the last login ends. For Juniper (sudo):
sudo loginctl enable-linger athena
# Hub picks up the Sessions tab and HUB_DEV_UNIVERSE_URL:
scripts/safe_docker_build.sh orion-hub up -d --build
```

The SessionStart and SessionEnd hooks work as soon as `.claude/settings.json` is on main. There is no need to re-run `scripts/install_claude_tmux.sh`.

## Risks / concerns

- Severity: medium
  - Concern: Resume starts a real `claude` process from a browser click. It is locked by pairing cookie, exact Origin, Host check and a page token. The folder always comes from the snapshot, never the request.
  - Mitigation: every launch and every refusal is logged to `~/.orion/dev-universe/attach.jsonl`; tests cover each refusal.
- Severity: low
  - Concern: Cursor resume through `cursor-agent --resume` is UNVERIFIED live. Every Cursor chat in the 14-day window was made in the Cursor app (no CLI store.db), so Resume correctly refuses them and only Copy is offered.
  - Mitigation: the refusal reason is on the row.
- Severity: low
  - Concern: the Hub tab inside a running Hub is UNVERIFIED. Hub was not rebuilt. Whether the Hub container reaches `100.92.216.81:8790` is also unproven; it uses host networking, so it should.
  - Mitigation: unit tests plus the post-merge deploy.
- Severity: low
  - Concern: the systemd unit has not been run (by design: not installed). The hand-started server on :8790 keeps running until install.
  - Mitigation: `install.sh --check` and `systemd-analyze verify` pass.
- Severity: low
  - Concern: the CORS step from the task was deliberately not done. Hub reads the map server server-side, so no CORS header is needed. Adding one would only widen who can read `/sessions.json`.
- Issues opened:
  - issue #4675: overlap baseline is skipped (predates this branch).
  - issue #4697: enable linger for athena (needs-juniper).
  - issue #4676: the https Hub cannot frame the http map (needs-juniper).
- Issues closed: issue #4193 by this PR.

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/4685

🤖 Generated with [Claude Code](https://claude.com/claude-code)
