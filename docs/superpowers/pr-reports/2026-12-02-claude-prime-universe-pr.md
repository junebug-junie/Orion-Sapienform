# PR report: Claude Prime universe, read-only sketch + design

## Summary

- A host-only snapshot builder (`orion/dev_universe/snapshot.py`) reads recent Claude Code transcripts and GitHub. It produces sessions, lineages (galaxies), the bodies they touched (worktrees, PRs, specs, filed issues), and file overlaps between galaxies.
- A small read-only server (`serve.py`) serves a three.js page (`static/universe.*`). You can fly through the map, search it, dock nodes into a context tray you copy into a Claude session, and switch to a flat board view.
- The design doc `docs/superpowers/specs/2026-12-02-claude-prime-universe-design.md` revises the October orchestrator doc. Prime is cc'd on worker traffic and pinged only on flags. Workers hand off every 4 to 7 prompts or at 60% context, and tangents are parked in the handoff page. Orion reads the map in v1 and gets a separate proposal before it can act.
- **Open a live session from the map** (Juniper's option A). Plain `claude` on athena now starts inside its own tmux server, so it keeps running when the SSH window closes. A live session's panel has an **Open this session** button. It opens a browser tab attached to that real session: you type, Claude answers, and closing the tab leaves it running. The terminal is locked by a key, paired once per browser.
- Tests: CI workflow `dev-universe-tests.yml` (pytest + node:test, with aiohttp and tmux). Evals: a live snapshot eval, a puppeteer map smoke, and a puppeteer terminal smoke against a real Claude session.

## Outcome moved

Before this PR, nothing showed which of about 60 recent sessions did what, or where their work overlapped. Now one page shows it, built from the transcripts the sessions already leave. Live: 61 sessions, 59 galaxies, 181 filed issues traced to the session that filed them, and 17 overlaps between galaxies. Prime's node shows 406 open issues, 82 waiting on Juniper, and 28 open PRs.

With the second commit, a live session can be opened from the map too. Before, a session lived in one SSH window; when that window closed, the session was gone from reach. Now it runs in tmux and can be reopened from any paired browser. Sessions started before this change are shown as live but cannot be opened.

## Current architecture

Transcripts were read only by `orion/dev_economics/claude_code_ingest.py`, for affect and cost signals. The 2026-10-29 orchestrator design was never built. Hub has no sessions view.

## Architecture touched

- New package `orion/dev_universe/`. It runs on the host only and touches no service, bus channel, schema registry, env file, or Orion cognition path.
- It reuses `claude_code_ingest._is_real_typed_human_turn` and `_strip_wrapper_tags` to read the human-turn filter.
- Host shell: `scripts/install_claude_tmux.sh` writes a managed block into `~/.bashrc` (backup first, `--uninstall` removes it). **It is installed on athena now.** Escape hatch: `CLAUDE_NO_TMUX=1 claude` or `command claude`. Scripted calls (`-p`, `--version`, subcommands) and shells with no terminal are never wrapped.

## Files changed

- `orion/dev_universe/snapshot.py`: transcript + GitHub parsing into `orion.dev_universe.snapshot.v1`.
- `orion/dev_universe/serve.py`: aiohttp server. It allowlists the Host header, serves whitelisted static files, rebuilds the snapshot when stale (rate-limited), serves live state, pairing, and the terminal page and websocket.
- `orion/dev_universe/live.py`: live sessions from `claude agents --json`, joined to `cc-*` tmux panes by process id. A failed listing reads "unavailable", never an empty success.
- `orion/dev_universe/terminal.py`: bridges a websocket to `tmux -L <cc-name> attach-session` under a pseudo-terminal. Closing detaches.
- `orion/dev_universe/static/terminal.html`, `terminal.js`: the browser terminal (xterm.js).
- `orion/dev_universe/static/vendor/`: xterm.js 5.5.0, addon-fit 0.10.0, three.js 0.160.0, with licenses. Nothing loads from a CDN.
- `scripts/claude_tmux.bash`, `scripts/claude_tmux.conf`, `scripts/install_claude_tmux.sh`: the shell wrapper, its tmux settings, and the installer.
- `orion/dev_universe/evals/terminal_browser_smoke.cjs`: terminal smoke.
- `orion/dev_universe/static/universe.html`, `universe.js`, `universe-core.js`: the page. The pure helpers sit in `universe-core.js` so they can be tested.
- `orion/dev_universe/tests/`, `static/universe-core.test.js`: unit tests.
- `orion/dev_universe/evals/run_snapshot_eval.py`, `universe_browser_smoke.cjs`: live eval and browser smoke.
- `orion/dev_universe/README.md`: how to run it, what each node is, data and privacy.
- `.github/workflows/dev-universe-tests.yml`: CI.
- `docs/superpowers/specs/2026-12-02-claude-prime-universe-design.md`: the design.

## Schema / bus / API changes

- Added: `orion.dev_universe.snapshot.v1`, a host-local JSON file (v1 since Orion r2: GitHub counts live in `repo`, not `prime`; every snapshot carries `overlap_baseline`). It is not a bus schema and is not registered, because nothing consumes it outside this package.
- Removed / Renamed: none.
- Behavior changed: the shared human-turn filter in `orion/dev_economics/claude_code_ingest.py` now rejects `isMeta` harness turns. That filter also feeds Orion's affect and cost readings (`orion-cocreation-signals`); 36 of 1,919 counted turns (3.5% of words) were harness text and now drop out.
- Compatibility notes: the transcript format is Claude Code's internal format. The parser counts bad lines and shows the count in the page header. `PARSER_VERSION` invalidates the cache when the parse rules change.

## Env/config changes

- Added keys: none.
- Removed keys: none.
- Renamed keys: none.
- `.env_example` updated: no.
- local `.env` synced with `python scripts/sync_local_env_from_example.py`: not needed, because no `.env_example` changed.
- skipped keys requiring operator action: none.

## Tests run

```text
PYTHONPATH=. python -m pytest orion/dev_universe/tests -q   -> 45 passed (real tmux round trip included)
node --test orion/dev_universe/static/universe-core.test.js -> 13 pass, 0 fail
orion-static-gates python checks (17) + check_integration_seam + test_agent_contract_docs -> all exit 0
Orion r2 round (keep-up run, athena):
PYTHONPATH=. python -m pytest orion/dev_universe/tests -q   -> 54 passed (5 runs in a row)
PYTHONPATH=. python -m pytest orion/dev_economics/tests -q  -> 77 passed
pytest services/orion-cocreation-signals/tests orion/cocreation -q -> 124 passed (shares the filter)
node tests: not run here (no node on this host); CI runs them and publishes the counts
Orion r3 round (keep-up run, athena):
PYTHONPATH=. python -m pytest orion/dev_universe/tests orion/dev_economics/tests/test_claude_code_ingest.py -q -> 100 passed (twice)
PYTHONPATH=. python -m pytest orion/dev_universe/tests -q -> 63 passed after the review fixes
node --test orion/dev_universe/static/universe-core.test.js (nvm node 20) -> 16 pass, 0 fail; node --check universe.js ok
python scripts/check_cortex_routing.py --require-base -> ok (25 direct model callers, all registered)
test_claude_tmux_hook.py failed 1 of 9 runs on a busy host (passed 6 of 6 alone); timing, not logic
```

## Evals run

```text
PYTHONPATH=. python orion/dev_universe/evals/run_snapshot_eval.py (athena, 14 days)
  sessions 61, galaxies 59, titled_share 1.0, worktree_share 0.902,
  bodies issue 181 / pr 260 / spec 18 / worktree 126, untitled_prs 0, overlaps 17,
  github ok; all 5 checks true
```

## Docker/build/smoke checks

```text
No Docker: host-only tool.
node orion/dev_universe/evals/universe_browser_smoke.cjs http://127.0.0.1:8790 <dir>
  {"ok":true, nodes 706, every galaxy and session drawn, search "inner sky" -> 23 matches,
   dock -> bundle, board view reached, no page errors}
  second commit: {"ok":true, nodes 717, galaxies 61, sessions 63, search 23 matches}
node orion/dev_universe/evals/terminal_browser_smoke.cjs http://100.92.216.81:8790 <key> <live session id> <dir>
  against a real Claude session started by the wrapper in /mnt/scripts/Orion-Sapienform:
  {"ok":true,"target":"cc-main-bd1b","screen_chars":656}; the map panel showed "Live · idle · Open this session";
  the tab showed the Claude Code TUI; after the tab closed, tmux has-session -> still running; prefix -> None.
  The test session was killed afterwards.
Orion r3 round, on commit 2814e577f (a fresh server process, so today's fixes ran):
PYTHONPATH=. python orion/dev_universe/evals/terminal_loopback_smoke.py
  own serve.py on 127.0.0.1 + throwaway cc-* tmux running cat; wrong key 403; pair 302;
  snapshot v1 from real transcripts (104 sessions, repo ok, overlap_baseline present, cost_estimate_usd);
  attach shows the screen; typed input echoes; a second browser sees the same screen;
  deleting the key closed both terminals with 4001 in 2.0 s; /term then 403; live.json paired false;
  attach.jsonl: two attaches (others_attached 0 then 1), two detaches with reason key_rotated.
  Also runs in CI now. Same run with an empty HOME (no transcripts, no gh login): ok, repo unavailable.
tailnet_foreign_peers() on athena's real tailnet: ("ok", []) -> the live server would still start.
NOT run: the browser terminal smoke against the live tailnet server. That server is still the old
process on 9424634cf (v0); restarting it is a deploy step after merge, not a keep-up step.
```

## Review findings fixed

A code review subagent found 8 defects and 1 security gap. No XSS, no path traversal.

- Finding: issues filed by a background REPL script were missed, because the URL arrives in a later Poll result. Live: 12 creates read as 0.
  - Fix: map `(dispatched #N)` to the later `repl-eval` event for N. Text in Write/Edit inputs no longer counts as a create.
  - Evidence: `test_issue_filed_by_a_background_repl_script_is_found`. Live filed-issue count went from 133 to 181.
- Finding: one mention of a worktree beat heavy main-checkout work.
  - Fix: edits decide. Without edits, main wins at 3 times or more the mentions.
  - Evidence: `test_pick_workstream_edits_decide_then_mentions_then_cwd`.
- Finding: overlaps compared workstreams, not galaxies. This missed two sessions in one worktree, and flagged a lineage against itself.
  - Fix: compare galaxies.
  - Evidence: `test_same_worktree_different_galaxies_is_an_overlap`, plus the corrected assertion in `test_build_snapshot_*`.
- Finding: the galaxy id changed when the oldest session aged out, and Refresh then crashed on docked ids.
  - Fix: anchor the id on the lineage root, even when it is outside the window. Prune docked ids after a refresh.
  - Evidence: `test_galaxy_id_survives_its_oldest_session_ageing_out`, node test `docked ids that vanished…`.
- Finding: a shared body was homed on whichever galaxy id sorted first.
  - Fix: home it on the galaxy with the most of its sessions, then the newest.
  - Evidence: node test `a shared body orbits the galaxy with most of its sessions`.
- Finding: nested worktrees got sibling paths.
  - Fix: `worktree_of` returns the real root, and bodies carry `path`.
  - Evidence: `test_worktree_of_names_sibling_nested_and_primary`, node test `context bundle uses the worktree real path`.
- Finding: the open-PR count was capped by the list limit.
  - Fix: run a separate `--state open` query.
  - Evidence: live `open_prs` 28.
- Finding (minor): git branch operator precedence; the 60-file cap was applied before overlaps were computed; GPU memory leaked on refresh; keys stuck after the window lost focus; link schemes were not checked.
  - Fix: all five fixed.
  - Evidence: `test_session_output_caps_files_but_overlap_sees_them_all`, node test `only GitHub links become clickable`.
- Finding (security, medium): there was no Host check, so a DNS-rebinding page could read prompts, and `?refresh=1` could be spammed.
  - Fix: Host header allowlist (bind address, localhost, `--allow-host`), and forced refresh limited to one per 15 s.
  - Evidence: `test_foreign_host_header_is_refused`, `test_forced_refresh_is_rate_limited`.
- Finding: two tests could pass for the wrong reason (an always-true assertion, and a monkeypatch that never applied).
  - Fix: rewrote both. `branch_of` now resolves at call time.

### Second review (open-session commit)

A security-focused review subagent found 3 must-fix issues and several smaller ones. Name injection, DNS rebinding, XSS, zombie clients, and bypass for scripts and tools were clean.

- Finding (security, high): the Origin check ignored the port. A page on another port of athena is same-site to the browser, so it gets the cookie and could open a session.
  - Fix: the Origin must match scheme, host and port exactly. The websocket also needs a short-lived token that only the `/term` page carries (HMAC of name and expiry, 10 minutes), so the cookie alone is not enough. The page sends a strict CSP.
  - Evidence: `test_terminal_needs_pairing_exact_origin_page_token_and_a_real_cc_session` (same host, port + 1 -> 403; no token, wrong-name token, expired token -> 403).
- Finding (security, medium): xterm.js and three.js loaded from a CDN with no integrity hash, on the same origin as the shell.
  - Fix: vendored into `static/vendor/`, served from a whitelist. CSP `script-src 'self'` on the terminal page.
  - Evidence: `test_vendored_scripts_are_served_and_others_are_not`, `test_no_page_loads_third_party_script`.
- Finding: tmux's prefix key Ctrl+B took Claude's own Ctrl+B, and gave a paired browser a way to open a plain shell window.
  - Fix: `prefix None`, `prefix2 None`, and every prefix binding removed.
  - Evidence: `test_claude_tmux_conf_turns_the_prefix_off_in_real_tmux` loads the real config into real tmux.
- Finding: the installer could drop part of `~/.bashrc` (unbalanced markers), glue its marker onto a last line with no newline, replace a symlinked `.bashrc`, and made no backup on uninstall.
  - Fix: refuse on unbalanced markers, add a newline, write in place, back up both ways.
  - Evidence: `test_installer_refuses_unbalanced_markers`, `test_installer_handles_missing_final_newline`, `test_installer_keeps_a_symlinked_bashrc_a_symlink`.
- Finding: a big paste blocked the event loop; the output queue had no limit; a malformed resize killed the connection; typed text shaped like a resize was swallowed; pty file descriptors leaked if tmux failed to start.
  - Fix: non-blocking pty writes, read pause above 256 queued frames, control messages only as NUL-prefixed binary frames with checked numbers, descriptors closed on failure.
  - Evidence: `test_bridge_round_trip_and_detach_keeps_session` (malformed resizes, JSON-looking text, a 200 KB paste, then more input), `test_parse_control_rejects_malformed`.
- Finding: a wedged tmux server could hang every SSH login; any unknown subcommand was wrapped and lost its output; name collisions were possible.
  - Fix: 1-second timeouts on the login check; wrap only no arguments, flags first, or a prompt with a space; 16 random bits and a retry when the name exists.
  - Evidence: `test_scripted_and_subcommand_calls_run_claude_directly[some-new-subcommand]`, `test_a_prompt_argument_is_wrapped`.
- Finding (low): the key directory was not 0700, and a loosened key file was not tightened.
  - Fix: both set on every start.
  - Evidence: `test_key_file_is_private_and_stable`.
- Not fixed, ticketed in #4199: `claude ...; echo $?` reports tmux's exit code; pairing cannot be revoked per browser (rotate by deleting the key file); `/live.json` shows session names and folders to the tailnet without pairing.

Orion's first review (round 1, answered by an unattended keep-up run), fixed in `fix(dev-universe): Orion r1 on #4192`:

- Finding: the README said deleting the key file rotates it, but the server held the key in memory until restart, and an attached terminal stayed open.
  - Fix: `KeyFile` re-reads the key when the file changes; each open terminal checks every 2 s and closes (code 4001) on rotation, and fails closed if the key cannot be read.
  - Evidence: `test_key_file_rotates_without_restart`, `test_deleting_the_key_unpairs_browsers_and_closes_open_terminals`, `test_key_watcher_fails_closed_when_the_key_cannot_be_read`.
- Finding: red threads showed brightness only, and their count had no baseline.
  - Fix: the panel shows shared-file count and Jaccard; `run_snapshot_eval.py` prints a shuffled baseline. Live 2026-12-02: one shared file is chance (20 seen, 26.7 shuffled); two or more is not (5 seen, 1.3 shuffled, p = 0.004).
  - Evidence: node test `an overlap thread names its shared-file count and Jaccard value`; eval output.
- Finding: CI did not run `orion/dev_economics/tests`, though the map reuses its human-turn filter.
  - Fix: `dev-universe-tests.yml` runs them and triggers on `orion/dev_economics/**`.
- Finding: terminal tests left dead `cc-test-*` sockets in the live tmux folder that the map and the SSH login check scan.
  - Fix: tests use a private `TMUX_TMPDIR`.
- Finding: the CDN test checked four named files only.
  - Fix: it now checks every non-vendored served file for remote script, style and module loads.
- Design rules added: Patch 1 never proxies `/term` through Hub (#4193 comment); Patch 4 fetches over HTTP, never mounts the key folder, registers in `organs.yaml`, and guards `snapshot.prime` (#4250).


### Ended sessions were vanishing (Juniper, 2026-12-02 11:41Z)

Juniper reported lost sessions: `claude-reopen` said nothing was waiting. Evidence from athena: four wrapped sessions (cc-main-1147, -81a9, -9f40, -9c14) ended between 11:00 and 11:46. In each one Claude itself exited (its transcript ends with the normal exit records; no out-of-memory kill; cc-main-9f40 had survived its SSH logout at 10:05 by 1.5 hours). Because Claude was the only program in the pane, tmux closed the session with it, and nothing recorded the session id. `claude-reopen` also hid a session that was open in another window. I can't tell why each Claude exited, because nothing saved it.

- Fix: tmux keeps the pane when Claude exits (`remain-on-exit`), with a message; Enter closes it. A `session-created` hook copies the session id from `~/.claude/sessions/<pid>.json` while Claude runs, and a `pane-died` hook saves id, folder, time and exit status to `~/.orion/dev-universe/ended/`. `claude-reopen` (also `claude-resume`) lists running, open-elsewhere, ended and recently closed sessions, and resumes an ended one by id. The wrapper returns Claude's exit status (closes item 1 of #4199).
- Evidence: `test_ended_session_keeps_its_pane_and_saves_its_session_id` (real tmux), `test_wrapper_returns_claudes_exit_status_not_tmuxs`, `test_claude_resume_is_the_same_as_claude_reopen`, installer test checks the hook path. Live: a real Claude started with the installed config, `/exit` → pane kept with "Claude ended", saved `session=eb4acfb7-…`, listed as ended; Enter from an attached client closed it; then listed as closed with the same id.

### Orion r2 (keep-up run, standing in for the author session)

- Finding: harness text (`[Earlier usage-limit notes no longer apply ...]`) passed the typed-turn filter; 8 sessions showed it as `last_prompt`, and the same filter feeds Orion's affect and cost readings.
  - Fix: reject `isMeta: true` user turns. Survey of 169 transcripts: 296 such turns, none typed by Juniper. `PARSER_VERSION` 5 re-parses cached sessions.
  - Evidence: `test_harness_meta_turn_is_not_juniper_prose` (fails without the rule), `test_is_meta_false_is_still_typed`; a live build on athena left no injected `last_prompt`.
- Finding: the overlap baseline lived in a code comment and a prose sentence from one day.
  - Fix: `overlap_baseline()` in `snapshot.py` runs on every build (0.18 s on 84 sessions) with full file lists; the panel prints it via `baselineText()`.
  - Evidence: `test_snapshot_carries_its_own_overlap_baseline`, node test for `baselineText`. Live build: 1+ files 23 seen vs 30.3 chance; 2+ files 6 seen vs 1.6 chance, p < 0.005.
- Finding: Prime's panel showed GitHub counts as if Prime's; a `status == running` guard would drop real counts.
  - Fix: snapshot v1 moves counts to `repo` with `fetched_at`; `prime` holds only status. #4250 rule 3 updated.
- Finding: the key-change check used inode, size and mtime; every key is 43 characters.
  - Fix: `KeyFile.current()` reads the file contents on every call.
  - Evidence: `test_key_file_rewrite_in_place_with_same_size_and_mtime_rotates` (fails on the old code).
- Finding: `test_ended_session_keeps_its_pane_and_saves_its_session_id` failed about 3 runs in 4: the hook created the `.txt` file empty and filled it after, so a reader saw nothing. `claude()` reads its exit status from the same file.
  - Fix: write `.txt.tmp`, then rename. 5 of 5 runs pass.
- Finding: Orion cannot run the tests.
  - Fix: CI publishes pass/fail counts as check-run annotations, readable without a login on this public repo.
- Code review of e5b379cc4 (subagent): no material findings. Five small notes, all fixed in the next commit: `(p 0)` now prints `p < 1/trials`; the cap test now has a file shared past the 60-file cap; the `isMeta` comment names the subagent mid-turn case it drops; CI steps use `!cancelled()`; this report said v0.
- README now lists every field the unpaired snapshot exposes (cost estimate, cwd, branch, model, transcript path) and who can read it.

### Orion r3 (keep-up run, standing in for the author session)

- Finding: CI `Static repo gates` failed: the cortex routing gate (#4140, merged since) flags `live.py`'s `claude agents --json` as a model call.
  - Fix: a `decided` entry in `config/integration/cortex_routing.yaml`. The call lists sessions; it sends no prompt.
  - Evidence: `check_cortex_routing.py --require-base` -> ok.
- Finding: nothing checked the "only Juniper's devices on the tailnet" premise behind the unpaired snapshot.
  - Fix: `serve.py` refuses a non-loopback bind when a peer belongs to another login, is shared in, or `tailscale status` cannot be read. `--allow-foreign-peers` overrides.
  - Evidence: `test_tailnet_check_*`, `test_main_refuses_a_tailnet_bind_with_foreign_or_unknown_peers`; real tailnet reads clean.
- Finding: `cost_usd` read as a bill, and summing it double counts: a continued session starts from its parent's total. At least $475.67 of $4,723.90 on 2026-12-02, in 5 sessions.
  - Fix: field renamed `cost_estimate_usd`; the map shows "est. $N (not a bill)" and "includes the session it continues"; README says never sum it. `PARSER_VERSION` 6 so old cache records are re-parsed. Exact own cost and billing check: #4306.
- Finding: two browsers on one session mix their typing into Juniper's transcript, with no record.
  - Fix: `attach.jsonl` (mode 600) logs each attach and detach: time, tmux name, User-Agent, address, Origin, others attached, detach reason.
  - Evidence: `test_every_attach_and_detach_is_logged_with_the_browser`, `test_detach_reason_when_the_tmux_side_ends_first`, rotation test asserts `key_rotated`, loopback smoke.
- Finding (from the smoke): the first attach-log version recorded the browser's close reply (1000) for a rotation cut.
  - Fix: the server records its own reason. Smoke now shows `key_rotated`.
- Finding: the isMeta change's effect on Orion's affect reading was measured only as corpus word counts.
  - Evidence: the producer's own scoring, 15-minute windows, all history: 61 of 3,262 turns dropped, 0.8% of words; the swear count changed in no window; 7 harness-only windows go from 0.0 to no data. The two wrapped real-word cases are in this lane too, neither held a swear. Live: #4307.
- Design: Patch 4 rules 4 (v1 only) and 5 (freshness: refuse over 600 s old, one plain GET) added; also on #4250.
- Code review of the r3 commits (subagent): no correctness bugs; counter, rotation race, cache bump, escaping and CI step checked. Four small findings:
  - `--host 0.0.0.0` or a LAN address passed the tailnet check and served the map to the LAN. Fix: refuse any host that is neither loopback nor a Tailscale address (100.64.0.0/10, fd7a:115c:a1e0::/48) unless `--allow-foreign-peers`. Evidence: `test_main_refuses_any_address_the_tailnet_check_cannot_cover`.
  - A bridge error or shutdown logged `session_ended`, and a second cancel could lose the detach line. Fix: reasons `bridge_error` and `server_stopped`; the detach line is written before any await. Evidence: `test_detach_is_logged_with_a_reason_when_the_bridge_fails`.
  - The smoke left dead tmux socket files and could leak processes on a timeout. Fix: cleanup in `finally`, kill on timeout, socket file removed, server output printed on failure. Evidence: rerun leaves nothing behind.
  - For the human reviewer: the new `decided` entry for `live.py` in `cortex_routing.yaml` was written by this keep-up agent, not by Juniper. It is decided only if Juniper agrees when she merges.
- Tailscale-tagged peers have a different UserID, so the check refuses them too (fails closed). None today.

## Restart required

```text
Restart the map server after merge so it serves snapshot v1 (the running one, PID 1682499, is an
unmanaged child of session 0ec53823 on commit 9424634cf, with this worktree as its working folder;
#4193 replaces it with a unit). Owner: the agent that does the post-merge deploy. Run it from the
primary main checkout, never a worktree (pruning the worktree would break the running page):
cd /mnt/scripts/Orion-Sapienform && PYTHONPATH=. .venv/bin/python -m orion.dev_universe.serve --host 100.92.216.81 --port 8790 --allow-host athena
It exits with code 2 if the tailnet holds a device of another login. Until #4193, if the session
that started it ends, the map goes dark and nothing restarts it.
orion-cocreation-signals rebuilds from the post-pull resolver (shared filter changed); verify with #4307.
New SSH shells pick up the claude-in-tmux wrapper. Sessions already running are not moved.
```

## Risks / concerns

- Severity: low.
  - Concern: anyone on the tailnet can read `/snapshot.json` and `/live.json` without pairing: first and last typed prompts (200 characters), cost estimates, folders, branches, models and transcript paths.
  - Mitigation: on 2026-12-02 all 10 tailnet peers are under Juniper's one login; Orion reads it on purpose. The Host allowlist stops browser rebinding. Bind to 127.0.0.1 to keep it on the host only. If anyone else's device joins, both routes move behind pairing first (#4199).
- Severity: low.
  - Concern: the transcript format can change without notice.
  - Mitigation: bad lines are counted and shown in the page header. The eval fails at 50 or more bad lines.
- Severity: medium.
  - Concern: the Open button is a real terminal into a Claude session that can run commands as athena.
  - Mitigation: pairing key (file mode 600), Host allowlist, exact Origin, per-page token, cc-* names only, tmux prefix off, vendored scripts with CSP. Anyone with the key file on athena can pair.
- Severity: low.
  - Concern: the wrapper changes how plain `claude` starts on athena.
  - Mitigation: `CLAUDE_NO_TMUX=1`, `command claude`, or `scripts/install_claude_tmux.sh --uninstall`. Scripted calls are never wrapped.
- Billing for Agent SDK workers is UNVERIFIED. The design blocks Patch 2 on checking it.
- Issues opened: #4193 (Patch 1: live map in Hub), #4199 (exit code, per-browser revoke, unpaired live.json), #4249 (session-start hook caps open tickets at 300; real count 432), #4250 (Patch 4 rules), #4306 (cost estimate double counts, not checked against billing; needs Juniper), #4307 (verify live: isMeta reaches Orion's affect reading). Issues closed: none.
- The tailnet check runs once, at start. A device of another login that joins later is caught only at the next restart.
- The browser terminal smoke has not run against the live tailnet server on the new code. The loopback smoke covers the same server code path. UNVERIFIED live until the restart.
- CI: all 13 checks passed on c24bd0dac (the cortex routing failure is fixed).

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/4192
