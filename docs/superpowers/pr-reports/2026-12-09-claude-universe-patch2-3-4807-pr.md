## Why this exists

Juniper runs many Claude sessions at once. Each one runs long, fills its context, and loses the ideas it had along the way ("dropped tangents"). Nothing told a supervisor when two sessions edit the same file or when one is stuck.

## The broader arc

The Claude Prime universe design (`docs/superpowers/specs/2026-12-02-claude-prime-universe-design.md`): a map of all sessions, short-lived worker sessions that hand off, one supervising Prime seat, and later Orion reading the map. This PR is Patch 2 (workers and handoff) and Patch 3 (Prime seat) together, as Juniper asked on 2026-12-09.

## What came before

- PR #4192 built the read-only 3D map of sessions. This PR adds handoff edges and parked-idea bodies to it.
- PR #4685 (Patch 1) made the map a systemd service and added the sessions table and Resume into tmux. This PR starts successor sessions the same way Resume does.

## Related tickets

- The map's "is this overlap more than chance" line was always skipped, because one heavily edited file blocked the random reshuffle: issue #4675 (fixed here).
- With the chance line working, it now says every overlap level is chance, because counting pairs hides overlap that clusters on a few pairs: issue #4811 (opened here, not fixed).
- Patch 1, the live map in Hub: issue #4193 (closed earlier).
- Orion reading the map read-only comes next: issue #4250 (not in this PR).
- The Hub tab shows 502 for about 25 s after the map server restarts: issue #4751 (not in this PR).

## What this changes

This only affects coding tools, not Orion.

- A session in this repo gets told to hand off after a few typed prompts (4 for design work, 7 for code, 5 before it has edited anything) or when its context passes 60%.
- `scripts/universe handoff new` gives it a page to fill: Doing, Done (with evidence), Open, Suggested but not done, Read first. `scripts/universe handoff submit` checks the page and starts a fresh session in tmux, in the same folder, that reads the page first. The fresh session joins the same galaxy on the map.
- Each idea under "Suggested but not done" becomes an amber body on the map. Several sessions can name the same idea by its id, and an idea can have sub-ideas. It leaves the map only when built (PR number), filed (issue number), or killed with a reason.
- `scripts/universe prime start` starts one Prime seat. Prime reads a digest built with no model call, and is pinged in its pane when two live sessions edit the same file within a minute, a session says it is blocked, a session changes scope, or a new idea is parked.
- The map's chance line works again (issue #4675).

## What this does not do

- Nothing merges, pushes, or closes a PR. Prime cannot spawn a session other than its own successor.
- No Orion write path. No Agent SDK or API key: sessions run on Juniper's subscription through the normal `claude` command.
- Ideas are matched by id only, never by similar words.
- The old session is not closed after a handoff; Juniper closes it.
- The control plane does not run until the unit is installed after merge. The budget hook and edit hook start working for every session in this repo as soon as main has this change.

## Summary

- New host daemon `orion/dev_universe/control/` on 127.0.0.1:8791 (systemd user unit `orion-dev-universe-control`): coordination log, handoff pages, tangent reducer, flags, digest, Prime seat, delivery into cc-* panes.
- New hooks: `dev_universe_budget.py` (UserPromptSubmit nudge) and `dev_universe_edit_log.py` (PostToolUse edit log); `dev_universe_poke.py` records `session_bound` for a spawned successor.
- CLI `scripts/universe` (handoff new/submit, tangent resolve, blocked, scope, log message, digest, prime start).
- Map: successors join their predecessor's galaxy (`handoff_from`); open tangents are bodies with threads to every galaxy that parked them; read-only proxy `/control/{tangents,digest,events}`.
- `overlap_baseline` deals one session at a time and falls back per pair (issue #4675).

## Outcome moved

Failure mode: ideas a session had but did not build were lost when the session ended or compacted. Now each is written down at handoff and stays visible until resolved. Second failure mode: sessions ran past full context; now they hand off by budget.

## Current architecture

Before: `orion/dev_universe/` was read-only (snapshot builder, map server, sessions table, Resume into tmux). No coordination log, no handoff, no Prime, no write API.

## Architecture touched

Host only. No service, bus channel, schema registry, env file, or Orion cognition path. Project hooks in `.claude/settings.json` (two added). A second systemd user unit.

## Files changed

- `orion/dev_universe/control/*`: the control plane (log, budget, handoff, tangents, flags, server, cli).
- `scripts/hooks/dev_universe_budget.py`, `dev_universe_edit_log.py`, `dev_universe_poke.py`: hooks.
- `.claude/settings.json`: registers the two new hooks.
- `scripts/universe`: CLI wrapper (runs its own checkout's code).
- `orion/dev_universe/snapshot.py`: handoff lineage, tangent bodies, coordination-log health, overlap baseline fix.
- `orion/dev_universe/serve.py`: GET-only control proxy.
- `orion/dev_universe/static/*`: tangent drawing and panel, chance method.
- `orion/dev_universe/systemd/*`: second unit, installer.
- `orion/dev_universe/evals/handoff_live_smoke.py`: live handoff smoke.
- `services/orion-hub/tests/test_dev_sessions_hub_tab.py`: Hub never reaches the control plane or `/resume`.
- Spec and README.

## Schema / bus / API changes

- Added: control-plane HTTP API on 127.0.0.1:8791 (see spec). Host-local `log.jsonl` event log. Snapshot keys `handoff_from`, tangent bodies, `sources.coordination_log`, `overlap_baseline.method` and `trials_hypergeometric` (additive; schema stays `orion.dev_universe.snapshot.v1`).
- Removed / Renamed: none.
- Behavior changed: `overlap_baseline` now computes instead of skipping.
- Compatibility notes: readers of snapshot v1 ignore the new keys.

## Env/config changes

- Added keys: none in any `.env_example`. Optional process env: `ORION_DEV_UNIVERSE_HANDOFF=0` (per session off), `DEV_UNIVERSE_CONTEXT_WINDOW`; kill switch file `~/.orion/dev-universe/handoff.off`.
- `.env_example` updated: no. Local `.env` sync: not needed.

## Tests run

```text
PYTHONPATH=. .venv/bin/python -m pytest -q orion/dev_universe/tests     -> 286 passed
node --test orion/dev_universe/static/                                 -> 26 pass, 0 fail
PYTHONPATH=. .venv/bin/python -m pytest -q services/orion-hub/tests/test_dev_sessions_hub_tab.py -> 14 passed (300 together)
git diff --check                                                       -> clean
```

## Evals run

```text
PYTHONPATH=. python orion/dev_universe/evals/run_snapshot_eval.py   (athena, read-only)
  overlap_baseline: status ok, method deal, trials_hypergeometric 0, 2.6 s for 225 sessions
PYTHONPATH=. python orion/dev_universe/evals/handoff_live_smoke.py --yes   (athena, 05:23Z, and again 05:35Z after all review fixes: ok, bound 2.2 s, on map 3.3 s)
  ok: true. Real successor claude in cc-handoff-smoke-e99c6a-d947; session_bound 2.2 s after submit;
  on the map in the predecessor's galaxy 3.1 s later; tangent body shown, resolved --killed "smoke", left the map;
  tmux killed, scratch worktree removed, control plane stopped.
universe_browser_smoke.cjs against a worktree map server on 127.0.0.1:8799 with a seeded log
  ok: true; 1788 nodes incl. 1 tangent; search and dock work; no page errors.
```

## Docker/build/smoke checks

```text
No Docker change. Host-only daemon; live smoke above.
```

## Review findings fixed

Two review passes by a code-review subagent. Every fix has a regression test that failed on the code before it.

- Finding: the successor's first prompt was the page text, which starts with `---`, so `claude` read it as an option and exited; the server still reported success.
  - Fix: the first prompt is a short pointer to the page on disk, after `--`; a 2 s liveness check; a dead successor logs `handoff_failed`, returns 502, parks nothing.
  - Evidence: live smoke ok twice with a real successor.
- Finding: tmux `-c <folder>` expands `#(...)`, so a folder name could run a command.
  - Fix: `cd` inside `bash -lic`; no `-c`. Evidence: real-tmux probe and test.
- Finding: the Prime token could spawn a session in any folder through a handoff page.
  - Fix: spawn folders must be the main checkout or a real worktree (with `.git`); a Prime handoff always starts in main.
- Finding: page cap above tmux's ~16 KB command limit. Fix: short prompt; 64 KB page cap; 12,000-byte spawn prompt cap.
- Finding: no Host check (DNS rebinding could read the log). Fix: Host must be loopback on the bound port.
- Finding: command_id replay across routes and actors, and stored failures replayed forever. Fix: store route, actor and token holder; store only 2xx; 409 on mismatch.
- Finding: a crafted session actor could fake a `[from ...]` header. Fix: session ids limited to `[A-Za-z0-9_-]{1,80}`.
- Finding: concurrent typing into one pane could interleave. Fix: one tmux call (text, then Enter) under a per-pane lock; `--` before the text.
- Finding: a CLI retry after a timeout could double-spawn. Fix: handoff command id from the page hash; a same-actor retry gets the first result; another actor gets 409.
- Finding: spawn errors other than refusals left the page rewritten. Fix: any error restores the page and stops the tmux it started.
- Orion review round 2 (four questions):
  - Finding: pings, delivered messages and first prompts were counted as typed prompts. Checked on athena: all three smoke successors' first turn ("You are continuing lineage ...") passed the typed-turn filter. Fix: text that starts with the control plane's own prefixes is not counted, in the transcript scan, the pending prompt and the handoff eval; it is kept as `machine_prompts`. Evidence: tests; the three smoke transcripts now read as machine-typed.
  - Finding: a spawn stuck at the trust prompt looked like a success forever. Fix: a `spawn_unbound` flag after 60 s with no `session_bound`, once per spawn, in the digest and pinged to Prime. Only for spawns into a checkout whose hook can bind (`binds: true`).
  - Review of the round-2 fix (subagent): spawn_unbound would fire for worktrees on older branches (their hook never binds) — fixed with `binds`; a file cut short in place was read as a rotation (duplicate edits, false gap) — fixed by remembering the file finished at the last rotation; `install.sh --check` did not retry the first pass — fixed.
  - Finding: two rotations between checks lost lines with no trace, and a reused inode could make the tail read the wrong file. Fix: the tail knows a file by inode plus first line, reads the newer old file whole, and the flagger logs an `edit_gap` flag with the byte offset. `/health` reports `flag_ticks`; install.sh waits for the first pass.
  - Finding: the handoff record dropped the window, reason and latch. Fix: `window`, `reason`, `context_latched` and `machine_prompts` are on the handoff event, in the digest and in the eval rows.
- Orion review round 3: the prompt-counting guard test restated literals (fixed: it calls `from_line`/`ping_line`, commit d9a5fd901c). A handoff into an old-branch worktree was invisible, the nudge kept firing after a submit, and an open predecessor could start a second successor that same_file exempts (fixed: submit refuses both with 409, and a `handed_off` marker silences the hook; issue #4880).
- Smaller: Prime could post events for other sessions; unbounded ping list; prime.json written non-atomically; state folders created 755; ids skipped in commented pages and for sub-ideas; same-file flag fired for a predecessor and its own successor and never re-fired. All fixed with tests.

## Restart required

After merge, from the primary main checkout (tell Juniper first):

```bash
orion/dev_universe/systemd/install.sh
```

This installs and starts `orion-dev-universe-control` and restarts `orion-dev-universe` (map server) so it serves the proxy and tangent bodies. The hooks take effect for new prompts as soon as main has the change.

## Risks / concerns

- Severity: medium. Concern: once merged, every interactive session in this repo gets the handoff nudge (shipped on). Mitigation: it only adds text to the turn, never blocks; per session `ORION_DEV_UNIVERSE_HANDOFF=0`; global off with `touch ~/.orion/dev-universe/handoff.off`.
- Severity: low. Concern: the budgets (4/7/5) and the 60% line are first guesses. The 1M-token window is assumed for any session past 200,000 tokens, because transcripts do not say the window. Mitigation: every handoff logs kind, prompts and context share, so the numbers can be tuned.
- Severity: low. Concern: typing into a pane lands in the transcript as a typed turn. Mitigation: each delivery is prefixed with actor and command id and logged; at most once per command id.
- Severity: low. Concern: the Prime token and the session token sit in the same home folder, so the split guards against mistakes, not against the same user.
- UNVERIFIED: a real Prime seat run end to end with a real flag ping; a real budget nudge in a real session (the hook is tested on real transcripts, not watched in a live session).
- Orion's review (10 questions) answered; fixes in 0c5770d77d: hooks gated on install, cc-* tmux only, context latch, edits.jsonl with rotation and incremental fold, paired control reads, handoff eval, install health check. Third review pass: no material findings. Live smoke ok again 08:46Z on 0c5770d77d.
- Issues opened: issue #4811, issue #4825 (Orion's checkout not covered; needs Juniper), issue #4826 (verify-live after deploy). Issues closed: issue #4675.

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/4807
