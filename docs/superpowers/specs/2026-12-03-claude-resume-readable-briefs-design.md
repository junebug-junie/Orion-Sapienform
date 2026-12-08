# Claude resume: readable labels and exit briefs

**Design specification · 2026-12-03**
**Status:** approved direction (Approach A). Not implemented.
**Parent:** `2026-12-02-claude-prime-universe-design.md` (map snapshot fields reused; no new cognition).

## Arsonist summary

`claude-resume` / `claude-reopen` only shows tmux socket names like `cc-main-6882`. Juniper’s `/rename` names and the map’s first/last prompts never appear, so the list is unusable. When a session ends, Claude’s own resume UUID line repeats, and the dead pane only says “Press Enter to close” — no way to resume in place, and no brief of what the session was doing.

This patch makes the resume list and the exit screen share one helper that reads facts the map already has (plus `/rename` and Hub Orion-review rounds), then: (1) prints rename + first/last prompt in the picker, (2) on exit writes a readable brief and binds Enter = leave, `r` = resume now.

## Current architecture

| Piece | Where | What it gives |
|---|---|---|
| tmux wrap + reopen list | `scripts/claude_tmux.bash` (`__orion_cc_list`, `claude-reopen`) | Lists `cc-*` servers; ended rows resume via `claude --resume <uuid>`. Labels are tmux names only. |
| pane-died / track hooks | `scripts/claude_tmux_hook.sh`, `scripts/claude_tmux.conf` | Saves `session=` / `cwd=` / `status=` / `ended_at=` under `~/.orion/dev-universe/ended/`. Dead pane: Enter kills session. No `r`, no brief. |
| `/rename` | `~/.claude/projects/<project>/<session-id>/custom-title.json` | `{"customTitle":"...","by":"user","at":"..."}`. Not read by reopen or the map today. |
| Map session facts | `~/.orion/dev-universe/snapshot.json` from `orion/dev_universe/snapshot.py` | Per session: `title` (first prompt), `last_prompt`, `workstream`, `human_turns`, `model`, `specs`, `prs`, `issues_filed`, `derived_from`, `files`. Stale until the next snapshot build. |
| PR titles/state in snapshot | same (`bodies` kind `pr`, `fetch_github`) | Open/merged titles when GitHub fetch succeeded. |
| Orion review rounds | Hub `GET /api/session-threads?pr=N` (`session_thread_routes.py`); rounds via `question_rounds_used` / max 3 | Authoritative count of Orion’s question rounds on that PR’s thread. Not in the snapshot. |

Gap: reopen never joins tmux name → session id → rename / snapshot / Hub. Exit never asks Hub or writes a brief.

## Missing questions

None blocking. Deferred product choices (not this patch):

- Whether the map UI should also show `/rename` as the galaxy/session label (follow-up; same helper can feed it later).
- Refreshing a stale snapshot on exit (out of scope; accept map freshness).

## Proposed schema / API changes

None. No bus channel, schema registry, or env key. Read-only consumers of:

- `custom-title.json`
- `snapshot.json` (existing file; if missing, omit prompt/PR sections)
- Hub `GET /api/session-threads?pr=N` (existing; short timeout)

New on-disk artifact (local, gitignored path under `~/.orion/`):

```text
~/.orion/dev-universe/ended/<tmux-name>.brief.txt
```

Written by the pane-died path after the ended `.txt` is saved. Not a schema contract.

## Files likely to touch

| File | Change |
|---|---|
| `orion/dev_universe/session_brief.py` (new) | Load rename + snapshot row + Hub rounds; format list lines and brief text. |
| `orion/dev_universe/tests/test_session_brief.py` (new) | Fixture-driven: list labels, brief sections, Hub down → `unavailable`, missing snapshot → no crash. |
| `scripts/claude_tmux.bash` | `claude-reopen` calls the helper for labels (rename, first/last prompt, open-PR hint). |
| `scripts/claude_tmux_hook.sh` | After writing ended `.txt`, invoke helper to write `.brief.txt`. |
| `scripts/claude_tmux.conf` | Dead-pane message: short header path/hint; Enter = leave; `r` = resume (run `claude --resume` in saved cwd after killing the dead server, same as reopen’s ended path). |
| `scripts/install_claude_tmux.sh` | Only if install copies conf/hook and must refresh bindings. |
| `orion/dev_universe/tests/test_claude_tmux_wrapper.py` / `test_claude_tmux_hook.py` | Assert list formatting and hook writes brief; conf has Enter/`r`. |
| `orion/dev_universe/README.md` | Document resume labels, exit keys, brief location. |

## Non-goals

- Replacing Claude’s own exit “Resume this session with: …” UUID spam (Claude Code prints that; we do not patch Claude).
- Rebuilding the snapshot on every exit.
- New Orion cognition, bus events, or Hub routes.
- Interactive full-screen closer replacing `remain-on-exit` (Approach B rejected).
- Changing how tmux session socket names are generated (`cc-<worktree>-<hex>` stays).

## What you see

### Resume list

For each row:

1. `N) <state>  <rename|clipped first prompt>  (cc-… · folder)`
2. Indent: last prompt if different; `open PRs: k` when snapshot has any.

Picking an ended row still resumes with `claude --resume <id>` in the saved cwd (unchanged behavior).

### Exit screen (dead pane)

- Short header in the remain-on-exit line or a line written into the brief pointer: rename or first prompt, workstream, turns, model, exit status.
- Keys: **Enter** = leave (kill session, as today); **`r`** = resume now (same resume path as reopen).
- Full brief at `ended/<tmux-name>.brief.txt`, including:
  - rename, first prompt, last prompt
  - workstream, human turns, model, cwd, ended_at, status
  - handoffs (`derived_from`)
  - specs edited
  - linked PRs (number, title, state from snapshot bodies when present)
  - for each linked **open** PR: Orion review rounds `used/3`, or `Orion reviews: unavailable` if Hub timed out / failed
  - issues filed
  - optional short file list (cap, same spirit as map panel)

## Failure behavior

| Failure | Behavior |
|---|---|
| No session id in ended/live file | No brief; Enter/`r` still work; `r` cannot resume without id (same as today). |
| Missing or unreadable `snapshot.json` | Brief/list omit map fields; rename still shown if present. |
| No `custom-title.json` | Use first prompt as primary label. |
| Hub timeout / error | Per-PR line `Orion reviews: unavailable`; do not block exit (timeout ≤ ~2s total budget). |
| Stale snapshot | Accept; same freshness as the map. |

## Acceptance checks

1. A session with `/rename` shows that name as the primary label in `claude-reopen`.
2. A session without rename shows clipped first prompt; last prompt on the second line when different.
3. Ending a session writes `ended/<name>.brief.txt` containing rename/prompts when known, and PR/issue/spec/handoff sections when present in the snapshot.
4. For an open PR linked in the snapshot, the brief shows Orion rounds `N/3` when Hub answers, else `unavailable`.
5. On the dead pane, Enter leaves; `r` starts `claude --resume <id>` in the saved cwd.
6. Unit tests cover fixture list lines, brief sections, and Hub-down path without a live Hub.

## Recommended next patch

Implement Approach A in one PR: `session_brief.py` + tests, wire bash/hook/conf, README. Reinstall tmux conf on athena via existing `install_claude_tmux.sh` so Enter/`r` bind live. Do not refresh snapshot cadence in this PR.

## Spec self-review

- No TBD/placeholder sections left for the approved scope.
- Orion review counts are in scope (Hub GET by PR); map label for `/rename` is explicitly deferred.
- Does not contradict the universe design: read-only reuse of snapshot + existing Hub API.
- Scope stays thin: one helper, three shell touch points, local brief file.
