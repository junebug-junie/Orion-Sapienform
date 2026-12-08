# Claude resume readable briefs Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Make `claude-resume` show `/rename` + first/last prompts, and on exit write a map-style brief with Orion review rounds plus Enter leave / `r` resume.

**Architecture:** One Python helper (`orion/dev_universe/session_brief.py`) reads `custom-title.json`, `snapshot.json`, and Hub `GET /api/session-threads?pr=N` (+ thread turns for `question_rounds_used`). Bash reopen/hook/conf call it. After tmux returns, `claude()` auto-resumes when the dead pane set a resume flag.

**Tech Stack:** Python 3 stdlib, existing tmux wrap scripts, Hub HTTP, pytest.

**Spec:** `docs/superpowers/specs/2026-12-03-claude-resume-readable-briefs-design.md`

**Worktree:** `/mnt/scripts/Orion-Sapienform-claude-resume-readable-briefs` (branch `docs/claude-resume-readable-briefs` — rename to `feat/claude-resume-readable-briefs` in Task 1).

## Global Constraints

- No bus/schema/env changes.
- Hub timeout budget ≤ ~2s total for review lookups; never block exit on Hub failure.
- Caps: clip prompts (~80 chars list / ~200 brief); max open PRs for Hub lookup = 5; max files listed = 12.
- Degrade to omit/unavailable; never raise out of the CLI entrypoints.
- Do not patch Claude Code’s own exit resume spam.
- Reuse `orion.session_threads.core.question_rounds_used` / `MAX_QUESTION_ROUNDS_PER_THREAD` (do not reimplement the round rule).
- Hub URL: `ORION_HUB_URL` or `http://localhost:8080` (same as `orion_session_thread_lib`).

---

## Task 1: `session_brief.py` + unit tests

**Files:**
- Create: `orion/dev_universe/session_brief.py`
- Create: `orion/dev_universe/tests/test_session_brief.py`

- [ ] Rename branch to `feat/claude-resume-readable-briefs` if still `docs/…`
- [ ] Write failing tests for: primary label (rename > title > tmux name), list two-line format, brief sections (handoffs/specs/PRs/issues), Hub rounds `N/3`, Hub down → `unavailable`, missing snapshot → no crash
- [ ] Implement helper API (suggested):
  - `load_rename(session_id, *, claude_projects_root) -> str | None` from `…/<session-id>/custom-title.json` (`customTitle`); search project dirs under `~/.claude/projects` when cwd unknown
  - `load_snapshot_session(session_id, *, snapshot_path) -> dict | None`
  - `orion_rounds_for_pr(pr: int, *, hub_get, timeout) -> str` → `"2/3"` or `"unavailable"`
  - `format_list_entry(...)` → `(line1, line2|None)`
  - `format_brief(...)` → full text
  - CLI: `python3 -m orion.dev_universe.session_brief list-label --session ID --tmux NAME --cwd PATH --state STATE` and `… write-brief --tmux NAME --ended-dir DIR` (or argv parse in `__main__`)
- [ ] For open PRs only (state OPEN/open from snapshot bodies): fetch threads then turns; `question_rounds_used`; cap 5 PRs
- [ ] Run `pytest orion/dev_universe/tests/test_session_brief.py -q` — must pass
- [ ] Commit: `feat(dev-universe): session brief helper for resume labels`

**Verify:** tests pass; no live Hub required.

---

## Task 2: Wire bash, hook, conf, README + shell tests

**Files:**
- Modify: `scripts/claude_tmux.bash`
- Modify: `scripts/claude_tmux_hook.sh`
- Modify: `scripts/claude_tmux.conf`
- Modify: `orion/dev_universe/tests/test_claude_tmux_wrapper.py`
- Modify: `orion/dev_universe/tests/test_claude_tmux_hook.py`
- Modify: `orion/dev_universe/README.md`
- Touch `scripts/install_claude_tmux.sh` only if needed for path to helper (prefer invoking `python3 -m orion.dev_universe.session_brief` with `PYTHONPATH`/repo discovery; install still copies hook+conf+inlines bash — document that `install_claude_tmux.sh` must be re-run)

**Resume-on-`r` mechanism (required):**
- Dead-pane bind: `r` appends `resume=1` to `ended/<name>.txt` (or sets sibling flag) then `kill-session`
- Enter: `kill-session` as today (no resume flag)
- Outer `claude()` after tmux returns: if ended file has `resume=1` and `session=`, clear flag/files as reopen does, then `claude --resume "$sid"` from saved cwd (new wrap)

**List:**
- `claude-reopen` calls helper for each row’s labels (pass session id from list)

**Hook:**
- After writing `.txt`, run helper `write-brief` (best-effort; ignore non-zero)
- Optionally set `remain-on-exit-format` to short header + “Enter=leave r=resume” + brief path

- [ ] Implement wiring + tests asserting conf has Enter/`r`, hook writes brief when helper stubbed or fixture present, reopen formatting includes rename/title
- [ ] Update README (resume labels, exit keys, brief path, reinstall note)
- [ ] Run `pytest orion/dev_universe/tests/test_session_brief.py orion/dev_universe/tests/test_claude_tmux_wrapper.py orion/dev_universe/tests/test_claude_tmux_hook.py -q`
- [ ] Commit: `feat(claude-tmux): readable resume list and exit brief with r-to-resume`
- [ ] Commit design+plan if not yet: `docs: claude resume readable briefs design and plan`

**Verify:** acceptance checks 1–6 from the spec, via tests.

---

## Task 3: Orchestrator close-out

- [ ] Full focused suite green
- [ ] Spec compliance pass on diff
- [ ] Draft PR report per `docs/agent-contract/pr-report-template.md` (orchestrator; do not `gh pr create` unless asked)
