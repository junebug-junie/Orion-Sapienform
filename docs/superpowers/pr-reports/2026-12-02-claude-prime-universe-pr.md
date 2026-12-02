# PR report: Claude Prime universe, read-only sketch + design

## Summary

- A host-only snapshot builder (`orion/dev_universe/snapshot.py`) reads recent Claude Code transcripts and GitHub. It produces sessions, lineages (galaxies), the bodies they touched (worktrees, PRs, specs, filed issues), and file overlaps between galaxies.
- A small read-only server (`serve.py`) serves a three.js page (`static/universe.*`). You can fly through the map, search it, dock nodes into a context tray you copy into a Claude session, and switch to a flat board view.
- The design doc `docs/superpowers/specs/2026-12-02-claude-prime-universe-design.md` revises the October orchestrator doc. Prime is cc'd on worker traffic and pinged only on flags. Workers hand off every 4 to 7 prompts or at 60% context, and tangents are parked in the handoff page. Orion reads the map in v1 and gets a separate proposal before it can act.
- Tests: CI workflow `dev-universe-tests.yml` (pytest + node:test). Evals: a live snapshot eval and a puppeteer browser smoke.

## Outcome moved

Before this PR, nothing showed which of about 60 recent sessions did what, or where their work overlapped. Now one page shows it, built from the transcripts the sessions already leave. Live: 61 sessions, 59 galaxies, 181 filed issues traced to the session that filed them, and 17 overlaps between galaxies. Prime's node shows 406 open issues, 82 waiting on Juniper, and 28 open PRs.

## Current architecture

Transcripts were read only by `orion/dev_economics/claude_code_ingest.py`, for affect and cost signals. The 2026-10-29 orchestrator design was never built. Hub has no sessions view.

## Architecture touched

- New package `orion/dev_universe/`. It runs on the host only and touches no service, bus channel, schema registry, env file, or Orion cognition path.
- It reuses `claude_code_ingest._is_real_typed_human_turn` and `_strip_wrapper_tags` to read the human-turn filter.

## Files changed

- `orion/dev_universe/snapshot.py`: transcript + GitHub parsing into `orion.dev_universe.snapshot.v0`.
- `orion/dev_universe/serve.py`: stdlib HTTP server. It allowlists the Host header, serves three whitelisted static files, and rebuilds the snapshot when stale (rate-limited).
- `orion/dev_universe/static/universe.html`, `universe.js`, `universe-core.js`: the page. The pure helpers sit in `universe-core.js` so they can be tested.
- `orion/dev_universe/tests/`, `static/universe-core.test.js`: unit tests.
- `orion/dev_universe/evals/run_snapshot_eval.py`, `universe_browser_smoke.cjs`: live eval and browser smoke.
- `orion/dev_universe/README.md`: how to run it, what each node is, data and privacy.
- `.github/workflows/dev-universe-tests.yml`: CI.
- `docs/superpowers/specs/2026-12-02-claude-prime-universe-design.md`: the design.

## Schema / bus / API changes

- Added: `orion.dev_universe.snapshot.v0`, a host-local JSON file. It is not a bus schema and is not registered, because nothing consumes it outside this package.
- Removed / Renamed: none.
- Behavior changed: none in any running service.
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
PYTHONPATH=. python -m pytest orion/dev_universe/tests -q   -> 14 passed
node --test orion/dev_universe/static/universe-core.test.js -> 12 pass, 0 fail
orion-static-gates python checks (17) + check_integration_seam + test_agent_contract_docs -> all exit 0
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

## Restart required

```text
No restart required. The page runs as a separate host process:
PYTHONPATH=. .venv/bin/python -m orion.dev_universe.serve --host 100.92.216.81 --port 8790
```

## Risks / concerns

- Severity: low.
  - Concern: anyone on the tailnet can read the first and last prompts, cut to 200 characters, of recent sessions while the server runs on the tailnet IP.
  - Mitigation: the Host allowlist stops browser rebinding. Bind to 127.0.0.1 to keep it on the host only. There is no auth, which is acceptable for a sketch on Juniper's own tailnet.
- Severity: low.
  - Concern: the transcript format can change without notice.
  - Mitigation: bad lines are counted and shown in the page header. The eval fails at 50 or more bad lines.
- Severity: low.
  - Concern: three.js loads from jsdelivr without SRI, the same as Inner Sky.
  - Mitigation: none in this PR. It goes with Patch 1 when the page moves into Hub.
- Billing for Agent SDK workers is UNVERIFIED. The design blocks Patch 2 on checking it.
- Issues opened: #4193 (Patch 1: live map in Hub). Issues closed: none.

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/4192
