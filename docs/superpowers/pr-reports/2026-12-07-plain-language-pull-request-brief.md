# Plain-language pull request brief

## Summary

- A client hook refuses `gh pr create` when the six-part brief is missing or empty.
- The same checker runs as a GitHub check named `pull-request-brief` on the description GitHub stored.
- Cursor and Claude share one skill file, copied, not linked. The steps live in `docs/agent-contract/pull-request-brief.md`.
- A waiver is logged and posted on an existing thread. The GitHub check does not read the waiver keys.
- The check is not required on main. That choice is issue #4653. The round-up still does not show check results. That is issue #4654.

## Outcome moved

A pull request opened without the brief fails the `pull-request-brief` check. A local `gh pr create` without the brief is refused before GitHub has the pull request. A crash in the client hook still lets the local command through.

## Current architecture

Orion's eight review questions and the technical pull request report were already in place. Nothing read the pull request description. `strip_heredocs()` in the draft gate deletes pasted text so it cannot be mistaken for a command.

## Architecture touched

- `scripts/hooks/pull_request_brief_gate.py` is the checker. Hook mode reads stdin and does not look up issues. CI mode is `--event` only.
- `.claude/settings.json` and `.cursor/hooks.json` run the hook. Cursor does not gain the draft gate.
- `.github/workflows/pull-request-brief.yml` is the check.
- Session start says when `ORION_PULL_REQUEST_BRIEF_GATE` is off.

## Files changed

- `scripts/hooks/pull_request_brief_gate.py`: the checker.
- `scripts/hooks/session_start_worktree_summary.py`: the kill-switch line.
- `docs/agent-contract/pull-request-brief.md`: the lookup steps.
- `docs/agent-contract/pr-report-template.md`: the six headings above Summary.
- `.cursor/skills/pull-request-brief/SKILL.md` and `.claude/skills/pull-request-brief/SKILL.md`: the same short skill.
- `.github/workflows/pull-request-brief.yml`: the check.
- `.claude/settings.json` and `.cursor/hooks.json`: the wires.
- `CLAUDE.md`: the procedure list. `AGENTS.md` is a link to it.
- `tests/scripts/test_pull_request_brief_gate.py`: the cases from the design.

## Schema / bus / API changes

- Added: none.
- Removed: none.
- Renamed: none.
- Behavior changed: `gh pr create` and `create_pull_request` can be refused. The GitHub check can fail.
- Compatibility notes: `ORION_ALLOW_PR_NO_BRIEF` and `ORION_PULL_REQUEST_BRIEF_GATE` are hook overrides, not service env.

## Env/config changes

- Added keys: none in a service `.env_example`.
- Removed keys: none.
- Renamed keys: none.
- `.env_example` updated: no.
- local `.env` synced: not applicable.
- skipped keys requiring operator action: none.

## Tests run

```text
/mnt/scripts/Orion-Sapienform/.venv/bin/pytest tests/scripts/test_pull_request_brief_gate.py tests/test_agent_contract_docs.py tests/scripts/test_session_start_worktree_summary.py -q
32 passed
```

## Evals run

```text
No eval harness for this hook. The tests above are the gate.
```

## Docker/build/smoke checks

```text
No service image changed. No Docker build.
```

## Review findings fixed

- Finding: none yet. This report is the patch that builds the design.
- Fix: not applicable.
- Evidence: tests listed above.

## Restart required

```text
No restart required.
```

## Risks / concerns

- Severity: low
- Concern: the check is not required on main, so a red check does not block a merge by itself. Juniper still merges.
- Mitigation: issue #4653 tracks that choice. The `no-brief` label was not built. The design says to add it only if Juniper says yes.
- Severity: low
- Concern: a description edit has to be what fires the red check. It did, on this pull request.
- Mitigation: green run https://github.com/junebug-junie/Orion-Sapienform/actions/runs/48001923590 and red run https://github.com/junebug-junie/Orion-Sapienform/actions/runs/48002355357 (`Missing: What this changes`). The description was put back after the red run.

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/4699
