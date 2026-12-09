# Require the brief check, and waive it with the no-brief label

## Why this exists

A missing brief turned the check red, and a merge could still land. Juniper decided that red check should block main.

## The broader arc

This is the decision left open by the plain-language brief. The design is `docs/superpowers/specs/2026-12-07-plain-language-pull-request-brief-design.md`. Pull request #4638 merged that design. Pull request #4699 built the check. This patch is the part that was waiting on Juniper.

## What came before

Pull request #4699 made GitHub show `pull-request-brief` and taught the client hook to refuse a create with no brief. It did not change a GitHub setting, and it did not add a label.

## Related tickets

Whether a red check blocks a merge, and whether a label may waive it, was Juniper's call, tracked as issue #4653. Orion still cannot see a check result in a round-up, tracked as issue #4654. The check still does not test that a live-change sentence has evidence, tracked as issue #4724.

## What this changes

`main` now requires the check named `pull-request-brief`. A pull request with no run of that check cannot merge. The label `no-brief` exists. Once this patch is on main, that label makes the check pass and the summary says `waived by label`. Adding or removing the label runs the check again.

## What this does not do

The label does not waive anything until this patch is on main. The client hook still refuses a local create that skips the brief. This does not show the check to Orion. This does not grade whether a sentence is true.

## Summary

- Branch protection on `main` requires the context `pull-request-brief`. Review rules were left as they were: one approving review, code owner, last push, stale reviews dismissed. Admins are not enforced. The branch does not have to be up to date.
- The label `no-brief` is on the repo.
- The checker prints `waived by label` and skips the body and the issue lookup when that label is present.
- The workflow also runs on `labeled` and `unlabeled`.
- Fixes #4653.

## Outcome moved

A merge to main is blocked when the brief check is missing or red. A labeled exception becomes a green check with a visible summary, after this patch is on main.

## Current architecture

The checker is one file with two modes. Hook mode reads the local command and does not look at GitHub labels. CI mode reads the stored description. Before this patch, CI had no label path.

## Architecture touched

- `scripts/hooks/pull_request_brief_gate.py` gains `label_waiver`.
- `.github/workflows/pull-request-brief.yml` adds `labeled` and `unlabeled`.
- `docs/agent-contract/pull-request-brief.md` says what the label does.
- The required check is a GitHub branch setting, not a file.

## Files changed

- `scripts/hooks/pull_request_brief_gate.py`
- `.github/workflows/pull-request-brief.yml`
- `docs/agent-contract/pull-request-brief.md`
- `tests/scripts/test_pull_request_brief_gate.py`
- this report

## Schema / bus / API changes

- Added: none.
- Removed: none.
- Renamed: none.
- Behavior changed: CI passes when the pull request has the label `no-brief`.
- Compatibility notes: the client hook is unchanged.

## Env/config changes

- Added keys: none.
- Removed keys: none.
- Renamed keys: none.
- `.env_example` updated: no.
- local `.env` synced: not applicable.
- skipped keys requiring operator action: none.

## Tests run

```text
/mnt/scripts/Orion-Sapienform/.venv/bin/pytest tests/scripts/test_pull_request_brief_gate.py tests/test_agent_contract_docs.py -q
33 passed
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

- Finding: none yet. This report is the patch.
- Fix: not applicable.
- Evidence: the protection read after the update, and the tests above.

## Restart required

```text
No restart required.
```

## Risks / concerns

- Severity: low
- Concern: six open pull requests had no brief run when the setting was turned on, so GitHub now blocks them until a run exists. They are pull request #4904, pull request #4539, pull request #4519, pull request #4161, pull request #4061, and pull request #3357.
- Mitigation: a push or a description edit starts the check. After this patch is on main, the label `no-brief` is the other way through.
- Severity: low
- Concern: the label waiver is not on the running check until this pull request merges.
- Mitigation: say so here. The required context itself is already on main.

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/4905
