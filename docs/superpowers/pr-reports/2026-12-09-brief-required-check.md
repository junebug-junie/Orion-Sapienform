# Require the brief check, and waive it with the no-brief label

## Why this exists

A missing brief turned the check red, and a merge could still land. Juniper decided that red check should count against a merge to main.

## The broader arc

This is the decision left open by the plain-language brief. The design is `docs/superpowers/specs/2026-12-07-plain-language-pull-request-brief-design.md`. Pull request #4638 merged that design. Pull request #4699 built the check. This patch is the part that was waiting on Juniper.

## What came before

Pull request #4699 made GitHub show `pull-request-brief` and taught the client hook to refuse a create with no brief. It did not change a GitHub setting, and it did not add a label.

## Related tickets

Whether a red check blocks a merge, and whether a label may waive it, was Juniper's call, tracked as issue #4653. Orion still cannot see a check result in a round-up, tracked as issue #4654. The check still does not test that a live-change sentence has evidence, tracked as issue #4724. A coding session can add the label to its own pull request, and who may add it is Juniper's call, tracked as issue #4928. The required check does not stop a merge by an admin, and Juniper merges as an admin, tracked as issue #4930. The waiver still has to be shown on a second pull request after this one merges, tracked as issue #4931.

## What this changes

`main` now requires the check named `pull-request-brief`. A non-admin cannot merge a pull request with no run of that check, or with a red one. The label `no-brief` exists. Once this patch is on main, that label makes the check pass on any pull request. Adding or removing the label runs the check again. Every run now leaves one line on the check: `checked:` with the issue numbers it looked up, `waived by label no-brief`, or `failed:` with the reason. A waived green and a checked green look the same in the checks list and in `gh pr checks`: both read `pull-request-brief pass`. Only two places tell them apart: the `no-brief` label on the pull request, and the annotation on the check run (read it with `gh api repos/junebug-junie/Orion-Sapienform/check-runs/<id>/annotations`).

## What this does not do

It does not stop Juniper's own merges: admins are not enforced on main (issue #4930). It does not say who may add the label, so a coding session can waive its own brief (issue #4928). The label does not waive anything on another pull request until this patch is on main. The client hook still refuses a local create that skips the brief. This does not show the check to Orion. This does not grade whether a sentence is true.

## Summary

- Branch protection on `main` requires the context `pull-request-brief`, for non-admins.
- The label `no-brief` is on the repo.
- With that label the checker skips the six parts and the issue lookup, and says so.
- Every CI run prints one annotation and appends one line to the step summary: `checked:`, `waived by label`, or `failed:`.
- The workflow also runs on `labeled` and `unlabeled`. One pull request has one live run: a newer event cancels the older run.
- The checker's tests now run in the static gates job. No workflow ran them before.
- Fixes #4653.

## Outcome moved

A red or missing brief check now shows as a failed required check on main. It blocks a non-admin. For Juniper it is a warning she can merge past (issue #4930). A labeled exception is a green check that says it was waived.

## Current architecture

The checker is one file with two modes. Hook mode reads the local command and does not look at GitHub labels. CI mode reads the stored description. Before this patch, CI had no label path, wrote nothing when it passed, and had no test in any workflow.

## Architecture touched

- `scripts/hooks/pull_request_brief_gate.py` gains `label_waiver`, `checked_line` and `_report`. In CI mode a crash now exits 1.
- `.github/workflows/pull-request-brief.yml` adds `labeled`, `unlabeled` and a concurrency group per pull request.
- `.github/workflows/orion-static-gates.yml` runs `tests/scripts/test_pull_request_brief_gate.py`.
- `docs/agent-contract/pull-request-brief.md` says what the label does and what each run reports.
- The required check and the label are GitHub settings, not files.

## Files changed

- `scripts/hooks/pull_request_brief_gate.py`
- `.github/workflows/pull-request-brief.yml`
- `.github/workflows/orion-static-gates.yml`
- `docs/agent-contract/pull-request-brief.md`
- `tests/scripts/test_pull_request_brief_gate.py`
- this report

## Schema / bus / API changes

- Added: none.
- Removed: none.
- Renamed: none.
- Behavior changed: CI passes when the pull request has the label `no-brief` (any letter case). Every CI run reports one line.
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
/mnt/scripts/Orion-Sapienform/.venv/bin/pytest tests/scripts/test_pull_request_brief_gate.py tests/test_agent_contract_docs.py -q -p no:cacheprovider
36 passed

Clean environment with only the static gates packages (pydantic pydantic-settings PyYAML pytest jinja2 httpx python-dotenv), GITHUB_STEP_SUMMARY set:
python -m pytest tests/scripts/test_pull_request_brief_gate.py -q -p no:cacheprovider
32 passed, summary file left empty
```

## Evals run

```text
No eval harness for this hook. The tests above are the gate.
```

## Docker/build/smoke checks

```text
No service image changed. No Docker build.

Live run on this pull request, 2026-12-09, head 91c4c42263 (a pull request runs its own copy of the workflow).
Read any line with: gh api repos/junebug-junie/Orion-Sapienform/check-runs/<id>/annotations

20:43:29Z push            check run 148650091019 success  checked: the six parts are present. Looked up in this repo and found as issues: issue #4653, issue #4654, issue #4724.
20:44:01Z label added     check run 148650444052 success  waived by label no-brief. The six parts and the issue lookup were not checked.
20:44:57Z one-line body   check run 148651070937 success  waived by label no-brief. (same line)
20:45:29Z label removed   check run 148651443118 failure  failed: Missing: Why this exists, The broader arc, What came before, Related tickets, What this changes, What this does not do.

gh pr checks 4905 then read "pull-request-brief fail": the newest of the four runs decided it.
The label events name the actor: orion-claude-bot[bot], labeled 20:43:54Z, unlabeled 20:45:23Z.
The description was put back at 20:46:02Z and the label is off.
Not shown live: one run cancelling another. The events above were about 30 seconds apart.
```

Protection read, with the bot token (the full `branches/main/protection` read answers HTTP 403 for it):

```text
gh api repos/junebug-junie/Orion-Sapienform/branches/main --jq '{protected, protection}'
{"protected":true,"protection":{"enabled":true,"required_status_checks":{"checks":[{"app_id":null,"context":"pull-request-brief"}],"contexts":["pull-request-brief"],"enforcement_level":"non_admins"}}}
```

GitHub also reports `isRequired: true` for `pull-request-brief` on this pull request (GraphQL `statusCheckRollup`). The review rules named in the first version of this report (one approving review, code owner, last push, stale reviews dismissed, branch need not be up to date) are UNVERIFIED by the keep-up run: only Juniper's login can read them.

## Review findings fixed

Orion's review (thread 2be74074a6ed), commit 2519105083:

- Finding: a passing check wrote nothing, a waived check overwrote the step summary, and both were a bare green.
  - Fix: `_report` appends one line and prints one annotation for checked, waived and failed.
  - Evidence: the four live check runs above.
- Finding: no concurrency group, so an older run could finish after a newer one.
  - Fix: one group per pull request, `cancel-in-progress: true`.
  - Evidence (keep-up run, 2026-12-10): the label went on at 01:31:04Z and off at 01:31:10Z. Run 148820203851 (label on) ended `cancelled` with "Canceling since a higher priority waiting request for pull-request-brief-4905 exists". While run 148820262316 (label off) was running, `gh pr checks 4905` read `pull-request-brief IN_PROGRESS pending`, never `cancelled` and never `pass`. Then it ended `success` with `checked: ...`. So during a cancel the required check reads pending, which blocks a non-admin merge until the newer run ends.
  - Evidence: `test_skills_match_and_hooks_are_wired` parses the workflow. A live cancel is not shown.
- Finding: nothing tested label removal, and the wiring test only searched for words.
  - Fix: `test_removing_the_label_turns_the_check_red_again` runs an `unlabeled` event through `main()`. The wiring test parses the YAML.
  - Evidence: 36 passed, and live check run 148651443118.
- Finding: the label match was exact-case, and no file named the label.
  - Fix: `WAIVER_LABEL` constant, a case-blind match, and the doc says a deleted label fails loud (nothing can be waived).
  - Evidence: `test_no_brief_label_waives_the_check_and_names_it`.
- Finding (keep-up run): no workflow ran the checker's tests.
  - Fix: a step in `orion-static-gates.yml`.
  - Evidence: the "Static repo gates" job on this pull request.

Code review subagent, commit 91c4c42263:

- Finding: the tests wrote false `failed:` lines into the real job summary on a runner.
  - Fix: an autouse fixture unsets `GITHUB_STEP_SUMMARY`.
  - Evidence: summary file empty after the suite ran with the variable set.
- Finding: a report that could not print could turn a red verdict into exit 0.
  - Fix: `_report` swallows its own errors, and a crash in CI mode exits 1.
  - Evidence: `test_a_report_that_cannot_print_does_not_turn_red_into_green`.
- Finding: the waiver test could not fail on "lookup skipped", and the unreadable-event line had no test.
  - Fix: the waiver test uses a body that reaches the lookup. The unreadable-event test asserts the annotation.
  - Evidence: 36 passed.

## Restart required

```text
No restart required.
```

## Risks / concerns

- Severity: medium
- Concern: a coding session can waive its own brief with the label. Nothing records why a label was added.
- Mitigation: the check says `waived by label`, and GitHub's timeline names who added it. The rule is Juniper's call: issue #4928 (opened, needs-juniper).
- Severity: medium
- Concern: the required check does not stop an admin. All 8 of the last 8 merges were by Juniper with no approving review, so she already merges past protection each time.
- Mitigation: issue #4930 (opened, needs-juniper) gives the options.
- Severity: low
- Concern: five open pull requests have no brief run, so GitHub blocks them for a non-admin until a run exists. Read at 2026-12-09T20:34Z: pull request #4539, pull request #4519, pull request #4161, pull request #4061, and pull request #3357. The first version of this report also named pull request #4904, which got a green run at 19:33Z.
- Mitigation: a push or a description edit starts the check. Pull request #3357 has merge conflicts and gets no run until they are resolved. Re-read the list at merge time: `gh api "repos/junebug-junie/Orion-Sapienform/commits/<head>/check-runs?check_name=pull-request-brief"` for each open pull request.
- Severity: low
- Concern: the waiver is shown live only on this pull request.
- Mitigation: issue #4931 (opened, verify-live) holds the second proof after the merge.
- Severity: low
- Concern: putting the description back at 20:46:02Z started no new check run, though the edit 70 seconds earlier did. Cause UNVERIFIED. Evidence: the pull request's `userContentEdits` (GraphQL) lists the 20:46:02Z edit; `gh run list --workflow pull-request-brief.yml --branch feat/brief-required-check` and the check runs on head 91c4c42263 have no run between 20:45:29Z and the push at 20:54:52Z. The repo events API is not the source: it showed only label events.
- Mitigation: a push is not a reliable backstop, because it fires only on a push, and a re-run replays the old description. The procedure doc now says so and says how to force a fresh read. Reading the live description from the API, so that a re-run is fresh, is follow-up work.

Issues opened: issue #4928, issue #4930, issue #4931. Issue closed on merge: issue #4653.

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/4905
