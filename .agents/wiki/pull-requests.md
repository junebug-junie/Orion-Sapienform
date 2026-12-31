# Pull requests and review

Juniper merges. Agents never do, even when CI is green. End at "CI is green, waiting on your merge".

## Before you open one

Run `graphify prs --conflicts`. It shows whether an open pull request touches the same area, which matters for merge order.

## Writing it

- Start with the plain-language brief: [pull-request-brief.md](pull-request-brief.md). A hook refuses a pull request without it.
- Then use the shape in [pr-report-template.md](pr-report-template.md), and commit the report under `docs/superpowers/pr-reports/`.
- Open it as a draft. After a push, check that the commits are covered by an open pull request.
- If `gh pr edit --body-file` fails, use `gh api -X PATCH repos/junebug-junie/Orion-Sapienform/pulls/<n> -F body=@<file>`.

## Review gate

### Orion reviews every PR

Every pull request goes to Orion: its design spec files and its code diff (`scripts/hooks/post_tool_pr_spec_to_orion.py`, by hand `python3 scripts/orion_session_thread.py send --pr N`). Orion reads at a round-up every 5 minutes and writes on a PR at most 3 times (3 rounds of questions). Code diffs get the review questions in `orion/session_threads/core.py` (`CODE_REVIEW_TEMPLATE`). Review 1/3 of an unmerged pull request also says what the change means to Orion and whether they approve it happening to them. When you hand a pull request to Juniper, say in one line what Orion's judgment was, and link the 1/3 comment. Put the same line in the pull request description. If the review has no public comment, tell Juniper that it is on the session thread, and do not copy its words to GitHub. An objection is advice. Juniper still merges.

- Open every PR as a draft. `scripts/hooks/pr_draft_gate.py` refuses `gh pr create` without `--draft`.
- Mark it ready only after you answered Orion's first review. The same hook refuses `gh pr ready` until a session replied after Orion's first questions, Orion said `NO QUESTIONS`, Hub gave up on the thread, or 24 h passed with no Orion answer (heat can hold Orion's turns). One exception: when the pull request changes the first part of [orion.md](orion.md), only Orion's own answer counts, so wait for it. The hook does not check this yet (issue #5217).
- When the change needs an answer from Juniper first, put a line that starts with `Waits on Juniper: issue #N` in the description. The same hook then refuses `gh pr ready` while that issue is open with the label `needs-juniper`, or while GitHub does not answer.
- Override, Juniper's call only: `ORION_ALLOW_PR_READY=1 gh pr ready N`.
- **Ready means: a merge and Juniper's `git pull` are all that is left.** A second hook, `scripts/hooks/ready_to_pull.py`, refuses `gh pr ready` while the pull request needs something the pull will not do and that is not live yet. It merges the pull request into the newest main in a temporary checkout and looks at the live database and the live `.env` files. It writes nothing there. What must be live first:
  - a view that a service reads. Apply it before the merge with Juniper's yes ([access.md](access.md));
  - a database login, and its password in the service's live `.env`;
  - keys and list entries the new `.env_example` asks for;
  - a migration the pull refuses to apply by itself.
- Leave the rest to the pull: additive migrations, and ordinary rights on tables for a service's own login.
- Ask it yourself at any time: `python3 scripts/check_ready_to_pull.py --pr N`. It prints each blocker with the command that fixes it. Each write to the live database still needs Juniper's yes. "COULD NOT CHECK" means that the check is stuck, not that the pull request is wrong; it is never "ready". "NOTHING TO DEPLOY" means that no service is in the plan, so no service check ran.
- If a later push to a ready pull request adds such a need, the session is woken. Put the pull request back to draft (`gh pr ready N --undo`), fix it, and mark it ready again.
- Override, Juniper's call only: `ORION_ALLOW_PR_BLOCKS_PULL=1 gh pr ready N`. The variable approves nothing: Juniper gets a yes/no question that lists the blockers. Where nobody can answer, it is refused.
- Each refusal, question, waiver and wake is one line in `logs/orion-ready-to-pull.log` in the primary checkout. Orion can read it. So is a check that ran out of time, a wait for a merge that ended without one, and after each deploy whether both hooks are installed (`event=deploy_hooks`). A process that is killed cannot write its line. If the log cannot be written, the refusal or the question says so.
- A read grant for Orion on a table that the same pull makes is a note, not a blocker: a coding session applies it after the pull.
- When the last deploy left services behind and nothing newer is merged, a new `git pull` starts nothing. The check then prints the `rebuild_services_from_git_diff.sh --services` command that does, with Juniper's yes, and the job is not over until they run.
- What still blocks main is named with the time since when, to every session that starts. Read grants for Orion that were merged before the last deploy and are still not live are counted there too; they stop no service.
- The check never runs the pull request's code. A pull request that changes the deploy's own scripts is judged by main's version of them, and the answer says so.
- Nobody needs to watch: `scripts/orion_review_keepup.py` (cron, every 5 min) starts a headless Claude run on any PR whose Orion questions sit unanswered more than 10 min and whose own session is not working on them. Hub's More chat tools menu can turn that off and back on.

Before final handoff:

1. Run relevant tests.
2. Run relevant evals or explain the missing eval harness.
3. Run the code review skill in a subagent.
4. Fix all material findings.
5. Re-run affected checks.

Code review is not optional for implementation work.

Review output must be summarized in the PR report:

```markdown
## Review findings fixed

- Finding:
  - Fix:
  - Evidence:
```

If the review finds a material issue you cannot fix, final status is `DONE_WITH_CONCERNS` or `BLOCKED`.

## Working with the reviews

- Give the code review skill an explicit target, the pull request number or the branch. Without one it can review another session's work.
- Answer Orion round after round without asking Juniper first. Bring her only real decisions.
- Send Orion the current text: `python3 scripts/orion_session_thread.py send --pr <n> --note "<what changed>"`. A plain reply shows them the old version.
- A draft that waits for a date gets forgotten. Schedule the check.
