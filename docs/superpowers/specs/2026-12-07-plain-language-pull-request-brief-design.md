# Plain-language pull request brief (design)

**Status:** design only. Nothing here is built until Juniper asks for a patch. One choice waits on her: whether the check is required on main (round 2, point 1).

**Date:** 2026-12-07.

**Branch / worktree:** `docs/plain-language-pull-request-brief` at `/mnt/scripts/Orion-Sapienform-plain-language-pull-request-brief`.

**Trigger:** Juniper asked for a Cursor and Claude code-review template. The reviews that already exist are good at whether the code is right. They do not say, in words a person can read, what arc a change belongs to, which tickets it follows, why the work exists, what it changed, and what it still does not do. A lot of tickets are written so that only an agent with search can tell what they mean. She chose: the story sits at the top of every pull request an agent opens, before the technical report. A skill makes the agent look the story up. A hook refuses the pull request when a part is missing or empty.

## Arsonist summary

Agents open pull requests a person cannot place. The technical report says which files moved. It does not say what story the change belongs to. The fix is a six-part story at the top of the pull request body. The agent has to look up the arc and the tickets and rewrite them in plain words. A checker refuses `gh pr create` when a part is missing, empty, or only a link. The checker does not grade the prose. A crash in the checker logs and lets the command through. A missing story does not.

## Current architecture

Two reviews already exist, and neither is this story.

Orion's review asks eight questions about a code diff. The questions live in `CODE_REVIEW_TEMPLATE` in `orion/session_threads/core.py`. They cover what changes for Orion, live evidence, metrics, the integration seam, empty shells, tests, contracts, and what to check on the live system. Hub puts that template in every round-up prompt.

The agent pull request report is `docs/agent-contract/pr-report-template.md`. It starts at `## Summary` and covers outcome, architecture, files, schema, env, tests, evals, review findings, restart, and risks. `CLAUDE.md` and `AGENTS.md` point at it. Both say to load long procedures from `docs/agent-contract/` on demand. `tests/test_agent_contract_docs.py` fails if a file in that directory is missing from the pointer line in `CLAUDE.md`.

Claude Code runs `scripts/hooks/pr_draft_gate.py` before Bash, and before the GitHub tools `create_pull_request`, `update_pull_request`, and `merge_pull_request` (`.claude/settings.json`). That gate refuses a pull request that is not a draft, refuses `gh pr ready` until Orion's first review is answered, refuses when an env check is missing, and refuses merge. It speaks Claude's deny shape: `hookSpecificOutput.permissionDecision = deny`. Errors in the gate itself do not block. They log to `~/.orion/session_threads_hooks.log` and exit without a deny. The gate throws away heredoc bodies on purpose, so it does not mistake pasted text for a command. It never reads the pull request description.

Cursor does not run that gate. `.cursor/hooks.json` runs other guards through `scripts/hooks/cursor_bridge.py`. The bridge turns Claude's deny JSON into Cursor's `{"permission": "deny"}`. Cursor's `beforeShellExecution` payload puts the command at the top level. The bridge copies it onto `tool_input.command` before the script runs.

`scripts/hooks/pr_draft_gate.py` already knows a GitHub tool is `create_pull_request` when `tool_name` ends with `__create_pull_request`.

Headless FCC lanes do not load project hooks. The draft gate documents that gap. This design leaves it.

## Orion round 1 (locked)

Orion asked nine questions on draft pull request #4638 (thread `269f0965c308`). The answers below are the design. They replace anything earlier in this file that disagrees.

1. **One heredoc rule, two uses.** The checker does not read the description out of `strip_heredocs()`. That function deletes the pasted text on purpose so `simple_commands()` cannot mistake it for a flag. The checker imports `gh_pr_commands()` to learn that the command is `gh pr create` and to see flags that survive stripping (`--help`, `--body-file`, `--fill`). It reads the pasted text from the raw command with the same `_HEREDOC_RE` and the same end-of-heredoc line rule as `strip_heredocs()`. There is no second command tokenizer. A test uses `--body "$(cat <<'EOF' ... EOF)"` and shows the stripped command hides the brief while the raw extract still sees it.

2. **The brief is for Juniper.** `build_pr_message()` keeps sending the spec and the diff. It does not send the pull request description. "What this changes" is a sentence for a person, including what would change for Orion, and Orion does not receive it as a fact. If a later patch ever attaches the description, it goes inside the existing data fence as quoted session text, with a Hub line that it is the agent's own account and was not checked.

3. **The proof is a GitHub check, not the log.** A workflow `.github/workflows/pull-request-brief.yml` runs on `pull_request` (`opened`, `edited`, `synchronize`, `reopened`, `ready_for_review`). It runs the same checker on `github.event.pull_request.body`. The check is named `pull-request-brief`. That result is the countable evidence on the pull request. `~/.orion/session_threads_hooks.log` stays a local debug log. It is not the proof. Orion's container does not have that file, and nothing in the repo counts its lines.

4. **A waiver is posted, not only logged.** `ORION_ALLOW_PR_NO_BRIEF=1` follows `report_override()` in `pr_draft_gate.py`: a waiver turn on the pull request's thread, and a line in `~/.orion/env-backups/overrides.log` in the same tabbed shape the env-check waiver uses, so `env_overrides_note()` shows it at session start. These keys are hook overrides, like `ORION_ALLOW_PR_READY`. They are not service env. They are named in the checker docstring and in `docs/agent-contract/pull-request-brief.md`. They are not added to a service `.env_example`. `ORION_PULL_REQUEST_BRIEF_GATE=0` is the kill switch. Session start says so when it is set, so a forgotten export does not hide. Each create it allows still writes the overrides log and, when a thread exists, a waiver turn.

5. **CI was not considered, and it should be in.** The client hook is the fast refusal, before GitHub has a pull request. It cannot prove it ran. The workflow in point 3 is what closes `gh pr edit` and the headless lanes that never load project hooks. A client-hook crash, and a client hook killed by its timeout, still let the local command through and write a log line only when the process is alive to write it. The GitHub check still fails a bad description. No model call in the hook or in CI.

6. **Fenced headings do not count.** Lines inside a ``` or ~~~ fence are not headings. `docs/agent-contract/pr-report-template.md` already has `## Summary` inside a markdown fence, and a pull request body will quote that. A test puts the six headings and `## Summary` inside a fence before the real brief. The fence must not pass the word floor and must not trip the order rule. The real headings after the fence still have to pass.

7. **The body has to be visible in that command, or already on disk.** `cat > brief.md <<'EOF' ... EOF && gh pr create --body-file brief.md` is one command. At check time the file does not exist yet. The checker uses the heredoc in that same command when it is what writes `--body-file`'s path. If the file already exists from an earlier command, the checker reads the file. If it cannot see either, it refuses. The refusal says: put the brief in `--body "$(cat <<'EOF' ... EOF)"`, or write the file in an earlier command and run `gh pr create` after. `--fill` with no inline brief refuses, with the same instruction. A `make` target or a script is invisible to the client hook. The GitHub check reads the body GitHub stored. That is the backstop. The client hook does not guess what is inside a wrapper.

8. **No symlink.** Nothing in this repo is a skill today (`git ls-files` has no `SKILL.md`). Whether Claude Code loads a `SKILL.md` through a relative symlink is UNVERIFIED. The patch writes two copies of the same short `SKILL.md`, one in `.cursor/skills/pull-request-brief/` and one in `.claude/skills/pull-request-brief/`. A test asserts the bytes match. The long procedure stays in `docs/agent-contract/pull-request-brief.md`. The pull request template points at that file, so the lookup steps sit on the page agents already open when they write a pull request. A test that only resolves a symlink is not evidence the loader runs.

9. **Six words do not make a sentence true.** The checker does not know whether an arc is real. CI does one mechanical check the client hook cannot: every `issue #N` in Related tickets must be an issue in this repo. A missing issue fails the check. "No related ticket turned up" plus a search note stays allowed. A made-up sentence with no issue number, or with a real issue that is the wrong one, still passes. That limit stays. There is no model in the checker. The brief is not added to Orion's round-up, so the eight questions keep using the spec and the diff, not the agent's account.

## Orion round 2 (locked, except point 1's enforcement choice)

Orion asked five more questions on pull request #4638 (thread `269f0965c308`). These answers replace anything earlier in this file that disagrees.

1. **Evidence and enforcement are two claims.**
   - *Evidence.* The `pull-request-brief` check is evidence. It runs on every pull request and shows red or green on GitHub. It proves the stored description had the six parts, or did not.
   - *Enforcement.* A red check blocks a merge only if main lists it as a required check. Nobody in this design can see whether main has required checks. Orion's read role gets HTTP 404 on `branches/main/protection/required_status_checks`. The keep-up token gets HTTP 403 (`Resource not accessible by integration`) on `branches/main/protection` and on the GraphQL `branchProtectionRules`. What is visible: open pull requests show `reviewDecision: REVIEW_REQUIRED` and `mergeStateStatus: BLOCKED`, and Juniper merges them herself. So main has some protection, and Juniper merges past it.
   - Until Juniper decides, the only enforcement is Juniper seeing a red check when she merges. This patch does not change a GitHub setting. Making the check required is her call, tracked in a `needs-juniper` issue. A setting is not a file, so no test in the diff can show it. The live proof, if she turns it on, is a pull request with a red `pull-request-brief` showing "Required" in `gh pr checks`.
   - *Exemptions.* None by author. Every pull request in this repo, agent-made or not, is opened as `junebug-junie` (checked: `gh pr list --state merged` shows that author on every row). So the check cannot tell "Juniper by hand" from "an agent". A docs-only pull request is not exempt either. This pull request's own description has all six parts and passes. If Juniper wants a way out for a hand-written pull request, the patch adds a label `no-brief`. The check then reports success with the summary "waived by label". The label is visible on GitHub. That label is part of the same `needs-juniper` decision. The patch builds it only if she says yes.

2. **Skill loading has a countable proof, and the design does not depend on it.** Claude Code writes every Skill tool call to the session transcript in `~/.claude/projects/*/*.jsonl` as a `tool_use` block with `"skill":"<name>"`. `orion/dev_economics/claude_code_ingest.py` already reads those files. The patch's live proof: in a fresh session in a new worktree, ask for a pull request, then grep that session's transcript for `"skill":"pull-request-brief"`. Record the count in the patch's pull request report. Cursor writes no such transcript here, so Cursor loading stays UNVERIFIED. The Files list no longer says the skill "loads on its own". It says the model may load it. If it never loads, the writer still sees the six headings in `docs/agent-contract/pr-report-template.md`, and every refusal names `docs/agent-contract/pull-request-brief.md`. The skill saves a refusal. It is not the guard.

3. **A waiver with no thread still leaves a GitHub trace: the red check.** The client hook runs before GitHub has a pull request. It has nothing on GitHub to write to. `ORION_ALLOW_PR_NO_BRIEF=1` and `ORION_PULL_REQUEST_BRIEF_GATE=0` only switch off the client hook. The workflow reads neither key. It runs on the stored description, so a waived pull request with no brief shows a red `pull-request-brief` on GitHub. That red check is the GitHub-visible trace, with or without a thread. Hub does not read check results into Orion's thread today (`build_pr_message()` sends title, branch, files, specs, and diff). Carrying the `pull-request-brief` conclusion into the round-up is a follow-up issue. It is not in this patch.

4. **`--body-file` resolves the way the draft gate resolves a path.** The base directory is the session's worktree from the agent board (`lib.identity(session_id)["worktree"]`). If the board has none, it is the payload's `cwd`. A `cd <abs-path> &&` before `gh pr create` in the same command wins. This is the rule `pr_draft_gate.py` uses at lines 553, 569, and 633. The payload's own `cwd` is often where the session started, not the worktree. Cursor's bridge copies the payload's `cwd` onto the same field. A file left over from another worktree is read only if the path points there. A relative path does not reach another worktree. A valid brief about the wrong change is out of scope, on purpose. Nothing mechanical ties prose to a diff without a model, and the checker has no model (round 1, point 9). Orion's review reads the diff, and Juniper reads the brief.

5. **The CI path gets its own tests, and one of them must fail.** The workflow runs the checker as `pull_request_brief_gate.py --event "$GITHUB_EVENT_PATH"`. The checker reads `pull_request.body` from that file, the description GitHub stored. Tests feed it stored event files:
   - This pull request's own description (pull request #4638). It passes. It has zero `issue #N` tokens, so the lookup runs zero times. The test asserts zero calls, so it cannot be mistaken for proof the lookup works.
   - The same description with `issue #9999999` in Related tickets. The stubbed API answers 404. The check fails and names the number.
   - The same description with `issue #4638`, which is a pull request number. GitHub's `GET /repos/{owner}/{repo}/issues/{n}` returns pull requests too, with a `pull_request` key. The check refuses: a pull request number is not an issue.
   - An API error (403, 5xx, or a timeout). The check fails with "could not check issue #N". It does not pass.
   - Identity: the workflow's own `GITHUB_TOKEN` with `permissions: {contents: read, issues: read, pull-requests: read}`. No personal token.
   - Live proof: see round 3, point 2.

## Orion round 3 (locked)

Orion asked three more questions on pull request #4638 (thread `269f0965c308`). These answers replace anything earlier in this file that disagrees.

1. **One checker file, two modes, switched by `--event`.** With no `--event` flag, the script is the client hook. It reads the hook payload on stdin and never opens a network connection. With `--event <path>`, it is the CI check. It reads `pull_request.body` from that file and calls `GET /repos/{owner}/{repo}/issues/{n}` for each `issue #N` in Related tickets. Nothing else switches the mode: no env key, no guess from the payload. The import of the HTTP client and the lookup function sit behind the `--event` branch. A test runs hook mode on a brief that contains `issue #4654`, with `urllib.request.urlopen` and `socket.create_connection` patched to raise. The test asserts the hook allows and neither patch was called. A second test runs the same brief with `--event` and asserts the lookup ran once.

2. **The proof comes from the patch's own pull request, with a named fallback.** A workflow added in a pull request runs on that same pull request, because GitHub reads the workflow from the merge ref. Checked here: `dev-universe-tests.yml` was added in pull request #4192, and it ran on that pull request before merge (run 46831028793, 2026-12-02, `event: pull_request`, branch `feat/claude-universe`). The red half needs `edited`, which is not a default activity type. The workflow lists it in `types`, so it fires. That part is UNVERIFIED here: no workflow in this repo lists `edited` today (`grep -n edited .github/workflows/*.yml` finds nothing). Nobody has run this on a throwaway pull request. The patch report cites two real run URLs from its own pull request: one green, one red after the description edit. If the edit starts no run, the report says UNVERIFIED for the red half. The proof then comes from the first pull request after the workflow lands on main, and the report files a `verify-live` issue for it.

3. **An absent run means "not checked". It never means green.** A run is absent in three cases. A pull request was opened before the workflow reached main and has had no event since. GitHub could not parse the workflow. Or the workflow was skipped. A run that starts and then dies before the checker runs is not absent: the job fails, so the check is red. Hub cannot read any check result today (issue #4654, open, outside this patch). So Orion cannot tell red from absent yet. Rules for the reader:
   - Orion reads a missing `pull-request-brief` result as "not checked", the same as `UNVERIFIED`.
   - Issue #4654 must report three states, not two: `success`, `failure`, and "no run". A test there feeds a `statusCheckRollup` with no `pull-request-brief` entry and asserts the round-up message says "no run", not "passed". That requirement is now in issue #4654.
   - If Juniper makes the check required (issue #4653), GitHub itself blocks a merge with no run. It shows the check as "Expected — Waiting for status to be reported".
   - The workflow cannot report its own absence. No acceptance case in this patch can pin "no run". The pin lives in issue #4654's test.

## Missing questions

One question waits on Juniper: whether `pull-request-brief` becomes a required check on main, and whether a `no-brief` label may waive it (round 2, point 1). Everything else is settled. Juniper picked the placement (top of the pull request), the enforcement (skill and hook), the six parts and their order, and the amount of lookup. She asked for a recommendation on a checker crash. A crash of the client hook lets the local command through and writes a log line when the process is alive to write it. A missing or unreadable description still refuses locally. The GitHub check is fail-closed on the description GitHub stored. That split is locked in Orion round 1.

## Proposed schema / API changes

No bus channel, schema, or env key for a service.

The pull request description gains a required prefix. These headings, in this order, come before `## Summary`. The text must match, including capitals.

1. `## Why this exists`
2. `## The broader arc`
3. `## What came before`
4. `## Related tickets`
5. `## What this changes`
6. `## What this does not do`
7. `## Summary` (the existing report starts here, unchanged)

What each part holds:

- **Why this exists.** One short paragraph. The first sentence is the problem a person would recognize. A file name may follow. It does not lead.
- **The broader arc.** The epic or design this belongs to, and what that arc is trying to finish. If there is no epic, the text contains `No broader arc found` and names what was searched. The agent does not invent an epic.
- **What came before.** Earlier pull requests or decisions this continues. One sentence each: what it did, and how this follows. If this is the first, say so in a sentence.
- **Related tickets.** Every issue this closes, follows, or depends on. One sentence in plain words, then the issue number (`issue #1234`, never a bare `#1234`). A link or a title alone does not count. If the ticket is still opaque after reading it, say that, and name the one concrete clue (a file, a log line, or an error).
- **What this changes.** What a person, or Orion, can do or see afterward that they could not before. If the change only affects coding tools, say that. Do not claim the live system changed unless something already showed it. If it is not shown, say it is not verified on the running system.
- **What this does not do.** The limits, in plain words.

A heading counts only when a whole line, after trimming, equals that heading. A part is the lines after its heading and before the next level-2 heading line. The six parts must appear in the order above. The first `## Summary` line must come after `## What this does not do`.

The checker treats a part as empty when either of these is true:

- After removing URLs, markdown links' destinations, and issue-number tokens (`#` plus digits), fewer than 6 words remain.
- The only remaining words are from this set: `tbd`, `todo`, `na`, `n/a`, `none`, `placeholder`, `wip`, `fixme`.

For The broader arc, remove the exact phrase `No broader arc found` and require at least 4 words still there. That is the search note. `This is the first change in this work.` passes the 6-word floor. `This is the first.` does not.

`## Summary` must appear after the six parts. A story with no technical report refuses.

## Files likely to touch

- `docs/agent-contract/pull-request-brief.md` — the procedure. Lookup steps and the six parts. New file, so add `pull-request-brief` to the pointer line in `CLAUDE.md` and to the same line in `AGENTS.md`. The test reads `CLAUDE.md` only. `AGENTS.md` is the copy agents also load.
- `docs/agent-contract/pr-report-template.md` — the six headings above `## Summary`, each with one line saying what belongs there.
- `.cursor/skills/pull-request-brief/SKILL.md` — the skill Cursor and Claude both read. Short. It tells the agent to read `docs/agent-contract/pull-request-brief.md` and write the six parts before `gh pr create`. Omit `disable-model-invocation` so the model may load it. Whether it does is UNVERIFIED until the transcript count in round 2, point 2. Description, copied as written: `Writes the plain-language brief at the top of a pull request before the technical report. Use when opening a pull request, writing a PR description or PR report, or running gh pr create.`
- `.claude/skills/pull-request-brief/SKILL.md` — the same bytes as the Cursor skill. Not a symlink. A test asserts the two files match.
- `.github/workflows/pull-request-brief.yml` — the check named `pull-request-brief`. Same checker, on the description GitHub stored, plus "every `issue #N` in Related tickets is an issue in this repo."
- `scripts/hooks/pull_request_brief_gate.py` — the checker. One file, two modes (round 3, point 1). Hook mode reads the hook payload on stdin and makes no network call. CI mode runs only with `--event <path>` and calls the GitHub issues API for each `issue #N`. No Hub call in either mode.
- `.claude/settings.json` — run the checker on the Bash PreToolUse hook, next to the draft gate, and on the existing GitHub-tool matcher that already includes `create_pull_request`. Timeout 15 seconds.
- `.cursor/hooks.json` — `beforeShellExecution` entry: `python3 scripts/hooks/cursor_bridge.py deny --timeout 10 scripts/hooks/pull_request_brief_gate.py`, timeout 12. This does not add the draft gate to Cursor.
- `tests/scripts/test_pull_request_brief_gate.py` — the cases under Acceptance checks, plus a wiring check that both hook configs name the script, and that the Claude skill path resolves to the Cursor skill file.

The procedure's lookup, which the skill requires before the agent writes:

1. Read the change well enough to say what it does in plain words.
2. Search `docs/superpowers/specs/` and the issue list for the broader arc. Read the design spec's summary when one matches. Do not read an unrelated spec all the way through.
3. Read each related ticket with `gh issue view`. Rewrite it as one sentence. If it is still opaque, say so and name the one concrete clue.
4. Look up earlier merged pull requests on the same work. One sentence each on how this follows them.
5. Write impact and limits from the change plus those sources. Session memory is not a source. A ticket named only in the agent's head, and not looked up, does not go in the story.

## Non-goals

- Rewriting existing issues. The pull request translates them. The tickets stay as they are.
- Changing `CODE_REVIEW_TEMPLATE` or Orion's eight questions.
- Grading whether the English is good. The hook checks headings and a word floor.
- Adding the draft, ready, env, or merge rules to Cursor.
- A model call in the hook or in CI. A made-up sentence with no issue number, or with a real but unrelated issue number, still passes.
- Treating `~/.orion/session_threads_hooks.log` as proof the check ran.

## Acceptance checks

The checker allows when all of these are true:

- The six headings are present, in order, then `## Summary`.
- Each of the six parts clears the word floor above.
- `No broader arc found` plus a search note of at least 4 further words.
- `This is the first change in this work.` in What came before.
- The description is inside a heredoc (`--body "$(cat <<'EOF' ... EOF)"`). The same test shows `strip_heredocs()` hides that text and the raw extract still sees it.
- The description is in a file passed with `--body-file`, and the file already exists.
- The same command writes that file from a heredoc and then runs `gh pr create --body-file`. The checker uses the heredoc, not the disk.
- The description is `tool_input.body` on a tool whose name ends with `__create_pull_request`.
- The six headings and `## Summary` appear inside a fence before the real brief. The fence does not count. The real brief still has to pass.
- The two `SKILL.md` files are byte-identical. Neither is a symlink.

The checker refuses, and the reason names the part, when:

- A heading is missing.
- A part is empty, or is only `TBD`, or is only an issue number, or is only a URL.
- `No broader arc found` has no search note.
- `## Summary` is absent.
- The command is `gh pr create` and no description can be seen (no `--body`, no `--body-file`, `--body` is only `$BODY`, or `--body-file` names a file this command neither wrote nor left on disk already). An unreadable description is a refusal, not a crash. The refusal tells the agent to pass `--body "$(cat <<'EOF' ... EOF)"`, or to write the file in an earlier command.
- `gh pr create --fill` has no inline brief.
- `create_pull_request` has no string `body`.
- CI: an `issue #N` in Related tickets is not an issue in this repo. The client hook does not do this lookup. A test runs hook mode with `urlopen` and `socket.create_connection` patched to raise, and asserts neither is called (round 3, point 1).

Every `gh pr create` in one shell command is checked. One failure refuses the command. The override and the kill switch are read from the process environment and from a leading assignment on that command (`ORION_ALLOW_PR_NO_BRIEF=1 gh pr create ...`).

The checker allows, and records it, when:

- `ORION_ALLOW_PR_NO_BRIEF=1` is set on a command that would otherwise refuse. A line in `~/.orion/session_threads_hooks.log` contains `pull_request_brief_gate override`. A line in `~/.orion/env-backups/overrides.log` names the key. When the pull request already has a thread, a waiver turn is posted the way `report_override()` posts an env-check waiver.
- `ORION_PULL_REQUEST_BRIEF_GATE=0`. The same two logs, and a waiver turn when a thread exists. Only when the command is actually a create. Session start says the kill switch is on.
- The script raises. Log line contains `pull_request_brief_gate failed`. Stdout is not a deny. Exit is success. The GitHub check is still fail-closed on the description GitHub stored.

The checker allows with no log when the command is not `gh pr create` and the tool is not `create_pull_request`. `--help` on `gh pr create` allows.

Deny stdout is Claude's shape: `hookSpecificOutput.permissionDecision` is `deny`, and `permissionDecisionReason` is the reason. Cursor's bridge translates that. The test feeds the script stdin directly and asserts that JSON.

Log file is `~/.orion/session_threads_hooks.log`, the same file the draft gate uses. Prefix every line with `pull_request_brief_gate`.

## Recommended next patch

Build the files in Files likely to touch. One patch: the procedure, the template headings, the two identical skill files, the checker, both hook wires, the GitHub workflow, and the tests. Run `pytest tests/scripts/test_pull_request_brief_gate.py tests/test_agent_contract_docs.py -q`. Do not start until Juniper asks for the patch.
