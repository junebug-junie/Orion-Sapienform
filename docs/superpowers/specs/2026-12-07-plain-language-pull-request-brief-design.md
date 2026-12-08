# Plain-language pull request brief (design)

**Status:** design only. Nothing here is built until Juniper asks for a patch.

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

## Missing questions

None left open. Juniper picked the placement (top of the pull request), the enforcement (skill and hook), the six parts and their order, and the amount of lookup. She asked for a recommendation on a checker crash. The recommendation is locked below: a crash lets the command through and writes a log line. A missing or unreadable description still refuses.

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
- `.cursor/skills/pull-request-brief/SKILL.md` — the skill Cursor and Claude both read. Short. It tells the agent to read `docs/agent-contract/pull-request-brief.md` and write the six parts before `gh pr create`. Omit `disable-model-invocation` so the skill loads on its own. Description, copied as written: `Writes the plain-language brief at the top of a pull request before the technical report. Use when opening a pull request, writing a PR description or PR report, or running gh pr create.`
- `.claude/skills/pull-request-brief/SKILL.md` — a relative symlink to the Cursor skill file. One file, so the two cannot drift.
- `scripts/hooks/pull_request_brief_gate.py` — the checker. Local only. No network. No Hub call.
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
- Closing the headless-FCC gap. Lanes that do not load project hooks still skip this, same as the draft gate.
- Watching `gh pr edit`. An edit can remove the story after create. That is a known hole. The first patch guards create only.
- A model call inside the hook.

## Acceptance checks

The checker allows when all of these are true:

- The six headings are present, in order, then `## Summary`.
- Each of the six parts clears the word floor above.
- `No broader arc found` plus a search note of at least 4 further words.
- `This is the first change in this work.` in What came before.
- The description is inside a heredoc (`--body "$(cat <<'EOF' ... EOF)"`).
- The description is in a file passed with `--body-file`, and the hook reads that file.
- The description is `tool_input.body` on a tool whose name ends with `__create_pull_request`.

The checker refuses, and the reason names the part, when:

- A heading is missing.
- A part is empty, or is only `TBD`, or is only an issue number, or is only a URL.
- `No broader arc found` has no search note.
- `## Summary` is absent.
- The command is `gh pr create` and no description can be seen (no `--body`, no `--body-file`, or `--body` is only `$BODY`). An unreadable description is a refusal, not a crash.
- `create_pull_request` has no string `body`.

Every `gh pr create` in one shell command is checked. One failure refuses the command. The override and the kill switch are read from the process environment and from a leading assignment on that command (`ORION_ALLOW_PR_NO_BRIEF=1 gh pr create ...`).

The checker allows, and logs, when:

- `ORION_ALLOW_PR_NO_BRIEF=1` is set on a command that would otherwise refuse. Log line contains `pull_request_brief_gate override`.
- `ORION_PULL_REQUEST_BRIEF_GATE=0`. Log line contains `pull_request_brief_gate disabled`. Only when the command is actually a create.
- The script raises. Log line contains `pull_request_brief_gate failed`. Stdout is not a deny. Exit is success.

The checker allows with no log when the command is not `gh pr create` and the tool is not `create_pull_request`. `--help` on `gh pr create` allows.

Deny stdout is Claude's shape: `hookSpecificOutput.permissionDecision` is `deny`, and `permissionDecisionReason` is the reason. Cursor's bridge translates that. The test feeds the script stdin directly and asserts that JSON.

Log file is `~/.orion/session_threads_hooks.log`, the same file the draft gate uses. Prefix every line with `pull_request_brief_gate`.

## Recommended next patch

Build the files in Files likely to touch. One patch: the procedure, the template headings, the skill and its symlink, the checker, both hook wires, and the tests. Run `pytest tests/scripts/test_pull_request_brief_gate.py tests/test_agent_contract_docs.py -q`. Do not start until Juniper asks for the patch.
