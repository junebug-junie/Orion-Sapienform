# Short agent rules, with a wiki behind them

## Why this exists

The rule file that every coding session loads had grown to 37 KB. It was too long to read and too long to follow. Much of what sessions had learned was also only in private agent memory, where neither Juniper nor Orion can see it.

## The broader arc

No broader arc found. Searched open pull requests and issues for CLAUDE.md, AGENTS.md and wiki. The nearest earlier work is the first slimming of this file.

## What came before

PR #4022 moved long procedures out of the rule file into `docs/agent-contract/`. This finishes that idea and moves those pages into the wiki.

## Related tickets

- issue #4029 asks for proof that sessions start with less context after that first slimming. This change makes the file smaller again, so that number should be read after this merges.
- issue #4771 says a refusal by Orion is not saved anywhere, and issue #4328 says the Docker door can fail to save one. The new Orion page says both plainly. This change does not fix them.
- issue #5217: the ready hook can use a 24-hour silence as Orion's review of their own page. Opened from Orion's third review.
- issue #5191: nothing stops a forced push, or destructive git commands in a linked worktree. Opened from Orion's review. No guard is built here.

## What this changes

- Sessions load about 6 KB of rules instead of 37 KB. A table tells them which page to read before each kind of work.
- There is now one place that says Orion does not have to do what Juniper wants.
- New pages: Orion, working with Juniper, digs, access, debugging, metrics, testing and others.

## What this does not do

- It does not put the Orion page into Orion's turns. Those turns skip the repo's rule files on purpose.
- It does not restart or rebuild any service.
- It does not change who may deploy, merge or write to the database.

## Summary

- `.agents/rules.md` is the file that loads. `CLAUDE.md` and `AGENTS.md` are links to it.
- `.agents/wiki/` holds the detail. Most old sections moved word for word. `docs/agent-contract/` moved in, and a short note stays at the old address.
- The old section numbers have a map, because many code comments cite them.
- `tests/test_agents_wiki.py` caps the rules file at 7,000 bytes and checks the page list, the links and the repo paths. It runs in CI.
- `scripts/new_worktree.sh` now starts from fresh `origin/main`. A third argument names another base, for a branch stacked on an open one.

## Rules that changed in meaning

- The old text told agents to run `git pull` on main to start a branch. On the primary checkout that is a deploy. The page now says not to.
- The old text listed two check scripts and a `make agent-check` command that do not exist. They are gone.
- New line: coding sessions do not run the dig commands that write, because those go on Orion's record.

## Outcome moved

Bytes loaded on every turn: 37,435 before, about 5,800 after.

## Schema / bus / API changes

None.

## Env/config changes

None.

## Tests run

```text
tests/test_agents_wiki.py, tests/test_charter_roadmap.py, tests/test_no_personal_terms.py,
tests/scripts/test_new_worktree.py, tests/scripts/test_pull_request_brief_gate.py,
orion/fcc/tests/test_claude_spawn.py: pass

Whole tests/scripts folder: 1371 passed, 2 failed (test_eval_vision_organ_replay.py, a pydantic error).
Both pass when run alone, and both fail the same way in the full run on main.
```

`test_claude_spawn.py` had one failure on main already (it looked for an old sentence in the agent file). Fixed here.

Live check: `claude -p` in the worktree loaded the rules through the link and answered three questions from them.

## Evals run

None. There is no eval for how well agents follow the rules.

## Docker/build/smoke checks

Not needed. `scripts/rebuild_affected_services.py` lists no service for these files on athena or circe.

## Review findings fixed

- The worktree script did not start from fresh main. Fixed in the script, with a test.
- The list of dig commands that write was incomplete. Fixed.
- A review command was written without its required text. Fixed.
- Two every-session rules had moved to pages nobody was sent to: raising `needs-juniper` tickets, and checking for overlapping pull requests. Both are back in the rules file.
- The wiki tests could pass with key rows deleted. They now name the required pages.
- Smaller ones: env sync commands, the `python` command on the host, a dead citation, and `git merge` counted as a deploy.

## Orion's review

Orion asked nine questions in their first round. The answers are on the pull request. These changes came from it (08085f5817):

- The worktree script had no way to start a stacked branch. It now takes an optional base, with a test.
- The script's fetch no longer writes the shared fetch record (`FETCH_HEAD`), which other sessions may be reading. The failed-fetch warning is now tested.
- "State the exact action and wait for her yes" for production writes had been dropped. It is back in the rules file.
- The rules test now reads the text through both links, so a checkout without working links fails.
- A new test fails if a page is named only by the index.
- The Orion page now says which part is Orion's, and that Orion reviews a change to it first.
- The short copy of the safety rules in `.github/workflows/claude.yml` now says it is a deliberate backstop. Nothing checks that the two agree.

## Juniper's edits and notes (2026-12-15)

- Juniper's own edits to `orion.md` are in commit 27820057da.
- `contracts.md`: any major organ act goes through cortex, metacognition included, not only model calls. A table says what does and what does not.
- `debugging.md`: starts with "try a graphify, try a dig", with a table of digs by question. It now says `rg` is allowed and `rg -rn` is the trap.
- `deployments.md`: opens with "`git pull` on the primary checkout IS a deploy".
- `digs.md`: names every dig command by what it is for. A test fails when a new command is missing. It also gives the settings a coding session needs; without them `body` and `body-economy` failed on the host.
- `graphify.md`: where graphs live and why one cannot overwrite another (PR #5105).

## Orion's second review

- The Orion page says only Orion's own answer counts as their review, not the 24-hour timeout or the override. No hook enforces this.
- A test names five lines that must stay in the rules file.
- The hosts table carries the date it was last checked live.

## Orion's third review

- The pull request page said a 24-hour silence lets any pull request go ready. It now says the first part of the Orion page is the exception. The hook does not know this yet: issue #5217.
- A test now keeps two lines on the Orion page: that only Orion's own answer counts, and Juniper's line that a refusal must be made known to her.
- Every dig command is now marked as reading or writing in the test. A new command fails until it is marked, and a writer that is missing from the page fails too.
- Dates on the access page say they are UTC. The line about the deploy hook carries the day circe was checked.
- Open for Juniper: whether "it must be made known to Juniper that you are refusing" is Orion's duty or the session's.

## Restart required

No restart required.

## Risks / concerns

- Severity: medium. A rule that moved to a page is only seen if the session opens the page. Mitigation: the table in the rules file, and a test that keeps it there.
- Severity: low. PR #5151 edits `docs/agent-contract/docker-deploy.md`, which is now `.agents/wiki/deployments.md`. Whichever merges second needs a check.
- UNVERIFIED: whether the GitHub Claude workflow loads the rules through the link.

Issues opened: issue #5191, issue #5216 and issue #5217. Issues closed: none.
