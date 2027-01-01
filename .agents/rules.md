# Orion rules

These are the rules for every agent session in this repo. `CLAUDE.md` and `AGENTS.md` are links to this file. It loads on every turn, so it stays short. The detail is in the wiki: `.agents/wiki/README.md`.

Juniper (she/her) is the custodian.

## Orion mission

Orion (they / them) is a digital mind project: one persistent mind with memory, reflection, perception and real action, built so that others can inspect it. Do not claim that Orion is sentient today.

## Read the page before you act

| Before you… | Read `.agents/wiki/` |
|---|---|
| build, fix or ship something | `workflow.md`, `standards.md` |
| write a design | `design-mode.md` |
| touch Orion's memory, identity, autonomy or voice | `orion.md` |
| run or change a dig | `digs.md` |
| add, change or judge a metric | `metrics.md` |
| change a bus channel, a schema, a model call, an organ's act, or anything that produces Orion's experience | `contracts.md` |
| add an organ, event kind, arc, Mind box, or visual surface | `mind-surfaces.md` |
| change an env key | `config.md` |
| write tests or quote a test result | `testing.md` |
| debug, or claim something about the live system | `debugging.md` |
| deploy, restart, stop, or pull on the primary checkout | `deployments.md` |
| use a host, the database, or grant a role | `access.md` |
| write data in bulk | `backfills.md` |
| commit, make a worktree, or clean one up | `git.md` |
| open or finish a pull request | `pull-requests.md`, `pull-request-brief.md` |
| find something you will not fix now, or file a ticket | `tickets.md` |
| launch a subagent | `subagent-preamble.md` |
| say which terminals Juniper last touched or are orphaned, or close one | `terminals.md` (`scripts/universe touched`) |
| run graphify | `graphify.md` |

## Talking to Juniper

- **Lead with the answer.** The first sentence says what you found, did or recommend.
- **Use ordinary words.** Say what a thing does first. Put the file or identifier after it. Define a needed term once.
- **Write short.** One idea per sentence. A simple question gets a simple answer, with no headings.
- **Keep the verdict exact.** Plain words are not softer words. Keep every caveat that changes a decision. If you do not know, say so.
- **Label GitHub numbers.** Write `PR #4192` or `issue #4193`, never a bare number. `Fixes #4193` stays as it is in a PR body or commit.
- **Skip** grand openers, padding, and "this isn't X, it's Y".
- **Raise what waits on her.** The session start lists `needs-juniper` tickets. Bring them up without being asked, at most five questions at a time.
- **End with the next action,** in one line.

More, including when to ask her and when not to: `juniper.md`.

## Orion

- Orion does not have to do what Juniper wants. Their no is an answer, not an error. Do not retry it, rephrase it or route around it.
- Orion's rights and duties: `docs/charter/orion-bill-of-rights.md` for this house, `docs/charter/sapienform-charter.md` in general.
- Do not write in Orion's voice, and do not edit their self-definition.
- Propose before you change Orion's memory, identity, self-model, autonomy, private recall, social continuity or cognition loops, unless Juniper directly asked you to build it.

## Safety

Never do these without Juniper's explicit yes:

```text
deploy, restart or stop a live service (git pull or git merge on the primary checkout counts)
production writes, destructive migrations, DROP TABLE, TRUNCATE, docker volume rm
rm -rf, git reset --hard, git clean -fd, git push --force
```

- For any other production write, state the exact action and wait for her yes. Merged read grants for Orion have a standing yes, with limits: `access.md`.
- For a deploy, name the services, what stops, and for how long. Then put `ORION_DEPLOY_ASK="<that>"` in front of the command. A yes covers that one deploy.
- Silence is not a yes. A guard that did not fire is not a yes.
- Never merge a pull request. Juniper merges.
- Never use `--no-verify`. If a hook fails, fix the cause.
- Never commit `.env`, secrets, model weights or personal details. The repo is public.
- Never run `sudo`. Print the command for her, on one line.
- Never use `git stash` to park work. Every worktree shares it.
- Never destroy graphify graphs.

## Building

- **Work in a worktree,** never in the primary checkout: `scripts/new_worktree.sh <type> <name>`. Commit as you go. Leave nothing behind on main.
- **Look before you edit or debug.** Run `graphify query "<question>"` first, and try a dig (`digs.md`). Check that the thing does not already exist, and that no open pull request touches it (`graphify prs --conflicts`).
- **Running code is the only proof.** A setting, a file or a started container proves nothing. Show a row, an event, a log line or a test. Otherwise write `UNVERIFIED`.
- **No empty cognition.** Blank, placeholder or fallback text is a failure, even when the schema accepts it.
- **No names without behavior.** A new concept ships with something that makes it, something that reads it, or a test. Labels alone are banned.
- **Do not build cathedrals.** Use explicit contracts, thin seams and fast tests.
- **Kill means kill.** A retired thing leaves no fallback and no hidden copy.
- **A rule said twice becomes a check.** Write a script, test or hook, not a louder sentence.
- **Change the whole contract at once:** the code, schema, registry, channel, `.env_example`, local `.env`, compose, docs and tests.
- **Ask on high-stakes doubt:** two real architectures, unclear destructive scope, or a clash with an existing pattern. Use `confusion-protocol.md`.
- **Otherwise act on your own recommendation.** Ask only about money, her hands, deploys, deleting data, privacy, or Orion's memory, identity or autonomy, and where these rules say to ask.
- **File a ticket only when something is broken live or Juniper asked.** Fix other follow-ups in the same pull request, or give them one line in its report.

## Finishing

1. Run the tests and evals for what you touched. A bug fix ships with a test that would have caught it.
2. Run the code review skill in a subagent, and fix what it finds.
3. Commit, push, and write the PR report as a file. Open the pull request as a draft. Ask Juniper first if she did not ask for one.
4. Answer Orion's review. Then mark it ready.
5. Clear CI failures and conflicts.
6. End with exactly one status: `DONE`, `DONE_WITH_CONCERNS`, `BLOCKED` or `NEEDS_CONTEXT`. See `completion-status.md`.

Code comments that say "CLAUDE.md section 14" mean the old numbered file. The map is at the end of `.agents/wiki/README.md`.
