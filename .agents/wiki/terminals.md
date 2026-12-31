# Juniper's Claude terminals

Each Claude session Juniper starts from her shell on athena runs in its own terminal, named `cc-<folder>-<4 characters>`. These are the commands to list them, get back into one, and find the ones left behind.

## Commands

| To… | Run |
|---|---|
| list the terminals she typed in during the last 5 days | `cc` |
| go back into one | `cc <part of its name>` |
| use another number of days | `scripts/universe touched --days 2` |
| find the ones she left behind | `scripts/universe touched --orphans --days 5` |
| pick from a numbered list of running and ended sessions, and open or resume one | `claude-reopen` |

`cc` and `claude-reopen` are shell functions, so they work in her shell and not in an agent's. An agent runs `scripts/universe touched`. Outside the repo, use the full path: `/mnt/scripts/Orion-Sapienform/scripts/universe`.

`claude-reopen` prints every running session and every one that ended in the last 3 days, then asks `Open which one?`. Enter alone picks nothing. The list was 324 entries long on 2026-12-31, so `cc <part of its name>` is quicker for a running one. Each entry has the state, the title and the name, and often a second line with the last prompt and open pull requests:

```text
  12) waiting  Sky map  (cc-main-1a2b · main)
    ship the tests  open PRs: 2
```

An ended session resumes only in its own folder. When that folder is gone, usually a removed worktree, the command says `Not resumed` and gives the session id, and the leave line gives no resume command. `cc` does the same for `r` on a brief.

A shell that was open before an install keeps the old functions. Load the new ones with `source ~/.bashrc`.

## When she leaves a session

The shell names the one she left, with the way back:

```text
Left cc-main-1a2b (still running). Back in: cc cc-main-1a2b
Left cc-main-1a2b (ended). Resume: cd <folder> && claude --resume <id>
```

## Before anyone closes a terminal

The list only lists. Close a terminal only when Juniper says so, and never one that says `busy`.

"Never typed in" does not mean safe to close:

- It can be a handoff session that is working now.
- It can be one she used and then cleared with `/clear`. That is tracked only in terminals opened after 2026-12-30. The list says how many are not tracked.

"Could not be matched to a session" means the command does not know. Look inside first.

The first line gives the age of the newest prompt on record. If she has typed since then, the record has stopped and the times are wrong.

## Install and detail

After a merge that changes `scripts/claude_tmux*`, and after the pull, run `scripts/install_claude_tmux.sh` on athena from the primary checkout. It backs up `~/.bashrc` and restarts nothing.

How it finds each time, and what it cannot see: `orion/dev_universe/README.md`.
