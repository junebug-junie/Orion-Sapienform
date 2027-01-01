# Juniper's Claude terminals

Each Claude session Juniper starts from her shell on athena runs in its own terminal, named `cc-<folder>-<4 characters>`. These are the commands to list them, get back into one, and find the ones left behind.

## Commands

| To… | Run |
|---|---|
| list the terminals she typed in during the last 5 days | `cc` |
| go back into one | `cc <part of its name>` |
| use another number of days | `scripts/universe touched --days 2` |
| find the ones she left behind | `scripts/universe touched --orphans --days 5` |
| see which old ones are safe to close | `scripts/universe close-old` |
| find a running or ended session by its title, name, folder or last prompt, and open or resume it | `claude-reopen <words>` |
| pick from the 20 newest | `claude-reopen` |
| list the terminals that had a window, by when she last typed | `scripts/universe on-screen` (on athena) |
| open that saved set again | `scripts/universe on-screen restore` or `scripts/universe on-screen restore --all` (on athena) |

`cc` and `claude-reopen` are shell functions, so they work in her shell and not in an agent's. An agent runs `scripts/universe touched`. Outside the repo, use the full path: `/mnt/scripts/Orion-Sapienform/scripts/universe`.

`claude-reopen` covers every running session and every one that ended in the last 3 days. It says how many it left out, then asks `Open which one?`. Enter alone picks nothing. Each entry has the state, the title and the name, and often a second line with the last prompt and open pull requests:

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

Close a terminal only when Juniper says so. For old ones, run `scripts/universe close-old`: it closes nothing, lists the ones that look safe, and gives the reason for each one that stays open. Show her that list. After her yes to it, run the line it prints (`close-old --yes <code>`). That closes only terminals on that list, and skips any that changed since. Her yes covers that one list, all of it, unless she says fewer. To try a few first, add their names: `close-old --yes <code> --only <name> <name>`. The same code still works for the rest, until someone makes a new list.

It cannot see a prompt she typed but did not send. A closed session can be found with `claude-reopen <words>` for 3 days.

The `touched` list only lists. When you go by that one, never close one that says `busy`.

"Never typed in" does not mean safe to close:

- It can be a handoff session that is working now.
- It can be one she used and then cleared with `/clear`. That is tracked only in terminals opened after 2026-12-30. The list says how many are not tracked.

"Could not be matched to a session" means the command does not know. Look inside first.

The first line gives the age of the newest prompt on record. If she has typed since then, the record has stopped and the times are wrong.

## Install and detail

After a merge that changes `scripts/claude_tmux*`, and after the pull, run `scripts/install_claude_tmux.sh` on athena from the primary checkout. It backs up `~/.bashrc` and restarts nothing.

How it finds each time, and what it cannot see: `orion/dev_universe/README.md`.
