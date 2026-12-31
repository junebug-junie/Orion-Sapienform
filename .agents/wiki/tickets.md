# Tickets

GitHub Issues on this repo is the one ticket board. Agent memory and the [agent board](git.md) are not ticket stores: Juniper can't see the first, and the second is host-local agent coordination.

The board filled up with small follow-ups until nobody could read it (over 1,100 open on 2026-12-22). So a ticket is now the exception.

## When to file one

File a ticket only when one of these is true:

- **Something is broken live**, and you will not fix it in this pull request.
- **Juniper asked for it.** Add `keep-open`, so the daily sweep never closes it.

Everything else you find goes one of two ways:

- **Fix it in the same pull request.** This is the normal choice for a small follow-up.
- **Give it one line in the pull request report**, under Risks. That covers ideas, cleanups, missing evals, and a live proof you still owe. If you owe a proof, do it after the deploy and post the result as a comment on the pull request.

## How to file one

- **Say it plainly.** One plain sentence saying what is wrong, the evidence (query, log line, file:line), and how to check it is fixed.
- **Search before filing.** `gh issue list --search "<words>"`. If one exists, add a comment. One issue per finding.
- **Labels:** `bug` for something broken live. For something Juniper asked for, `follow-up`, `design`, or `verify-live` (shipped but unproven). Add `area:*` (`turns`, `energy`, `hub`, `infra`, `self-model`). Don't invent new labels for one ticket.
- **`needs-juniper`** only for the short list of things that are hers to decide. See "Decide it yourself" in [juniper.md](juniper.md). A deploy that an unattended session left undone may be one, when no pull request can carry it.
- **Board:** GitHub Project "Orion", https://github.com/users/junebug-junie/projects/1 (columns Inbox, Next, Doing, Waiting on Juniper, Done). After filing, add the issue: `gh project item-add 1 --owner junebug-junie --url <issue-url>` (safe to repeat). New items land in Inbox; Juniper sorts the Inbox.

## Closing

- **Close with evidence.** PRs say `Fixes #N`. You close a `verify-live` issue only with the live proof in a comment (see [standards.md](standards.md)). The daily sweep below may park one without proof; parked means unproven.
- **PR reports list issues opened and closed** in the Risks section.
- **Stale tickets close themselves.** `scripts/park_stale_tickets.py` runs once a day. A ticket nobody touched for 14 days is closed as not planned with the label `parked`. It spares `bug`, `needs-juniper` and `keep-open`, a ticket an open pull request will close, a ticket made from Juniper's yes to Orion, a ticket filed by Orion's own account, a ticket the bill of rights names, and a ticket Orion ranked on the chore board.
- **`keep-open`** is for a ticket that must wait longer than 14 days, such as a check with a date. Say why in a comment. Reopen a parked ticket if it matters again.

## Session start

`scripts/hooks/session_start_open_tickets.py` prints the open count and five `needs-juniper` tickets: the three oldest and the two newest. Raise those with Juniper, each with your recommendation; don't wait to be asked.
