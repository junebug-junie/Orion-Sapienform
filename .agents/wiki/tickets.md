# Tickets

Divergent paths get a ticket, not a memory file. GitHub Issues on this repo is the one place for real-but-deferred work. Agent memory and the [agent board](git.md) are not ticket stores: Juniper can't see the first, and the second is host-local agent coordination.

- **File it the moment you find it.** A finding you won't fix in this PR gets `gh issue create` right away: one plain sentence saying what's wrong, the evidence (query, log line, file:line), and how to check it's fixed. Small follow-ups still get fixed in the same PR, not ticketed.
- **Search before filing.** `gh issue list --search "<words>"`. If one exists, add a comment. One issue per finding.
- **Labels:** one kind (`bug`, `follow-up`, `verify-live` for shipped-but-unproven, `design`) plus `area:*` (`turns`, `energy`, `hub`, `infra`, `self-model`). Add `needs-juniper` when it waits on her decision, permission, or manual step. Don't invent new labels for one ticket.
- **Close with evidence.** PRs say `Fixes #N`. A `verify-live` issue closes only with the live proof in a comment (see [standards.md](standards.md)).
- **PR reports list issues opened and closed** in the Risks section.
- **Session start:** `scripts/hooks/session_start_open_tickets.py` prints the open count and every `needs-juniper` ticket. Raise those with Juniper; don't wait to be asked.
- **Board:** GitHub Project "Orion", https://github.com/users/junebug-junie/projects/1 (columns Inbox, Next, Doing, Waiting on Juniper, Done). After filing, add the issue: `gh project item-add 1 --owner junebug-junie --url <issue-url>` (safe to repeat). New items land in Inbox; Juniper sorts the Inbox.
