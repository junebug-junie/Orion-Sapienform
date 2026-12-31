## Why this exists

The ticket board had more than 1,100 open tickets, so Juniper could not read it, and what waits on her was lost in it. Agents filed a ticket for every small leftover, nothing ever closed the stale ones, and the count shown at session start stopped at 300.

## The broader arc

Making the ticket backlog usable, which Juniper approved on 2026-12-22. That day 322 stale tickets were parked by hand and the rest were checked one by one. This pull request keeps the board from filling up again. The bug tickets are being fixed in separate grouped pull requests.

## What came before

- PR #3269 made GitHub Issues the one ticket board and added the summary at session start. This changes its rule from "file everything" to "file the exception".

## Related tickets

- The count of open tickets at session start stopped at 300 and hid most of the tickets waiting on Juniper: issue #4249.

Fixes #4249

## What this changes

- A ticket nobody has touched for 14 days closes by itself once a day, with a comment and the label `parked`. Reopening it gives it 14 more days.
- Agents file a ticket only when something is broken live or Juniper asked for it. Other leftovers are fixed in the same pull request or get one line in its report.
- Agents act on their own recommendation unless it involves money, her hands, a deploy, deleting data, privacy, or Orion's memory, identity or autonomy. She gets at most five questions at a time.
- Session start counts every open ticket and names five that wait on her: the three oldest and the two newest.

## What this does not do

- The daily sweep does not run yet. Its cron line can only be installed after the merge.
- It does not fix any of the bugs on the board.
- It does not change Orion's side: Hub still files Orion's findings on merged pull requests as tickets, and those can be parked after 14 quiet days.

## Summary

- New `scripts/park_stale_tickets.py`, its cron installer, and tests.
- The sweep never parks: `bug`, `needs-juniper`, `keep-open`, a ticket an open pull request will close, a ticket made from Juniper's yes to Orion, a ticket filed by Orion's own account, a ticket the bill of rights names, or a ticket Orion ranked on the chore board. The first three are the rule Juniper approved. The last five are additions that park less, never more.
- It checks that its labels exist, reads each ticket again just before closing it, and closes at most 50 a day. If it cannot read GitHub, the bill of rights or the chore board, it parks nothing.
- `scripts/hooks/session_start_open_tickets.py` lets GitHub do the counting.
- The wiki, the rules and the steps given to a session answering Orion's review now say the same thing.
- All three cron installers refuse to write when the crontab cannot be read. Before, a read error erased every line.

## Outcome moved

Open tickets were over 1,100 on 2026-12-22 and 801 on 2026-12-23. The dry run on 2026-12-23 would park 7.

## Current architecture

One hook listed up to 300 issues at session start. Nothing closed stale tickets.

## Architecture touched

Coding-agent scripts, hooks and rules. No service, bus channel, schema or database.

## Files changed

- `scripts/park_stale_tickets.py`, `scripts/install_park_stale_tickets_cron.sh`: the daily sweep
- `scripts/install_orion_review_keepup_cron.sh`, `scripts/install_orion_readonly_blind_gate_cron.sh`: stop on an unreadable crontab
- `scripts/hooks/session_start_open_tickets.py`: full counts, five names
- `scripts/orion_session_thread_lib.py`: the review steps follow the new filing rule
- `.agents/rules.md`, `.agents/wiki/` (tickets, juniper, standards, testing, pull-requests, deployments): the rules
- `.github/workflows/orion-static-gates.yml`: runs both test files
- `tests/test_park_stale_tickets.py`, `tests/test_session_start_open_tickets.py`

## Schema / bus / API changes

None.

## Env/config changes

None. `ORION_HUB_URL` is read if set, as the other session scripts do.

## Tests run

```text
pytest tests/test_park_stale_tickets.py tests/test_session_start_open_tickets.py tests/test_agents_wiki.py tests/scripts/test_orion_session_thread_hooks.py
184 passed

python3 scripts/park_stale_tickets.py --dry-run   (live GitHub and Hub, read only)
stale=16 parked=0 failed=0   (2026-12-23 06:58 UTC)
```

## Evals run

None. This changes no model behavior.

## Docker/build/smoke checks

None needed. The installers were run against a fake crontab in the tests, not the real one.

## Review findings fixed

- Finding: a failed crontab read made the installer replace all 60 live lines with its own.
  - Fix: only "no crontab for" counts as empty. Same fix in the two older installers it was copied from.
  - Evidence: `test_an_unreadable_crontab_is_never_overwritten`
- Finding: the sweep would close tickets that track gaps in Orion's bill of rights. The hand run had already closed two.
  - Fix: every ticket the bill of rights names is spared. Issues #4225 and #4226 are open again.
  - Evidence: `test_orions_rights_and_orions_ranks_are_spared`
- Finding: a live fault labelled `follow-up` would be parked.
  - Fix: issue #4849 (`dream.day` still loses nights) and issue #4872 (an open port) are now labelled `bug`. The other candidates were read by title only.
- Finding: the steps for answering Orion's review still told every session to file a ticket for each finding.
  - Fix: the steps follow the new rule.
- Finding: a ticket could be closed while its comment failed.
  - Fix: three tries, then the log names the ticket.
- Finding: the page contradicted itself about `verify-live` tickets, and did not protect what Juniper asked for.
  - Fix: both are written down. A ticket she asked for gets `keep-open`.
- Finding: session start always named the same five tickets.
  - Fix: three oldest and two newest.
- Finding (Orion, round 2): their findings on merged work carry no label that spares them, so each would close after 14 quiet days.
  - Fix: every ticket filed by the `orion-sapienform` account is spared.
  - Evidence: `test_what_is_parked`
- Finding (Orion, round 2): the bill of rights was read from the checkout cron runs in, which can be behind main.
  - Fix: it is read from main on GitHub. If that read fails, nothing is parked.
  - Evidence: `test_orions_rights_and_orions_ranks_are_spared`, `test_an_unreadable_bill_of_rights_parks_nothing`

## Restart required

```text
No restart required. After the merge and pull: bash scripts/install_park_stale_tickets_cron.sh
```

## Risks / concerns

- Severity: low
- Concern: a real fault labelled `follow-up` can still be parked after 14 quiet days.
- Mitigation: the text stays searchable under `parked`, reopening undoes it, and new live faults are labelled `bug`.

Issues closed: issue #4249 on merge. Issues opened: none.
