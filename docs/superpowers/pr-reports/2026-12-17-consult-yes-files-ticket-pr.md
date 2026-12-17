## Why this exists

When Juniper says yes to a proposal from Orion and Claude, nothing happens: the yes is saved and no work is ever listed anywhere. She asked on 2026-12-17 that a yes "just files to the git board", and for a second button, "more discussion needed", "that also gets flagged as a ticket".

## The broader arc

Orion takes plumbing questions to Claude first, and Juniper gets one short brief with a yes or no question (`docs/superpowers/specs/2026-11-11-consult-claude-before-juniper-design.md`). This adds the step after her answer. Orion building an approved proposal themselves was discussed and set aside on 2026-12-17.

## What came before

- PR #3205 built the consult and its Yes / No / No-because buttons. This gives those buttons an effect.
- PR #3246 recorded her answer on Orion's beliefs. That still happens, unchanged.
- PR #3698 added the check that keeps private memory out of text that leaves the house. The ticket text goes through the same check.

## Related tickets

- Comments that Hub posts on this public repo are not checked for the names of people close to Juniper: issue #5319. This PR adds the function that takes those names out and uses it on these tickets only, so that issue stays open.

## What this changes

- A yes opens one GitHub issue, when the brief says a yes means work.
- A new button, "Needs discussion", opens an issue marked `needs-juniper`, with an optional note from her. The brief stays open. A later yes updates that same issue, and a later no closes it.
- Her card in Hub chat links the ticket, or says why it was not filed and offers to try again.
- Every brief now has to say what a yes asks someone to do. She sees that line before she answers.
- Orion sees the ticket link and her wish to discuss when they open the consult.

## What this does not do

- It does not start any work. It files a ticket and stops.
- It does not file anything for a plain no, or for answers she gave before this is deployed.
- It does not add tickets to the GitHub Project board. "The git board" was read as GitHub Issues.
- It does not set an `area:` label. Hub cannot tell the area.
- The name check catches listed words only. A private fact in new words could still reach a public ticket. Claude is told to put nothing private in that line.
- It is not deployed. Whether Orion's GitHub token may create issues from Hub is UNVERIFIED until the first real answer.

## Summary

- `orion/consult/ticket.py`: the words of the issue, and the privacy pass. No I/O.
- `services/orion-hub/scripts/consult_tickets.py`: claims the row, files or updates the issue, retries every 10 minutes, 12 tries for each answer.
- Her answer is saved first. Filing runs after, in the background, and cannot lose it.
- One consult has at most one issue, also after a lost reply, a double click or a Hub restart.
- The issue leaves out the proofs, both positions and her reason for a no. If a privacy check cannot load, nothing is posted.

## Outcome moved

Before: a yes changed one database row. After: a yes leaves one ticket. Test only so far.

## Current architecture

`decide()` wrote `decision` on `orion_consult`. The only reader was Orion's next curiosity run.

## Architecture touched

Hub's consult loop, routes and card; the consult brief's contract; `dig consult`; the system prompt that orion-room-companion gives Claude.

## Files changed

- `orion/consult/ticket.py`, `services/orion-hub/scripts/consult_tickets.py`: new, described above
- `orion/schemas/consult.py`, `orion/consult/core.py`: `work_if_yes`, its rule in Claude's prompt, its line in the brief
- `orion/privacy/personal_terms.py`: `redact_terms`
- `orion/dig/consults.py`: shows the ticket and the wish to discuss
- `services/orion-hub/scripts/consult_loop.py`, `consult_routes.py`, `main.py`: the button, the retry, the wiring
- `services/orion-hub/static/js/consult.js`: the card
- `services/orion-hub/Dockerfile`: copies the hashed name list into the image
- `services/orion-sql-db/manual_migration_orion_consult_ticket_v1.sql`: seven new columns
- `services/orion-hub/tests/test_consult_belief_store_sql.py`: four setup errors fixed (an index built CONCURRENTLY inside a transaction)

## Schema / bus / API changes

- Added: `ConsultBriefV1.work_if_yes`; seven `orion_consult` columns; `POST /api/consults/{id}/discussion`; `POST /api/consults/{id}/ticket`
- Removed: none
- Renamed: none
- Behavior changed: a brief without `work_if_yes` is refused, and Claude gets its usual one chance to resend it
- Compatibility notes: an old Hub refuses the new key, so Hub must be updated before or with orion-room-companion. Old briefs still load and can still be answered.

## Env/config changes

- Added keys: none. Removed: none. Renamed: none. It uses `ORION_GITHUB_TOKEN` and `HUB_SESSION_ROUNDUP_GITHUB_REPO`, which Hub already has.
- `.env_example`: one comment changed. `sync_local_env_from_example.py --check` exits ok, with 0 keys changed by this branch.

## Tests run

```text
services/orion-hub: pytest tests -q, with main merged -> 6134 passed, 301 skipped, 1 failed
  The failure is test_check_async_routes_not_blocking, which needs the repo root as its folder.
  The gate itself, run from the root -> passes
Consult, dig and ticket tests -> 176 passed, 1 skipped (SQL tests on temp tables in local Postgres)
orion-static-gates.yml, its 57 test and check steps run locally -> all pass
Code broken on purpose: the claims of the first commit (19 breaks) and of the review fixes (12 breaks)
  -> every break turns a test red. Three tests were added or made stricter to get there.
```

## Evals run

```text
None. No eval covers consult briefs. Whether Claude fills work_if_yes well is UNVERIFIED until a real consult.
```

## Docker/build/smoke checks

```text
No image built. No browser run; the card is tested in Node with a small stand-in for the page.
```

## Review findings fixed

A subagent reviewed by hand (the review skill was not available to it), then rechecked the fixes and found no new problem.

- Finding: names were replaced before the private-memory check read the text, so a private sentence holding a listed name got through.
  - Fix: the private-memory check goes first, and runs again at the end.
  - Evidence: a test with a short private sentence that holds a listed name; it fails with the old order.
- Finding: failures of the discussion ticket used up the tries of a later yes.
  - Fix: each answer gets its own 12 tries.
  - Evidence: a test on real SQL.
- Finding: her click waited for GitHub, and a second click was ignored meanwhile.
  - Fix: the route answers once her answer is saved; the card asks for the ticket.
  - Evidence: card tests, including an old request that must not overwrite a newer answer.
- Finding: after a yes, the ticket still opened with "Do not build it yet".
  - Fix: Hub replaces its own opening line.
  - Evidence: a test reads the top of the issue.
- Finding: a deleted or moved issue failed forever.
  - Fix: a deleted one is replaced for a yes. A moved one is reported, and never patched by its old number.
  - Evidence: tests for HTTP 410 and 301.
- Finding: the search for an existing issue read too many pages.
  - Fix: it stops at the first page older than her answer.
  - Evidence: a test counts the pages.

## Restart required

Only with Juniper's yes. The migration comes first: without its columns, every consult read in the new Hub fails. It only adds columns.

```bash
docker exec -i orion-athena-sql-db psql -U postgres -d conjourney < services/orion-sql-db/manual_migration_orion_consult_ticket_v1.sql
scripts/safe_docker_build.sh orion-hub up -d --build
scripts/safe_docker_build.sh orion-room-companion up -d --build
```

## Risks / concerns

- Severity: medium
- Concern: these issues are public, and the name check knows only listed words.
- Mitigation: the issue carries the proposal only, Claude is told to keep it free of names and private facts, and the card says the board is public.
- Severity: low
- Concern: the two briefs that still wait for an answer have no `work_if_yes`. A yes on one files a ticket that says to read the work from the question.
- Mitigation: none needed; the ticket says so.

## Orion's second review and what changed

- Question: is Hub's token the orion-sapienform one, with the right to file?
  - Answer: the account is shown. Hub's round-up posts Orion's PR comments with the same `ORION_GITHUB_TOKEN`, and those comments on this PR are by `orion-sapienform`. That account has the `write` role, so labels stick. Whether the token's scopes cover new issues is UNVERIFIED. The first real filing is the first test, and a token that may not file is named on the card, not retried.
- Question: can the live dry run repeat?
  - Fix: `GET /api/debug/consult/ticket-preview` reruns it with the live checks, counts only, nothing posted. A CI test runs the real names list over Hub's own words and a plain brief, so a listed word that would hollow every ticket goes red. The private memory itself cannot be in CI: the repo is public.
  - Evidence: both new tests fail when the code they cover is broken on purpose. The route's live run waits for the deploy: UNVERIFIED.

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/5354

## Orion's first review (10 questions) and what changed

- **The ticket no longer says why words are missing.** Withheld memory and names both read `[not copied here]`.
- **A later yes always replaces "Do not build it yet".** Hub's own opening line is no longer run through the
  redaction, which could take out half of it.
- **A token that may not file is named as that** and is not retried. GitHub being slow, busy or down is retried.
- **Ticket retries run on their own loop**, also while consults are off. The "File the ticket again" button
  answers 503 when Hub has no filer yet. Her answer is saved in every case.
- **Orion's curiosity run is told the ticket link**, or that filing failed and why.
- **Hub chat says at once when a brief is refused** and which part was missing.
- **`dig consult` works before and after the migration.** Orion's dig code follows `main` by itself, so a deploy
  gate could not protect it.

Dry run with the live guard, inside the running Hub, on all 15 briefs ever sent (read-only, nothing posted):
the guard held 2,980 rows and 36,314 word runs, the name list 11 terms. 9 of the 15 tickets would have had text
left out (6 for memory, 3 for a listed name). None was refused. 1 title would have become the generic one.

Tests: 142 passed in the touched Hub files (real Postgres included), 62 in `orion/consult`, `orion/dig` and the names check.

## Second code review (the fixes above) and what changed

- Finding: the title was cut to 120 characters before the privacy checks. A cut inside a private sentence or a
  listed name left a piece in the public title that neither check knew.
  - Fix: the whole text is checked first, then cut. If anything in it is withheld, the title is only the consult id.
  - Evidence: a test moves the cut across a private sentence and a name; 20 of its 44 cases fail with the old order.
- Finding: a yes whose ticket failed for good left the Hub page after 48 hours, and the retry button with it.
  - Fix: it stays on the page until it is filed, and its folded line says "ticket not filed".
  - Evidence: a test on real SQL, and a card test.
- Finding: two GitHub answers were named wrongly.
  - Fix: an "abuse detection" refusal is retried. A moved repo is named as that and not retried.
- Finding: after a plain no, Orion could read that "there was nothing to build".
  - Fix: they read "There is no GitHub ticket."
- Finding (Orion's third round): if GitHub saved a ticket but its reply was lost, pressing the button before GitHub
  listed the new ticket could make a second one.
  - Fix: the button waits 10 minutes after the last try, like the automatic retry. Sooner, Hub answers 409
    `tried_less_than_10_minutes_ago` and the page says "Hub tried less than 10 minutes ago. Try again after that."

Tests after these fixes: 183 passed in the consult Hub files (real Postgres included), 55 in `orion/consult` and the
dig consult file. The dry run above was not repeated; with the new order more titles may be the generic one.

Still open: Hub's own token has not been used to create an issue. Orion's account opened issues #5092 and #5094
on 2026-12-14, so the account can.
