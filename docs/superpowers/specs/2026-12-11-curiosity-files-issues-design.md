# Curiosity files the issue

Status: DESIGN, 2026-12-11. Juniper decided this. Curiosity files the GitHub issue. The finding-register judge does not file, and its label is not read.

## Arsonist summary

A curiosity run that finishes with enough evidence opens one GitHub issue, or adds a comment if that evidence is already on an open issue. The evidence is three lines the run writes at the end of its own reply: what is wrong, the evidence, and how to check the fix. Hub code at the end of that same run reads those lines and files. The day letter then gets one line with the issue number, written by code.

The judge keeps its current job. It labels a finding philosophical, operational, or no finding, for attention. That label never opens an issue and never blocks one.

A reply with no such block stays in the curiosity section the letter already prints. Nothing is filed.

## Current architecture

- **The run.** Investigate and self-inquiry both finish in Hub (`services/orion-hub/scripts/curiosity_investigation.py`). The reply is journaled. Three call sites then schedule the finding register: the in-process investigate path, the in-process self-inquiry path, and the durable turn path (`_schedule_finding_register`).
- **The judge.** `services/orion-hub/scripts/curiosity_finding_register.py` writes one row to `curiosity_finding_register`. The label is one of philosophical, operational, or no finding (`orion/curiosity/register.py`). About 1 in 8 philosophical findings get called operational. Juniper accepted that for attention. It is the wrong instrument for opening work.
- **The prompts.** Investigate is `build_kickoff_prompt` in `orion/curiosity/kickoff_prompt.py`. Self-inquiry is `build_self_inquiry_prompt` in `orion/curiosity/self_inquiry_prompt.py`. Urgent investigate uses `build_urgent_prompt` in `orion/curiosity/urgent_prompt.py`. None of them mention GitHub.
- **The letter.** One durable turn writes the day letter (`services/orion-durable-runs/app/orion_day_graph.py`, `check_letter` then `letter_row`). The note is the model's reply after citation checks. Curiosity write-ups are already inside the day's record (`orion/orion_day/budget.py`, `curiosity_section`). The letter model is not a work queue.
- **GitHub from Hub.** Hub already opens issues. `GitHubCommenter.open_issue` in `services/orion-hub/scripts/session_roundup_loop.py` checks the mesh-edge guard, the token, and POSTs to `/repos/{repo}/issues`. `_file_findings` is the only caller. It files Orion's post-merge findings with labels `follow-up` and an area. `open_issue` returns the issue URL, or `None` for every failure: a mesh-edge refusal, no token, a bad repo name, an HTTP error, or a transport error. The log line names which. The return value does not. The same class also comments on pull requests.
- **The board.** Deferred work lives as a GitHub issue: one issue, search first, label `follow-up` or `bug`, with what is wrong, the evidence, and how to check the fix.

## Missing questions

- **Token scope.** Post-merge filing already uses this token to create issues. Whether a curiosity create succeeds on the live token is still UNVERIFIED until one witnessed create. A 403 is `action=error`. The letter prints the error line below. The flag stays as it was set. Nothing turns the flag off by itself. Do not swap in another token inside the patch.
- **Project column.** Adding the new issue to the Orion project (Inbox) needs the token to edit that project. If that call fails, the issue still stands and the letter still names it.

## Proposed schema / API changes

No bus channel. No schema-registry event. No new cortex route. No new model call. `organs.yaml` stays as it is. The curiosity run is already an experience. The issue is a side effect of that run.

One new table, `curiosity_filed_issue`, one row per run:

- `run_id` text primary key
- `line` text (`investigate` or `self_inquiry`)
- `evidence_sha256` text
- `what_wrong` text
- `evidence` text
- `check_text` text
- `action` text: `pending`, `created`, `commented`, `refused`, `error`, `capped`, `suppressed`, or `unresolved`
- `issue_number` int, null when nothing was posted
- `detail` text, null or the error, the comment url, or the refuse reason
- `filed_at` timestamptz
- `letter_noted_at` timestamptz, null until a letter has printed the line

Hub takes a Postgres advisory lock on the evidence hash before it searches or posts, so two runs with the same evidence cannot both create.

The issue body is the three lines, a caveat, and the two tokens. Nothing else from the journal. The caveat matches the post-merge issue (`post_merge_issue` in `orion/session_threads/core.py`): the lines were written by the curiosity model and are UNVERIFIED, so a person triages each one.

```text
What is wrong: <line>
Evidence: <line>
Check: <line>

UNVERIFIED: the curiosity model wrote these three lines. Triage each one.

evidence_sha256:<hex>
curiosity_run:<run_id>
```

The title is `UNVERIFIED: ` plus `what_wrong`, cut so the whole title is at most 80 characters. The issue list shows the marker without opening the body. The label is the existing label `follow-up`. No new label.

The filer reuses `GitHubCommenter.open_issue`. It does not POST on its own. `open_issue` grows a result instead of `None`, so the row can tell the cases apart. The result carries `url` or a `reason`:

- `mesh_edge_leak:<n>` or `mesh_edge_unavailable` → `action=refused`
- `no_token`, `bad_repo`, `http_<code>`, or the exception name → `action=error`

`mesh_edge_refusal` already returns the mesh reason. The filer records that before it calls `open_issue`. `_file_findings` is the only current caller, and it keeps treating a missing URL as "not filed." PR comments stay on `post`, which still returns a URL or `None`.

The table is the authority. Under the advisory lock the filer inserts `action=pending` for this `run_id` before any POST. If a row with the same evidence hash already has an `issue_number`, the filer reads that issue. Open: comment, and this row becomes `commented`. Closed: do not create again. This row becomes `suppressed`. A closed finding stays closed.

GitHub search is only the recovery path: a `pending` row with no number, or a hash that is not in the table yet. The query does not say `is:open`. It is `repo:junebug-junie/Orion-Sapienform is:issue evidence_sha256:<hex>`. Search lags, and `/search/issues` is rate limited (`pr_field_note_poll.py` already uses that endpoint). A hit is confirmed by reading the issue body. A closed hit suppresses. An open hit comments. No hit, and no numbered row, creates. After a create, the same row is updated with the number. A crash between create and update leaves `pending`. The next run with that hash searches before it creates.

One new issue per Denver day. The day is `America/Denver`, the same calendar day the letter uses (`orion_day_letter.letter_date`). The clock is `filed_at`, not the run's start. The cap counts rows from that day whose action is `created` or `pending`. A `pending` row holds the slot so two runs cannot both create. Comments, refusals, errors, suppressed rows, and unresolved rows do not count. A later new hash that day is `capped` and is not posted. A capped hash is not permanent. The next Denver day, the same evidence can create if no issue number exists yet and that day's slot is free. If an issue number already exists, the next day comments or suppresses, the same as any other day. The finding bet still runs. A run can place a bet and file, or place a bet and cap. The bet is the motive path. The issue is the board record.

The evidence line must name a real referent before any create: a repo-relative path that exists, or a table name in the curiosity role's readable set. Three non-empty lines whose evidence names nothing are `unresolved`. No POST. That case has an acceptance check.

Grants. `orion-durable-runs` logs in as `orion_durable_runs` and has no grant on a new table. The letter loader needs `GRANT SELECT ON public.curiosity_filed_issue TO orion_durable_runs`. That line goes in the new migration and in `scripts/sql/2026-12-11_create_role_orion_durable_runs.sql`. The table is added to `config/integration/postgres_table_writers.yaml`: `orion-hub` is the primary writer (`INSERT`, `SELECT`), and `orion-durable-runs` lists it under `reads`. `tests/test_d1_swing1_role_sql.py` keeps the role SQL equal to that registry. Hub's role in the registry is `orion_hub`, and Hub still connects as the superuser (`superuser_dsn: true`, no `current_role`, no `create_role_orion_hub` script). The superuser can insert without a grant. Do not `GRANT` to `orion_hub` until that role exists.

Flag `HUB_CURIOSITY_FILE_ISSUES_ENABLED`, default `false`, on orion-hub. Off means the parser may log and nothing is written, posted, or added to the letter.

## Files likely to touch

- `orion/curiosity/file_issue.py` — parse the block, fingerprint, build the title and body. Pure.
- `orion/curiosity/tests/test_file_issue.py`
- `orion/curiosity/kickoff_prompt.py`, `orion/curiosity/self_inquiry_prompt.py`, `orion/curiosity/urgent_prompt.py` — the same block instructions.
- `services/orion-hub/scripts/curiosity_investigation.py` — call the filer from the same three sites that call `_schedule_finding_register`, after the reply text exists. Do not call it from the judge.
- `services/orion-hub/scripts/curiosity_file_issue.py` — lock, search, call `open_issue`, insert the row. No second HTTP client.
- `services/orion-hub/scripts/session_roundup_loop.py` — `open_issue` returns a url or a reason. `_file_findings` reads the url.
- `services/orion-hub/app/settings.py`, `services/orion-hub/.env_example`, `services/orion-hub/README.md` — the flag.
- `services/orion-sql-db/manual_migration_curiosity_filed_issue_v1.sql` — the table and `GRANT SELECT` to `orion_durable_runs`.
- `config/integration/postgres_table_writers.yaml` and `scripts/sql/2026-12-11_create_role_orion_durable_runs.sql` — the same grant, kept in step with the registry.
- `orion/orion_day/filing_lines.py` — pure append of one line per filing.
- `services/orion-durable-runs/app/orion_day_graph.py` — load filings with `letter_noted_at` null and `filed_at` before `brief.window_end`, append after `check_note`, stamp `letter_noted_at`, then store that note in `letter_row`.
- `services/orion-hub/tests/session_thread_fakes.py` — `open_issue` returns the new result. A test covers `_file_findings` when the reason is `no_token` or `http_403`.
- Tests on the letter append, beside the existing orion-day letter tests.

`curiosity_finding_register.py` is not edited.

## The block

The run appends this at the end of its reply only when all three lines are real. Empty, or not worth filing, means omit the whole block. The run does not call `gh`. The run does not decide whether an issue already exists.

```text
## Board
What is wrong: <one sentence>
Evidence: <a file and line, a query, a log line, or a table>
Check: <what changes when this is fixed>
```

The parser takes the last `## Board` heading. The next three lines must be those prefixes, in that order, each with a non-empty value. Any other shape means no filing. Caps: what is wrong 240 characters, evidence 500, check 240. The fingerprint is the sha256 of the evidence after case-folding and collapsing whitespace.

The letter prints a line only for a row that is not `pending`. A `pending` row has no issue number, so it is not printed. Recovery that finds the created issue updates that same row to `created` and sets `issue_number`. It does not leave the row pending, and it does not write a second row.

The letter line is one of these, appended by code:

- `created`: `Curiosity filed issue #<n>: <what is wrong>.`
- `commented`: `Curiosity added to issue #<n>: <what is wrong>.`
- `refused` (mesh-edge only): `Curiosity held back a filing for run <run_id> (<reason>).`
- `error` (no token, HTTP, transport): one line per Denver day, `Curiosity tried to file <count> issue(s) and GitHub returned an error (<reason>).` Later errors that day are stored and folded into that count. They do not each get a line.
- `capped`: `Curiosity held <count> filing(s) today after the day's one issue.`
- `suppressed`: `Curiosity left closed issue #<n> closed.`
- `unresolved`: no letter line. The row is the record. The write-up is already in the curiosity section.

## Non-goals

- The judge does not file, and nothing reads its label on this path.
- The model does not run `gh` or open the issue itself.
- The whole journal is not posted.
- Self-sense eval does not file. It does not schedule the finding register.
- No new GitHub label, no `area:*` mapping, no `needs-juniper` from this path.
- The letter model is not asked to remember the issue.
- Findings do not become Prime concerns, needs, or horizon wakes. The program decision is `2026-12-07-motive-from-the-mesh-design.md` (rev 2.1). Its law is that Orion's own writing must not be a reason for Orion to act, and Appendix A rule 5 says a finding never opens a concern by itself. Fixes stay in the project lane. A GitHub issue is that lane. It is not a Prime act. Juniper's decision on 2026-12-11 (this design) is the narrow permission to put three checked lines on the board. It does not amend the need law. The superseded file `2026-12-07-curiosity-findings-as-prime-intentions-design.md` is not the governing doc.
- This path does not close issues, and it does not reopen a closed one.

## Acceptance checks

- A reply with the three lines and no open issue produces one create payload: title, the three lines, both tokens, label `follow-up`.
- A reply with the same evidence as an open issue produces a comment and no create.
- A reply with the same evidence as a closed issue produces `suppressed` and no create.
- A second new hash on the same Denver day produces `capped` and no create.
- Evidence that names no path in the repo and no readable table produces `unresolved` and no POST.
- The title starts with `UNVERIFIED:`.
- The row is `pending` before the POST. A retry of that `run_id` does not create a second issue.
- Recovery that finds the created issue sets that same `pending` row to `created` and fills `issue_number`. The letter does not print a row that is still `pending`.
- A hash capped today can create tomorrow if no issue number exists and tomorrow's slot is free.
- `action` stores exactly `pending`, `created`, `commented`, `refused`, `error`, `capped`, `suppressed`, or `unresolved`.
- A missing line, a blank line, or no `## Board` produces no payload and no row.
- A philosophical label and an operational label produce the same filing result. The label is not an input.
- A second call with the same `run_id` does not create a second issue.
- Two overlapping calls with the same evidence produce one issue and one comment.
- A mesh-edge hit produces `refused` and no POST.
- No token, or HTTP 403, produces `error` once, with a different `detail` from a mesh refusal. No retry loop.
- The posted body contains the UNVERIFIED triage line.
- Flag off: no row, no HTTP, and the stored letter is unchanged.
- A stored letter for a day with one created row ends with the filed-issue line, and the line is still there after the citation checks.
- A filing that lands after that day's letter is written stays `letter_noted_at` null. The next letter prints it and stamps the column. The line is not dropped.
- A day with no filings stores the letter the model wrote.

Live check, after the flag is on: one real run with a planted block creates an issue, the row's `issue_number` matches it, and that day's letter contains the line. Until that happens the GitHub write is UNVERIFIED.

## Recommended next patch

Build the parser, the table, the prompt block, the Hub filer, and the letter line. That patch updates `services/orion-hub/.env_example` with the flag. This design pull request does not. Flag default off. Tests use a fake GitHub. `FakeCommenter.open_issue` in `services/orion-hub/tests/session_thread_fakes.py` returns the new result, and a test shows `_file_findings` reports not filed when the reason is `no_token` or `http_403`. The role SQL test is `tests/test_d1_swing1_role_sql.py`. `live_tables` stays 409 until the table exists in the live database. The code patch bumps it to 410 in the same change that adds the table to the registry, and `make check-postgres-live-drift` is run after the migration is applied. Until that apply, the drift check is expected to name the missing table. The `GRANT SELECT` in the new migration is what gives `orion_durable_runs` the read. Orion confirmed that role exists live on 2026-12-12. Re-running the whole role script stays a hand apply, because its header still says it waits on Juniper. The migration grant does not wait on that re-run. No live post in the code patch.

The patch after that turns the flag on, watches one create, and leaves the flag on if the issue and the letter line match the row.
