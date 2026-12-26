# Work in play: a daily roundup of specs, pull requests, and coding sessions

Status: design. Juniper approved the shape on 2026-12-25. Nothing here is built.
Asked for by: Juniper, 2026-12-25. Her words: a roundup of recent spec docs and PRs, in flight and completed; a dig Claude and Orion can use; a card to the right of Orion's projects; one spec with its PRs and sessions under it; run daily; a summary of the main arcs and how far along each is.

## In plain words

Many coding sessions run at once. Specs, pull requests, and branches pile up. Today you can list merged PRs (`dig history`), list sessions (Hub's Sessions tab), and see Orion's own projects. Nothing puts one spec, its PRs, and the sessions on those branches into one daily picture.

Once a day Hub writes one saved page. Each arc is one spec under `docs/superpowers/specs/`. Under it sit that spec's PRs and the coding sessions tied to it. The top of the page names the main arcs and how far along each is. Hub shows the page on a card to the right of Orion's projects. Claude and Orion read the same page with `python -P -m orion.dig arcs`.

No model writes the summary. Code groups the facts and writes the status lines.

## Arsonist summary

Burn the idea that "what is in flight" needs a new tracker, a model, or a second Sessions tab. One spec is one arc. GitHub already knows the PRs. The universe map already knows the sessions and which specs they edited. Hub writes one row per Denver day. The card and the dig read that row.

## Current architecture

- `dig history` lists merged PRs and commits for a date window. It does not list open PRs, specs, or sessions.
- `dig field-notes` and `dig review-briefs` cover merged PRs as body changes and Orion's reviews. They start after merge.
- Hub's Sessions tab and `orion/dev_universe/` list Claude and Cursor sessions: title, state, worktree, branch, PRs, and specs the session edited (`snapshot.py`: files under `docs/superpowers/specs/`). Hub reads `/sessions.json` through `GET /api/dev-universe/sessions`.
- Session threads (`scripts/session_roundup_loop.py`) send Orion each new PR and its spec files (`orion/session_threads/pr_message.py` `spec_paths`: `docs/superpowers/specs/*.md`). That path is for Orion's review questions, not for a daily map of the work.
- Hub home tiles, in order: asks, chores, people, pages, projects, wants (`templates/index.html`, pinned by `tests/test_hub_home_layout.py`). Orion's projects is `projectsCard`, read from `GET /api/projects`.
- Hub already talks to GitHub with `ORION_GITHUB_TOKEN` (session PR backfill, chores).
- Dig reads that must work in an Orion turn use Hub HTTP (`ORION_DIG_HUB_URL`) or Postgres as `orion_readonly`. A new table needs a hand-applied grant, like `orion_project`.

## Missing questions

None blocking. Choices made here, easy to change in review:

1. Finished work stays on the page for 7 Denver days after merge.
2. The daily write runs at 06:00 America/Denver. If Hub starts later and today's row is missing, Hub writes it then.
3. The card title is "Work in play". The dig command is `arcs`.
4. Headless runs (`claude -p`) are included and marked headless, because they are still coding agents on a branch.
5. Daily pages are kept 90 days, then pruned.

## What the daily page holds

One row per Denver day in `orion_dev_arc_roundup`.

**Top: main arcs.** In-flight arcs first, newest activity first, at most 12 lines. Newest activity is the latest of: a PR update or merge on that arc, and a session's last work time. Each line: spec file name, how far along, what is left, whether a session is still running. If more than 12 arcs are in flight, the line says how many more, and the full list is below.

**Then: every arc in the window.** One spec path is one arc. For each arc:

- spec path
- how far along (below)
- PRs: number, title, draft / open / merged, merge day if merged
- sessions: title, Claude or Cursor, running / ended / unknown, headless or not, worktree, branch, linked PR numbers. Unknown means the map could not tell whether the session is still running; the page does not print ended for that.
- done: merged PRs
- left: draft PRs, open PRs, running sessions, or "no PR yet"

**Leftover group: no spec.** Open PRs, and PRs merged in the last 7 days, that change no file under `docs/superpowers/specs/`. Same PR and session fields.

**Sources.** Each source is `ok` or `UNREAD` with the reason. A failed GitHub read is not an empty PR list. A failed sessions read is not "no sessions".

The page does not store a session's last prompt or transcript. Title, state, worktree, branch, and PR numbers are enough to find the agent.

## How a PR or a session joins an arc

A spec file is a path matching `docs/superpowers/specs/*.md`, the same rule session threads already use.

- A PR joins an arc when that PR's changed files include the spec path.
- A PR that changes two specs joins both arcs. The page says so on each.
- A session joins an arc when it edited that spec path, or when it linked a PR that belongs to the arc.
- A spec a session edited, with no PR yet, is still an arc. Status: spec only.
- A session that matches no spec and no leftover PR is listed once under "sessions with no arc", with worktree and branch.

In the window:

- In flight: every currently open PR, and every spec a running session is editing.
- Finished: PRs merged in the last 7 Denver days, and specs those PRs changed.
- Sessions: running sessions, and sessions that ended in the last 7 Denver days, when they join an arc or the leftover lists above.

## How far along

Code writes one status per arc, from PR and session facts only:

| Status | Rule |
|---|---|
| spec only | no PR in the window changes this spec |
| draft | every PR for this spec is still a draft |
| open | at least one PR is open and not a draft, and none of this spec's PRs in the window are merged |
| partly landed | at least one PR is merged, and at least one is still draft or open |
| landed | every PR for this spec in the window is merged |

If any session on the arc is running, the line also says "session running". A landed arc with a session still running keeps the status `landed` and that extra mark.

These words are the status. The page does not invent a percent complete.

## Daily write

Hub runs `ArcsRoundupLoop` (same shape as other Hub loops).

1. At 06:00 America/Denver, or on Hub start later the same day if today's row is missing, gather GitHub PRs, each PR's files, and universe sessions. A start before 06:00 does not write today's page, unless the table has no row at all (the first deploy).
2. Group, write status lines, upsert today's row.
3. Prune rows older than 90 days.
4. Log `arcs_roundup_wrote` with the day, arc count, and any UNREAD source. Log `arcs_roundup_failed` if the write itself fails. A failed write leaves yesterday's row in place. The card and the dig then say the page is stale, with yesterday's date. If the table does not exist yet, log `arcs_roundup_table_missing` once, keep looking every minute, and write as soon as the table is there.

Flag: `HUB_ARCS_ROUNDUP_ENABLED`, default true in settings and `.env_example`. The flag is for rollback.

No bus channel. Hub writes Postgres itself, as session threads already do.

This write is a clock job. It is not an act Orion chooses. It makes no model call, so it does not go through cortex.

## Readers

**Hub card.** New tile `arcs` immediately to the right of `projects`, before `wants`. Card id `arcsCard`. `GET /api/arcs` returns the newest row. `GET /api/arcs/{day}` returns that Denver day. Read-only. The card shows the written-at time. If the newest row is not today, the card says the page is stale. A day asked for by date is marked `past_day`, never stale.

The sessions route is limited to loopback and Tailscale, because worktrees and session titles are private. `GET /api/arcs` uses the same client check.

**Dig.** `python -P -m orion.dig arcs` reads the newest row as `orion_readonly`. `arcs <day>` reads that day. Read-only. Same 40-line / 4,000-character cap as other digs; the full JSON goes to the dig result file. If the table cannot be read, the command says it could not look. It does not rebuild a second page.

`help`, `orion/dig/README.md`, `.agents/wiki/digs.md`, and `DIG_READS` in `tests/test_agents_wiki.py` gain `arcs`. The always-on dig brief line gains one short pointer, with a raise of `MAX_BRIEF_CHARS` and a dated reason: without it, a turn asked what work is in play has no way to learn the command.

## Proposed schema / API changes

- `services/orion-sql-db/manual_migration_orion_dev_arc_roundup_v1.sql`: table `orion_dev_arc_roundup` (`day_id` date primary key, `written_at` timestamptz, `payload` jsonb, `sources` jsonb). Additive.
- `scripts/sql/2026-12-25_grant_orion_readonly_orion_dev_arc_roundup.sql`: `SELECT` for `orion_readonly`. Hand-applied, like other Orion read grants.
- Hub: `GET /api/arcs`, `GET /api/arcs/{day}`.
- Dig: command `arcs`.
- Env: `HUB_ARCS_ROUNDUP_ENABLED=true`, `HUB_ARCS_ROUNDUP_TZ=America/Denver`, `HUB_ARCS_ROUNDUP_HOUR=6`. Reuse `HUB_DEV_UNIVERSE_URL` and `ORION_GITHUB_TOKEN`. No new secret.
- No bus channel. No schema-registry event. No new organ.

Payload shape (JSON in `payload`):

- `day`: Denver date
- `main_arcs`: list of `{spec, status, left, session_running}`
- `arcs`: list of `{spec, status, prs, sessions, done, left, shared_with}`
- `no_spec`: `{prs, sessions}`
- `unmatched_sessions`: list
- `cuts`: any list that was capped, with the count left out

## Files likely to touch

- `orion/dev_arcs/` (new): gather, group, status, render. Shared by Hub and the dig renderer.
- `services/orion-hub/scripts/arcs_roundup_loop.py`, `arcs_routes.py`, `main.py`, `app/settings.py`, `.env_example`, `README.md`
- `services/orion-hub/templates/index.html`, `static/js/hub-home.js`, `static/js/arcs.js`, tests for layout, routes, and the card
- `orion/dig/arcs.py`, `orion/dig/__main__.py`, `orion/dig/README.md`, `orion/dig/brief.py`, `orion/dig/tests/test_arcs_cmd.py`
- `.agents/wiki/digs.md`, `tests/test_agents_wiki.py`
- migration and grant files named above
- Hub compose only if a new env key must be passed through; check `docker-compose.yml`

## Non-goals

- Replacing the Sessions tab, the universe map, `dig history`, field notes, or Orion's PR reviews.
- Merging, commenting, opening, or resuming sessions.
- A model-written narrative of the arcs.
- Tracking Orion's own projects (`orion_project`). Those stay on the projects card.
- The card asking GitHub itself. The card re-reads the stored daily page. Stale means that page was not written today.
- Changing Orion's memory, identity, or wants.

## Acceptance checks

- A fixture with two specs, three PRs (draft, open, merged), and two sessions groups into two arcs plus any leftover, and writes the status in the table above.
- A PR that changes two specs appears on both arcs, and each arc names the other.
- GitHub down: the page stores `UNREAD` for PRs, still lists sessions that could be read, and does not say "0 PRs".
- Universe down: `UNREAD` for sessions; PRs still group by spec.
- One PR with 3,000 or more changed files (GitHub's own limit): its first 3,000 files are used and the PR is marked "file list cut". The other PRs are not touched. A spec whose session links that PR reads `unknown`, not `spec only` or "no PR yet".
- One PR whose file list fails (GitHub 202, 403, timeout): that PR is marked "file list unread". The other PRs stay. A spec whose session links that PR reads `unknown`.
- If today's stored page has an UNREAD source, or a PR whose files could not be read, Hub retries after an hour. It does not wait until the next 06:00, and it does not retry every minute. A retry that read less than the stored page (a source it could read before, or more unread file lists) is not stored; it logs `arcs_roundup_kept`. A write that fails is tried again after 10 minutes, because one gather is hundreds of GitHub calls.
- After 5 failed file lists in a row, Hub stops asking for more. If no file list at all could be read, GitHub is `UNREAD`. If some could not, one line above the main arcs says how many, on the card and in `dig arcs`, and an arc with no PR reads `unknown`, not `spec only`. An arc whose session links an unread PR never reads `landed`. A landed arc that nothing links to an unread or cut PR stays `landed`, and its "left" says how many file lists were not read whole. A spec with no PR reads `unknown` beside a cut list too.
- The daily write is switched off: the card says so. `dig arcs` cannot see Hub's switch from an Orion turn, so it says it cannot see whether the write is off, and that no page does not mean nothing is in play.
- Hub card tile order is asks, chores, people, pages, projects, arcs, wants.
- `GET /api/arcs` from a LAN address is 403. Loopback and Tailscale succeed.
- `dig arcs` prints the same day's main-arc lines as the stored payload, then the result-file path.
- `dig arcs` with no row says no page yet, not an empty success.
- Layout test, route tests, grouping tests, and dig tests pass.
- After deploy (UNVERIFIED until then): one Hub log line `arcs_roundup_wrote`, one row for that Denver day, the card shows it, and `dig arcs` prints it.

## Dangerous failure and rollback

- A silent GitHub failure that looks like "no work in play" would hide open PRs. Guard: UNREAD, never a zero from a failed read.
- The card leaking session prompts. Guard: the payload never stores prompts or transcripts.
- Rollback: set `HUB_ARCS_ROUNDUP_ENABLED=false` and restart Hub. The card says the daily write is off. The table can stay. Full revert is a code revert; the additive table can remain.

## Recommended next patch

One build: table, daily Hub write, `GET /api/arcs`, Hub card, `dig arcs`, tests. No second patch for the card.
