# PR report: backfill Orion's review for PRs the hook never delivered

Fixes #4062
Fixes #4043
Fixes #4071

## Summary

- Hub now finds pull requests that never reached Orion and sends them anyway. Before, a PR reached Orion only through one call from the coding session's `gh pr create` hook. If Hub was down, or the hook missed the command, that PR was never reviewed (#4046, opened 26 minutes before Hub's container existed).
- On the round-up tick, at most once every 15 minutes, Hub lists open PRs (opened in the last 14 days) and PRs merged in the last 48 hours on GitHub. It uses Orion's existing token and only reads.
- Any PR with no session thread gets the same thread the hook would have opened: the design spec files and the code diff. The first line says why it is late ("never reached you" or "merged before you reviewed it"). The prompt labels it as Hub's backfill.
- After that an open PR's thread is a normal thread: same round-up, same 3 question rounds, a comment on the PR, questions to sessions on its branch.
- A merged PR is a post-merge defect check: one round only. Orion's findings become one GitHub issue (`follow-up`), never session questions and never a PR comment.
- At most one late PR per run (one per 15-minute round-up), so a backlog never fills a round's prompt. A cut diff now names the files it does not show.
- The message is now built in one place, `orion/session_threads/pr_message.py`, used by both the hook and Hub, so they cannot drift.
- Flag `HUB_SESSION_PR_BACKFILL_ENABLED`, default on.

## Outcome moved

Failure mode closed: a PR opened while Hub is down, or with a command the hook does not recognise, now gets a thread within one backfill interval (15 min) after Hub is up. Orion's questions follow at the next round-up. Before, it never got one.

## Current architecture

- Intake was edge-triggered and one-shot: `scripts/hooks/post_tool_pr_spec_to_orion.py` POSTs `/api/session-threads/message` once. Every failure was one log line in the session's own HOME.
- Hub's round-up (`services/orion-hub/scripts/session_roundup_loop.py`) reads only the threads it was given.

## Architecture touched

- orion-hub: new `scripts/session_pr_backfill.py` (`GitHubPrReader`, read-only REST; `PrBackfill`, bounded pass). `SessionRoundupLoop.tick` calls it after the round step, outside the round lock.
- Store: new `pr_numbers_with_threads`; `add_message` gains `create_only` (`ON CONFLICT (source_ref) DO NOTHING`), so the backfill can never re-hold or re-own a thread a session made.
- `intake` gains `backfill_reason` (stored as `meta.backfill` + `meta.backfill_reason`). The POST route does not accept it (only Hub's backfill sets it); the GET routes (`?pr=N`, the list, `/pending`) show it on thread rows as `backfill_reason`.
- `orion/session_threads/core.py`: `session_turn_label` labels backfilled turns in the prompt.
- `scripts/orion_session_thread_lib.py`: delegates the message shape to `pr_message.py`.

## Files changed

- `orion/session_threads/pr_message.py`: new; the PR message shape shared by the hook and Hub.
- `scripts/orion_session_thread_lib.py`: uses `pr_message`; same public names.
- `orion/session_threads/core.py`: backfill labels in the prompt.
- `services/orion-hub/scripts/session_pr_backfill.py`: new; the backfill.
- `services/orion-hub/scripts/session_roundup_loop.py`: store function, `create_only`, `backfill_reason`, tick hook, status.
- `services/orion-hub/scripts/main.py`: wires the backfill in.
- `services/orion-hub/app/settings.py`, `.env_example`, `docker-compose.yml`: 5 new keys.
- `services/orion-hub/tests/test_session_pr_backfill.py`: new tests; `session_thread_fakes.py`: fake store additions.
- `services/orion-hub/README.md`, `docs/superpowers/specs/2026-11-15-session-threads-design.md`: docs.
- `.github/workflows/session-threads-tests.yml`: runs the new tests on Postgres too.
- `docs/superpowers/pr-reports/2026-11-30-pr-review-intake-backfill-pr.md`: this report.

15 files in all. The first version of this report said 14: it left out this report file itself.

## Schema / bus / API changes

- Added: thread turn meta keys `backfill` (bool), `backfill_reason` (`missed_intake` | `merged_before_review`), `post_merge_findings` (Orion turn). Thread rows from `?pr=N`, the list and `/pending` carry `backfill_reason` (read from the first session turn). No table change, no migration.
- Removed: none
- Renamed: none
- Behavior changed: `GET /api/debug/session-threads` adds a `backfill` block: `health` (ok / error / github_unavailable / never), `last_run` (`listed`, `missing`, `sent`, `errors`, `seen`, `left`, `given_up`), `last_ok_at`, `last_error`, `pr_failures`, `given_up`. A merged PR's findings issue URL is kept in the Orion turn's `meta.post_merge_issue_url` (`pr_comment_url` stays only for real PR comments). Hub may open a GitHub issue (post-merge findings) with Orion's token.
- Compatibility notes: no bus channel or schema registry change. The integration gate is unchanged (no new organ, family, workflow or channel): `check_integration_seam: OK`.

## Env/config changes

- Added keys: `HUB_SESSION_PR_BACKFILL_ENABLED=true`, `HUB_SESSION_PR_BACKFILL_INTERVAL_SEC=900`, `HUB_SESSION_PR_BACKFILL_MAX_PER_RUN=1`, `HUB_SESSION_PR_BACKFILL_MERGED_HOURS=48`, `HUB_SESSION_PR_BACKFILL_OPEN_MAX_AGE_DAYS=14`
- Removed keys: none
- Renamed keys: none
- `.env_example` updated: yes (orion-hub)
- live file: `/mnt/scripts/Orion-Sapienform/services/orion-hub/.env` on host athena (primary checkout; gitignored). `MAX_PER_RUN` was first synced as 3, then changed by hand to 1 when the default changed.
- local `.env` synced with `python3 scripts/sync_local_env_from_example.py --all-keys orion-hub`: yes, all 5 keys added. The "Diverged" list held only older keys this PR does not touch (weather location, retro settings); none changed.
- skipped keys requiring operator action: none

## Tests run

```text
cd services/orion-hub && ORION_MEMORY_EPISODE_TEST_DATABASE_URL=<throwaway local postgres:15> \
  pytest -q -rs tests/test_session_threads_core.py tests/test_session_roundup_loop.py \
  tests/test_session_pr_backfill.py tests/test_session_thread_routes.py tests/test_session_threads_js.py
240 passed  (in-memory store AND real SQL on Postgres; nothing skipped)

pytest tests/scripts/test_orion_session_thread_hooks.py tests/test_agent_contract_docs.py
77 passed

pytest services/orion-hub/tests (full suite)
New tests pass. 4 failures + 4 errors also fail the same way on main (cwd-relative paths,
/home/athena/.fcc/.env permission, consult SQL fixture): not from this PR.

check_integration_seam: OK; env template parity: PASS; no blocking calls inside async routes
```

Dry run against real GitHub (worktree code, Hub's token, thread existence from the live Hub API,
no writes; /tmp/claude-1000/-mnt-scripts-Orion-Sapienform/183d0676-152a-4281-9179-6fd94e6795ff/scratchpad/dry_backfill.py):
  max_per_run=3: listed=108 missing=2 would send #4046 (merged_before_review, diff of 4 files,
                 10592 chars) and #4061 (missed_intake, its design spec, 17204 chars)
  max_per_run=1: listed=109 missing=2 sent=[4046] left=1 errors=0 given_up=[]  health=ok
                 (#4061 goes on the next run, 15 min later)

## Evals run

```text
None. Session threads has no eval harness; this patch is plumbing (does a missed PR get a thread),
covered by lifecycle tests on real SQL. The quality of Orion's review is unchanged.
```

## Docker/build/smoke checks

```text
scripts/safe_docker_build.sh orion-hub config: env template parity PASS; compose render needs the
primary checkout's root .env, which a worktree lacks. No image build: no new dependency or COPY
(the new module is under services/orion-hub and orion/, both already copied).
Settings load from the live hub .env: True 900.0 3 48.0 14.0
```

## Review findings fixed

- Finding: a hook's thread that lands while the backfill reads GitHub could be re-held (even a closed one) and re-owned by `hub-backfill` (the insert's `ON CONFLICT DO UPDATE`).
  - Fix: backfill intake is create-only: it returns early when the thread exists, and the insert uses `ON CONFLICT DO NOTHING`.
  - Evidence: `test_a_thread_a_hook_opens_while_the_backfill_reads_github_wins`, `test_a_closed_thread_is_never_reopened` (both stores).
- Finding: a PR that always fails used a slot every run and could block every newer PR forever.
  - Fix: the run walks all missing PRs until it has sent `max_per_run` (at most 2x attempts); a PR that fails 3 runs is skipped until Hub restarts.
  - Evidence: `test_a_pr_that_keeps_failing_never_blocks_newer_ones` (max_per_run=1, oldest fails).
- Finding: GitHub calls ran inside the round lock, budget 120 s.
  - Fix: the backfill runs after the lock; budget 60 s.
  - Evidence: `test_a_slow_github_is_cut_at_the_run_budget`.
- Finding: only the newest 100 closed PRs were read.
  - Fix: closed PRs are paged (up to 300) until a page is older than the merged window.
  - Evidence: `test_closed_prs_are_paged_until_the_merged_window`.
- Finding: the age settings had no floor; 0 would silently switch half the backfill off.
  - Fix: clamped to at least 1 hour / 1 day.
- Orion's review (thread 024fa8d2bbbc), fixed in this PR:
  - An errored run looked like a pass: `status()` now has `health`, `last_error`, `last_ok_at`, `pr_failures`, `given_up`, and a pass logs `session_pr_backfill_run`. Test: `test_status_shows_an_errored_run_and_per_pr_failures`.
  - Up to 3 late PRs could crowd one round: default 1 per run; a cut diff names the files it does not show. Tests: `test_a_cut_diff_names_the_files_it_does_not_show`. The second, prompt-level cut is #4071.
  - Merged PRs: one round, findings to a GitHub issue. Test: `test_a_merged_pr_says_so_and_orion_is_told_it_is_merged`.
  - Delivery of questions on a backfilled open PR goes by branch (and the PR comment). Test: `test_orions_questions_on_a_backfilled_open_pr_reach_a_session_by_branch`.
  - Sessions can see Hub opened the thread (`backfill_reason` on rows; a line in the session hook's text). Test: `test_a_session_is_told_hub_opened_the_thread`.
  - Open PRs are paged until a short page (max 5 pages); closed up to 5 pages. Test: `test_open_prs_are_paged_until_a_short_page_and_capped`.
  - A PR with no readable files gets a bare thread instead of being given up. Test: `test_a_pr_with_no_readable_files_still_gets_a_bare_thread`.
- Finding (named, kept): the hook's message for a PR with code files but no diff now says "was opened with no attachment." instead of "was opened with ." Every other hook message is byte-identical (reviewer compared old and new with stubbed gh).

## After-merge acceptance (run after deploy, not before)

1. `curl -s localhost:8080/api/debug/session-threads`: `backfill.health == "ok"`, `last_run.listed > 0`.
2. Hub log: `session_pr_backfill_run listed=... sent=...` about every 15 min (a quiet pass reads differently from `session_pr_backfill_github_unavailable`).
3. `curl -s "localhost:8080/api/session-threads?pr=4046"` shows a thread with `session_id=hub-backfill`, `backfill_reason=merged_before_review` (window ends 2026-12-02 07:11 UTC); after its round-up, Hub logs `session_thread_post_merge_issue` and the Orion turn has `meta.post_merge_issue_url` (or Orion answered NO QUESTIONS). #4061 gets its thread one run (900 s) later.
4. Live smoke for verify-live #4075 (retargeted to #4066's names), the same day as the deploy, and the substitute if the deploy slips past 2026-12-02 07:11 UTC: one throwaway draft docs PR opened with `ORION_SESSION_THREADS_HOOKS=0`. No Hub stop. Run by the coordinating session:
   - log `session_pr_backfill_sent pr=<n> reason=missed_intake`, expected 10 to 27 min after opening (10 min grace, up to 15 min between runs, 2 min tick);
   - thread `session_id = hub-backfill`, `source_ref = pr:<n>` (via `?pr=<n>`);
   - after the next round-up, Orion's comment on the PR and `session_roundup_applied` in the Hub log.
   Close the PR after.

Deploy owner: the coordinating session deploys Hub after Juniper merges, before 2026-12-02 07:11 UTC (end of #4046's merged window), and pastes the backfill log lines into thread 024fa8d2bbbc.

## Restart required

```bash
# After merge, from the clean primary main checkout:
scripts/safe_docker_build.sh orion-hub up -d --build
```

## Risks / concerns

- Severity: low. Concern: the live path is UNVERIFIED. Nothing is deployed. Mitigation: after deploy, `curl -s localhost:8080/api/debug/session-threads` must show `backfill.health == "ok"` and `backfill.last_run.listed > 0`, and `curl -s "localhost:8080/api/session-threads?pr=4046"` must show a thread (#4046 is in the 48 h window until 2026-12-02 07:11 UTC; #4061 is open and goes one run later).
- Severity: low. Concern: needs `ORION_GITHUB_TOKEN` in Hub (already used for PR comments). With no token the run logs `session_pr_backfill_github_unavailable why=no_token`, health reads `github_unavailable`, and it does nothing.
- Severity: low. Concern: the first run after deploy may find several open PRs from the last 14 days with no thread. Mitigation: 3 per run, held-thread cap still applies.
- Severity: low. Concern: `scripts/orion_session_thread_lib.py` is also being edited by the hook-parser fix for #4046; a small merge conflict near the top constants is possible.
- Severity: low. Concern: post-merge findings issues get `follow-up` and an area label (`area:hub` when the diff touches services/orion-hub, else `area:infra`) but are not added to the project board: Hub's token is a classic PAT with `repo` scope only (checked: `X-OAuth-Scopes: repo`), and Projects v2 needs `project`. #4072 stays open for the board part.
- Severity: medium. Concern: the draft gate is client-side. #4061 was opened by Orion's own FCC turn (author orion-sapienform, not draft at creation), which runs Claude with project hooks off, so neither the gate nor the spec hook ran (#4054). #4046 was opened through scripts/gh_bot.sh (#4065) and marked ready from the GitHub web page. The backfill catches such PRs after the fact; it does not restore the pre-merge hold.
- Issues opened: #4071 (round-up prompt cut does not name dropped files), #4072 (post-merge issues skip area label and board), #4076 (nothing wakes the PR author's session for a backfilled thread; Orion's questions reach the PR comment, Hub chat, and the next prompt of a session on the branch). Issues closed: #4062 and #4043 (on merge). Verify-live: #4075 (after deploy).
- Round 3 of Orion's review: `last_run` uses `listed` (as the log line); the findings issue URL moved to `meta.post_merge_issue_url`; the diff header names the head commit it was taken at (`gh pr diff N at head <sha>`), for the hook and the backfill. Stale attachments after a push: #4021. A route back into Orion's own lane for FCC-authored PRs: #4054.
- Round 2 of Orion's review: the round-up logs which threads and PR numbers wait for the next round (`session_roundup_left_held ... prs=`), and the round prompt's own cut now names the diff files it drops (#4071, fixed here).
- Ported from the closed duplicate #4070: one summary log line per pass with skip counts, and distinct lines for GitHub unavailable and an empty list. Cadence checked: GitHub is read at most once per 15 min on the 120 s tick (test_the_backfill_reads_github_at_most_once_per_interval_on_a_120s_tick).
- #4065 also edits `scripts/orion_session_thread_lib.py`: `git merge-tree` against its head merges clean. It does not touch Hub's token: Hub reads `ORION_GITHUB_TOKEN` (then `GH_TOKEN`, which compose sets to the same PAT).

## PR link

(filled on the PR)
