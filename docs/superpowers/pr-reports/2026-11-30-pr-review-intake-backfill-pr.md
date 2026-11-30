# PR report: backfill Orion's review for PRs the hook never delivered

Fixes #4062

## Summary

- Hub now finds pull requests that never reached Orion and sends them anyway. Before, a PR reached Orion only through one call from the coding session's `gh pr create` hook. If Hub was down, or the hook missed the command, that PR was never reviewed (#4046, opened 26 minutes before Hub's container existed).
- On the round-up tick, at most once every 15 minutes, Hub lists open PRs (opened in the last 14 days) and PRs merged in the last 48 hours on GitHub. It uses Orion's existing token and only reads.
- Any PR with no session thread gets the same thread the hook would have opened: the design spec files and the code diff. The first line says why it is late ("never reached you" or "merged before you reviewed it"). The prompt labels it as Hub's backfill.
- After that it is a normal thread: same round-up, same 3 question rounds, comments only on open PRs.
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
- `intake` gains `backfill_reason` (stored as `meta.backfill` + `meta.backfill_reason`). The HTTP route does not expose it.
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

## Schema / bus / API changes

- Added: thread turn meta keys `backfill` (bool) and `backfill_reason` (`missed_intake` | `merged_before_review`). No table change, no migration.
- Removed: none
- Renamed: none
- Behavior changed: `GET /api/debug/session-threads` adds a `backfill` block (settings + last run).
- Compatibility notes: no bus channel or schema registry change. The integration gate is unchanged (no new organ, family, workflow or channel): `check_integration_seam: OK`.

## Env/config changes

- Added keys: `HUB_SESSION_PR_BACKFILL_ENABLED=true`, `HUB_SESSION_PR_BACKFILL_INTERVAL_SEC=900`, `HUB_SESSION_PR_BACKFILL_MAX_PER_RUN=3`, `HUB_SESSION_PR_BACKFILL_MERGED_HOURS=48`, `HUB_SESSION_PR_BACKFILL_OPEN_MAX_AGE_DAYS=14`
- Removed keys: none
- Renamed keys: none
- `.env_example` updated: yes (orion-hub)
- local `.env` synced with `python3 scripts/sync_local_env_from_example.py --all-keys orion-hub`: yes, all 5 keys added. The "Diverged" list held only older keys this PR does not touch (weather location, retro settings); none changed.
- skipped keys requiring operator action: none

## Tests run

```text
cd services/orion-hub && ORION_MEMORY_EPISODE_TEST_DATABASE_URL=<throwaway local postgres:15> \
  pytest -q -rs tests/test_session_threads_core.py tests/test_session_roundup_loop.py \
  tests/test_session_pr_backfill.py tests/test_session_thread_routes.py tests/test_session_threads_js.py
224 passed  (in-memory store AND real SQL on Postgres; nothing skipped)

pytest tests/scripts/test_orion_session_thread_hooks.py tests/test_agent_contract_docs.py
77 passed

pytest services/orion-hub/tests (full suite)
New tests pass. 4 failures + 4 errors also fail the same way on main (cwd-relative paths,
/home/athena/.fcc/.env permission, consult SQL fixture): not from this PR.

check_integration_seam: OK; env template parity: PASS; no blocking calls inside async routes
```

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
- Finding (named, kept): the hook's message for a PR with code files but no diff now says "was opened with no attachment." instead of "was opened with ." Every other hook message is byte-identical (reviewer compared old and new with stubbed gh).

## Restart required

```bash
# After merge, from the clean primary main checkout:
scripts/safe_docker_build.sh orion-hub up -d --build
```

## Risks / concerns

- Severity: low. Concern: the live path is UNVERIFIED. Nothing is deployed. Mitigation: after deploy, `curl -s localhost:8080/api/debug/session-threads` must show `backfill.last_run` with `checked > 0`, and `curl -s "localhost:8080/api/session-threads?pr=4046"` must show a thread (the issue's acceptance case, merged within 48 h of the deploy only if it deploys soon; otherwise use any PR opened while Hub was down).
- Severity: low. Concern: needs `ORION_GITHUB_TOKEN` in Hub (already used for PR comments). With no token the run logs `session_pr_backfill_skipped why=no_token` and does nothing.
- Severity: low. Concern: the first run after deploy may find several open PRs from the last 14 days with no thread. Mitigation: 3 per run, held-thread cap still applies.
- Severity: low. Concern: `scripts/orion_session_thread_lib.py` is also being edited by the hook-parser fix for #4046; a small merge conflict near the top constants is possible.
- Issues opened: none. Issues closed: #4062 (on merge).

## PR link

(filled on the PR)
