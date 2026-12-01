## Summary

- Hub now sends any open pull request that has no thread to Orion. This is a backstop for the session hook, which missed #4025, #4027 and #4035.
- Every 5 minutes the round-up tick lists the repo's open PRs on GitHub. A PR older than 10 minutes and younger than 48 hours with no thread is sent with its description and full diff, from session `hub-sweep`. At most 3 per pass, oldest first.
- A PR that has a thread in any status is never sent again.
- Three new Hub settings, all on by default.

## Outcome moved

A PR can no longer go unreviewed because the hook did not fire. Before: #4025, #4027 and #4035 sat with no Orion review for hours (no row in `orion_session_thread`). Fixes #4043.

## Current architecture

- Intake: the hook (`scripts/hooks/post_tool_pr_spec_to_orion.py`) runs after `gh pr create` and POSTs to Hub. It sends nothing when the tool output holds no PR URL (hook log: `no_pr_url_in_output` for #4025 and #4035). For #4027 it logged nothing.
- Hub's `SessionRoundupLoop.intake` stores the message; `tick` starts a round every 15 minutes.

## Architecture touched

- `services/orion-hub/scripts/session_roundup_loop.py`: `GitHubCommenter.open_pulls` and `pull_diff` (read-only, same token and repo as the comment poster); `SessionRoundupLoop.sweep`, called at the start of `tick` inside the lock. A sweep error is one log line and never stops the tick.
- It reuses `intake`, so the caps (held threads, diff size) and duplicate check apply as for the hook.

## Files changed

- `services/orion-hub/scripts/session_roundup_loop.py`: the sweep.
- `services/orion-hub/app/settings.py`, `.env_example`, `docker-compose.yml`, `scripts/main.py`: three settings and their wiring.
- `services/orion-hub/tests/test_session_roundup_loop.py`, `session_thread_fakes.py`: tests and the fake GitHub reader.

## Schema / bus / API changes

- None. No bus channel, no schema, no new table. Uses the existing `orion_session_thread` rows (`source_ref` `pr:<n>`).

## Env/config changes

- Added keys: `HUB_SESSION_ROUNDUP_SWEEP_ENABLED=true`, `HUB_SESSION_ROUNDUP_SWEEP_MIN_AGE_SEC=600`, `HUB_SESSION_ROUNDUP_SWEEP_MAX_AGE_SEC=172800`.
- `.env_example` updated: yes.
- local `.env` synced: see the sync result in the PR comment.

## Tests run

```text
pytest services/orion-hub/tests -k session: 230 passed, 48 skipped
8 new tests: old-enough PR sent and young/old/has-thread PRs not; sent once and GitHub listed every 5 min; no-diff PR still sent and 3-per-pass cap; switch off and GitHub failure never stop the tick; GitHub reader uses the configured repo
mutation: replacing the has-a-thread check with False makes 2 of them fail
scripts/check_env_template_parity.py: PASS; scripts/check_integration_seam.py: OK
```

The Postgres half of the lifecycle tests skipped locally (no test database). CI runs it. UNVERIFIED locally.

## Evals run

No eval harness for intake. Live check below.

## Docker/build/smoke checks

Not run in the worktree. After merge: rebuild `orion-hub` from primary main with `scripts/safe_docker_build.sh`.

## Review findings fixed

- Finding: the sweep checked for a thread, then waited up to 20 s for the diff, then wrote. If the hook sent the PR in that window, the store's upsert would overwrite the hook's thread (session_id to `hub-sweep`, worktree and spec paths wiped, a closed thread reopened).
  - Fix: `intake(create_only=True)` skips when the PR already has a thread; the sweep logs `session_thread_sweep_skipped why=thread_appeared`.
  - Evidence: new test `test_the_sweep_never_overwrites_a_thread_the_hook_made_while_it_fetched_the_diff`; it fails when `create_only` is turned off.
- Finding (Orion's review): the failure paths were silent. Fix: distinct log lines for no token / bad repo, HTTP error, empty list, a full 50-PR page, and a per-pass line `session_thread_sweep_pass listed= sent= too_young= too_old= bad_date= has_thread= capped=`. Evidence: two new tests (`caplog`), plus a bad-date test.
- Reviewer's note that the sweep waits up to 15 minutes: not a bug. The tick runs every 120 s, so a young PR is re-checked within 5 minutes of reaching 10 minutes old.

## Restart required

```bash
scripts/safe_docker_build.sh orion-hub   # from primary main, after merge
```

Live check (UNVERIFIED until deployed): tracked in #4075. Smoke: one throwaway draft PR opened with the hook off (`ORION_SESSION_THREADS_HOOKS=0`), so only the sweep can send it. Expect `session_thread_sweep_sent pr=<n>` 10 to 20 minutes after it opens. Existing open PRs younger than 48 hours with no thread (if any) will be swept on first deploy: expect up to 3 per pass.

## Risks / concerns

- Severity: low.
- Concern: first deploy may send a few older open PRs to Orion at once. Capped at 3 per pass, and held-thread caps still apply.
- Concern: the sweep needs the GitHub token in Hub (`ORION_GITHUB_TOKEN` or `GH_TOKEN`). With no token it does nothing, silently apart from no sends. Orion's PR comments need the same token.
- Concern: the diff comes from GitHub's API and Hub cuts it at the usual limit.
- Mitigation: `HUB_SESSION_ROUNDUP_SWEEP_ENABLED=false`.
- Not fixed here: the hook itself still misses detached-script PRs (cause UNVERIFIED). #4041 (constructor default 3600) is separate.

## PR link

(see PR)
