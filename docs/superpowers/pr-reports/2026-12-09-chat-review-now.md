## Why this exists

When Juniper typed "review PR #4809" in Hub chat, Orion did not review it. Hub put the PR in the review queue, printed "Queued as a forced claim for the next free round-up seat", and waited for a free seat. She wants the review to happen now, in that chat window, with everything else the same as Orion's usual PR review.

## The broader arc

Orion reviews every pull request through session-thread round-ups (docs/superpowers/specs/2026-11-15-session-threads-design.md). This PR rewrites the chat ask added by PR #4729.

## What came before

- PR #4729 added "review PR #N" in Hub chat as a queue claim. It counted seats, pushed the newest queued review out (status `deferred`), and could take one extra seat. It still waited for a seat when every seat was busy.

## Related tickets

None. Juniper asked for this directly in chat on 2026-12-09.

## What this changes

Juniper says "review PR #N" in Hub chat. Hub starts that PR's review at once and says "Orion is reviewing PR #N now." When Orion finishes, the review opens in the same chat window. Everything else is the same as a normal review. Orion gets the same prompt and review questions. GitHub stays read-only for Orion. Hub posts Orion's questions on the PR. The review uses the same thread.

The review counts as one of Orion's 3 rounds on that PR. If Orion has used all 3, Juniper's ask still gets a full review, and Hub still posts it. The 3-round limit still applies to reviews Orion starts on its own.

## What this does not do

- It does not stream the review into chat as Orion writes it. The review appears when the run ends, as every round does.
- It does not change how Orion reviews PRs on its own.

## Summary

- Hub stores the chat ask as a message on the PR's thread, marked `meta.review_request = true`. The mark lives in Postgres, so a Hub restart keeps it.
- A round with that mark skips the 5-minute wait, the seat limit and the wait after a failure. It reviews that one PR alone, and its GPU request is `urgent`.
- That round counts as a question round and is never the closing "answer phase", so Hub posts its questions even past 3.
- Hub chat opens Orion's answer when the answer carries the mark.
- Removed: seat counting, pushing other reviews out of the queue, the `deferred` status, and the extra seat.

## Outcome moved

Before, "review PR #N" waited behind the review queue (live: "slots were 15/3", queued). Now it starts at once, and the answer opens in chat.

## Current architecture

Each session-thread round-up (`SessionRoundupLoop`) runs once per 5-minute bucket. Up to `HUB_SESSION_ROUNDUP_MAX_CONCURRENT` rounds run at once, each a durable run at priority `system`. Hub writes each answer to the thread and sends it to every chat window as one collapsed line. Hub posts PR comments for 3 rounds. After that, Orion's answer is a closing note.

## Architecture touched

- `orion/session_threads/core.py`: `REVIEW_REQUEST_META`, `is_review_request`, `review_request_note`, `review_request_receipt`. The prompt note for an asked-for round. Claim-plan code removed.
- `services/orion-hub/scripts/session_roundup_loop.py`: `claim_pr_review`, `_force_start_thread`, `tick`, `_candidates`, `_submit`, `_apply`, `intake(review_request=...)`.
- `services/orion-hub/static/js/session-threads.js`: opens an asked-for answer in chat.

## Files changed

- `orion/session_threads/core.py`: review-request rules and their prompt note. The slot plan is removed.
- `services/orion-hub/scripts/session_roundup_loop.py`: the ask starts the round now, and the tick reads the mark from the store.
- `services/orion-hub/scripts/pr_review_claim_chat.py`, `session_review_claim_request.py`, `session_thread_routes.py`: callers no longer pass `allow_over_allot`.
- `orion/schemas/pr_review_claim_request.py`: `allow_over_allot` is kept but ignored, with a comment saying so.
- `orion/cognition/workflows/registry.py`: workflow description.
- `services/orion-hub/static/js/session-threads.js`: opens an asked-for answer. The `deferred` label is removed.
- Tests: `test_pr_review_claim_loop.py` (rewritten), `test_session_threads_core.py`, `test_session_threads_js.py`, `session_thread_fakes.py`.
- `docs/superpowers/specs/2026-12-08-chat-pr-review-claim-design.md`: rewritten for the new behavior.

## Schema / bus / API changes

- Added: turn meta key `review_request` (JSONB, no migration).
- Removed: thread status `deferred`. Live had 0 rows in that status on 2026-12-09.
- Behavior changed: `POST /api/session-threads/claim-review` and `orion:session_threads:review_claim:request` start the review now. They no longer queue it.
- Compatibility notes: `allow_over_allot` stays on `PrReviewClaimRequestV1` and the HTTP body, but Hub ignores it. The model forbids extra fields, so an older cortex-orch that still sends the field keeps passing validation.

## Env/config changes

- Added keys: none
- Removed keys: none
- Renamed keys: none
- `.env_example` updated: no
- local `.env` synced with `python scripts/sync_local_env_from_example.py`: not needed
- skipped keys requiring operator action: none

## Tests run

```text
cd services/orion-hub && ORION_MEMORY_EPISODE_TEST_DATABASE_URL=<throwaway postgres:16 container> \
  .venv/bin/python -m pytest tests/test_pr_review_claim_loop.py tests/test_session_threads_core.py \
  tests/test_session_roundup_loop.py tests/test_session_threads_js.py -q
330 passed (fake and Postgres lanes, plus node for the JS)

pytest tests -k "claim or session_thread or session_roundup or roundup or websocket or draft or pr_review"
518 passed, 1 error: test_consult_belief_store_sql (CREATE INDEX CONCURRENTLY inside a transaction, consult migration; unrelated, untouched)

pytest services/orion-cortex-orch/tests -k "claim or workflow"   66 passed
pytest orion/cognition -k "workflow or registry"                  5 passed

CI gates: check_chat_route_poachers, check_async_routes_not_blocking, check_integration_seam --require-base,
check_cortex_routing --require-base, check_metric_lineage --gate, check_definition_drift --gate,
check_postgres_table_writers --require-base, check_priority_one_scale, check_gpu_pool_config,
check_settings_defaults orion-hub --example-drift, check_sentience_instruments --static-only,
check_migration_required_by --base origin/main: all pass
```

## Evals run

```text
None. The session-thread loop has no eval harness. The lifecycle tests above run the real loop against Postgres.
```

## Docker/build/smoke checks

```text
No image build. This changes Python and static JS only, with no new dependencies. Live smoke after deploy: UNVERIFIED.
```

## Review findings fixed

- Finding: a failed asked-for round was retried every tick. A failure puts the ask back unread, and the ask skipped the once-a-bucket rule and the wait after a strike. 3 strikes could end the thread in minutes, and a heat refusal could retry forever at urgent.
  - Fix: an asked-for thread follows the once-a-bucket rule and the strike wait in `tick`. The ask itself still starts at once through `claim_pr_review`.
  - Evidence: `test_a_failed_asked_round_is_retried_at_the_next_round_up_not_every_tick`.
- Finding: an ask during an answers-only round was dropped. The reply said "already reviewing", but that round only took in answers.
  - Fix: when the round in flight is answers-only, Hub stores the ask, and the next round is the full review. The reply says so.
  - Evidence: `test_an_ask_while_an_answers_only_round_runs_gets_its_own_full_review_after_it`.
- Finding: a second ask with the same words could be dropped as a duplicate message, while the reply said a review would start.
  - Fix: the ask text carries the time and a fresh id. A refused or dropped ask, and a start that was skipped, get a reply that says no review will start.
  - Evidence: `test_two_asks_with_the_same_words_are_two_reviews`, receipt tests in `test_session_threads_core.py`.
- Finding: "started" could be claimed for a round that failed or was skipped at once.
  - Fix: the outcome is read from the start result (`failed`, `skipped`, `waiting` for durable-runs, `started`). Each one has its own reply.
  - Evidence: `test_a_failed_asked_round_...` checks outcome `failed` and its reply.

## Review findings fixed (Claude GitHub review, PR comment 2026-12-09 07:01Z)

- Finding: the "already reviewing" reply promised the review in chat, but that round's answer did not open there.
  - Fix: Hub remembers that thread, and its next Orion answer carries `meta.open_in_chat`. The chat opens on `open_in_chat`, which every asked-for round also sets. Hub keeps this in memory only, so a Hub restart mid-round loses it. That round has no lifted limit, because it was not her ask.
  - Evidence: `test_a_pr_already_being_read_starts_nothing_new` (checks the answer opens), `test_session_threads_js.py`.
- Finding: an asked-for thread that fits no prompt blocked every other held thread on every tick.
  - Fix: Hub skips it (it stays held) and the loop continues with the threads behind it.
  - Evidence: `test_an_asked_thread_that_fits_no_prompt_does_not_hold_up_the_others`.
- Finding: the "waiting" reply said "within a minute" as a fixed claim.
  - Fix: the reply now gives the tick interval (`tick_sec`).
- Note: the claim holds the round-up lock across `_submit`. The durable-runs client has a 15 s timeout (`DurableRunsClient`), so a tick waits at most that long. The old claim code did the same.

## Restart required

```bash
scripts/safe_docker_build.sh orion-hub up -d --build   # from the clean primary main checkout, after merge
```

## Risks / concerns

- Severity: low
  - Concern: an asked-for round is `urgent` on the GPU pool. The pool may pause a background or system hold to serve it (never an interactive chat turn).
  - Mitigation: only Juniper's explicit ask sets the mark. Each ask is one round.
- Severity: low
  - Concern: if the PR's thread already holds the most unread messages Hub allows, Hub refuses the ask's message. That round then has no mark, so it follows the normal limit.
  - Mitigation: Hub logs `session_review_claim_note_refused`. The round still starts at once.
- Severity: low
  - Concern: no cap on asked-for rounds running at once. Each ask skips `HUB_SESSION_ROUNDUP_MAX_CONCURRENT` and runs urgent, so asking about several PRs quickly starts several urgent rounds together. The old design had a ceiling.
  - Mitigation: only Juniper's explicit ask does this, one round per ask. The GPU pool's `urgent_max_concurrent` still caps active urgent leases.
- Live behavior is UNVERIFIED until Hub is deployed and Juniper asks once.
- Issues opened: none. Issues closed: none.

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/4815
