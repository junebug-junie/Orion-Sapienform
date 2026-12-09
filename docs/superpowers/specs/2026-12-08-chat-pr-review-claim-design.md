# Chat ask: "review PR #N" runs the review now

Revised 2026-12-09. The first version (PR #4729) put the PR in the review queue and could push other reviews out of it
(cancel-newest, `deferred`, over-allot). Juniper: "I basically want it to work all the same mechanics, only
difference is when I ask for it, it happens in chat." The queue-claim design is removed.

## Arsonist summary

Juniper says "review PR #N" in Hub chat. Hub starts that PR's round-up review at once and shows Orion's answer in the
same chat window. Everything else is the round-up as it is: same prompt and review questions, read-only GitHub, Hub
posts the questions on the PR, same session thread.

## Current architecture

- PR reviews run as session-thread round-ups (`SessionRoundupLoop`, held -> reading -> durable
  `session_roundup.orion_turn`), up to `HUB_SESSION_ROUNDUP_MAX_CONCURRENT` at once, every 5-minute bucket.
- Orion gets `MAX_QUESTION_ROUNDS_PER_THREAD = 3` rounds of questions per PR; after that a round is the answer phase.
- Chat phrase -> `pr_review_claim` -> Hub `claim_pr_review` (unified chat intercept, bus, or HTTP).

## Proposed schema / API changes

- The ask is stored as a session turn on the PR's thread with `meta.review_request = true`
  (`core.REVIEW_REQUEST_META`). JSONB meta: no migration. Restart-safe: the tick reads it from the store.
- A round holding such a turn: no bucket wait, no seat cap, no strike wait, the thread is read alone, and its durable
  run is `priority="urgent"` on the GPU pool (the pool may pause a background or system hold, never an interactive one).
- It counts as one of the 3 rounds. It is never the answer phase: past 3 it is still a full review and Hub posts its
  questions. The next ordinary round after it is the answer phase again.
- Orion's answer turn carries `meta.review_request = true`; Hub chat opens that thread where Juniper asked.
- A PR already in a full-review round: nothing new starts; that round's answer is the review. A PR in an
  answers-only round (3 rounds used): the ask is stored, and the round after it is her full review.
- A failed asked-for round follows the normal pacing (once a bucket, the wait after a strike); it stays urgent.
- Removed: `plan_review_claim`, `ReviewClaimPlan`, slot math, `deferred` status, `defer_thread`,
  over-allot. `allow_over_allot` stays on `PrReviewClaimRequestV1` and the HTTP body, ignored, so an older
  cortex-orch still validates.

### A round that is not really reviewing (2026-12-09, issue #4816)

When the PR's thread is `reading`, Hub reads the round's durable run before it answers "already reviewing":
- dead (`core.stuck_run_reason`): `retrying`, no lease or hold, no event for 15 min, and no retry scheduled in the
  future (`retry_at`). Live: 3 round-ups sat there 4+ h after a failed checkpoint resume, and the ask for PR #4797 got
  "already reviewing".
  Out of scope on purpose: a `retrying` run that still shows a hold. Hub cannot tell a live hold from a stale one
  without the pool's view, and cancelling a run whose hold is live would throw away a seat it is using. Such a run is
  left to its deadline, and the durable-runs fix (issue #4816) must cover it. The three live runs' holds before the
  cancel were not recorded, so whether they had one is UNVERIFIED.
- not started (`core.run_not_started`): still `waiting_resource` for a GPU, no `run.started` event, and not her own
  asked-for round. Live: PR #4797's new round waited at `system` priority while she asked again.

Either is cancelled, its round failed as an outage (`orion_run_cancelled:stuck:<why>`, no strike), and her ask starts
an urgent round now. The round's other threads go back to held and the next tick reads them. A run whose turn began is
never cancelled.

## Non-goals

- Streaming Orion's review token by token into chat. The answer lands when the round ends, as every round's does.
- Changing the 3-round rule for reviews Orion does on its own.

## Acceptance checks

1. Every seat taken, other threads held: the ask starts its own urgent one-thread round now; nobody else is deferred.
2. PR already being read: no new round; the reply says Orion is already reviewing it.
3. The asked round counts as one of 3; a later ask past 3 is a full review, posted on the PR (4th comment).
4. durable-runs down at the ask: the next tick starts it, even after a Hub restart, past the seat cap.
6. A failed asked-for round is not retried every tick; it is retried at the next round-up, still urgent.
7. An ask during an answers-only round gets its own full review right after.
8. Two asks with the same words are two reviews (never dropped as a duplicate message).
5. Hub chat opens the asked-for answer; an ordinary round's answer stays one collapsed line.

Tests: `services/orion-hub/tests/test_pr_review_claim_loop.py`, `test_session_threads_core.py`,
`test_session_threads_js.py`.

## Live smoke checklist

1. In Hub Orion-mode chat: `review PR #<open PR>`.
2. The reply says "Orion is reviewing PR #N now."
3. Log `session_review_claim_force_started`; the round's durable run has priority `urgent`.
4. Orion's answer opens in chat; a PR comment is posted.

**Out of scope: a dead run that still holds a GPU hold.** Hub calls a run dead only with no lease and no hold (`core.stuck_run_reason`). A run that holds a hold may be about to use it, and from Hub's side a stale hold cannot be told apart from a live one. Cancelling it could kill real work, so Hub waits for the run deadline in that case. Detecting a stale hold belongs to durable-runs, under issue #4816 (Orion, PR #4817 r3).
