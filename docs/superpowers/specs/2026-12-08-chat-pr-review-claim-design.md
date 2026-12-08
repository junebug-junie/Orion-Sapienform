# Chat-driven PR review claim (Phase 1)

## Arsonist summary

From Hub chat, Juniper can say “review PR #N.” That ask claims one of Orion’s three concurrent review slots. If the slots are full with held (unread) reviews, Hub cancels the newest held thread (status `deferred`) so the ask fits, then forces the named PR into a round-up without waiting for the 15-minute bucket. A further ask may over-allot when nothing held remains to cancel.

## Current architecture

- PR reviews use session threads + `SessionRoundupLoop` (held → reading → durable `session_roundup.orion_turn`).
- Soft claim budget: `reading` + `held` count toward `REVIEW_CLAIM_SLOTS` (3), aligned with `HUB_SESSION_ROUNDUP_MAX_CONCURRENT`.
- Per-PR question rounds (`MAX_QUESTION_ROUNDS_PER_THREAD = 3`) are unchanged.
- Chat phrase → workflow `pr_review_claim` → bus `orion:session_threads:review_claim:request` and/or Hub `POST /api/session-threads/claim-review`.
- Orion/Agent unified mode intercepts the phrase before FCC (`pr_review_claim_chat.py`).

## Acceptance checks

1. 1 reading + 2 held → claim new PR → newest held deferred; claimed PR forced.
2. 3 reading → claim → over-allot; nothing deferred.
3. Under cap → no cancel; force only.
4. Missing/closed PR → clear failure; no cancel side effects.
5. Unified Orion-mode chat with PR number never enters `execute_unified_turn`.
6. `deferred` never appears in normal held candidates.
7. Per-PR 3 question rounds still enforced after a claimed review.

## Phase 2 (parked)

Chat “prioritize PR N” reorders scheduled/deferred runs without cancel-newest.

## Live smoke checklist

1. Ensure two held PR threads and one reading (or fill three held).
2. In Hub Orion-mode chat: `review PR #<new>`.
3. Confirm receipt names canceled PR / over-allot; newest held is `deferred`; claimed PR is `reading` or forced-queued.
4. Confirm `GET /api/debug/session-threads` shows `last_claim`.
