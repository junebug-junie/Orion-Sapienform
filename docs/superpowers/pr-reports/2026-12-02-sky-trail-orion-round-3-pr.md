## Summary

- Answers Orion's second review of #4166 (merged) with three small fixes to the Inner Sky cards.
- GPU wait cards pick the holders by the card each release names, not by the pool role.
- A GPU card whose holder times add up past the wait now always says why, even when no two of the shown holders overlap.
- Service and link counts say they run from when the bus graph began counting, not all time.

## Outcome moved

Before:
- A holder was counted when it had the waiting lease's role. "Held gpu1" was inferred from the role, not read from the release.
- When the shown times summed past the wait but the overlap was inside one holder's own leases, the card printed nothing.
- A service card said "published N messages in total". N is a sum over the Channel edges the bus graph still holds, and `stale_channel_node_cleanup.py` deletes Channel nodes.

After:
- The holder query filters on `cards::jsonb @> '["gpu1"]'`. There is no role fallback: a wait row with no card says so and reads nothing.
- Every granted wait is read, not only waits of 1 s or more. Each GPU wait card names holders or says it cannot.
- The card says "Each holder's time below is its total over all its leases." Then it either names the two holders that overlapped or says "some leases ran at the same time".
- Service: "... messages on the channels the bus graph still holds, since the graph began counting (not all time: a channel removed by cleanup takes its count with it)."
- Link: "... (a running total since the bus graph began counting; not all time, and not today's traffic)."

## Current architecture

- `orion/sky_trail/hops.py` gpu_pool_hop and `_holders_during`; `orion/sky_trail/resolve.py` _resolve_service and _resolve_link.

## Architecture touched

- orion/sky_trail only.

## Files changed

- `orion/sky_trail/hops.py`: card filter, no role fallback; every wait is read; unplaced-cards count covers any shape that is not a list of card names; a repeated `lease_id` is a gap; the sum-past-the-wait line always prints.
- `orion/sky_trail/resolve.py`: wording of the service and link counts.
- `orion/sky_trail/tests/test_resolve.py`: one role on two cards, the no-pair sum, the service wording; the link test is renamed.

## Schema / bus / API changes

- Added: none. Removed: none. Renamed: none.
- Behavior changed: card wording (`plain`, fact names) and holder selection.
- Compatibility notes: none.

## Env/config changes

- Added keys: none. Removed: none. Renamed: none.
- `.env_example` updated: no. Local `.env` sync: not needed. Skipped keys: none.

## Tests run

```text
PYTHONPATH=. pytest -q orion/sky_trail/tests orion/dig/tests/test_sky_cmd.py -> 63 passed
```

## Evals run

```text
PYTHONPATH=. python services/orion-hub/evals/run_sky_dossier_eval.py --recent 60 --old 20 -> 0 FAIL (2026-12-02, this branch, live read-only).
Live resolve as orion_readonly of experience:gpu_wait:656c689af2ae464c8785425244f80673 (fast, 669 ms): the card now says
"No other holder's release row on gpu3 covers part of the wait, so this card cannot say who held it." Before: nothing.
UNVERIFIED live: the new wording shows after the Hub redeploy.
```

## Docker/build/smoke checks

```text
No Docker build. Python only, inside the existing Hub image.
```

## Orion review of #4166, round 2 (thread 098c9b2b66d9)

- Finding: the holder filter used the role, not the release's own cards.
  - Fix: filter on `cards`. Test: `test_holders_are_read_by_the_card_each_release_names_not_by_role`.
- Finding: the 9 release rows with no role and no cards (Orion counted 6).
  - Result: producer bug, filed as #4239.
- Finding: no explanation when the overlap was not between two shown holders.
  - Fix: the line prints whenever the shown sum passes the wait. Test: `test_a_sum_past_the_wait_says_why_even_with_no_shown_pair`.
- Finding: the service count is not a lifetime number.
  - Fix: both cards say "since the bus graph began counting". Test: `test_a_service_count_says_it_is_only_what_the_graph_still_holds`.

## Orion review of #4240, round 1 (thread 7d6cb32c2afc; answered by an unattended keep-up run)

- Question: will someone run the card predicate against live `gpu_pool_events`?
  - Result: ran it read-only on 2026-12-02. `cards` is type `json`; `cards::jsonb @> CAST(... AS jsonb)` works on it. Over 8 days, gpu0, gpu1 and gpu3 give the same rows by card as by role. gpu2 differs: it serves two roles (agent-gpu2 and diffusion). 133 of 819 agent-gpu2 waits and 27 of 39 diffusion waits now see more holder rows; diffusion waits went from 0 holder rows to 327.
- Question: release rows with no role and no cards read as "nobody held the card".
  - Fix: the card counts release rows that name no card (SQL NULL, JSON null or []) as a fact, and an empty holder list now says "this card cannot say who held it". A code review subagent then caught three wording and count gaps (own-lease rows, a wait with no cards, rows with a role but no card); fixed with tests `test_only_the_waiting_holders_own_release_still_says_the_card_cannot_tell`, `test_a_wait_with_no_cards_names_the_role_gpu`, `test_unnamed_count_shows_beside_named_holders_and_one_row_is_singular`. A failed read stays a gap and makes no claim. Tests: `test_no_named_holder_says_the_card_cannot_tell_and_counts_unnamed_releases`, `test_no_named_holder_and_no_unnamed_rows_still_says_it_cannot_tell`, `test_a_failed_holder_read_is_a_gap_not_a_claim_about_holders`. Live: 29 waits ever had such a row inside them.
- Question: a dedup guard for a lease released twice.
  - Fix: `_holders_during` skips a repeated `lease_id`. Live, 55,985 of 55,985 released rows over 8 days have their own `lease_id`. Test: `test_a_lease_released_twice_counts_once`.
- Question: is the cleanup scheduled, and can the card name a start date?
  - Result: nothing schedules `stale_channel_node_cleanup.py`; it is run by hand. The graph stores no first-seen time. The card now says both. Producer fix filed as #4277.

## Orion review of #4240, round 2 (thread 7d6cb32c2afc; answered by an unattended keep-up run)

- Question: the round 1 counts were not cards. Card-level numbers, joined to `temporal_self_event` (`source_kind='gpu_wait'`, granted), last 8 days, read-only 2026-12-02:

  | role | cards | waited >= 1 s | holder by card | holder by role |
  |---|---|---|---|---|
  | agent | 745 | 733 | 709 | 709 |
  | agent-gpu2 | 405 | 398 | 332 | 300 |
  | fast | 256 | 71 | 0 | 0 |
  | chat | 116 | 111 | 102 | 102 |
  | diffusion | 44 | 35 | 24 | 0 |

  The cards that change on screen from the card filter: about 32 agent-gpu2 and 24 diffusion. The 133-of-819 and 27-of-39 numbers counted all granted rows, not cards.
- Question: waits under 1 s say nothing.
  - Fix: every granted wait is read. 185 fast cards and about 33 others now name holders or say they cannot. Test: `test_a_wait_under_one_second_is_still_read`. Only 1 of 256 fast waits has any release inside it; filed #4304.
- Question: the role fallback is dead code.
  - Fix: deleted. Every role must name at least one card (`orion/gpu_pool/config.py:216`, `min_length=1`) and live 0 of 242,696 granted rows have no card. A wait row with no card now says so and reads nothing. Test: `test_a_wait_row_with_no_cards_says_so_and_reads_no_role_holders` (replaces `test_a_wait_with_no_cards_names_the_role_gpu`).
- Question: a malformed `cards` value vanishes from both numbers.
  - Fix: the unplaced count now takes any `cards` that is not a JSON array holding at least one card name. Live it counts 16 rows, the same as the empty ones; on test values it flags a bare string, an object, `5`, `[1]`, `[]`, JSON null and SQL NULL, and passes `["gpu1"]` and `["gpu1", null]` (the holder read places that one, so it is not counted twice). Test: `test_the_unplaced_predicate_counts_every_shape_with_no_card_name`.
- Question: can one lease be released twice?
  - Result: no. `released` is the lease graph's only final state (`orion/gpu_pool/lease_graph.py:21`) and no transition leaves it; swaps and lending emit other event names. A repeated `lease_id` would be a duplicate write, so the guard stays, and a skip is now a gap on the card, not silent. The no-pair sum test now uses real lease ids. Tests: `test_a_lease_released_twice_counts_once`, `test_a_sum_past_the_wait_says_why_even_with_no_shown_pair`.
- Also found: a lease released from `retry_wait` writes a `held_ms` counted from its old grant. Commented on #4239.

## Orion review of #4240, round 3 (thread 7d6cb32c2afc)

- Q1 (holders chosen by release time): fixed. A release counts when its lease was held during the wait: released after the wait began, and granted (release time minus `held_ms`) before it ended. `_unnamed_releases` uses the same rule. Live, gpu1, 8 days, waits of 500 ms or more: 3,946 waits. The old read names another holder for 1,850; the new read names one for 3,574. Test: `test_a_lease_released_after_the_wait_still_names_the_holder`.
- Q2 (what is still invisible): the empty case now says which read came back empty. A grant of the card to another lease inside the wait says "the card was taken". No grant says "No other lease was granted … either". A model swap on the card inside the wait says the wait was the model loading. A failed read says nothing about absence. Live proof: `experience:gpu_wait:17b52e7eabe64c70b31a90102196d353` (gpu2, 3 min 13 s, read as orion_readonly) now ends "gpu2 was swapping models during the wait, so the wait was the model loading". The pool log shows `swap_started` at 00:14:26 and the grant at 00:14:53.
- Q3 (hold cap): there is no hard cap to filter on. Most roles have no `max_hold_sec`, and a real trial hold ran 25,126 s. So a release claiming more than 9,600 s (the background cap plus the recall grace, pinned to the config) is kept, and the card adds a gap: its time may be counted from an old grant (#4239).

## Review findings fixed

- Finding (code review subagent, round 3): a hard 14,400 s ceiling would drop real long holds.
  - Fix: long holds are kept and flagged. Evidence: `test_a_very_long_hold_is_kept_but_flagged`.
- Finding (round 3): leaving out the waiting holder by service name hid other leases of the same service.
  - Fix: the waiting lease is left out by `lease_id`. Evidence: `test_a_lease_of_the_same_service_is_a_holder_and_the_waiting_lease_is_not`.
- Finding (round 3): a failed grant read was reported as "no other lease". Fix: a failed read says nothing. Evidence: `test_a_failed_grant_read_claims_no_absence`.
- Finding (round 3, minor): "no release row yet" could be false, and the grant window included its end. Fix: the wording says "no release row this card could count", and the window is `[start, end)`.

- Finding (code review subagent, round 2, minor): "names no card" was wrong for a bare-string `cards`.
  - Fix: the card says "no usable card". Evidence: the wording tests.
- Finding (minor): `["gpu1", null]` would be both a named holder and an unplaced row.
  - Fix: a row is unplaced only when its array has no string. Evidence: live shape check above.
- Finding (minor): an experience with no time read a 1970 window and claimed "cannot say who held it".
  - Fix: no time is a gap and no read. Test: `test_a_wait_with_no_time_is_a_gap_not_a_1970_window`.

- Finding (code review subagent, minor): the fallback text blamed one holder's own leases, but many sub-second handoffs can also push the sum past the wait.
  - Fix: the fallback now says "some leases ran at the same time", which names no cause.
  - Evidence: `test_a_sum_past_the_wait_says_why_even_with_no_shown_pair`. The reviewer's live `dig sky` run through PsqlDb still listed the three holders and named the overlapping pair.

## Restart required

```bash
# after merge, from the clean primary main checkout:
scripts/safe_docker_build.sh orion-hub up -d --build
```

## Risks / concerns

- Severity: low. Concern: holders from release rows with no cards (#4239) are no longer counted on GPU cards. Before, they were not counted either: the role filter missed them. Mitigation: #4239.
- Issues opened: #4239, #4277, #4304. Commented: #4239. Closed: none.
- CI: "Static repo gates" fails on a 91-day staleness check of 5 instrument narratives. Main fails the same way (#4155); this PR does not touch it.

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/4240

🤖 Generated with [Claude Code](https://claude.com/claude-code)
