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
- The holder query filters on `cards::jsonb @> '["gpu1"]'`. It falls back to the role only when the waiting row names no card.
- The card says "Each holder's time below is its total over all its leases." Then it either names the two holders that overlapped or says "some leases ran at the same time".
- Service: "... messages on the channels the bus graph still holds, since the graph began counting (not all time: a channel removed by cleanup takes its count with it)."
- Link: "... (a running total since the bus graph began counting; not all time, and not today's traffic)."

## Current architecture

- `orion/sky_trail/hops.py` gpu_pool_hop and `_holders_during`; `orion/sky_trail/resolve.py` _resolve_service and _resolve_link.

## Architecture touched

- orion/sky_trail only.

## Files changed

- `orion/sky_trail/hops.py`: card filter; the sum-past-the-wait line always prints.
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
PYTHONPATH=. pytest -q orion/sky_trail/tests orion/dig/tests/test_sky_cmd.py -> 52 passed
```

## Evals run

```text
No eval change. run_sky_dossier_eval.py runs on #4238's branch with 0 FAIL; this branch touches only wording and the holder filter.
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

## Review findings fixed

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
- Issues opened: #4239, #4277. Closed: none.

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/4240

🤖 Generated with [Claude Code](https://claude.com/claude-code)
