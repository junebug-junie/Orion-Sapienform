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
- Issues opened: #4239. Closed: none.

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/4240

🤖 Generated with [Claude Code](https://claude.com/claude-code)
