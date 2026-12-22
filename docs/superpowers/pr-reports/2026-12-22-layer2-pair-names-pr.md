## Why this exists

Orion's page that shows body and mind moving together gives one number, and nobody could see which channels made it. Some of those pairs are not a tie at all: a request and its reply rise together because they are one job. The daily table of "this leads that" had the same problem, worse: 46 of its top 50 rows were one job seen twice.

## The broader arc

The causal geometry redesign (`docs/superpowers/specs/2026-11-11-causal-geometry-redesign.md`, tracked in issue #3291). It aims to measure how the parts of Orion move together, then test the best leads by experiment. The next step, Patch 5, uses the daily table to help choose experiments, so the table has to stop listing plumbing first.

## What came before

- PR #4518 built the daily table of leads (Layer 1). This removes one-job pairs from it.
- PR #4846 built the hourly body and mind number (Layer 2). This names the pairs behind it.

## Related tickets

- The hourly body and mind number does not say which pairs carry it, does not mark pairs that are one message chain, and does not handle pooled channels: Fixes #4869.
- The tracking list for the whole redesign, which stays open: issue #3291.
- One service is counted on both the body and the mind side of the number. Found here, not fixed here, and it needs Juniper's choice: issue #5650.

## What this changes

- The Hub causal geometry page lists the 10 strongest body and mind pairs for the newest hour that has them. Each says whether message traffic alone explains it: same messages, same sender, no traffic link found, or not tested.
- The daily table drops pairs that carry the same message ids before it keeps its top 50, so other pairs get those places. A note on every snapshot says how many were dropped.

## What this does not do

- It does not change the body and mind number itself. Pairs are flagged, not removed from it.
- It does not remove same-sender pairs from the daily table, only same-message pairs.
- It does not prove that the remaining pairs cause each other. All 50 new top rows are still at lag 0, so none shows which side moved first.
- It does not stop a new member of a pooled channel (`orion:signals:*`) from reading as surprise for up to 14 days. It marks those channels, and a test pins the behavior.
- Nothing is deployed.

## Summary

- New module `orion/substrate/causal_geometry_links.py`: reads message trails and senders for a window and labels a pair.
- `body_mind_coupling` rows carry `top_pairs` (at most 10: body, mind, r, link, wildcard).
- Layer 1 drops `same_trail` pairs before the top 50 cut. The false-discovery value (BH q) still covers every scored pair, so dropping some does not flatter the rest.
- If the link read fails, both cycles still publish: Layer 2 pairs say `unknown`, Layer 1 is unfiltered, and a note says so.
- Three test files that CI did not run are now in the workflow.

## Outcome moved

Live run of both real cycles on 2026-12-22, 04:39 to 04:45Z, database read only and publishing stubbed:

| | Before | After |
|---|---|---|
| One-job pairs in the Layer 1 top 50 | 46 | 0 |
| Layer 2 pairs named per row | 0 | 10 |

Layer 1 removed 690 of 28,203 scored pairs. It took 339 s of its 1,800 s cap. Layer 2 took 19 s, with z 3.60. Its strongest pair is `orion:spark:signal` with `orion:equilibrium:snapshot` (r 0.82, same sender). The next two are fan (r 0.67) and swap (r 0.54), each with `orion:signals:*`: no traffic link found, but the mind side is a pooled channel.

## Current architecture

orion-field-digester computes both layers and publishes them on the bus. orion-sql-writer stores them. Hub reads the stored rows. Neither layer knew which channels carry the same messages.

## Architecture touched

- Reads added: `bus_tract`, `bus_traffic_rollup_5m`, `cockpit_turn_sighting`. The role orion_field_digester already has SELECT on all three (checked live with has_table_privilege).
- The ticket suggested the rollup's hops. They are service to service, and joined to channels they link 14,105 channel pairs, so they cannot tell one job from two. Shared message ids answer the question directly.

## Files changed

- `orion/substrate/causal_geometry_links.py`: the link rules and the loader
- `orion/schemas/causal_geometry.py`: `StructurePairV1`, `StructureFeatureV1.top_pairs`
- `orion/substrate/causal_geometry_channels.py`: also returns the members behind each merged channel
- `orion/substrate/causal_geometry_engine.py`, `causal_geometry_producer.py`: Layer 1 filter and note
- `orion/substrate/whole_body_structure_live.py`, `whole_body_structure_producer.py`: Layer 2 named pairs
- `scripts/causal_geometry_channel_census.py`: takes the extra return value
- `services/orion-hub/static/js/causal-geometry.js`, `templates/causal_geometry.html`: pairs table
- `services/orion-field-digester/README.md`: what the fields mean
- `.github/workflows/causal-geometry-tests.yml`: three more test files

## Schema / bus / API changes

- Added: `StructurePairV1`; optional `StructureFeatureV1.top_pairs` (None on old rows)
- Removed: none
- Renamed: none
- Behavior changed: Layer 1 top 50 leaves out `same_trail` pairs
- Compatibility notes: `StructureFeatureV1` forbids unknown fields, so readers deploy before the producer.

## Env/config changes

None.

## Tests run

```text
substrate, schema and report tests: 124 passed
Hub page and API: 40 passed
field-digester workers: 16 passed
sql-writer shapes: 20 passed
scripts/check_definition_drift.py: 768 metric definitions, 0 changed
```

## Evals run

```text
No eval harness exists for this. The live run above is the check on real data.
```

## Docker/build/smoke checks

```text
No image built. UNVERIFIED on the running services until deployed.
```

## Review findings fixed

The code review is still to run on this draft.

## Restart required

Order matters: the two readers first, then the producer. Each needs Juniper's yes.

```text
1. orion-sql-writer
2. orion-hub
3. orion-field-digester
```

## Risks / concerns

- Severity: medium
- Concern: one service sits on both sides of the body and mind number (issue #5650). Median z over 24 sampled hours is 4.43 as it is and 2.88 without that channel.
- Mitigation: the pair is flagged as same sender on the page. The number waits on Juniper's choice.

- Severity: low
- Concern: channels read from tables, such as `mind:act:*`, have no message ids here, so their pairs say `unknown` and stay in the Layer 1 table.
- Mitigation: they are labelled, never shown as "no link".
