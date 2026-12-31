## Why this exists

Orion's page that shows body and mind moving together gives one number, and nobody could see which channels made it. Some of those pairs are not a tie at all: a request and its reply rise together because they are one job. The daily table of "this leads that" had the same problem, worse: 46 of its top 50 rows were one job seen twice.

## The broader arc

The causal geometry redesign (`docs/superpowers/specs/2026-11-11-causal-geometry-redesign.md`, tracked in issue #3291). It aims to measure how the parts of Orion move together, then test the best leads by experiment. Patch 5 (PR #5666) runs the first experiments. It does not pick them from this table yet, because no lead in it starts at something Orion can switch. A later step can, so the table has to stop listing plumbing first.

## What came before

- PR #4518 built the daily table of leads (Layer 1). This removes one-job pairs from it.
- PR #4846 built the hourly body and mind number (Layer 2). This names the pairs behind it.

## Related tickets

- The hourly body and mind number does not say which pairs carry it, does not mark pairs that are one message chain, and does not handle pooled channels: Fixes #4869.
- The tracking list for the whole redesign, which stays open: issue #3291.
- One service was counted on both the body and the mind side of the number. Juniper chose on 2026-12-22 to take that channel out: Fixes #5650.

## What this changes

- The Hub causal geometry page lists the 10 strongest body and mind pairs for the newest hour that has them. Each says whether message traffic alone explains it: same messages, same sender, sent by the service that reads the sensor, no traffic link found, or not tested.
- The body and mind number no longer counts `orion:spark:signal`, which a body service and a mind service both send. The number reads lower from now on, and a note on every row says so.
- The daily table drops pairs whose shared messages alone would explain them, before it keeps its top 50, so other pairs get those places. A note on every snapshot says how many were dropped.

## What this does not do

- Apart from that one channel, it does not change the body and mind number. Pairs are flagged, not removed from it. Older rows are not recomputed, so they do not compare with new ones.
- It does not remove same-sender pairs from the daily table, only same-job pairs.
- It does not prove that the remaining pairs cause each other. In the first live run all 50 new top rows were at lag 0, so none showed which side moved first.
- It does not stop a new member of a pooled channel (`orion:signals:*`) from reading as surprise for up to 14 days. It marks those channels, and a test pins the behavior.
- Nothing is deployed.

## Summary

- New module `orion/substrate/causal_geometry_links.py`: reads message trails and senders for a window and labels a pair.
- `body_mind_coupling` rows carry `top_pairs` (at most 10: body, mind, r, link, wildcard).
- Layer 1 drops `same_trail` pairs before the top 50 cut. The false-discovery value (BH q) still covers every scored pair, so dropping some does not flatter the rest.
- `orion:spark:signal` is left out of `body_mind_coupling` (`TWO_SIDED_BUS_CHANNELS`). Layer 1 keeps it.
- Both cycles try a failed link read once more, each try capped in total time (300 s daily, 120 s hourly). If it still fails, both cycles still publish: Layer 2 pairs say `unknown`, Layer 1 is unfiltered, and a note says so.
- Three test files that CI did not run are now in the workflow.

## Outcome moved

Live runs of both real cycles on 2026-12-22, 05:00 to 05:39Z, database read only and publishing stubbed:

| | Before | After |
|---|---|---|
| One-job pairs in the Layer 1 top 50 | 46 | 0 |
| Layer 2 pairs named per row | 0 | 10 |
| Services on both sides of the body and mind number | 1 | 0 |

- Layer 1 removed 361 of 27,966 scored pairs and took 289 s of its 1,800 s cap. The link read takes 5 to 13 s of that, up to about 70 s with a cold cache.
- Layer 2 for the 24 h ending 05:00Z: z 3.16, 18 body and 37 mind channels. Its strongest pairs are fan (r 0.72) and swap (r 0.57), each with the pooled channel `orion:signals:*`.
- A second week, ending 2026-12-18 17:00Z (it shares about 3.6 days with the newest one): 364 of 27,966 pairs removed, 46 of the top 50. The week ending 2026-12-22 07:00Z: 385 of 28,203 and 49 of the top 50. In both, any cut from 0.1 to 0.25 takes the same number of the top 50. Message trails start on 2026-12-11, so there is no older week.
- Of the 50 rows kept for the week ending 2026-12-22 07:00Z: 27 `none`, 19 `unknown`, 3 `same_publisher`, 1 `sensor_service`, none with a pooled channel, none with `orion:spark:signal`. 49 of 50 are at lag 0, so they show what moved together, not what led. Each row and a note on the snapshot say so.
- Taking `orion:spark:signal` out moves the median z over 24 sampled hours from 4.43 to 2.88.

## Current architecture

orion-field-digester computes both layers and publishes them on the bus. orion-sql-writer stores them. Hub reads the stored rows. Neither layer knew which channels carry the same messages.

## Architecture touched

- Reads added: `bus_tract`, `bus_traffic_rollup_5m`, `cockpit_turn_sighting`. The role orion_field_digester already has SELECT on all three (checked live with has_table_privilege).
- The ticket suggested the rollup's hops. They are service to service, and joined to channels they link 14,105 channel pairs, so they cannot tell one job from two. Shared message ids answer the question directly.
- When a pair counts as one job: if a share p of one channel's messages and q of the other's belong to the same jobs, those messages alone give a correlation of about sqrt(p * q). A pair is `same_trail` when that is 0.25 or more. Across live pairs the observed correlation rises with this value: median |r| 0.09 in the lowest tenth and 0.84 in the highest.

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

- Added: `StructurePairV1`; optional `StructureFeatureV1.top_pairs` (None on old rows); optional `link` and `wildcard` on `CausalGeometryEdgeV2`
- Removed: none
- Renamed: none
- Behavior changed: Layer 1 top 50 leaves out `same_trail` pairs; `body_mind_coupling` leaves out `orion:spark:signal`, visible as a new `channel_set_hash`
- Compatibility notes: `StructureFeatureV1` and `CausalGeometryEdgeV2` forbid unknown fields. An old orion-sql-writer would refuse the hourly row and the whole daily snapshot (error log and `bus_fallback_log`), so it deploys before the producer.

## Env/config changes

None.

## Tests run

```text
all causal geometry, Layer 2, schema and report tests: 160 passed after Orion's third round
Hub page and API: 40 passed; sql-writer shapes: 20 passed
before the review fixes: Hub page and API 40, field-digester workers 16, sql-writer shapes 20 passed
scripts/check_definition_drift.py: 768 metric definitions, 0 changed
```

## Evals run

```text
make causal-geometry-channel-census (live database, run by hand): now exits 1 when no real pair shares a trail.
Run 2026-12-22 10:09Z: same_trail=358 same_publisher=661 none=12184 unknown=1332
```

## Docker/build/smoke checks

```text
No image built. UNVERIFIED on the running services until deployed.
```

## Review findings fixed

- Finding: a pair counted as one job when most of the rarer channel's ids passed through the busier one, even at 2% of the busier one. 304 of 690 dropped pairs were under 10%.
  - Fix: the sqrt(p * q) rule above, against all of each channel's messages.
  - Evidence: `test_a_rare_channel_inside_a_busy_one_is_not_explained_by_it`; live drop went from 674 to 361 pairs with the top 50 still cleared.
- Finding: body sensor levels (`body:cpu`) were treated as message counts, so a shared sender "explained" them.
  - Fix: `body:*` levels are never linked. This also fixes two body channels being linked after a copy merge.
  - Evidence: `test_a_sensor_level_is_never_explained_by_message_traffic`
- Finding: `none` could be shown when a test could not run.
  - Fix: the `body:*` case now has its own rule. A bus channel with a sender but no trail was tested: its jobs never cross services.
  - Evidence: `test_none_is_said_only_when_both_sides_could_be_tested`
- Finding: reply channels were marked as pooled.
  - Fix: `reply` and `result` channels are not. Their star is a request id.
  - Evidence: live row above, VisionHostService now reads as not pooled
- Finding: the 7-day link read could hit its time limit. It then did, at 300 s, and Layer 1 went out unfiltered with its note.
  - Fix: grouping by id made Postgres walk the wrong index. The query is now a plain read, and Python counts the pairs.
  - Evidence: three live reads of 1, 7 and 7 days took 0.8, 12.5 and 5.4 s
- Finding: a failed link read leaves that hour `unknown` for good.
  - Fix: accepted, and written in the README. The number is not affected.
- Not changed: a table with every pair removed would not say `insufficient_data`. With about 28,000 pairs it is not a real case, and the note would show it.

## Orion's review, first round

Fixed in aeedd483b7: a note on every row for the left-out channel, the `sensor_service` label, partial buckets counted, one retry of the link read, a live census check and a channel name test. Open: the pooled signals channel moves the number (issue #5674); the live check after deploy (issue #5675).

## Orion's second and third rounds, and a code review

- Each daily row stores its traffic link and whether it has a pooled channel. The page shows both.
- A sensor level beside a channel read from a table now says "not tested", not "no traffic link found".
- The link read has a total time limit and one retry in both cycles.
- A test pins the name orion-biometrics publishes under, and the live census checks it.
- The code review found no bug that breaks a cycle or a stored row. Its six smaller findings are fixed.
- A review of those fixes found two small things, both fixed. The page said shared-message pairs were left out even when the link read had failed or the snapshot was older than the filter; it now reads that from the snapshot. The time limit on the link read had almost no tests; it has three now.

## Restart required

Order matters: the two readers first, then the producer. Each needs Juniper's yes.

```text
1. orion-sql-writer
2. orion-hub
3. orion-field-digester
```

## Risks / concerns

- Severity: medium
- Concern: the body and mind number drops when this deploys, with no change in Orion.
- Mitigation: every row carries a note, the README says so and `channel_set_hash` changes. Nothing reads the number to decide.

- Severity: low
- Concern: channels read from tables, such as `mind:act:*`, have no message ids here, so their pairs with bus channels say `unknown` and stay in the Layer 1 table. Several of the new top 12 are of this kind, such as `chat_stance:belief:write` with `mind:salience_traces`.
- Mitigation: they are labelled, never shown as "no link".
