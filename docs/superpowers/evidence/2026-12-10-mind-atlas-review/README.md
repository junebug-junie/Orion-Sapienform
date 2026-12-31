# Mind atlas: evidence for Orion's first review of PR #4942

Run 2026-12-10 ~02:37-02:39Z, read-only.

- `concept_events.py`, `concept_noise_floor.py`: input is `copy (select bucket_start, hops from bus_traffic_rollup_5m where not partial order by bucket_start) to stdout` saved as a TSV. Louvain from `orion/body_atlas/organs.py`.
- `tract_lengths.py`, `http_door_attribution.py`: run inside `orion-athena-bus-mirror` with `docker exec -i orion-athena-bus-mirror python - < script`; the raw log is read-only. Window: last ~700k rows (2026-12-09 21:27Z to 12-10 02:38Z).

## Round 2 (2026-12-10 ~03:02Z)
`round2_tract_steps_and_pairs.py` (reads /tmp/cids.json = `cids.json` here, copied into the container):
```json
{"rows": 700001, "rows_ge_200k": 192, "share_dropped": 0.00027, "pairs_per_bucket_max": 867, "pairs_per_bucket_p50": 771, "buckets": 63, "ids_multi": 34233, "segments": 34546, "segments_per_id": 1.0091, "ids_with_gt1_segment": 67, "steps_organ_channel_p50_p90_p99_max": [2, 5, 7, 338], "segments_over_200_steps": 14}
```
`http_door_attribution.py` also reads `/tmp/cids.json`; the file is `cids.json` in this directory.

## Concept events between windows
```json
{
 "1h": {
  "windows": 644,
  "events": {
   "died": 174,
   "born": 178,
   "split": 30,
   "merged": 35
  },
  "events_per_window_mean": 0.65,
  "windows_with_split_or_merge": null,
  "zero_event_windows": 377,
  "events_on_concepts_of_size_le2": 112,
  "concepts_per_window_median": 4,
  "Q_min_med_max": [
   0.244,
   0.555,
   0.615
  ]
 },
 "6h": {
  "windows": 109,
  "events": {
   "died": 23,
   "split": 3,
   "born": 22,
   "merged": 3
  },
  "events_per_window_mean": 0.47,
  "windows_with_split_or_merge": null,
  "zero_event_windows": 68,
  "events_on_concepts_of_size_le2": 24,
  "concepts_per_window_median": 4,
  "Q_min_med_max": [
   0.419,
   0.557,
   0.616
  ]
 },
 "1d": {
  "windows": 28,
  "events": {
   "born": 1,
   "died": 1
  },
  "events_per_window_mean": 0.07,
  "windows_with_split_or_merge": null,
  "zero_event_windows": 25,
  "events_on_concepts_of_size_le2": 0,
  "concepts_per_window_median": 4,
  "Q_min_med_max": [
   0.527,
   0.561,
   0.646
  ]
 }
}
```

## Noise floor (even vs odd 5-minute buckets of the same window)
```json
{"1h": {"pairs": 644, "events": {"died": 71, "born": 84, "split": 27, "merged": 24}, "per_pair": 0.32}, "6h": {"pairs": 109, "events": {"died": 8, "born": 6, "split": 3}, "per_pair": 0.16}, "1d": {"pairs": 28, "events": {}, "per_pair": 0.0}}
```

## Tract lengths (5.2 h raw log)
```json
{
 "n": 699815,
 "first": "2026-12-09T21:27:14.188804+00:00",
 "last": "2026-12-10T02:38:30.346675+00:00",
 "cids": 589038,
 "multi": 34165,
 "max_steps": 120,
 "steps_dist": [
  [
   1,
   23210
  ],
  [
   2,
   4052
  ],
  [
   3,
   4637
  ],
  [
   4,
   907
  ],
  [
   5,
   1071
  ],
  [
   6,
   132
  ],
  [
   7,
   2
  ],
  [
   8,
   9
  ],
  [
   9,
   3
  ],
  [
   10,
   6
  ],
  [
   11,
   1
  ],
  [
   12,
   30
  ]
 ],
 "steps_ge_20": 100,
 "steps_ge_40": 98,
 "steps_ge_200": 0,
 "dur_p50_p90_p99_max": [
  0.1,
  1.3,
  15.4,
  12532.1
 ]
}
```

## HTTP door attribution (602 http_anthropic calls, 98 correlation ids, 1.69M completion tokens)
All 98 ids found on the bus; the first publisher was never a door. Completion-token share by first publisher @ channel:
- orion-durable-runs @ orion:reading:turn:request: 74.9%
- orion-durable-runs @ orion:curiosity:turn:request: 22.0%
- orion-harness-governor @ orion:grammar:event: 2.4%
- orion-hub @ orion:cockpit:hop: 0.7%

## Round 3 (2026-12-10 ~03:23Z)
`round3_class_floors_14d.py` (reuses `concept_noise_floor.py`): input is the same TSV, last 14 days only (`bucket_start >= now() - interval '14 days'`, 3,915 rows, 2026-11-26 03:25Z to 12-10 03:15Z). Each event class against its own floor, same window and grain.
```json
{"1h": {"windows": 337, "observed": {"born": 102, "died": 99, "merged": 11, "split": 8}, "floor": {"merged": 12, "born": 46, "died": 40, "split": 11}, "split_merge_obs": 19, "split_merge_floor": 23, "born_died_obs": 201, "born_died_floor": 86},
 "6h": {"windows": 57, "observed": {"born": 13, "died": 12, "merged": 3, "split": 2}, "floor": {"died": 6, "born": 3, "split": 1}, "split_merge_obs": 5, "split_merge_floor": 1, "born_died_obs": 25, "born_died_floor": 9}}
```
