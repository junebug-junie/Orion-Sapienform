# Feeling arc closeout: quiet-day marker, missing readings, domain-weight sweep

Issue #5646, leftover from Feeling Patch 1. Issue #5625 stays open: this change does not settle the hand-set numbers.

## Arsonist summary

A quiet Feeling day whose daily rollup write fails currently looks like a dead loop. This change writes one marker a local day into `temporal_self_event` when that write fails, and `GET /feeling/state` reads it. A missing valence or activation in the now says `no reading`. The domain-weight sweep is read-only. Live Feeling math stays as it is while the Understanding holdback and Noticing checks collect.

## Current architecture

`feeling_daily_rollup` is the Postgres record of a quiet day. If only that write fails, logs and `/health` know, and a day with `feeling_transition` rows still shows the loop ran. A quiet day has no such row. `orion/temporal_self/now.py` prints `unknown` when a transition has no valence or activation. `scripts/analysis/replay_feeling.py --sensitivity` already sweeps region bands, news thresholds, and signed-item gains. Domain weights have no sweep.

## Missing questions

None. Issue #5646 named the marker, the reading rule, and the reader. Issue #5625 asked for a source, a fit against something outside Feeling, or removal. A sweep is not that fit.

## Proposed schema / API changes

- New `TemporalSourceKind` `feeling_rollup_lane_failed`. `event_id` = `feeling_rollup_lane_failed:<day_id>`. One row a local day, `ON CONFLICT DO NOTHING`. Payload: `day_id`, `error_class`, `first_failed_at`.
- Kept out of every now (`SHADOW_NOW_EXCLUDED_KINDS`), Prime catch-up, the explorers, and Understanding. Feeling already uses its two now seats.
- `GET /feeling/state` adds `rollup_lane_failed`: today's marker payload, or null. `rollup_lane_failed_unread` is true when that read failed.
- Now labels: missing valence or activation print `no reading`. The stored summary uses the same word. Rows stored before deploy keep the old word.
- `replay_feeling.py --sensitivity` also prints domain-weight sensitivity. Live `VALENCE_WEIGHTS` and `ACTIVATION_WEIGHTS` are restored after the sweep.

`orion_scope.temporal_self_event` already exposes every `source_kind`. No view change. No new grant.

Deploy: the marker is kept out of every now and out of catch-up by `orion-durable-runs` itself. An older `orion-explorer` still queries `temporal_self_event` with a skip list that does not name the new kind, so deploy `orion-explorer` before `orion-durable-runs` writes the first marker. The pull already starts `orion-explorer` before `orion-durable-runs` (`start_before` in `scripts/service_rebuild_paths.yaml`).

## Files likely to touch

The new-kind lists in the noticing spec, plus `feeling_store.py`, `temporal_self_graph.py`, `GET /feeling/state`, the rollup migration header, `now.py`, and `replay_feeling.py`.

## Non-goals

- Changing live Feeling constants, mobilization gains, or region bands.
- Closing issue #5625 or issue #5637.
- Putting the marker in Orion's now, catch-up, explorers, or Understanding.
- Disturbing the live Understanding holdback or Noticing checks.

## Acceptance checks

- A failed rollup write on a local day leaves one `feeling_rollup_lane_failed:<day_id>` row. A later failed tick the same day does not write a second.
- A successful rollup write writes no marker.
- `GET /feeling/state` returns today's marker or null. A failed marker read sets `rollup_lane_failed_unread`.
- A transition with no valence or activation reads `no reading` in the now and in a newly stored label, never `unknown`.
- Domain-weight sweep moves valence when a family's valence weight is 0, and restores the live weights.
- Live Feeling constants are unchanged.
