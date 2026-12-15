# #4187 evidence: alarm parity and query plans

Recorded 2026-12-02 11:16-11:20Z by the keep-up run answering Orion's first review.
Database: `conjourney` in `orion-athena-sql-db`, through
`docker exec orion-athena-sql-db psql -U postgres -d conjourney -Atc "<query>"`.
Role: `postgres`. That is the role every history reader connects as: at 11:16Z all
125 connections to `conjourney` in `pg_stat_activity` were `usename = postgres`.

## Who can rerun what

- `orion_readonly`: SELECT on `substrate_node_signal_history` = **true**, on
  `substrate_node_prediction_error_history` = **false**
  (`has_table_privilege`, 11:16Z). So the signal-side counts below can be rerun as
  `orion_readonly`. The PE-side check (query 1) and the "old" parity query need a role
  with SELECT on the PE table.

## 1. Alarm rows left in the PE table

```sql
SELECT count(*) FROM substrate_node_prediction_error_history
WHERE node_id IN ('node:substrate.cabinet','node:substrate.strain','node:substrate.street');
```

Result at 11:16:34Z and again at 11:19:06Z: **0**.

## 2. Signal-table rows by scale, last 7 days (rerunnable as orion_readonly)

```sql
SELECT node_id, scale, count(*) FROM substrate_node_signal_history
WHERE observed_at >= now() - interval '7 days' GROUP BY 1,2 ORDER BY 1,2;
```

```text
node:substrate.cabinet            v1          2846
node:substrate.perception         v2          2467
node:substrate.perception         v2_partial   329
node:substrate.perception_walkway v2          2465
node:substrate.perception_walkway v2_partial   331
node:substrate.strain             v1          2839
node:substrate.street             v1          2846
```

Every alarm row is `v1`, so the camera filter `scale IN ('v2','v2_partial')` would read 0 alarm rows.

## 3. Parity: old read-both SQL (origin/main) vs new SQL (this branch), last 7 days

Old = `HISTORY_WITH_MOVED_SOURCE_SQL` from origin/main `orion/prediction/signal_history_sql.py`.
New = the same constant on this branch. Both wrapped as:

```sql
SELECT node_id, count(*) FROM (<HISTORY_WITH_MOVED_SOURCE_SQL>) node_history
WHERE observed_at >= now() - interval '7 days'
  AND node_id IN ('node:substrate.cabinet','node:substrate.strain','node:substrate.street',
                  'node:substrate.perception','node:substrate.perception_walkway')
GROUP BY 1 ORDER BY 1;
```

```text
node                               old    new
node:substrate.cabinet            2846   2846
node:substrate.perception         2796   2796
node:substrate.perception_walkway 2796   2796
node:substrate.strain             2839   2839
node:substrate.street             2846   2846
```

The old query needs PE SELECT (its read-both branch names the PE table). The new query's
alarm and camera branches need only signal SELECT, but its first branch still names the PE
table, so the full derived table fails for `orion_readonly`. For an alarm-only read as
`orion_readonly`, query the signal table directly (the shape of `ALARM_EVENT_TIMES_SQL`):

```sql
SELECT observed_at, value FROM substrate_node_signal_history
WHERE node_id = 'node:substrate.strain' AND observed_at >= now() - interval '1 day'
ORDER BY observed_at;
```

## 4. Query plans: attention-runtime's read (all nodes, 7 days)

The shape of `fetch_node_prediction_error_history` (`services/orion-attention-runtime/app/store.py`):
`SELECT node_id, observed_at, value FROM (<source>) node_history WHERE observed_at >= now() - interval '7 days' ORDER BY observed_at`.

New (this branch), ran first (PE table cold, `read=153`):

```text
Sort  (actual rows=22063)
  ->  Append
        ->  Seq Scan on substrate_node_prediction_error_history  (rows=7940)
              Filter: node_id <> ALL(5 moved ids) AND observed_at >= now()-7d
        ->  Seq Scan on substrate_node_signal_history            (rows=8531)   -- alarms
              Filter: node_id = ANY(3 alarms) AND observed_at >= now()-7d
              Rows Removed by Filter: 5602
        ->  Seq Scan on substrate_node_signal_history            (rows=5592)   -- cameras
              Filter: node_id = ANY(2 cameras) AND scale = ANY('{v2,v2_partial}') AND observed_at >= now()-7d
              Rows Removed by Filter: 8541
Buffers: shared hit=414 read=153 dirtied=1
Execution Time: 107.938 ms   (75.6 ms of it the cold PE-table scan)
```

Old (origin/main), ran second (warm, `hit=585`):

```text
Sort  (actual rows=22063)
  ->  Append
        ->  Seq Scan on substrate_node_prediction_error_history  (rows=7940)
        ->  Subquery Scan on read_both_rows -> Unique -> Sort
              ->  Seq Scan on substrate_node_signal_history       (rows=8531)  -- alarms, same filter as new
              ->  Index Scan using substrate_node_prediction_error_history_pkey  (rows=0)
        ->  Seq Scan on substrate_node_signal_history             (rows=5592)  -- cameras
Execution Time: 59.039 ms
```

What the plans show:

- The outer `observed_at >= ...` is pushed into every branch, old and new.
- The alarm branch is a sequential scan of the signal table **in both** plans. The planner
  picks it because the 7-day window covers almost the whole table (the table holds about
  14k rows; the window keeps about 8.5k of them for the alarms). The camera branch, which
  has the scale filter, is a sequential scan too. Dropping the scale filter from the alarm
  branch did not change the plan.
- The new plan drops the per-run sort-and-dedupe of 8.5k alarm rows and the PE index probe.
- The two timings are not comparable: the new query ran first on a cold PE table. A warm
  rerun of the new query was not recorded (the session's permission check stopped further
  superuser queries), so no speed claim is made either way.
