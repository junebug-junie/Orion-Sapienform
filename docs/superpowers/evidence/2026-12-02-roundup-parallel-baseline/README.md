# Round-up baseline before parallel rounds (#4134, #4141), and the first live rounds after

Saved 2026-12-02 ~09:20Z for issue #4142 (seat-wait before/after) and #4133 (parallel rounds verify-live), at Orion's
request (PR #4134 review round 2, Q1). The "before" gets harder to rebuild every hour, so it is written down here.

Deploy: orion-athena-hub started 2026-12-02 08:51:18Z with HUB_SESSION_ROUNDUP_MAX_CONCURRENT=3,
HUB_SESSION_ROUNDUP_ORION_TIMEOUT_SEC=4320, HUB_SESSION_ROUNDUP_PROMPT_MAX_CHARS=100000. durable-runs started
08:48:52Z (restart count 0), harness-governor 08:50:57Z, orion-mind 08:52:33Z, thought 08:55:43Z.

## 1. Seat wait for other agent-lane runs (durable_resource_events)

`python3 scripts/session_roundup_recon.py seats --days 8`, run 2026-12-02 09:46Z. runs = non-review durable runs on
llm.route.agent; p50/p90/max = minutes from run.accepted to first run.resource_granted; seat-h = GPU seat-hours
round-ups held. 2026-12-02 is a partial day (00:00-09:46Z) that straddles the deploy.

```text
day          runs  p50 min  p90 min  max min  roundup seat-h  leases
2026-11-25    143     37.4     83.5    120.3            3.36      24
2026-11-26    219     16.5     52.3    277.9            3.79      14
2026-11-27    149      5.2     22.4     67.8            0.28       3
2026-11-28    136      9.6     28.3     80.5             0.0       0
2026-11-29    154      6.0     26.6     71.1            0.81       3
2026-11-30    145      9.7     24.4     35.8            3.59      21
2026-12-01    165      5.3     19.8     36.4            12.2      48
2026-12-02     16      0.0      5.6      8.8            4.73      36
```

Note: #4142's body has 2026-12-01 as 107 runs / 8.00 seat-h. That copy was taken before the day ended; the row
above is the whole day.

## 2. GPU pool leases on the agent-class roles (gpu_pool_events), before the deploy

Per UTC day and role, 2026-11-25 00:00Z to 2026-12-02 08:51Z. grants = `granted` events; wait = waited_ms of
grants; held_h = sum of held_ms on `released`; roundup_held_h = the part whose holder names a session-roundup run.

```text
day        role        grants  p50 wait min  p90 wait min  held_h  roundup_held_h
2026-11-25 agent        2776   0.0  0.5  40.6  2.0
2026-11-25 agent-gpu2    875   0.0  0.6  60.0  1.0
2026-11-25 chat          298   0.0  0.0   1.4  -
2026-11-26 agent        2689   0.0  0.4  43.0  1.2
2026-11-26 agent-gpu2    960   0.0  0.6  64.5  2.4
2026-11-26 chat          259   0.0  0.0   1.5  -
2026-11-27 agent        1977   0.0  0.3  33.0  0.3
2026-11-27 agent-gpu2    791   0.0  0.3  50.0  -
2026-11-27 chat          404   0.0  0.0   5.8  -
2026-11-28 agent        1817   0.0  0.3  30.2  -
2026-11-28 agent-gpu2    509   0.0  0.0  43.6  -
2026-11-28 chat          804   0.0  0.0   5.3  -
2026-11-29 agent        2034   0.0  0.3  36.8  0.3
2026-11-29 agent-gpu2    716   0.0  0.4  55.5  0.5
2026-11-29 chat          813   0.0  0.0   5.4  -
2026-11-30 agent        2138   0.0  0.1  34.1  2.7
2026-11-30 agent-gpu2    791   0.0  0.0  58.4  0.9
2026-11-30 chat          954   0.0  0.0   7.3  -
2026-12-01 agent        2282   0.0  0.2  32.4  4.0
2026-12-01 agent-gpu2    759   0.0  0.0  47.5  5.0
2026-12-01 chat         1434   0.0  0.3  19.2  2.2
2026-12-02 agent         534   0.0  0.0   8.8  2.8   (00:00-08:51Z)
2026-12-02 agent-gpu2    151   0.0  0.0   9.0  1.4   (00:00-08:51Z)
2026-12-02 chat          251   0.0  0.0   2.8  0.1   (00:00-08:51Z)
```

The raw table is 55,070 rows (21 MB) for these roles and dates, too big for git. It will not stay in Postgres: an
earlier copy of this note said gpu_pool_events had no prune job, and that was wrong. orion-sql-writer deletes rows
older than `GPU_POOL_EVENTS_RETENTION_DAYS` (live value 30; `apply_gpu_pool_events_retention` in
`services/orion-sql-writer/app/grammar_truth.py`). On 2026-12-02 12:08Z the oldest row was 2026-11-02 12:00Z, so the
2026-11-25 rows go around 2026-12-25. (durable_resource_events, used in section 1, has no prune: oldest row 2026-09-14.)

So the range is exported here at one-hour grain, per role (468 rows, 26 KB, exported 2026-12-02 12:08Z):
`gpu_pool_hourly_2026-11-25_to_2026-12-02T0851Z.csv`. Columns: hour_utc, role, grants, p50/p90/max wait (min) of
grants, held_h and roundup_held_h (sum of held_ms on `released`), roundup_releases. Hourly percentiles cannot be
merged back into daily ones exactly; the daily table above was computed from the raw rows. Any later before/after
comparison for #4142 uses the hourly file (and the same hourly query on the "after" days), so both sides have the
same grain. The retention window is the sql-writer's setting; changing it is an operator decision (Juniper), and this
export means #4142 does not need it changed. Daily query:

```sql
SELECT to_char(date_trunc('day',generated_at),'YYYY-MM-DD') d, role, count(*) FILTER (WHERE event='granted'),
  percentile_cont(0.5) WITHIN GROUP (ORDER BY waited_ms) FILTER (WHERE event='granted') / 60000,
  percentile_cont(0.9) WITHIN GROUP (ORDER BY waited_ms) FILTER (WHERE event='granted') / 60000,
  sum(held_ms) FILTER (WHERE event='released') / 3600000,
  sum(held_ms) FILTER (WHERE event='released' AND holder LIKE '%session-roundup%') / 3600000
FROM gpu_pool_events WHERE generated_at >= '2026-11-25' AND generated_at < '2026-12-02 08:51Z'
  AND role IN ('agent','agent-gpu2','chat') GROUP BY 1,2 ORDER BY 1,2;
```

## 3. Packing before the deploy (orion_session_turn, 7 days to 2026-12-02 09:20Z)

Threads per round (distinct threads with an Orion turn per roundup_id):

```text
threads in round   rounds
1                  62
2                  20
3                   6
5                   4
```

Rounds per 15-minute bucket: no bucket had more than one round with an Orion answer (no `-r2` id before the
deploy).

Threads waiting at each bucket start (a proxy: threads with a session message in the 24 h before the bucket and
no Orion turn after it by the bucket start; it also counts gate waiver records and messages on threads Orion had
closed, so it over-counts):

```text
threads waiting   buckets (of 674)
0                 484
1                  30
2                  22
3                  21
4                  15
5+                102
```

## 4. First live rounds after the deploy (durable_resource_events, 08:50Z-09:20Z)

GPU seats each round-up run held (grant -> release):

```text
run                                lane    granted   released  secs  reason
session-roundup-20261202T0800      agent   08:51:44  08:51:46     2  listener_absent (Hub still starting)
session-roundup-20261202T0800-r2   chat    08:52:47  08:52:51     5  listener_absent
session-roundup-20261202T0745      agent   08:55:41  09:03:17   455  completed
session-roundup-20261202T0800      chat    09:04:58  09:14:29   571  completed
session-roundup-20261202T0800-r2   agent   09:14:30  (held at 09:20)
```

Up to 3 rounds were in flight (Hub log `in_flight=3`), but at no moment did two round-ups hold a GPU seat at once:
the other agent-class seats were held by other work (agent-gpu2 and chat by run 1b4c758565e6 from 08:54/09:05,
pr-field-note-4134 on agent 09:03-09:10), so the extra rounds waited in the pool queue (positions 1 and 2 at 09:03).

Metacog side calls (#4131): orion-mind logged `mind_llm_surface_instability_metacog_skipped
reason=background_metacog_off` for all three round-up mind runs after the deploy (T0745, T0800, T0800-r2), and no
metacog trigger for a round-up session.

## 5. Reading the before/after: which number, which store, who reads it (Orion, PR #4205 r2 Q3-Q5)

Added 2026-12-02 by an unattended keep-up run. The SQL below was NOT run live in that run (its database reads were
refused), so it is UNVERIFIED until someone runs it once and pastes the output under it.

**The one number for #4142** (do other agent-lane runs wait longer?): the daily **p90 seat wait** of section 1 —
minutes from `run.accepted` to the first `run.resource_granted`, for non-review durable runs on `llm.route.agent`.
Source: `durable_resource_events`, via `python3 scripts/session_roundup_recon.py seats --days 7`. Baseline, the five
most recent full days before the deploy (2026-11-27..12-01): 19.8-28.3 min (11-25 and 11-26 ran 52-84 min). A 7-day "after"
median p90 above 28.3 min is a regression worth acting on (lower `HUB_SESSION_ROUNDUP_MAX_CONCURRENT`). Who reads
it: the session that closes #4142 (Postgres as `postgres`). Orion cannot read `durable_resource_events` until the
grant in #4171 lands (waits on Juniper). The section 2 pool waits cannot show this harm: the waiting happens in
durable-runs admission before a pool request exists, so the pool's own p50 wait is 0.0 min almost every hour.

**Round-up seat safety, readable by `orion_readonly`** (the drain's acceptance check for #4141/#4133, from
`gpu_pool_events` only). Two invariants; both must hold over the 7 days after the deploy:

1. At no moment do more round-up leases hold a seat than `HUB_SESSION_ROUNDUP_MAX_CONCURRENT` (3).
2. No round-up lease is held more than 5 min past its round's deadline (bucket + `HUB_SESSION_ROUNDUP_RUN_DEADLINE_SEC`,
   live 18000 s = 5 h; change the SQL's `5 hours` if that value changes). durable-runs clips every turn to that
   deadline, then cancels the harness and releases the hold, which takes seconds (hence the 5 min slack). Hub's drain
   only starts 30 min after the deadline, so a lease held well past it means the run did not end on its own and the
   drain is the only thing still counting that seat.

```sql
SET TIME ZONE 'UTC';
WITH g AS (
  SELECT lease_id, max(holder) AS holder,
         min(generated_at) FILTER (WHERE event = 'granted') AS t0,
         -- A hold that ends on a cancel emits only `cancelled`, never `released` (services/orion-gpu-pool/app/runtime.py).
         min(generated_at) FILTER (WHERE event IN ('released','cancelled','aborted','expired','dead_lettered')) AS t1
  FROM gpu_pool_events
  WHERE holder LIKE '%session-roundup-%' AND generated_at >= now() - interval '7 days'
  GROUP BY lease_id HAVING min(generated_at) FILTER (WHERE event = 'granted') IS NOT NULL),
e AS (SELECT t0 AS t, 1 AS d FROM g UNION ALL SELECT coalesce(t1, now()), -1 FROM g)
SELECT (SELECT max(n) FROM (SELECT sum(d) OVER (ORDER BY t, d) AS n FROM e) x) AS max_concurrent_leases,
       (SELECT count(*) FROM g
         WHERE coalesce(t1, now()) > (to_timestamp(substring(holder from 'session-roundup-(\d{8}T\d{4})'),
                                                   'YYYYMMDD"T"HH24MI')::timestamp AT TIME ZONE 'UTC')
                                     + interval '5 hours 5 minutes')
         AS leases_past_deadline;
```

Expected: `max_concurrent_leases` <= 3 and `leases_past_deadline` = 0. If the first is above 3, group by holder
before calling it a breach (a run can hold more than one lease). The drain branch itself (cancel failed, seat
counted until the run ends) runs only on an overdue round; there were 0 `orion_run_overdue` rounds in the 96 h to
2026-12-02. If none happens in the 7 days, invariant 2 still closes the seat-safety part of #4133: it is the harm the
drain exists to prevent, and it is read from a store Orion can read. The drain branch stays proven by unit tests
only (`services/orion-hub/tests/test_session_roundup_loop.py`), and live UNVERIFIED until a natural overdue round.

**Priority mix (#4265).** `gpu_pool_events.priority` exists; the hourly CSV above does not split by it. PR #4265
moves hold-work from `system` to `background` in this same table. Until a per-priority export is added (issue
#4292, due before the 2026-11-25 rows prune around 2026-12-25), compare before/after with this query, split by priority, and write down #4265's deploy
time next to #4141's:

```sql
SET TIME ZONE 'UTC';
SELECT date_trunc('hour', generated_at) AS hour_utc, role, priority, count(*) FILTER (WHERE event = 'granted') AS grants,
  round((percentile_cont(0.9) WITHIN GROUP (ORDER BY waited_ms) FILTER (WHERE event = 'granted') / 60000)::numeric, 2)
    AS p90_wait_min,
  round((sum(held_ms) FILTER (WHERE event = 'released') / 3600000)::numeric, 3) AS held_h
FROM gpu_pool_events
WHERE generated_at >= '2026-11-25T00:00Z' AND role IN ('agent','agent-gpu2','chat')
GROUP BY 1, 2, 3 ORDER BY 1, 2, 3;
```

`held_h` here, and in section 2 and the CSV, sums `held_ms` on `released` only, so holds that ended on a cancel are
left out. Both sides of #4142 use the same rule, so the comparison stays fair; do not mix in a query that counts them.

Deploy times to pin: #4141 round-up changes, Hub started 2026-12-02 08:51:18Z (section header). #4265: not merged
when this was written; add its durable-runs / gpu-pool start time here when it deploys.
