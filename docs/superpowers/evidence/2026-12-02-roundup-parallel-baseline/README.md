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

**Held hours by how the hold ended (Orion, PR #4205 r3 Q3).** This table shows the seat-hours that the
released-only rule leaves out. `held_h` above, `roundup_held_h`, and the CSV sum `held_ms` on `released` only. Both
sides of #4142 keep that rule, so the comparison stays like for like, but it drops the holds that ended another
way. Here they are beside it, for the same window (2026-11-25 00:00Z to
2026-12-02 08:51Z, roles agent, agent-gpu2, chat). Each hold is one grant to the next end event on its lease, timed
from the event timestamps (`cancelled` carries no `held_ms`):

```text
holder      ended by    holds   held_h
round-up    released      137    26.76
round-up    expired         6     1.38
round-up    aborted         1     0.17
round-up    (after cut)     2        -
other       released    26749   667.03
other       aborted        18    25.74
other       expired        90     6.22
other       cancelled       3     0.00
other       (after cut)    10        -
```

When the pool expires a hold and releases the lease in the same step, it emits `expired` and then `released` a few
ms later, both with the full `held_ms`. The table counts that hold once, under `expired`; the released-only sum
already includes it (33 other holds, 1.69 h; no round-up ones). So released-only drops 1.55 of 28.31 round-up
seat-hours (5.5%) and 30.27 of 698.99 other seat-hours (4.3%). `dead_lettered` adds no seat time: every
`dead_lettered` comes a few milliseconds after an `expired` on `heartbeat_lost`, after the pool already took the
seat back. These non-clean ends are not stuck seats.
`expired` means the holder stopped heartbeating and the pool freed the seat within about 90 s. Round-up
`dead_lettered` holds were 0 before the deploy and 24 on 2026-12-02 after it (heartbeat RPC timeouts; #4268/#4269,
#4267). The `held_ms` sum (669.49 h other) and the timestamp sum (667.03 h) differ by those 1.69 h of same-step
`expired`+`released` holds plus 0.31 h of releases whose grant was before the window. Query:

```sql
SET TIME ZONE 'UTC';
WITH ev AS (
  SELECT lease_id, holder, event, generated_at AS t, lead(event) OVER w AS ended_by, lead(generated_at) OVER w AS t1
  FROM gpu_pool_events
  WHERE generated_at >= '2026-11-25T00:00Z' AND generated_at < '2026-12-02T08:51Z' AND role IN ('agent','agent-gpu2','chat')
    AND event IN ('granted','released','expired','aborted','cancelled','dead_lettered')
  WINDOW w AS (PARTITION BY lease_id ORDER BY generated_at, event))
SELECT (holder LIKE '%session-roundup-%') AS roundup, coalesce(ended_by, '(after cut)') AS ended_by, count(*) AS holds,
       round((sum(extract(epoch FROM t1 - t)) / 3600)::numeric, 2) AS held_h
FROM ev WHERE event = 'granted' GROUP BY 1, 2 ORDER BY 1, 3 DESC;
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

**What size of change would count (Orion, PR #4205 r3 Q4).** In the 7 days before the deploy, this p90 has no
visible link to round-up load. The rank correlation between daily p90 and round-up seat-hours (section 1) is -0.18.
The day with the most round-up seat-hours (12.2 h, 2026-12-01) had the lowest p90 (19.8 min). A day with 0 round-up
seat-hours had 28.3 min, and 11-25/11-26 ran 52-84 min at low round-up load. Round-ups held 0-12 seat-hours a day
out of roughly 100 agent-class seat-hours a day (section 2), so they are a small part of the load.

The test that would count: a one-sided Mann-Whitney test of the 7 daily p90 values after against the 7 before, at
p < 0.05 (U <= 11 for 7 against 7). With the before days spread from 19.8 to 83.5 min, that needs most "after" days
above about 50 min, which is more than double a typical day. Round-ups at this share of the seats are not a
plausible cause of a change that large, and smaller changes cannot be told apart from the day-to-day noise.
Recommendation: close #4142 as not measurable with this metric. Keep one gross-harm tripwire: if the after-week
median p90 is above 83.5 min (the before maximum), lower `HUB_SESSION_ROUNDUP_MAX_CONCURRENT`. Closing #4142 is
Juniper's call (it is labelled needs-juniper).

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

`held_h` here, and in section 2 and the CSV, sums `held_ms` on `released` only. Both sides of #4142 use the same
rule. The hours that rule leaves out are printed in section 2 ("Held hours by how the hold ended").

Deploy times to pin: #4141 round-up changes, Hub started 2026-12-02 08:51:18Z (section header). #4265: not merged
when this was written; add its durable-runs / gpu-pool start time here when it deploys.

## 6. Health checks beside the baseline (not part of it, and not evidence about the drain)

Moved out of section 5 on 2026-12-02 (Orion, PR #4205 r3 Q1, Q2, Q5). These checks read `gpu_pool_events`, which
`orion_readonly` can read. They are health checks. Neither one can tell whether Hub's overdue drain works. Here is
why, in causal order:

1. Hub's drain does not end GPU holds. It only keeps Hub counting an overdue round's seat, so Hub does not start a
   new round while the old run may still hold one.
2. durable-runs clips every turn to the round's deadline and then ends its hold.
3. The gpu-pool takes back any seat whose holder stops heartbeating, within about 90 s (`expired`,
   `reason=heartbeat_lost`: 86 such expiries on round-up holds in the 7 days to 2026-12-02 22:06Z).
4. So a hold that lasts past its deadline means durable-runs is alive, still heartbeating, and did not clip the turn.
   That is a durable-runs fault. It reads the same whether the drain code runs or not.
5. More than 3 rounds holding seats at once needs Hub to run more than 3 rounds. The drain matters there only when
   durable-runs has also failed to end an overdue run: two faults at once. In a normal week this check reads green
   whether or not the drain exists.

The drain branch itself (cancel failed, seat still counted) runs only on an overdue round. It is proven by unit tests
(`services/orion-hub/tests/test_session_roundup_loop.py`) and is live UNVERIFIED. Its live evidence is Hub's log lines
`session_roundup_drain_gave_up` / `session_roundup_drain_run_missing` on a natural overdue round, or the forced
test in #4202 (needs-juniper). An earlier copy of this note said the deadline check below closes the seat-safety part
of #4133. That was wrong, for the reason in step 4.

**Failure readings, stated before the drain deploys:**

- `max_rounds_holding_at_once` above 3 (`HUB_SESSION_ROUNDUP_MAX_CONCURRENT`): Hub ran more rounds at once than its
  limit allows. File a bug on Hub's round accounting. Physically possible: the agent class can be granted agent,
  agent-gpu2 (2 slots), agent-deep and chat (`config/gpu_pool.yaml`), so 4 or more round-up holds can coexist.
- `holds_ended_past_deadline` above 0, or `open_holds_past_deadline` above 0: durable-runs kept a turn past its
  deadline. File a bug on durable-runs' deadline clip.
- `open_holds` above 0 with `open_holds_past_deadline` = 0: normal. A round is holding a seat right now.
- Limit: `max_rounds_holding_at_once` counts closed holds only, so a breach still in progress reads low until its
  holds end. While one is suspected, read `open_holds` and the pool's live lease list as well.

**How the query reads a hold.** One lease can be granted several times: the pool takes the seat back on
`heartbeat_lost` and grants it again later. So a hold is one `granted` event up to the next end event on the same
lease. The end events are `released`, `expired`, `aborted`, `cancelled` and `dead_lettered`. `recalled` is not an
end: it asks the holder to give the seat back, and the hold goes on until one of the end events (all 17 recalled
recalls, on 16 round-up leases, in the 7 days all ended later with released, expired or aborted). A hold with no end event yet is not
stretched to "now". It is counted on its own line (`open_holds`), so a lost end event cannot report a breach that
did not happen. Times are UTC. The deadline is bucket + `HUB_SESSION_ROUNDUP_RUN_DEADLINE_SEC` (live 18000 s = 5 h,
read from the Hub container 2026-12-02); change `5 hours` in the SQL if that value changes.

`cancelled` holds: the pool emits `cancelled` when durable-runs ends a hold because its run was cancelled
(`services/orion-durable-runs/app/admission_runtime.py`, `_end_hold` and the `control == "cancelled"` path). For a
round-up that happens when Hub's overdue path cancels the run, or an operator cancels it. There were 0 round-up
cancels in the 7 days because no round went overdue and nobody cancelled one. Other holders produced 454 `cancelled`
events in the same 7 days, so the pool path itself is live. A round-up cancel is the #4202 forced test.

```sql
SET TIME ZONE 'UTC';
WITH ev AS (
  SELECT lease_id, holder, event, generated_at AS t,
         lead(event) OVER w AS ended_by, lead(generated_at) OVER w AS t1
  FROM gpu_pool_events
  WHERE holder LIKE '%session-roundup-%' AND generated_at >= now() - interval '7 days'
    AND event IN ('granted','released','expired','aborted','cancelled','dead_lettered')
  WINDOW w AS (PARTITION BY lease_id ORDER BY generated_at, event)),
s AS (
  SELECT lease_id, substring(holder from 'session-roundup-(\d{8}T\d{4}(?:-r\d+)?)') AS round, t AS t0, t1, ended_by,
         (to_timestamp(substring(holder from 'session-roundup-(\d{8}T\d{4})'), 'YYYYMMDD"T"HH24MI')::timestamp
            AT TIME ZONE 'UTC') + interval '5 hours' AS deadline
  FROM ev WHERE event = 'granted'),
closed AS (SELECT * FROM s WHERE t1 IS NOT NULL)
SELECT (SELECT count(*) FROM closed) AS closed_holds,
       (SELECT max(n) FROM (SELECT a.t0, count(DISTINCT b.round) AS n FROM closed a
                              JOIN closed b ON b.t0 <= a.t0 AND b.t1 > a.t0 GROUP BY a.t0) x) AS max_rounds_holding_at_once,
       (SELECT count(*) FROM closed WHERE t1 > deadline + interval '5 minutes') AS holds_ended_past_deadline,
       (SELECT count(*) FROM s WHERE t1 IS NULL) AS open_holds,
       (SELECT count(*) FROM s WHERE t1 IS NULL AND now() > deadline + interval '5 minutes') AS open_holds_past_deadline;
```

Live run, 2026-12-02 22:06Z (as `postgres`), 7 days back. The window is mostly before this PR's drain deploys:

```text
closed_holds  max_rounds_holding_at_once  holds_ended_past_deadline  open_holds  open_holds_past_deadline
247           3                           0                          1           0
```

The open hold is round `20261202T2130`, granted 22:01:53Z, deadline 2026-12-03 02:30Z. The earlier version of this
query (first grant to first end per lease) read 2 at once, because it cut a re-granted lease at its first expiry.
Counting each grant as its own hold reads 3, which is the limit since #4141 deployed. Not a breach.
