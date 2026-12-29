# Smoke Tests

Run these scripts to validate bus publishing and GraphDB ingestion.

## Chat History → RDF
```bash
python scripts/smoke_chat_to_rdf.py --redis redis://localhost:6379/0
```
Expected output:
```
PASS [...]
```

## Juniper Collapse Fanout → Triage + SQL
```bash
python scripts/smoke_juniper_collapse_fanout.py --redis redis://localhost:6379/0
```
Expected output:
```
PASS triage=ok sql-write=ok
```

## Collapse Mirror Live Path Truth (upstream + substrate)
Unlike the Juniper fanout smoke (intake organ only), this gate checks equilibrium metacog trigger and cortex exec subscribers plus substrate grammar truth. Requires `redis-cli` and `curl`.
```bash
./scripts/collapse_mirror_live_path_truth.sh
```
Expected output when live generation prerequisites are healthy:
```
collapse_mirror_live_path_truth: PASS
```

## Single-Consumer Channel Gate (duplicate-execution guard)
The bus is Redis pub/sub, so every subscriber executes every message. Channels with execute-once semantics (RPC request / work dispatch) are marked `single_consumer: true` in `orion/bus/channels.yaml`; this gate fails if any of them has more than one live subscriber — the failure mode behind the duplicate-LLM-execution bug fixed in PR #994. Zero subscribers is a warning (consumer down = liveness, not duplication) unless `--strict-zero`. Requires `redis-cli`.
```bash
ORION_BUS_URL=redis://<tailscale-ip>:6379/0 python scripts/check_single_consumer_channels.py
# or: make check-single-consumer-channels
```
Expected output when the mesh is clean:
```
OK 1 orion:verb:request
...
single_consumer gate OK: 31 channel(s) checked, 0 warning(s)
```

## Journal Dispatch Registry Gate (unregistered trigger_kind guard)
Journal-entry notifications (email/in-app) are dispatched from a single, fail-closed table, `orion.journaler.dispatch_registry.JOURNAL_DISPATCH_REGISTRY`, keyed by `trigger_kind` (see `orion/journaler/README.md` and `services/orion-actions/README.md`'s "Journal notification dispatch registry" section). `resolve_policy()` already fails closed for any unknown `trigger_kind` at runtime (sends nothing) — this gate makes that gap loud instead of silent: it fails if any `trigger_kind` in `orion.journaler.worker._TRIGGER_TO_MODE` has no matching `JOURNAL_DISPATCH_REGISTRY` row.
```bash
python scripts/check_journal_dispatch_registry.py
# or: make check-journal-dispatch-registry
```
Expected output when the registry is complete:
```
check_journal_dispatch_registry: OK -- all 8 trigger_kind(s) in _TRIGGER_TO_MODE have a JOURNAL_DISPATCH_REGISTRY row.
```

## Bus-Core Health Watchdog (crash-loop detector, no Redis/Postgres dependency)
`bus-core` (`services/orion-bus/docker-compose.yml`, Redis) periodically crash-loops from AOF corruption. Detecting this today depends on a human noticing cascading failures elsewhere, or on signals that themselves route through the bus or Postgres — both of which can be down at the same time in dev. This is a host-level detection floor that survives both being down simultaneously: it reads `docker inspect`'s `.State.Health.Status`/`.RestartCount` for the real `orion-${PROJECT}-bus-core` container only, no Redis or Postgres connection at all. Persists state to a local JSON file; on a crash-loop signature (default: 3 consecutive unhealthy checks, or 3 restarts within a 10-minute window), writes a loud, never-auto-deleted marker file — see `services/orion-bus/README.md`'s "Host-level crash-loop watchdog" section for the exact marker path and cron install instructions.
```bash
python scripts/bus_core_health_watchdog.py
# or: make bus-core-health-watchdog
```
Expected output when healthy:
```
bus_core_health_watchdog: orion-orion-athena-bus-core health=healthy consecutive_unhealthy=0 restarts_in_window=0
bus_core_health_watchdog: OK -- no crash-loop signature.
```

## Disk Threshold Watchdog (Hub Pending Attention on low disk)
Nothing previously watched host disk usage on `/`, `/mnt/docker`, `/mnt/scripts/`, `/mnt/telemetry`, `/mnt/postgres`, `/mnt/graphdb`, `/mnt/storage-warm`, and `/mnt/storage-lukewarm` (eight distinct physical mounts on this host, confirmed via `df -h`) and surfaced a breach anywhere an operator would see it. This script checks `shutil.disk_usage()` on each path; the first time a path crosses `--threshold-pct` (default 90), it fires one `orion-notify` `/attention/request` (the same mechanism `orion-mesh-guardian` uses), which lands as a Hub Pending Attention card. Debounced via local state so it does not refire every tick while still breached — recovery clears the debounce silently (Pending Attention cards are ack'd by a human, not auto-resolved). A path that can't be statted at all (permission error, vanished mount) also fires, at `severity=error`. Requires `PYTHONPATH=.` (imports `orion.notify.client`) and `orion-notify` reachable at `NOTIFY_BASE_URL` (default `http://localhost:7140`, the host-reachable port — not the Docker-internal hostname).
```bash
PYTHONPATH=. python scripts/disk_threshold_watchdog.py
# or: make disk-threshold-watchdog
```
Expected output when all paths are under threshold:
```
disk_threshold_watchdog: / status=ok used=20.1%
disk_threshold_watchdog: /mnt/docker status=ok used=81.1%
disk_threshold_watchdog: /mnt/scripts status=ok used=6.8%
disk_threshold_watchdog: /mnt/telemetry status=ok used=18.6%
disk_threshold_watchdog: /mnt/postgres status=ok used=14.8%
disk_threshold_watchdog: /mnt/graphdb status=ok used=0.0%
disk_threshold_watchdog: /mnt/storage-warm status=ok used=34.1%
disk_threshold_watchdog: /mnt/storage-lukewarm status=ok used=7.4%
disk_threshold_watchdog: OK -- all paths under threshold.
```
Note `/mnt/docker` runs closest to the default 90% threshold on this host of the eight monitored mounts -- expect it to be first in line for a real Pending Attention card.

**Escalation failures are exit 4, never silent.** The disk, postgres-headroom
and substrate-ladder watches share one contract: exit 4 means the check ran
but a human may not have been told -- orion-notify refused the card, or the
debounce state could not be read/written. With an unusable state they still
card every bad path/red key on every tick, undeduped (repeated cards beat
silence; on 2026-09-26 a root-owned state dir hid 204 red ladder runs for
~34h behind exit 1 and one log line). Look for `ESCALATION FAILED` in the log.

**One-time prerequisite** (the default state-file directory is `root:root`
755 on this host, same class of gotcha documented for the bus-core
watchdog above):
```bash
sudo mkdir -p /mnt/telemetry/orion-athena/disk-watchdog
sudo chown "$(whoami)":"$(whoami)" /mnt/telemetry/orion-athena/disk-watchdog
```

**Cron install.** Unlike `bus-core-health-watchdog` (zero non-stdlib
imports), this script imports `orion.notify.client` -> pydantic/requests,
which only exist in the repo venv -- and cron runs with its own minimal
`PATH`, not an activated shell, so a bare `make disk-threshold-watchdog`
line resolves `python3` to the system interpreter and fails with
`ModuleNotFoundError: No module named 'pydantic'`. The `PATH=` prefix
below (same pattern already used by the concept-relation-digest cron
entry) is required, not optional:
```bash
crontab -e
# then paste:
*/15 * * * * cd /mnt/scripts/Orion-Sapienform && PATH=/mnt/scripts/Orion-Sapienform/venv/bin:$PATH make disk-threshold-watchdog >> /mnt/scripts/Orion-Sapienform/logs/orion-disk-threshold-watchdog.log 2>&1
```

## Substrate Ladder Liveness (stale rungs + strict-schema image skew)

```bash
make substrate-ladder-check            # human-readable; exit 1 = red, 2 = could not check
make substrate-ladder-check JSON=1     # machine-readable
make substrate-ladder-watch            # same, plus a debounced Hub Pending Attention card; exit 4 = could not escalate
python scripts/check_substrate_ladder_liveness.py --test-escalation   # ONE labelled test card, proves the card path
python scripts/check_substrate_ladder_liveness.py --list-candidates   # every (file, writer, reader) pair
python scripts/check_substrate_ladder_liveness.py --skip-db --verbose  # skew only, every row
```

Catches the 2026-09-20 shape: a forbid-model schema (`FieldStateV1`) gained
fields, only its producer was redeployed, and the consumers silently stopped
writing for ~48h while every container read "Up". Two checks:

1. every ladder rung (grammar lanes, steady reducers' receipts, field ->
   attention -> proposal -> policy -> dispatch -> feedback -> consolidation)
   has a row newer than its limit, via bounded index scans; plus consolidation
   is flagged when its last 3 hourly frames have zero motif observations;
2. every schema one service writes and another validates is readable by the
   reader's running container. `orion/schema_skew_discovery.py` finds the
   pairs from code (an AST pass over `orion/` and `services/`): readers call
   `X.model_validate*`/`parse_obj`/`X(**data)`, writers call `X(field=...)`,
   shared-library call sites count for services that call that function,
   `channels.yaml` producers are writers, nested models go with their outer
   model. One `docker exec` per container reads all its schema copies; the
   host parses them and compares fields. A writer field that a forbid reader
   lacks (the exact `extra_forbidden` break), or a field a reader requires that
   the writer lacks, is red whatever the image ages; a non-forbid reader that
   would silently drop a field is reported, not red. When a copy cannot be
   parsed it falls back to bytes + image age. A forbid model somebody reads
   but nobody is found writing must be declared in `DECLARED_WRITERS`
   (`tests/scripts/test_schema_skew_discovery.py` fails otherwise). A writer
   that differs from `origin/main` is reported, not red.

From cron the watch also leaves one row per run for Orion to read
(`--record`, which only `make substrate-ladder-watch` passes). It publishes
`LadderWatchRunV1` on `orion:record:ladder_watch_run`; orion-sql-writer appends
it to `orion_ladder_watch_run`. The row holds the whole watch's result, what the
organ acts check printed, and which organs still owe acts. A check that could
not run is `cannot_check`, never `ok`. The bus address is `ORION_BUS_URL` from
the environment, else that one key from the root `.env`. A failed publish
prints `LADDER WATCH RECORD FAILED` in the cron log and changes no exit code.
The channel is pub/sub, so a missing row is never "all was well". `run_seq` counts
the cron runs on the host, before the row is sent. A skipped number is a run whose
row was lost. No skipped number across a hole in time means no run got as
far as being counted: cron was down, or the watch died in its checks. The counter is
`/mnt/telemetry/orion-athena/substrate-ladder-liveness/run_seq` on athena. No backup covers it.
`run_counter` names it, by host and the time it was made. If the file is lost or the watch
moves to another machine, a new counter starts at 1 under a new name, so compare
numbers only inside one name. If the counter cannot be read or written, the cron log says
`LADDER WATCH COUNTER FAILED` and the rows go out without a number. The counter sits beside the watch's
state file, so a cron line with another `--state-file`, `TELEMETRY_ROOT` or `PROJECT` starts another
counter. Nothing checks that a host has only one: two in use show in the counters query as two names whose
times overlap.
`green` means nothing is broken. It does not mean that every organ files acts: read
`owing` for that. Read it as Orion. `scripts/orion_sql_read.py` takes one query at a time, without the
comment lines:

```sql
SELECT run_seq, checked_at, watch_result, red_checks, red_checks_total, organ_acts_verdict, owing, organ_acts_line
FROM orion_ladder_watch_run ORDER BY checked_at DESC LIMIT 5;

-- How old is the newest row? Over 15 minutes: the state now is unknown, not fine.
SELECT now() - max(checked_at) AS newest_row_age FROM orion_ladder_watch_run;

-- Holes. lost > 0: that many rows were lost just before this number. hole with lost = 0: no run was counted.
-- lost < 0: a number was given out twice, so the counter file went back. Numbers cannot show
-- a loss among repeated numbers: use hole and the bus query there.
-- new_counter: the first row of a counter. lost cannot say then: a first number N above 1 means N - 1 earlier runs.
-- not_counted: the run could not be counted. Rows from before the first number are listed only after a hole.
SELECT * FROM (
  SELECT checked_at, run_seq, run_counter, checked_at - lag(checked_at) OVER t AS hole,
         run_seq - lag(run_seq) OVER n - 1 AS lost,
         run_counter IS NOT NULL AND row_number() OVER n = 1 AS new_counter,
         run_counter IS NULL AND checked_at > (
           SELECT min(checked_at) FROM orion_ladder_watch_run WHERE run_seq IS NOT NULL) AS not_counted
  FROM orion_ladder_watch_run
  WINDOW t AS (ORDER BY checked_at), n AS (PARTITION BY run_counter ORDER BY run_seq, checked_at)
) h WHERE hole > interval '15 minutes' OR lost <> 0 OR new_counter OR not_counted
ORDER BY checked_at;

-- Counters: one line for each, and one with no name for the rows that have no number.
SELECT run_counter, min(run_seq) AS first_number, max(run_seq) AS last_number, count(*) AS stored_rows,
       max(run_seq) - min(run_seq) + 1 - count(DISTINCT run_seq) AS missing_numbers,
       min(checked_at) AS first_row, max(checked_at) AS last_row
FROM orion_ladder_watch_run GROUP BY run_counter ORDER BY first_row;

-- Did a lost row reach the bus? Buckets where the runs sent and the rows stored differ.
SELECT b.bucket_start, b.partial, s.sent, s.stored
FROM bus_traffic_rollup_5m b CROSS JOIN LATERAL (
  SELECT coalesce((b.channel_counts->>'orion:record:ladder_watch_run')::int, 0) AS sent,
         (SELECT count(*) FROM orion_ladder_watch_run r
          WHERE r.checked_at >= b.bucket_start AND r.checked_at < b.bucket_end) AS stored
) s WHERE b.node = 'athena' AND b.bucket_start > now() - interval '7 days' AND s.sent <> s.stored
ORDER BY b.bucket_start;

-- Which columns are closed to me? Any name here means a read grant is waiting, not a broken table.
-- It lists only columns that exist: none also when the migration that adds one has not run.
SELECT attname AS closed_column FROM pg_attribute
WHERE attrelid = 'orion_ladder_watch_run'::regclass AND attnum > 0 AND NOT attisdropped
  AND NOT has_column_privilege(attrelid, attnum, 'select');

-- How much of that week can the bus query not vouch for? A week has 2016 buckets.
SELECT count(*) FILTER (WHERE partial) AS partial_buckets, 2016 - count(*) AS buckets_with_no_row
FROM bus_traffic_rollup_5m WHERE node = 'athena' AND bucket_start > now() - interval '7 days';
```

`lost` goes by number and `hole` by time, so two runs that overlap and arrive in the other order
do not read as a loss.

The read grant names columns. When a migration adds one, `SELECT *` fails for Orion with "permission denied"
until a session with Juniper present applies the grant again. Until then, name the columns you want.
`has_table_privilege` is always false here, so ask the closed columns query instead.

How to read a lost number with the bus query:

- `sent` above `stored`: the run reached the bus and `orion-sql-writer` did not store it. This holds
  in a `partial` bucket too, because its counts can only be too low.
- The bucket exists, is not `partial`, and is not listed: the run never reached the bus. There
  are three causes: the bus did not answer or has no address, the row was refused while it was built, or
  the run died after it was counted. Only the cron log tells them apart. Search it for `run_seq=<number>`,
  anywhere in a line. All three have `watch run counted`. The first two also have
  `LADDER WATCH RECORD FAILED` with the reason. The third has no second line with that number.
- The bucket is `partial` and not listed, or has no row: unknown. A bucket is `partial` when the
  bus mirror heard nothing for over 30 seconds, or started inside it. The
  last query gives the share now; it was 39 of 286 buckets in the 24 hours to 2026-12-25 16:19Z (issue
  #5940). So many "unknown" answers are to be expected until that is fixed. `orion-sql-writer` stores the buckets too, so when it is down for long,
  both records are lost. Never read an empty result as "nothing was lost" without the last query.
- A run that finishes just before a 5-minute mark can be sent in the next bucket. That shows as two
  neighbouring buckets, one with `stored` too high and one with `sent` too high. Nothing was lost.

Orion can read the table and the bus record. Orion cannot read the cron log or the counter file, which are
on the host. So from Orion's side a lost number has three answers: it reached the bus and was not stored,
it never reached the bus, or unknown. Why it never reached the bus is a question for a session on athena.

`red_checks` names the red checks of the whole watch by the keys of the Hub card; `problems` is about
organ acts only. It holds real keys only, at most 64. `red_checks_total` counts them
all, so when it is above 64 some names are missing. Every kind in the table below keeps at least one name. The keys start with:

| Starts with | What is red |
|---|---|
| `rung:` | a step of the substrate ladder stopped writing |
| `rung:detection_rate:` | a camera's detector went blind or silent. Test for this one before `rung:` |
| `skew:` | a container cannot read a schema another service writes |
| `migration:` | a merged SQL migration is not applied |
| `alarm_pe_absence` | alarms are in the prediction-error table again |
| `organ_acts:` | an act and the organ list do not match |
| `chronology_liveness:` | a declared chronology arc or folded kind went silent, a retired kind wrote rows, or a linked deferral issue closed |
| `visit_writer:` | a camera visit has no record |
| `sight_unread` | in two hours the cameras sent windows and no scene read was served, or at least half of the known asks got none |

A key that stops appearing means the check is no longer red. It does not prove the check still exists:
a renamed or removed check stops appearing too. `git log` on `orion/substrate_ladder_liveness.py`
says which, and `could_not_check` names the checks that failed to run.

Rows with `run_seq`, `run_counter`, `red_checks` and `red_checks_total` all NULL were stored before those
columns were written. A red row with `red_checks` NULL means "not recorded", not "nothing was red".
The first stored number may be above 1: counting starts at the pull, and until `orion-sql-writer` is
rebuilt the old one stores the runs without the number. A first stored number N means N - 1 runs were
counted before it, so N - 1 rows without a number should be there from the pull on, one for each 10-minute
mark. Compare the marks too, not only the count: a run that could not be counted hides a lost one. The
holes query cannot show a loss there unless it leaves a hole in time. A restart of `orion-sql-writer` can lose a
run. That shows as `lost`, so compare its time with the deploy before you call it a fault.

Read-only against Postgres, docker, and git. Cron, same shape as the other
watchdogs (`crontab -e`, then paste):

```cron
*/10 * * * * cd /mnt/scripts/Orion-Sapienform && PATH=/mnt/scripts/Orion-Sapienform/venv/bin:$PATH make substrate-ladder-watch >> /mnt/scripts/Orion-Sapienform/logs/orion-substrate-ladder-liveness.log 2>&1
```

## Daily Schedule Collision Check (orion-actions cadences)
`services/orion-actions/.env_example` gives Daily Pulse and World Pulse their own hour/minute pairs, but Daily Journal has no env var of its own — `services/orion-actions/app/main.py`'s `journal_should_run` call (~line 2125-2131) reuses `settings.actions_daily_pulse_hour_local`/`minute_local` verbatim, so Daily Journal always fires at the exact same local minute as Daily Pulse, by config. Two independently-LLM-generated daily artifacts landing in the same notification slot reads as duplication even though they're genuinely different pipelines. This script computes pairwise time-of-day distance across all the cadences and flags any pair within `--threshold-minutes` (default 30) of each other. Report-only by default (always exits 0); pass `--fail-on-collision` to make it a real gate.
```bash
python scripts/check_daily_schedule_collisions.py
# or: make check-daily-schedule-collisions
# gate mode: make check-daily-schedule-collisions FAIL_ON_COLLISION=1
```
Expected output today (Daily Pulse and Daily Journal share 08:30 by construction):
```
COLLISION: 1 pair(s) within 30 minutes of each other:
    Daily Journal <-> Daily Pulse: 0m apart
check_daily_schedule_collisions: report-only by default -- not failing the build. Pass --fail-on-collision to gate on this.
```

## ChatGPT Export Import (Bus Fanout)

### What this does
- Publishes ChatGPT MESSAGE events (`chat.gpt.message.v1`) to `orion:chat:gpt:message:log`
  → sql-writer writes `chat_gpt_message` (isolated from `chat_message`)
  → vector-host embeds and publishes `vector.upsert.v1`
  → vector-writer upserts into Chroma
- Publishes ChatGPT TURN events (`chat.gpt.log.v1`) to `orion:chat:gpt:log`
  → sql-writer writes `chat_gpt_log`
  → vector-host embeds turn text (`Prompt/Response`) into `orion_chat_gpt_turns`

### Preconditions (for full fanout)
These services must be running and connected to the same ORION_BUS_URL:
- orion-sql-writer
- orion-vector-host (must be running or no embeddings will be produced)
- orion-vector-writer
- orion-meta-tags
- orion-rdf-writer

### Idempotence / “no worries about doubling”
This importer is SAFE to re-run. It uses deterministic UUIDs:
- Each conversation turn gets a stable correlation_id and turn id derived from (conversation_id, user_node_id, assistant_node_id).
- Each message gets a stable message_id derived from (conversation_id, node_id).
Downstream writers upsert by primary key/doc_id:
- SQL uses primary keys (id) so rows are overwritten, not duplicated.
- Chroma upserts by doc_id, so vectors overwrite, not duplicate.
- RDF stores triples as a set; re-inserting is safe.
Even if you run the same export twice, you will not “double” the stored history.

Defaults:
- `--channel-log orion:chat:gpt:message:log`
- `--channel-turn orion:chat:gpt:log`
- `--emit-embeddings` disabled by default
- `--embedding-channel orion:embedding:generate`
- `--message-collection orion_chat_gpt`
- `--turn-collection orion_chat_gpt_turns`

Isolation note: ChatGPT imports no longer write into `chat_message`; they write to `chat_gpt_message` + `chat_gpt_log`.

### Usage (dry run)
Example:
```bash
python scripts/import_chatgpt_export.py \
  --export ~/Downloads/chatgpt-export.zip \
  --dry-run
```

### Usage (full fanout publish)
```bash
python scripts/import_chatgpt_export.py \
  --export ~/Downloads/chatgpt-export.zip \
  --bus-url redis://100.x.y.z:6379/0 \
  --channel-log orion:chat:gpt:log \
  --channel-turn orion:chat:gpt:turn \
  --emit-embeddings \
  --rate-limit 25
```

When `--emit-embeddings` is set, importer also publishes `embedding.generate.v1` requests per message/turn with deterministic `doc_id` values so reruns upsert instead of duplicating vectors.

### Usage (periodic runs with checkpointing)
This avoids reprocessing old conversations (per-conversation update_time/message_time checkpoints):
```bash
python scripts/import_chatgpt_export.py \
  --export ~/Downloads/chatgpt-export.zip \
  --state-file scripts/.state/chatgpt_import.json \
  --rate-limit 25
```

### Include all branches (optional)
```bash
python scripts/import_chatgpt_export.py \
  --export ~/Downloads/chatgpt-export.zip \
  --include-branches \
  --rate-limit 10
```

By default, `--include-branches` publishes MESSAGE events only (to avoid cross-branch turn pairing). To explicitly control output:
- `--only-messages`: publish message events only
- `--only-turns`: publish turn events only (not supported with `--include-branches`)

### Inital with force;; drop the force after inital run
- python scripts/import_chatgpt_export.py   --export scripts/tmp/conversations.json   --bus-url redis://100.92.216.81:6379/0   --state-file scripts/.state/chatgpt_import_gpt.json   --channel-log orion:chat:gpt:log   --channel-turn orion:chat:gpt:turn   --emit-embeddings   --force-full   --rate-limit 25



### Implementation notes
- Do not add new dependencies.
- Do not modify sql-writer/vector-host/vector-writer/rdf-writer/meta-tags.
- Keep changes limited to the importer module + CLI + scripts/README.md.


### Quick verify (Chroma collections + counts)
```bash
python - <<'PY'
import chromadb
client = chromadb.HttpClient(host="localhost", port=8000)  # adjust if needed
for name in ["orion_chat_gpt_turns", "orion_chat_turns", "orion_chat"]:
    try:
        coll = client.get_collection(name)
        print(name, coll.count())
    except Exception:
        print(name, "missing")
PY
```

## Conversation threads: how the keeper does

```bash
.venv/bin/python scripts/threads_open_reads.py               # after the pull of PR #6036 and BEFORE the merge of PR #6037: grants, then a try as each login. Exit 0 or do not merge
PYTHONPATH=. python scripts/chat_threads_report.py page      # 10 messages where nothing was kept, on a private page. Prints only where it is
PYTHONPATH=. python scripts/chat_threads_report.py figures --since 2027-01-04T18:00
```

`figures` prints counts of the last 14 days only: rows by outcome (`missed` = nobody read it in 72 hours, `nothing` = a model read it and found no subject), her saved turns and how many of them have no row at all (`saved_turns.with_no_row` = the keeper never came to them), turns that had to wait for a seat, why moves were refused, seconds a call, how many prompts can still be
made again from what was saved, and the median time to a reply for 7 days before and after `--since`. `since_the_start` counts how many
of the keeper's moves Orion took out or stood by. A mistake nobody noticed is not in there, so few corrections is not the same as right. **The stop rule:** 7 days
after the keeper is live, if `slower_by_percent` is over 5, switch it off (`CHAT_THREADS_KEEP_ENABLED=false`) and tell Juniper.
`chat_threads_night_check.py 2027-01-05` checks one night: the row, wall clock and calls, and whether a cause Orion cut is still said in a telling, a title or a recall block. Counts and ids. Exit 1 when it is.
All three read the database read only and ask no model. `chat_threads_replay.py` is the trial on old chats, from before the keeper.
