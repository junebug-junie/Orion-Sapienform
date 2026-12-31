# Background jobs and backfills

Long-running write jobs require the backfill protocol.

Before modifying data:

1. Identify the target rows or objects.
2. Snapshot what will change to `/tmp/<job-name>/`.
3. If the snapshot would exceed 100k rows or 100MB, stop and ask Juniper.
4. Start the job only after snapshot safety is resolved.

Monitoring is deterministic. Write a small monitor script that reads real job state and emits progress.

Progress log path:

```text
/tmp/<job-name>/progress.log
```

Print:

```bash
tail -f /tmp/<job-name>/progress.log
```

Each progress line includes:

```text
event title
percent done
ETA
rows processed / total
rate
error count
anomalies
```

On completion, write:

```text
/tmp/<job-name>/report.md
/tmp/<job-name>/before_after.csv
```

Final report must include:

- verdict
- measurable outcome
- before/after examples
- error count
- whether it needs another pass
- exact files written under `/tmp/`

Read-only background analysis does not need a data snapshot, but it still needs monitoring.

After the job, watch for new activity too. A repair can start work downstream, not only correct a field. A script's "dry run" may still make real calls, so read what the flag covers.
