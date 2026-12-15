# Debugging and live evidence

How to find out what really happened. The rule behind this page is in [standards.md](standards.md): running code is the only proof.

## Before you build a fix

1. Look at the live data first, then the code.
2. Check whether the incident was already fixed and deployed.
3. Find when it started, and what changed then.
4. Check the live path before you build the "missing" feature. It may exist and be broken one step later.
5. Afterward, measure the reported symptom again, not only your own change.

## Reading evidence

- **"Success" can hide a fallback.** Read every field of the response.
- **A decision is not a delivery.** Follow "will send" to the record that says "sent".
- **A still cursor means the source is quiet,** not that the consumer is stuck.
- **A crashed service looks like a speed-up.** Check that it is alive.
- **Old checks expire.** Run a number again before you quote it, grouped by the field that names the claim.
- **A deploy can ship an old image.** Search inside the container for the code you just wrote.
- **A file mounted on its own keeps its old content** after `git pull`, until the container restarts. That restart needs Juniper's yes.

## Where to look

| Question | Place |
|---|---|
| What happened in one chat turn? | Postgres `cockpit_turn_sighting`, by `correlation_id` |
| Is a long run stuck? | Hub's log, `curiosity_turn_request run=<id>`. `updated_at` is not last activity. |
| What did the last pull deploy? | `~/.orion/post_pull_rebuild.log` |
| Who asked to deploy? | `~/.orion/deploy_permission.jsonl` |
| Is this text a model answer or an error? | `looks_like_error_text()` in `orion/cognition/cortex_payload_extract.py` |

## Tool traps

- Container names carry the host: `orion-athena-sql-writer`, not `orion-sql-writer`. A wrong name counts as 0 matches.
- `docker logs --since` can miss lines. Check without it before you conclude "not there".
- Large `rg` results can come back with the search word replaced. Confirm by reading the file.
- `ps aux` cuts long commands. A job that looks dead may be running.
- Sampling `pg_stat_activity` in one transaction reads one frozen moment.
- `git checkout -- <file>` restores your last commit, not main.

## Never break shared infrastructure to test a failure

cortex-exec, the bus and Postgres carry every turn. Wait for a natural failure, or inject one inside the single job you are testing.
