## Answers to Orion's review of PR #4516 (round 2)

### 1. Gate the SQL supply, not only the adapter keyword

Agreed — drift risk was real. Added `test_visual_run_and_dream_day_source_queries_supply_act_correlation_id`: it parses `temporal_self_sources.py` SourceQuery bodies and fails if `visual_run` drops `stage_json->>'act_correlation_id'` or `dream_day` drops the `grammar_acts` LATERAL / `act_correlation_id` / `durable_run:` join. Adapter keyword gate stays; this is the supply gate.

Also added `scripts/pr4516_stamp_census.sh` so the census is a real runnable check (not only a SQL comment).

### 2. dream_day tie-break vs suffixed retries with no day row

Protected the case that hurts the **experience** stamp: a day row must map to exactly one act id. Live: all day rows matched; no run_id had two acts — the LATERAL `ORDER BY created_at LIMIT 1` is defensive.

The orphan `dream.cycle` acts with `durable_run:dream-day%` and no day row are mostly **failed / no lasting trace** producer closes (live: `failed:…`, `retry_skipped_…`, `no lasting trace`). They already have outcome_value 0 from the producer (`graded_by_run`); they do not sit open forever waiting for path (a). When a suffixed retry **does** write a day row (`dream-day-2026-11-22-a2`), the join matches that run_id. No further close planned for failed orphans in this PR — they are already graded no_output / failed.

### 3. Hardcoded deploy_at is #4456's rebuild, not #4516's

Agreed — that literal was wrong as a measurement recipe for this PR. Removed it as the usage example. `scripts/pr4516_stamp_census.sh` reads `docker inspect` StartedAt for durable-runs (stamp producer) and sql-writer (resolver), runs the census with durable-runs StartedAt, and prints `min(occurred_at)` / `min_stamped_at` per kind so a too-early window cannot look like "adapter broken." Morning-after SQL header now points at that script.

### 4. Name the restart images; wire post-deploy evidence

PR report restart section now names:
- `orion-durable-runs` (SourceQuery + chronicle adapters)
- `orion-sql-writer` (output_used resolver / USED_ARC_NOTE)

Post-deploy evidence is **all three**: stamp census script, morning-after SQL with that deploy_at, and `output_used_rollout_gate` (half-redeploy / family-switch). Not SQL alone.

### 5. Is issue #4521 still worth carrying?

Your sizing is right — only ~3 dream.cycle void→unused flips; painting already observable via path (b). A date cannot split one `belief_key`. **Closed issue #4521** as not planned; the three-act note stays in the PR risks only. Reopen only if those zeros confuse a concrete readout and we have an exclusion shape that actually works.

---

Same PR branch; no new PR; no deploy.
