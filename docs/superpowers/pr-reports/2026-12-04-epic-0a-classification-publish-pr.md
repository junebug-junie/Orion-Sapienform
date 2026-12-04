# PR report: Epic 0a classification publish on the stance_react path

Evidence board: `docs/superpowers/evidence/2026-12-04-embodiment-chat-cognition-read/README.md`
Design: `docs/superpowers/specs/2026-12-04-cognition-walls-from-embodiment-chat-design.md` (Epic 0a). Proposal mode was PR #4421.

## Summary

- Hub turns classify in `stance_react`, then `assemble_stance_grounding` stored a thin slice and never published it. That hop now calls `publish_chat_stance_classification`.
- The thin slice kept `task_mode` and dropped `interaction_regime`. It now keeps the regime too, so the row can be non-null when the step text has one.
- A failed publish is logged at warning (`chat_stance_classification_publish_skip`), not debug.
- The row stores the effective regime and mode. `raw_interaction_regime` and `raw_task_mode` are the classifier values from before enforce, and only the synthesize path passes them. Hub and mind-handoff omit them, so those columns stay null and `classification_mutated` stays null. False means enforce ran and regime and mode did not change. Belief rows leave the three new fields unset.
- Fill-rate acceptance, once this is deployed, prints four counts over 24 hours, not only a ratio. `hub_turns` is `chat_history_log` rows with `source = 'hub_orion'`. `with_classification_row` is those turns that have a belief-log row with regime or mode set (the publish ran). `with_regime` is those turns whose classification row has `interaction_regime` set (the classifier filled it). `with_mode` is the same for `task_mode`. A 6-hour window can hold zero hub turns. `hub_turns` of 0 is not a pass. `hub_turns > 0` and `with_classification_row = 0` means the publish did not run. `with_classification_row > 0` and `with_regime` well below it means the row landed and the regime was empty. The ratio `with_regime / hub_turns` is greater than 0.80 only when `hub_turns` is at least 8.

## Outcome moved

A hub turn's stance decision can land on `chat_stance.belief.write.v1` as a classification row (null anchor, regime and mode set). Before this, that row never existed. Live baseline on 2026-12-04, read-only: 78,978 `chat_stance_belief_log` rows since 2026-09-05, 0 with a null anchor, 0 with a regime. Last 24 hours: 283 belief rows, 0 classification rows, 22 hub turns. The same 24 hours of `thought_decision` slices already carry a non-blank regime on 224 of 225 rows, so the classifier output is there. The missing step was the publish. Post-deploy fill is UNVERIFIED until the legacy cortex-exec container and sql-writer restart. Hub stance does not run in cortex-exec-chat.

## Current architecture

`stance_react` returns JSON with `stance_harness_slice`. `assemble_stance_grounding` copied `task_mode` and `conversation_frame` into `ctx["chat_stance_brief"]` for recall, and stopped. `publish_chat_stance_classification` already existed on the executor `synthesize_chat_stance_brief` path, after `enforce_chat_stance_quality`, and wrote only the effective regime and mode. Hub unified turns do not take that path. The belief channel and sql-writer already persist rows whose `anchor_summary` is set. A classification row has interaction_regime or task_mode set. A null anchor is not that mark: a belief row with no anchors is also null. Belief rows leave regime and mode null.

## Architecture touched

- `orion-cortex-exec` grounding hop and the existing synthesize publish.
- Schema `ChatStanceBeliefLogV1`, bus payload on the existing channel `orion:chat_stance:belief:write`, sql-writer model and boot ALTER.
- No new channel, no new table, no new env key.

## Files changed

- `services/orion-cortex-exec/app/grounding_capsule.py`: parse regime; publish after the slice is stored.
- `services/orion-cortex-exec/app/chat_stance.py`: optional raw fields, mutation flag, skip log at warning.
- `services/orion-cortex-exec/app/executor.py`: synthesize path passes the pre-enforce regime and mode.
- `orion/schemas/chat_stance_belief.py`: three optional fields.
- `orion/substrate/chat_stance_belief_bus.py`: those fields on the payload.
- `orion/bus/channels.yaml`: description notes the new optional fields.
- `services/orion-sql-writer/app/models/chat_stance_belief.py`: columns and the ALTER statements.
- `services/orion-sql-writer/app/main.py`: run that ALTER at boot.
- Tests listed under Tests run. CI integration job lists the Postgres test.

## Schema / bus / API changes

- Added: `raw_interaction_regime`, `raw_task_mode`, `classification_mutated` on `ChatStanceBeliefLogV1` and `chat_stance_belief_log`.
- Removed: none.
- Renamed: none.
- Behavior changed: hub grounding publishes a classification row. Synthesize publish now includes raw vs effective. Skip log level is warning.
- Compatibility notes: the three fields default to null, so an old payload still validates. Belief rows do not set them. sql-writer adds the columns with `ADD COLUMN IF NOT EXISTS` at boot. Restart sql-writer before relying on the raw fields. Regime and mode columns already exist, so those two fill as soon as the legacy cortex-exec publishes.

## Env/config changes

- Added keys: none.
- Removed keys: none.
- Renamed keys: none.
- `.env_example` updated: no.
- local `.env` synced with `python scripts/sync_local_env_from_example.py`: not run, no example change.
- skipped keys requiring operator action: none.

## Tests run

```text
PYTHONPATH=.:services/orion-cortex-exec pytest -q \
  services/orion-cortex-exec/tests/test_grounding_capsule_assembly.py \
  services/orion-cortex-exec/tests/test_chat_stance_belief_publish.py \
  orion/substrate/tests/test_chat_stance_belief_bus.py \
  services/orion-cortex-exec/tests/test_mind_handoff_shortcut.py
43 passed

PYTHONPATH=.:services/orion-cortex-exec pytest -q \
  services/orion-cortex-exec/tests/test_unified_pcr_phase01.py \
  services/orion-cortex-exec/tests/test_lived_relevance.py \
  services/orion-cortex-exec/tests/test_core_page_grounding.py \
  services/orion-cortex-exec/tests/test_recall_retrieval_query_callers.py
61 passed

PYTHONPATH=.:services/orion-sql-writer pytest -q \
  services/orion-sql-writer/tests/test_chat_stance_belief_log_sql_shape.py \
  services/orion-sql-writer/tests/test_chat_stance_belief_classification_integration.py
8 passed, 1 skipped (Postgres URI unset)

ORION_SQL_WRITER_TEST_DATABASE_URI=postgresql://postgres:postgres@127.0.0.1:55541/conjourney \
  PYTHONPATH=.:services/orion-sql-writer pytest -q -m integration \
  services/orion-sql-writer/tests/test_chat_stance_belief_classification_integration.py
1 passed
```

The Postgres test builds the pre-change table, runs the boot ALTER, publishes a bus payload, writes it with `worker._write_row`, and reads the row back: null `anchor_summary`, regime `relational`, mode `reflective_dialogue`, raw `instrumental` / `direct_response`, `classification_mutated` true.

## Evals run

```text
No quality eval for this seam. Acceptance is the bus payload shape, the Postgres round-trip, and the 24-hour hub fill query after deploy.
```

## Docker/build/smoke checks

```text
No image build. Live read-only Postgres (2026-12-04, later read):
chat_stance_belief_log: 79109 rows, 10 columns, null_anchor 0, with_regime 0, with_mode 0.
raw_interaction_regime, raw_task_mode, classification_mutated are not on the table yet.
last 7 days: 2824 belief rows, 2548 correlation ids, 63 hub turns, 0 classification rows.
last 24h: 363 belief rows, 330 correlation ids, 22 hub turns, 0 classification rows.
last 6h hub turns: 0.
All 63 hub turns in 7 days have a thought_decision slice with regime and mode.
Post-deploy fill: UNVERIFIED.
```

Re-check after restart. Use 24 hours. Last 24 hours on 2026-12-04 held 22 hub turns; the same clock's last 6 hours held 0.

```sql
WITH hub AS (
  SELECT DISTINCT correlation_id
  FROM chat_history_log
  WHERE source = 'hub_orion'
    AND created_at >= NOW() - INTERVAL '24 hours'
    AND correlation_id IS NOT NULL
),
cls AS (
  SELECT correlation_id,
         bool_or(interaction_regime IS NOT NULL OR task_mode IS NOT NULL) AS row_exists,
         bool_or(interaction_regime IS NOT NULL) AS regime_set,
         bool_or(task_mode IS NOT NULL) AS mode_set
  FROM chat_stance_belief_log
  WHERE created_at >= NOW() - INTERVAL '24 hours'
  GROUP BY correlation_id
)
SELECT (SELECT count(*) FROM hub) AS hub_turns,
       (SELECT count(*) FROM hub h JOIN cls c USING (correlation_id) WHERE c.row_exists) AS with_classification_row,
       (SELECT count(*) FROM hub h JOIN cls c USING (correlation_id) WHERE c.regime_set) AS with_regime,
       (SELECT count(*) FROM hub h JOIN cls c USING (correlation_id) WHERE c.mode_set) AS with_mode;
```

Print all four counts. `with_regime / hub_turns` greater than 0.80 is the pass only when `hub_turns` is at least 8. `hub_turns` of 0 means the window had no hub chat; wait. `hub_turns > 0` and `with_classification_row = 0` means the publish did not run: the legacy executor did not pick up this code, or `llm_stance_react` did not succeed. `with_classification_row > 0` and `with_regime` much smaller means the row exists and the regime was empty. Restarting `cortex-exec-chat` does not publish these rows.

Live baseline, read-only, 2026-12-04, before this code is in the running containers. The table has 79,109 rows and 10 columns. `raw_interaction_regime`, `raw_task_mode`, and `classification_mutated` are not there yet. Last 7 days: 2,824 belief rows, 2,548 distinct correlation ids, 63 hub turns. All 63 have a belief row. None have a classification row. All 63 have a `thought_decision` slice with regime and mode, so the classifier already fills regime and the publish is the missing step. Last 24 hours: 363 belief rows, 330 correlation ids, 22 hub turns, 0 classification rows, 22 slices with regime. Last 6 hours: 0 hub turns.

## Review findings fixed

- Finding: the new columns were inserted so `__table_args__` sat outside the model class.
  - Fix: indexes moved back inside the class; ALTER statements stay module-level.
  - Evidence: `test_chat_stance_belief_log_sql_shape.py` imports the model and maps every schema field onto a column (8 passed).
- Finding: a publish error inside the PCR try would have been logged as a PCR failure and skipped recall.
  - Fix: publish has its own try, and `publish_chat_stance_classification` still never raises.
  - Evidence: `test_assemble_ships_identity_only_capsule_when_pcr_raises` still passes, and the new grounding test sees a classification call with null anchors.

## Restart required

From the clean primary checkout on `main`, after this merges. sql-writer first, so the new columns exist before new payloads arrive.

```bash
scripts/safe_docker_build.sh orion-sql-writer up -d --build sql-writer
scripts/safe_docker_build.sh orion-cortex-exec up -d --build cortex-exec
```

Hub `stance_react` is published by orion-thought to `orion:cortex:exec:request`. The container on that channel is `orion-athena-cortex-exec` (`EXEC_LANE=legacy`). `cortex-exec-chat` listens on `orion:cortex:exec:request:chat` and, in the 24 hours before this note, ran `chat_quick`, not `stance_react`. Restart the legacy service. The boot ALTER runs when sql-writer starts. Do not run these from a worktree.

## Risks / concerns

- Severity: low
- Concern: post-deploy fill is UNVERIFIED until sql-writer and the legacy cortex-exec restart. The live table still has zero classification rows, which is the pre-change state.
- Mitigation: the bus payload and the Postgres round-trip passed. Re-run the 24-hour query after restart and print hub_turns, with_classification_row, with_regime, and with_mode. hub_turns greater than 0 and with_classification_row of 0 means the legacy executor did not pick up this code, or the stance step failed. with_classification_row greater than 0 and with_regime much smaller means the row landed and the regime was empty. Restarting the chat lane does not fix either.

- Severity: low
- Concern: if the boot ALTER fails, the new sql-writer includes the new columns on every belief insert and Postgres rejects the whole row.
- Mitigation: same `ADD COLUMN IF NOT EXISTS` pattern as `interaction_regime` / `task_mode`. The failure is a warning in the sql-writer log. Check that log after the restart.

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/4430
