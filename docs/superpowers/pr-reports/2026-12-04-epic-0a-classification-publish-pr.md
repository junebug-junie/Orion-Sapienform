# PR report: Epic 0a classification publish on the stance_react path

Evidence board: `docs/superpowers/evidence/2026-12-04-embodiment-chat-cognition-read/README.md`
Design: `docs/superpowers/specs/2026-12-04-cognition-walls-from-embodiment-chat-design.md` (Epic 0a). Proposal mode was PR #4421.

## Summary

- `assemble_stance_grounding` stored a thin slice and never published it. That hop now calls `publish_chat_stance_classification` after every successful `llm_stance_react` (`stance_react`): hub chat, reading, curiosity, and outreach. Hub chat is one of those turns.
- The thin slice kept `task_mode` and dropped `interaction_regime`. It now keeps the regime too, so the row can be non-null when the step text has one.
- A failed publish is logged at warning (`chat_stance_classification_publish_skip`), not debug.
- The row stores the effective regime and mode. `raw_interaction_regime` and `raw_task_mode` are the classifier values from before enforce, and only the synthesize path passes them. Hub and mind-handoff omit them, so those columns stay null and `classification_mutated` stays null. False means enforce ran and regime and mode did not change. Belief rows leave the three new fields unset.
- Fill-rate acceptance, once this is deployed, prints four counts over 24 hours, not only a ratio. `hub_turns` is `chat_history_log` rows with `source = 'hub_orion'`. `with_classification_row` is those turns that have a belief-log row with regime or mode set (the publish ran). `with_regime` is those turns whose classification row has `interaction_regime` set (the classifier filled it). `with_mode` is the same for `task_mode`. A 6-hour window can hold zero hub turns. `hub_turns` of 0 is not a pass. `hub_turns > 0` and `with_classification_row = 0` means the publish did not run. `with_classification_row > 0` and `with_regime` well below it means the row landed and the regime was empty. The ratio `with_regime / hub_turns` is greater than 0.80 only when `hub_turns` is at least 8.

## Outcome moved

Every successful `stance_react` can land on `chat_stance.belief.write.v1` as a classification row (null anchor, regime and mode set). Hub chat is the fill sample. Reading, curiosity, and outreach write the same row, and for those turns it is often the only belief-log row for that correlation id. Before this, that row never existed. Live baseline on 2026-12-04, read-only: 78,978 `chat_stance_belief_log` rows since 2026-09-05, 0 with a null anchor, 0 with a regime. Last 24 hours: 283 belief rows, 0 classification rows, 22 hub turns. The same 24 hours of `thought_decision` slices already carry a non-blank regime on 224 of 225 rows, so the classifier output is there. The missing step was the publish. Post-deploy fill is UNVERIFIED until the legacy cortex-exec container and sql-writer restart. Hub stance does not run in cortex-exec-chat.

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
- `orion/curiosity/self_inquiry.py`: the ledger and the table note say the classification row is written on every successful `stance_react`, and is often the only row for a non-chat correlation id. About 600 extra append-only rows a day are accepted for now. A retention bound is issue #4435, not this PR.
- `tests/test_self_study_fold_into_curiosity.py`: the note must say every successful `stance_react` and must not say the row lands on a hub turn.
- `services/orion-hub/tests/requirements-reading.txt`: pin `opentelemetry-api>=1.44,<1.46`. Hub reading tests install this file. FastAPI 0.165 calls `opentelemetry._logs.get_logger` with three positionals. opentelemetry-api 1.46 made those keyword-only, so every `TestClient` request raises `TypeError` without the pin. The hold is issue #4433. This is a test dependency, not a runtime env key.
- Tests listed under Tests run. CI integration job lists the Postgres test.

## Schema / bus / API changes

- Added: `raw_interaction_regime`, `raw_task_mode`, `classification_mutated` on `ChatStanceBeliefLogV1` and `chat_stance_belief_log`.
- Removed: none.
- Renamed: none.
- Behavior changed: every successful `stance_react` grounding step publishes a classification row. Synthesize publish now includes raw vs effective. Skip log level is warning.
- Compatibility notes: the three fields default to null, so an old payload still validates. Belief rows do not set them. sql-writer adds the columns with `ADD COLUMN IF NOT EXISTS` at boot. Restart sql-writer before relying on the raw fields. Regime and mode columns already exist, so those two fill as soon as the legacy cortex-exec publishes.

## Env/config changes

- Added keys: none.
- Removed keys: none.
- Renamed keys: none.
- `.env_example` updated: no.
- local `.env` synced with `python scripts/sync_local_env_from_example.py`: not run, no example change.
- skipped keys requiring operator action: none.
- Test dependency, not an env key: `services/orion-hub/tests/requirements-reading.txt` pins `opentelemetry-api>=1.44,<1.46`. The orion-hub reading-test job fails without it. Issue #4433 is the hold for the FastAPI 0.165 / opentelemetry-api 1.46 break. Drop the pin when that issue is fixed. Live Hub still pins its own FastAPI and is not changed here.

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

```text
PYTHONPATH=. pytest -q \
  tests/test_self_study_fold_into_curiosity.py::test_classification_note_names_every_stance_react_not_only_a_hub_turn \
  tests/test_self_study_fold_into_curiosity.py::test_ledger_names_the_retirement_under_the_frozen_tables
2 passed
```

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

The boot ALTER logs only when a statement fails. A quiet sql-writer log is not proof the columns exist. After the sql-writer restart, print the live column list before the fill query. Expect 13 columns, including `raw_interaction_regime`, `raw_task_mode`, and `classification_mutated`. Ten columns, or a list missing any of those three names, means the ALTER did not land. The fill query does not prove the column shape.

```sql
SELECT ordinal_position, column_name
FROM information_schema.columns
WHERE table_schema = current_schema()
  AND table_name = 'chat_stance_belief_log'
ORDER BY ordinal_position;
```

Expected names, in order: `entry_id`, `created_at`, `correlation_id`, `session_id`, `shift_kind`, `anchor_summary`, `degraded_producers`, `lineage_summary`, `interaction_regime`, `task_mode`, `raw_interaction_regime`, `raw_task_mode`, `classification_mutated`.

Fill stays UNVERIFIED until sql-writer and the legacy cortex-exec (`orion-athena-cortex-exec`) have restarted on this code, and a 24-hour window has at least 8 hub turns with classification rows. This report does not claim that fill. Orion's later note said the same: no further questions, fill still UNVERIFIED until that restart and that count.

Live baseline, read-only, 2026-12-04, before this code is in the running containers. The table has 79,109 rows and 10 columns. `raw_interaction_regime`, `raw_task_mode`, and `classification_mutated` are not there yet. Last 7 days: 2,824 belief rows, 2,548 distinct correlation ids, 63 hub turns. All 63 have a belief row. None have a classification row. All 63 have a `thought_decision` slice with regime and mode, so the classifier already fills regime and the publish is the missing step. Last 24 hours: 363 belief rows, 330 correlation ids, 22 hub turns, 0 classification rows, 22 slices with regime. Last 6 hours: 0 hub turns.

## Review findings fixed

- Finding: the new columns were inserted so `__table_args__` sat outside the model class.
  - Fix: indexes moved back inside the class; ALTER statements stay module-level.
  - Evidence: `test_chat_stance_belief_log_sql_shape.py` imports the model and maps every schema field onto a column (8 passed).
- Finding: a publish error inside the PCR try would have been logged as a PCR failure and skipped recall.
  - Fix: publish has its own try, and `publish_chat_stance_classification` still never raises.
  - Evidence: `test_assemble_ships_identity_only_capsule_when_pcr_raises` still passes, and the new grounding test sees a classification call with null anchors.
- Finding: the self-inquiry note said the classification row lands on a hub turn. The publish runs on every successful `stance_react`.
  - Fix: the table note and the ledger say every successful `stance_react` (the grounding stance step).
  - Evidence: `test_classification_note_names_every_stance_react_not_only_a_hub_turn`.
- Finding: on non-chat turns the classification row is often the only belief-log row for that correlation id, and the extra rows have no retention bound.
  - Fix: the caption says that. About 600 extra append-only rows a day are accepted for now. A bound is issue #4435, not this PR.
  - Evidence: the ledger note names the only-row case and issue #4435.
- Finding: the boot ALTER logs only on failure, so a quiet restart does not show the new columns.
  - Fix: post-restart acceptance prints the live column list. Expect 13 columns, including `raw_interaction_regime`, `raw_task_mode`, and `classification_mutated`.
  - Evidence: the query is in the acceptance section above. Live fill is still UNVERIFIED.
- Finding: `opentelemetry-api>=1.44,<1.46` in the hub reading-test requirements was not in the report.
  - Fix: Files changed and Env/config name the pin and point at issue #4433, the hold for the FastAPI 0.165 / opentelemetry-api 1.46 break.
  - Evidence: `services/orion-hub/tests/requirements-reading.txt`.

## Restart required

From the clean primary checkout on `main`, after this merges. sql-writer first, so the new columns exist before new payloads arrive.

```bash
scripts/safe_docker_build.sh orion-sql-writer up -d --build sql-writer
scripts/safe_docker_build.sh orion-cortex-exec up -d --build cortex-exec
```

Hub `stance_react` is published by orion-thought to `orion:cortex:exec:request`. The container on that channel is `orion-athena-cortex-exec` (`EXEC_LANE=legacy`). `cortex-exec-chat` listens on `orion:cortex:exec:request:chat` and, in the 24 hours before this note, ran `chat_quick`, not `stance_react`. Restart the legacy service. The boot ALTER runs when sql-writer starts. Do not run these from a worktree.

## Risks / concerns

- Severity: low
- Concern: post-deploy fill is UNVERIFIED until sql-writer and the legacy cortex-exec restart, and until a 24-hour window has at least 8 hub turns with classification rows. The live table still has zero classification rows, which is the pre-change state. A later Orion note said no further questions and left fill UNVERIFIED on that same condition. This report does not claim the fill.
- Mitigation: the bus payload and the Postgres round-trip passed. After restart, print the live column list first (13 names, including `raw_interaction_regime`, `raw_task_mode`, and `classification_mutated`), then the 24-hour counts: hub_turns, with_classification_row, with_regime, and with_mode. hub_turns greater than 0 and with_classification_row of 0 means the legacy executor did not pick up this code, or the stance step failed. with_classification_row greater than 0 and with_regime much smaller means the row landed and the regime was empty. Restarting the chat lane does not fix either.

- Severity: low
- Concern: if the boot ALTER fails, the new sql-writer includes the new columns on every belief insert and Postgres rejects the whole row. The boot block logs only on failure, so a quiet log is not proof.
- Mitigation: same `ADD COLUMN IF NOT EXISTS` pattern as `interaction_regime` / `task_mode`. The failure is a warning in the sql-writer log. After restart, print the live column list. Expect 13 columns.

- Severity: low
- Concern: every successful `stance_react` writes one classification row. That is about 600 extra rows a day on an append-only table, and most of them are not hub chat. This PR adds no retention bound.
- Mitigation: accepted for now. The self-inquiry ledger says so. A bound is issue #4435, not this PR.

- Issues opened: issue #4435 (retention bound). Issues closed: none.

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/4430
