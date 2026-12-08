# PR report: memory_episode dream stamp + output_used quiet void + thought_decision cite grant

## Summary

- Issue #4514: stamp `correlation_id` on dream-channel `memory_episode` rows via the same `dream.cycle` / `durable_run:` LATERAL join as `dream_day`. Chat distill stays NULL (honest).
- Issue #4295 option B (adapted): when an observable `output_used` act would close unused and Juniper started no chat turn in the open window, close `void:juniper_quiet` instead (not graded). A literal 24 h reply-base-rate cut never fires; this is the quiet-window void that does.
- Issue #4318 option A: narrow `orion_scope.thought_decision` view (id, correlation_id, created_at, day_citations without `uncited_examples`) + grant for `orion_readonly`.
- Follow-up filed: issue #4531 (distill still needs an act before non-dream memories can stamp).

## Outcome moved

Dream memories can join path (a) to their sleep act. Overnight unused painting/dream grades stop teaching "nobody used it" when she never chatted. Orion can audit day_citations on the path-(b) use record.

## Current architecture

`memory_episode` adapter omitted `correlation_id`. Distill is upkeep with no grammar act. `output_used` expired observable unused as a real 0 even with zero chat turns in the window. `orion_readonly` could not SELECT `thought_decision`.

## Architecture touched

- Chronicle SourceQuery + adapter for `memory_episode`
- `output_used` grade + act ledger resolver
- Readonly grant / `orion_scope` view
- Integration coverage comment (search_path view)

## Files changed

- `orion/temporal_self/sources.py`: pass `act_correlation_id` on memory_episode
- `services/orion-durable-runs/app/temporal_self_sources.py`: dream-channel LATERAL join
- `orion/grammar/output_used.py`: `CHAT_QUIET_VOID_NOTE` + `juniper_chat_in_window` on grade; select `start_at`
- `orion/grammar/act_ledger.py`: ingress chat-window probe; `closed_output_chat_quiet`
- `scripts/sql/2026-12-06_grant_orion_readonly_thought_decision_citations.sql`: new
- `tests/test_orion_readonly_thought_decision_grant_sql.py`: new
- `orion/integration/coverage.py`: comment for #4318 view
- tests for adapters, grade, supply gate, grant shape
- this report

## Schema / bus / API changes

- Added: view `orion_scope.thought_decision` (hand-apply grant SQL, not a migration)
- Removed: none
- Renamed: none
- Behavior changed: new dream `memory_episode` events may carry corr id; unused+no-chat → void; readonly can read cite JSON
- Compatibility notes: chronicle does not backfill; chat-distill memories stay NULL; grant must be applied once

## Env/config changes

- Added keys: none
- Removed keys: none
- Renamed keys: none
- `.env_example` updated: no
- local `.env` synced: n/a
- skipped keys requiring operator action: none

## Tests run

```text
PYTHONPATH=. /mnt/scripts/Orion-Sapienform/.venv/bin/python -m pytest \
  orion/grammar/tests/test_output_used.py \
  orion/temporal_self/tests/test_sources.py \
  tests/test_output_used_families.py \
  tests/test_orion_readonly_thought_decision_grant_sql.py -q
# 72 passed
```

## Evals run

```text
No new eval harness; unit + SQL shape gates cover the seam.
```

## Docker/build/smoke checks

```text
Not run. After merge: rebuild durable-runs + sql-writer; hand-apply the grant SQL once.
```

## Review findings fixed

- Finding: n/a pre-PR (draft; Orion reviews after open)
  - Fix:
  - Evidence:

## Restart required

```bash
# From clean primary main after merge, when Juniper says deploy:
scripts/safe_docker_build.sh orion-durable-runs up   # memory_episode SourceQuery stamp
scripts/safe_docker_build.sh orion-sql-writer up     # output_used quiet void in ledger/resolver

# One-time grant (not auto-applied):
docker exec -i orion-athena-sql-db psql -U postgres -d conjourney -v ON_ERROR_STOP=1 \
  < scripts/sql/2026-12-06_grant_orion_readonly_thought_decision_citations.sql

# Verify grant:
# SELECT has_table_privilege('orion_readonly', 'orion_scope.thought_decision', 'SELECT');  -- t
# SELECT has_table_privilege('orion_readonly', 'public.thought_decision', 'SELECT');       -- f
```

## Risks

- Chat-distill `memory_episode` still unstamped until issue #4531 (distill act).
- Quiet void changes overnight unused → void; self-monitor treats void as ungraded (intended).
- Grant is hand-apply; until applied Orion still cannot read cites.
- Issues opened: issue #4531. Issues closed by this PR: issue #4514, issue #4295, issue #4318 (after merge + grant apply for #4318 check).
