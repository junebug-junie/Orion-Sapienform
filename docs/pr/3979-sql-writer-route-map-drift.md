## Summary

- `sync_local_env_from_example.py` now compares JSON object env values **per entry** (route maps and other dict `*_JSON` keys).
- A template kind that is missing from or differs in the live `.env` is printed on its own loud line naming that kind (e.g. `SQL_WRITER_ROUTE_MAP_JSON[memory.field_goals.proposed.v1]`).
- `--check` fails on those entry mismatches even when the branch did not touch the key; host-only live entries are not a failure.
- `SQL_WRITER_ROUTE_MAP_JSON` is in `SYNC_EXACT` so the default sync/check scope actually sees the route map (it was invisible before).
- Regression tests replay the FieldGoalProvenanceLogSQL vs FieldGoalEpisodeSQL drift from issue #3979.

## Outcome moved

Silent local route-map drift (the #3940 / issue #3979 failure mode) becomes a named `--check` failure before `up`, instead of a whole-key diverge that default sync never looked at.

## Current architecture

Local `.env` sync compares whole string values. JSON route maps with host-only extras always looked "diverged" as a blob, or were outside default sync scope entirely (`SQL_WRITER_ROUTE_MAP_JSON` matched no prefix). After #3940, a stale `memory.field_goals.proposed.v1` → `FieldGoalProvenanceLogSQL` entry survived in the live `.env` with nothing naming that kind.

## Architecture touched

- Env sync / deploy gate script only (no service runtime change).
- No schema, bus, or Docker compose changes.

## Files changed

- `scripts/sync_local_env_from_example.py`: per-entry JSON object compare; `SYNC_EXACT` for the route map; `--check` fails on entry drift.
- `tests/scripts/test_sync_local_env_from_example.py`: regression for the FieldGoal route-kind drift and host-extra pass.
- `docs/pr/3979-sql-writer-route-map-drift.md`: this report.

## Schema / bus / API changes

- Added: none
- Removed: none
- Renamed: none
- Behavior changed: none at runtime
- Compatibility notes: `--check` is stricter for in-scope JSON object keys (route-map entry mismatch now exits 1).

## Env/config changes

- Added keys: none
- Removed keys: none
- Renamed keys: none
- `.env_example` updated: no
- local `.env` synced with `python scripts/sync_local_env_from_example.py`: n/a (gate script only)
- skipped keys requiring operator action: none

## Tests run

```text
/mnt/scripts/Orion-Sapienform/.venv/bin/python -m pytest tests/scripts/test_sync_local_env_from_example.py -q --tb=short -p no:cacheprovider
72 passed in 30.70s
```

## Evals run

```text
No eval harness for this sync-script gate. Deterministic regression tests cover the acceptance check.
```

## Docker/build/smoke checks

```text
N/A — script/test only; no image or compose change.
```

## Review findings fixed

- Finding: self-review — branch-touched entry drift must not also list under `entry_differs`.
  - Fix: `check_scope` skips `entry_diverged` labels whose parent key is in `branch_keys`.
  - Evidence: `test_check_fails_naming_stale_route_map_kind` + `test_check_fails_untouched_in_scope_route_map_entry_drift`.

## Restart required

```text
No restart required.
```

## Risks / concerns

- Severity: low
- Concern: `--force-keys SQL_WRITER_ROUTE_MAP_JSON` still replaces the whole map and can drop host-only live entries (pre-existing force behavior).
- Mitigation: operators with host-only route entries should re-add them by hand after force; hold-main still protects origin/main entries until merge.
- Issues opened: none
- Issues closed: Fixes #3979

## PR link

(filled after `gh pr create`)
