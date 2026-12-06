# PR report: temporal-arc correlation_id stamp + arc provenance

## Summary

- Stamp `correlation_id` on `visual_run`, `dream_cycle`, `dream_day`, `dream_hypothesis`, and `retro_look` experiences so `output_used` path (a) can join (issue #4317).
- Shared `orion.dream.correlation.cycle_correlation_id` (dream service re-exports it).
- Path (a) notes say `via arc-spread` when the winning cite was `|arc:` (issue #4490).
- CI fails if those five adapters omit `correlation_id=` (issue #4508).
- `INTEGRATION_HEADLINE_MODEL_ONLY_SINCE` → 2026-12-06 (PR #4456 deploy day).
- `memory_episode` deferred → issue #4514 (no act-matching column).

## Outcome moved

Painting / dream / retro experiences can carry the same id as their acts. Arc-spread grades are labeled on the outcome note. Live path-(a) proof still needs deploy + morning-after SQL.

## Current architecture

Chronicle adapters for those kinds omitted `correlation_id`. Listed day-one actors could not close on experience_use path (a). USED_NOTE did not distinguish `|arc:` from a model-named cite.

## Architecture touched

- `orion/temporal_self/sources.py` adapters
- `services/orion-durable-runs/app/temporal_self_sources.py` SourceQuery SELECTs
- `orion/grammar/output_used.py` note / use_path
- `orion/dream/correlation.py` (new shared helper)
- Gate tests in `tests/test_output_used_families.py`

## Files changed

- `orion/dream/correlation.py`: shared cycle↔act id
- `services/orion-dream/app/act_emit.py`: import shared helper
- `orion/temporal_self/sources.py`: stamp five kinds
- `services/orion-durable-runs/app/temporal_self_sources.py`: select act ids for visual_run / dream_day
- `orion/grammar/output_used.py`: USED_ARC_NOTE + experience_arc path
- `orion/integration/coverage.py`: since-date 2026-12-06
- `scripts/sql/pr4456_output_used_arc_path_morning_after.sql`: accept arc note stem
- tests for adapters, grade note, and #4508 / #4490 gates
- this report

## Schema / bus / API changes

- Added: none
- Removed: none
- Renamed: none
- Behavior changed: new experiences of the five kinds get `correlation_id`; resolver notes arc-spread on path (a)
- Compatibility notes: chronicle never rewrites stored events; only new rows after deploy get the stamp

## Env/config changes

- Added keys: none
- Removed keys: none
- Renamed keys: none
- `.env_example` updated: no
- local `.env` synced: n/a
- skipped keys requiring operator action: none

## Tests run

```text
PYTHONPATH=. .venv/bin/python -m pytest \
  orion/grammar/tests/test_output_used.py \
  orion/temporal_self/tests/test_sources.py \
  tests/test_output_used_families.py -q
# 65 passed

PYTHONPATH=. .venv/bin/python -m pytest \
  services/orion-dream/tests/test_dream_cycle_act.py -q
# 13 passed
```

## Evals run

```text
No new eval harness for this seam; unit + AST gate cover the contract.
```

## Docker/build/smoke checks

```text
Not run (no compose/env change). Deploy only when Juniper says so, from clean primary main.
```

## Review findings fixed

- Finding: n/a pre-PR (draft; Orion reviews after open)
  - Fix:
  - Evidence:

## Restart required

```bash
# After merge, from clean primary main only when Juniper says deploy:
# rebuild durable-runs (chronicle SourceQuery + adapters via image),
# sql-writer (output_used resolver), and any image that vendors orion.temporal_self / orion.grammar.
```

## Risks

- Live path (a) stays UNVERIFIED until morning-after SQL returns ≥1 row after deploy.
- `memory_episode` still unstamped (issue #4514).
- dream_day join depends on `grammar_acts.object_ref = 'durable_run:' || run_id`; verified live for recent days.
- Issues opened: issue #4514. Issues closed by this PR: issue #4317, issue #4508, issue #4490 (after merge). Do not treat closed issue #4120 as path-(a) live proof until morning-after paste.
