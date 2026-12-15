## Summary

- One shared rule for code-expanded experience cites (`|seed:` / `|arc:`): each consumer names which marks it refuses.
- Headline use rate and Prime hunger count model-named cites only (Fixes issue #4186).
- `output_used` grading accepts arc cites and still refuses seed cites (Fixes issue #4120); rollout gate matches.
- Sky trail and Inner Sky label arc cites as code-via-arc, not the organ's own use (Fixes issue #4241).
- Via-seed / via-arc lines count distinct experiences beside uses (Fixes issue #4242).

## Outcome moved

Code-written cites no longer inflate the headline integration rate, while painting/dream/retro `output_used` bets can grade "used" through any stance that names an arc (not only Juniper chat). Sky/Inner Sky stop mislabeling arc cites as model choices.

## Current architecture

`CODE_CITE_MARKS` held `|seed:` and `|arc:`. Headline coverage used `sql_not_seed_cite` (arc stayed in the rate). `output_used` and Prime hunger used `sql_model_cite` (both refused). The rollout gate hardcoded an arc refuse and did not refuse seed. Sky/Inner Sky/`split_citing_ref` only knew the seed mark. Via lines counted rows, not distinct experiences. Live 14-day census (2026-12-06): arc=109, seed=8, field_goal=0 — there is no `field_goal` mark in code.

## Architecture touched

- Shared helpers in `orion/schemas/temporal_self.py`
- Act grading: `orion/grammar/output_used.py`, rollout gate eval
- Integration coverage SQL + report script
- Sky trail resolve, Hub Inner Sky routes/JS, dig organ roundup

## Files changed

- `orion/schemas/temporal_self.py`: `sql_refuse_code_marks`; marks colocated; `split_citing_ref` returns `(run_ref, mark, via_ref)`
- `orion/grammar/output_used.py`: seed-only refuse; arc cites grade used
- `orion/grammar/evals/output_used_rollout_gate.py`: same seed-only refuse
- `orion/integration/coverage.py`: headline uses `sql_model_cite`; via SQL gains `experiences`
- `scripts/report_integration_coverage.py`: print experiences; arc out of rate wording
- `orion/sky_trail/resolve.py`, Hub Inner Sky routes/JS: arc via labeling
- `orion/dig/organs.py`: via-arc line + distinct experience counts
- Tests for the above

## Schema / bus / API changes

- Added: `sql_refuse_code_marks`; `split_citing_ref` third return (`mark`); Inner Sky cite shape fields `via=arc` and `arc_ref`
- Removed: none
- Renamed: none
- Behavior changed: headline rate excludes arc; `output_used` accepts arc; sky/inner-sky/dig treat arc as code-written
- Compatibility notes: dig/report via tuples widen with an `experiences` count (additive)

## Env/config changes

- Added keys: none
- Removed keys: none
- Renamed keys: none
- `.env_example` updated: no
- local `.env` synced: n/a
- skipped keys requiring operator action: none

## Tests run

```text
PYTHONPATH=. pytest orion/temporal_self/tests/test_arc_use.py::test_the_arc_markers_are_the_ones_every_reader_matches \
  orion/sky_trail/tests/test_resolve.py -k 'seed_cite or arc_cite' \
  tests/test_report_integration_coverage.py \
  orion/dig/tests/test_organs.py -k 'seed_cite or arc_cite or what_it_cited' -q
→ 8 passed

PYTHONPATH=. pytest services/orion-hub/tests/test_inner_sky_routes.py -k 'seed_cite or arc_cite' -q
→ 2 passed

node --test services/orion-hub/static/js/inner-sky-core.test.js
→ 18 passed

ORION_SQL_WRITER_TEST_DATABASE_URI=postgresql://postgres:postgres@127.0.0.1:55432/conjourney \
PYTHONPATH=. pytest services/orion-sql-writer/tests/test_output_used_acts_integration.py -k 'seed_cite or arc_spread' -q
→ 2 passed (seed not a use; arc is a use)
```

## Evals run

```text
No new eval harness for this seam. Rollout gate SQL string pinned to match output_used.
```

## Docker/build/smoke checks

```text
No image rebuild in this PR. After merge, deploy hub + durable-runs (+ sql-writer resolver path already shares the grammar package) from clean main.
```

## Review findings fixed

- Finding: (pre-PR self-check) rollout gate refused arc but not seed, disagreeing with `output_used` after the flip.
  - Fix: both use `sql_not_seed_cite`.
  - Evidence: gate module `.replace("__NOT_SEED_CITE__", sql_not_seed_cite(...))`; unit pin in `test_arc_use.py`.
- Finding: decisions named `field_goal` but no mark exists live or in `CODE_CITE_MARKS`.
  - Fix: documented; nothing extra to exclude until a mark is added.
  - Evidence: live census 0 `|field_goal:` in 14 days; comment on issue #4186.

## Restart required

After Juniper merges, from the clean primary `main` checkout (not between 07:00–08:30Z; tell Juniper first):

```bash
ORION_ALLOW_SHARED_CHECKOUT_WRITE=1 scripts/safe_docker_build.sh orion-hub up -d --build
ORION_ALLOW_SHARED_CHECKOUT_WRITE=1 scripts/safe_docker_build.sh orion-durable-runs up -d --build
ORION_ALLOW_SHARED_CHECKOUT_WRITE=1 scripts/safe_docker_build.sh orion-sql-writer up -d --build
```

## Risks / concerns

- Severity: medium
- Concern: headline experience use rate will drop on the day this deploys (arc share leaves the rate). That is a definition change, not a regression.
- Mitigation: via-arc line stays; pre-deploy headline baselines are in `docs/superpowers/evidence/2026-12-06-pr4456-integration-rate-baseline.json` (14 d, queried 2026-12-06). Dig/report footnote the definition change from `INTEGRATION_HEADLINE_MODEL_ONLY_SINCE` (2026-12-07, deploy UNVERIFIED). Also closed issue #4094 (weight (a) does not widen) and issue #4091 (dream.carry verified live) outside this PR.

## Issues opened / closed

- Closes via Fixes: issue #4186, issue #4120, issue #4241, issue #4242
- Closed separately with evidence: issue #4094, issue #4091
- Comment on issue #4295: arc grading lands here

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/4456
