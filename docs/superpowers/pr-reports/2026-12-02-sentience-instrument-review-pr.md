# fix(sentience): re-review five stale instrument unlock narratives

Fixes #4155

## Summary

- The CI step "Sentience program instrument manifest (static lane)" failed on main and every PR: five unlock narratives in `orion/sentience_striving_program/instruments.yaml` passed the 90-day review window.
- Each of the five was re-read against current code and live rows, not just re-dated. Four narratives were stale and are corrected; all five get `last_reviewed: 2026-12-02`.
- `ast_hot_reducer/narrative_diversity` now counts narrative shapes (quoted ids and numbers masked), because the raw count rose about one per tick and could never hold.
- `branch_coverage` and `curiosity_worldview/not_self_grading` re-recorded from live data.

### Review note per instrument

- **ast_hot_reducer**: STALE. The narrative is no longer "a fixed template with one substituted slot": twelve cause sentences since 2026-09-04 and a no-winner sentence since 2026-10-10; live it has 9 shapes. `top_down_override` now fires (141 of 2,851 retained rows). All prediction-error domains are retired, so its PE fields read None by design. `field_salience_only` has still never fired.
- **prediction_error_domains**: Mostly accurate (retirement chain through 2026-11-24 checked). Added what the module still holds and why it is not a prediction error: codebase churn (node retired) and camera picture-change size (feeds camera scene change, #3827). Alarms left the PE slot 2026-11-24.
- **goal_provenance**: STALE. `PREDICTION_ERROR_NATIVE_TARGETS` is empty since 2026-11-24, so no body signal can name a goal. Live 24 h attention-runtime log: winners are only `world:chat`, `node:substrate.perception`, `node:prediction.room_joint`; zero body goals (was 6,005 of 6,005 body goals on 2026-11-10).
- **emergent_clustering_probe**: STALE by omission. Still AMBIGUOUS, never re-run, script unchanged since 2026-07-21. Both old runs were dominated by now-retired `node:substrate.*` nodes. Live 72 h (corrected after Orion's review): 12 targets, none retired, 51% of frames empty (8-87% per hour). A re-run is a new baseline.
- **curiosity_worldview**: STALE on one line. "Contributes nothing to O3" is wrong since 2026-09-06: the curiosity lane of `attention_schema_surface` reports which prior a run tested. Detector re-read live: still PASS (330 runs with a revision, 129 downward revisions, 51 refuted priors). Removed the claim that README 15d is still wrong (it was fixed).

## Outcome moved

The static CI gate exits 0 again, and the five narratives match the code and live data as of 2026-12-02.

## Current architecture

`scripts/check_sentience_instruments.py` reads `instruments.yaml`. The static lane fails when any `last_reviewed` is older than `review_max_age_days` (90). The full lane also runs each SQL claim against live Postgres and flags drift.

## Architecture touched

Manifest data only. No code, schema, bus, env, or Docker change.

## Files changed

- `orion/sentience_striving_program/instruments.yaml`: corrected narratives, review dates, re-recorded claims, `narrative_diversity` SQL now counts shapes.
- `docs/superpowers/pr-reports/2026-12-02-sentience-instrument-review-pr.md`: this report.

## Schema / bus / API changes

- Added: none
- Removed: none
- Renamed: none
- Behavior changed: `narrative_diversity` claim measures template shapes, not raw distinct strings, and (Orion round 2) holds while the 7-day shape count is between 4 and 20, not equal to 9. Three of the 9 shapes occurred on 2026-11-26 only, so equality would drift for retention reasons. Under 4 is the one-sentence failure; over 20 is a mask leak.
- Who runs the full lane: nobody on a schedule. It runs by hand (`make check-sentience-instruments`) and each time someone opens the Hub page `/sentience-program`, which re-runs the SQL claims live. CI runs only `--static-only`, where SQL claims are SKIPPED. #4222 is the ticket for a scheduled run that alerts on DRIFT.
- Compatibility notes: none

## Env/config changes

- Added keys: none
- Removed keys: none
- Renamed keys: none
- `.env_example` updated: no
- local `.env` synced with `python scripts/sync_local_env_from_example.py`: not needed
- skipped keys requiring operator action: none

## Tests run

```text
python3 scripts/check_sentience_instruments.py --static-only   -> exit 0 ("All claims hold.")
.venv/bin/python -m pytest orion/sentience_striving_program/tests -q   -> 24 passed
git diff --check   -> clean
```

## Evals run

```text
.venv/bin/python scripts/check_sentience_instruments.py --report   (full lane, live Postgres)
  narrative_diversity ok (9), branch_coverage ok (2)
  round 2, evaluate_claim live: narrative_diversity HOLDS (True: count in 4..20), branch_coverage HOLDS (2)
  2 DRIFT on instruments outside this PR: cortex_lane_is_constant (2 -> 8),
  runs_resumed (2 -> 41). Filed #4195.
Live read-only checks: substrate_attention_self_model, substrate_attention_frames,
substrate_goal_provenance_streak, attention-runtime logs (24 h), FalkorDB orion_worldview.
```

## Docker/build/smoke checks

```text
Not relevant: manifest data only.
```

## Review findings fixed

Code review subagent: no material findings. It confirmed every dated claim from git history, confirmed that YAML parses the new SQL into valid Postgres and that it returns 9 live, and found the note on the changed meaning honest.

- Finding (nit): the branch_coverage note blamed the empty domain set for `field_salience_only` firing only on a stale broadcast lane. That was always true.
  - Fix: reworded to "fires only when the broadcast lane is stale or absent (unchanged)".
  - Evidence: `attention_self_model.py` elif order.
- Finding (minor omission): `prediction_error.py` also still holds `vision_channel_staleness_pressure`, which is live.
  - Fix: named in the prediction_error_domains narrative as an age, not a forecast.
  - Evidence: callers in substrate-runtime worker and `vision_organ_loop/extract.py`.

## Restart required

```text
No restart required.
```

## Risks / concerns

- Severity: low
- Concern: `narrative_diversity` now asks a different question. A future template change will (correctly) drift it.
- Mitigation: the note records the change and the old raw values.
- Issues opened: #4195 (two other full-lane drifts, not in CI), #4221 (Orion's read role cannot read the O3 tables, needs-juniper), #4222 (full-lane drift and manual claims never re-run automatically). Issues closed: #4155.

## Orion review round 1 (fixed)

- Shape mask now also masks the unread-source list; both claims pin `WHERE created_at > now() - interval '7 days'` (retention is 168 h). Still 9 and 2 live. Per-day shapes are 4-7; the note says any move, up or down, is a DRIFT on purpose.
- Clustering narrative re-read over 72 h instead of 6 h (the 6 h target list was too narrow).
- not_self_grading note lists the full status tail and says why a new status word cannot zero the downward-revision leg.

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/4196

## Orion round 2 on #4196 (keep-up run, standing in for the author session)

- Manifest-only edits now run the mask test: `retired-pe-guards.yml` triggers on `orion/sentience_striving_program/instruments.yaml` (pull_request and push).
- The mask test now reads all three masks out of the claim's SQL, in the order Postgres applies them, and fails if any is dropped, edited or reordered. Mutation check: replacing the number mask in the YAML makes it fail.
- `narrative_diversity` SQL returns `(in_band, n)`. `evaluate_claim` keeps an optional second column as `ClaimResult.context` and adds "value behind it: n" to the detail, so a drift shows 3 vs 783. New tests in `test_instruments.py`. Live run of the new SQL is UNVERIFIED (this run had no database access).
- The 9 shape strings are not recorded yet: #4297 (follow-up). Orion's read access waits on #4221 (needs-juniper).
