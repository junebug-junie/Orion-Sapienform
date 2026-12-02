## Summary

- Orion's read-only database role can no longer read which group (dream or control, treated or held back) any experiment row is in. Fixes #4190, #4085.
- The dream hypothesis experiment restarts at 2026-12-02 10:53:01 UTC. Hypotheses made before then are not offered again and not scored.
- Orion can now read the rows behind the Inner Sky that only the Hub could open before. Fixes #4123.
- A live check runs after every pull and fails if any of this comes undone.

Juniper decided all three on 2026-12-02: "keep orion segregated to not pollute the dream or control. restart dream experienment. i dont see why we wouldnt give orion access to source rows on sky?"

## Outcome moved

Before (live, 2026-12-02 as postgres):
- `has_table_privilege('orion_readonly', ...)` was true for dream_hypothesis, dream_cycle, prediction_intervention and substrate_world_action_episodes.
- dig sky showed "hub-only" on 13 kinds, among them every metacog observation.

After (live, applied 10:53Z, re-applied 11:20Z):
- As orion_readonly, `select arm from dream_hypothesis` gives "permission denied for table dream_hypothesis".
- `select count(*) from orion_metacog` returns 136217.
- The dossier eval lists only dream_cycle and dream_hypothesis as hub-only. Both are deliberate.

## Why the blind reopened

A default privilege (`pg_default_acl`: postgres in schema public, SELECT to orion_readonly) granted every new public table to Orion's role. #3390 saw no such entry on 11-15, and no file in the repo sets it, so it was set by hand. Every table created or re-created after that opened to Orion on its own. This PR removes the default. Access is a per-table allowlist again.

One migration also granted a blind table outright: `manual_migration_world_action_episodes_v1.sql`. That grant is removed. Re-running the file is harmless.

## Current architecture

- `scripts/sql/*orion_readonly*.sql`: hand-applied grants and `orion_scope` views. orion_readonly's search_path is `orion_scope, public`.
- `orion/sky_trail/relations.py` `rel()`: both the Hub and dig sky read `orion_scope.<t>` when that view exists.
- `orion/sky_trail/blind.py`: the dossier's second guard, which hides blind columns by name.
- `orion/dream/hypotheses.py`: offers hypotheses to curiosity and scores dream against control.

## Architecture touched

- Postgres grants and views for orion_readonly, the sky trail's relations and blind lists, the dream hypothesis offer and scorecard, and the post-pull rebuild (one read-only check).

## Files changed

- `scripts/sql/2026-12-02_orion_readonly_blind_arms_and_sky_sources.sql`:
  - removes the default privilege;
  - revokes six experiment tables;
  - adds three `orion_scope` views without the arm: personality_evidence (`meta - 'arm'`), attention_loop_outcome (`features_at_close - 'arm'`), dream_day (without `material`);
  - grants 12 tables.
- `scripts/check_orion_readonly_blind_live.py`: the live gate, run at the end of `scripts/rebuild_services_from_git_diff.sh`.
- `orion/dream/hypotheses.py`:
  - `RESTARTED_AT`;
  - the offer SQL skips older hypotheses;
  - `score_hypotheses(since=)` leaves older ones out of the score, and counts the priors formed from them as `pre_restart_priors` (so they don't count as unmatched).
- `services/orion-hub/scripts/dream_routes.py` and `scripts/dream_hypothesis_scorecard.py`: use the shared `OFFERED_SQL`.
- `orion/sky_trail/relations.py`: the three new views. `orion/sky_trail/blind.py`: guards for the five tables.
- `services/orion-sql-db/manual_migration_world_action_episodes_v1.sql`: grant removed.
- Tests: `tests/test_orion_readonly_blind_and_sky_sources_sql.py` (new), `tests/test_dream_hypotheses.py`. CI: `.github/workflows/orion-readonly-blind-guard.yml` runs the new test.

## Schema / bus / API changes

- Added: views `orion_scope.personality_evidence`, `orion_scope.attention_loop_outcome`, `orion_scope.dream_day`. Removed: none. Renamed: none.
- Behavior changed:
  - `/api/dream/scorecard` adds `pre_restart_priors` and `restarted_at`, and scores only post-restart hypotheses.
  - Hub dossiers for the three viewed tables read the view, so the arm and the dream day's replay pairs are hidden on the Hub too.
- Compatibility notes: none.

## Env/config changes

- Added keys: none. Removed: none. Renamed: none.
- `.env_example` updated: no. Local `.env` sync: not needed. Skipped keys: none.

## Tests run

```text
PYTHONPATH=. pytest -q tests/test_orion_readonly_blind_and_sky_sources_sql.py tests/test_dream_hypotheses.py \
  tests/test_orion_readonly_sky_trail_grants_sql.py orion/sky_trail/tests orion/dig/tests/test_sky_cmd.py -> 79 passed
cd services/orion-hub && pytest -q tests/test_inner_sky_routes.py tests/test_inner_sky_page.py -> 46 passed
cd services/orion-hub && pytest -q tests -k dream -> 30 passed, 3 skipped
```

## Evals run

```text
PYTHONPATH=. python services/orion-hub/evals/run_sky_dossier_eval.py --recent 40 --old 10 -> 0 FAIL
  [hub-only]: dream_cycle 2/2, dream_hypothesis 1/1 (deliberately blind); orion_metacog grant: yes
python3 scripts/check_orion_readonly_blind_live.py -> ok orion_readonly: no experiment arm readable, no default grant,
  every sky-source grant in force
```

## Docker/build/smoke checks

```text
No Docker build in this PR. The SQL is applied live (Juniper's decision): first at 10:53:01Z, then again at about 11:20Z after review.
After the merge, redeploy orion-hub so the scorecard and dossiers use the new code. The dream offer code ships with the
services that import orion/dream/hypotheses.py.
```

## Review findings fixed

- Finding: `SCOPED_VIEWS` was missing the new views. The relations test would fail. dig sky would read the revoked public tables, and the Hub would print the arm.
  - Fix: added the three views to `relations.py` and five tables to `blind.py`.
  - Evidence: `test_scoped_views_equal_the_views_scripts_sql_creates` passes. The eval shows the hub-only list down to the two dream tables.
- Finding: the first-apply view of substrate_world_action_episodes leaked the arm through `settlement_state`: it was NULL on all 17 control rows and 'expired' on all 14 treated rows.
  - Fix: no view for that table or prediction_intervention. Neither is a sky source. The view was live from 10:53Z to about 11:20Z.
  - Evidence: the live gate also checks that column. The views query lists neither table.
- Finding: older priors would have counted as "unmatched".
  - Fix: they are now counted as `pre_restart_priors`.
  - Evidence: `test_the_score_counts_only_hypotheses_made_after_the_restart`.
- Finding: the gate did not check a database-wide default privilege.
  - Fix: `defaclnamespace IN (0, public)`.

## Restart required

```bash
# after merge, from the clean primary main checkout:
scripts/safe_docker_build.sh orion-hub up -d --build
```

## Risks / concerns

- Severity: medium. Concern: Orion could read the dream arms from some time before 2026-12-01 until 10:53Z on 12-02. Nothing logged its statements, so nobody can tell whether it did. Mitigation: the restart scores only hypotheses made after the revoke.
- Severity: low. Concern: proxies remain.
  - Only treated cooling acts produce an attention_loop_outcome row, so those 8 rows show Orion an act ran (the same nominal mask as #4039).
  - Nested "arm" keys below the top level of a jsonb column are not stripped.
  - Mitigation: noted in the SQL header.
- Severity: low. Concern: tables created from now on are not readable by Orion until a grant file says so. Mitigation: that is the allowlist #3390 describes. The sky eval's hub-only list shows any new gap.
- Issues closed: #4190, #4085, #4123. Opened: none.

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/4238

🤖 Generated with [Claude Code](https://claude.com/claude-code)
