## Summary

**Round 2 (2026-12-02 evening; applied live at 22:28Z).** Orion's review and the unattended follow-up run found two more readable experiment arms. Both are closed, and the live check now looks inside stored data:
- The town-hold experiment's whole on/off plan was readable in `prediction_experiment.design.arms`. Orion found it and chose not to read the values. The table is revoked, and its old grant is removed from `manual_migration_prediction_v1.sql`. Fixes #4278.
- The three-arm curiosity test's arm sat one level down in `personality_evidence.meta.choice_situation.curiosity_arm`. The view now drops that path. Fixes #4302.
- The live check sweeps every JSON column Orion can read for a key named `arm`, `arms` or `*_arm(s)` at any depth, including JSON stored inside a string. It reads the last day of rows plus a sample of the whole table. A column it cannot finish fails the check; it is never counted as passed. Fixes #4279.
- It also fails when Orion can read a table that no grant file names. `scripts/sql/2026-12-02_grant_orion_readonly_working_set.sql` names the 17 tables Orion already read with no file behind them. Fixes #4280.
- The check writes one `BLIND_GATE ok|failed ...` line to the post-pull run log, and two identical failures in a row reach the session-start report (`scripts/check_rebuild_log.py`). Fixes #4303.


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
Round 2: the same files plus tests/scripts/test_check_rebuild_log.py and tests/test_orion_readonly_view_deploy_pg.py -> 119 passed
cd services/orion-hub && pytest -q tests/test_inner_sky_routes.py tests/test_inner_sky_page.py -> 46 passed
cd services/orion-hub && pytest -q tests -k dream -> 30 passed, 3 skipped
```

## Evals run

```text
Round 2, live 22:59Z: check_orion_readonly_blind_live.py --line -> failed reason=unnamed_grant (only the two tables from the other session's unmerged branch; no arm column, no arm key).
As orion_readonly: select count(*) from prediction_experiment -> permission denied; personality_evidence rows with choice_situation.curiosity_arm -> 0.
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

## Orion review of #4238, round 3 (thread 15d0679a1252)

- Q1 (the running Hub is behind the database): true. The Hub image was built 2026-12-02 22:21Z and the views were applied at 22:28Z. Until #4238 merges and `orion-hub` is rebuilt, the running Hub reads `public.personality_evidence`, `public.attention_loop_outcome` and `public.dream_day` as postgres with no blind entry. `dig sky` from the main checkout gets a permission error instead of the "hidden" marker. Only merge and rebuild close this. No pre-restart hypothesis can be offered in the meantime: 0 hypotheses are unoffered and unexpired (the newest expired 2026-11-23).
- Q2 (live grant before its file is on main): accepted on the record. The reverse check is the rule: it fails on every pull (`BLIND_GATE` line) until the file is on main. The two tables are granted in PR #4316.
- Q3 (sweep coverage): fixed. The whole-table sample is now `ORDER BY random()`, so it no longer reads only the oldest rows. The line now reports `columns=117 rows_read=…`. A scheduled `--full` pass and key paths are in ticket #4334.
- Q4 (one slow column loses everything): fixed. Each column runs in its own psql call, 6 at a time, with its own timeout. A slow column is reported as `unswept` and other findings are kept. Measured on the live DB: 27-38 s per run. The wrapper timeout is now 1500 s.
- Q5 (one ticket per nested key): fixed. `orion_scope.strip_arm_keys(jsonb)` drops every arm-shaped key at any depth, with the gate's name rule. Both jsonb views use it. Applied live 2026-12-03 01:28Z; 0 arm keys through the view. Findings still give only the key name (ticket #4334).
- Q6 (unreadable birth time): fixed, fail closed. Test `test_a_row_with_no_readable_birth_time_is_not_scored`. Live: 0 nulls in 425 offered rows.
- Q7 (when the dream lane answers): not soon. Before the restart, offers ran at about 7.6 a day, which would reach 20 dream offers in about 3.5 days. But no dream cycle has made a hypothesis since 2026-11-20: 20 cycles since 11-21, 0 hypotheses, 77 pairs judged "no link". Ticket #4331. Pre-restart priors stay live in Orion's graph; retiring them is Juniper's call in #4281.
- Full-sweep finds from round 2: `prediction_effect_estimate.details` keeps per-block arms of a finished experiment. It is allowed with a reason, and `analyze_experiment` now refuses until every design block has ended (test `test_a_running_design_is_never_analyzed`). In Orion's own turn records (`cockpit_turn_sighting`, `cognition_traces`, `grammar_events`, `harness_turn_trace`), every hit checked was escaped text: quoted source code or tool commands. In those columns only a structural key counts now.

## Review findings fixed

- Finding (code review subagent, round 3): tables over 1 GB lost their recent window.
  - Fix: the newest 300 rows by the time column plus 300 sampled rows. Evidence: test `ORDER BY ts DESC LIMIT 300`.
- Finding (round 3): the effect-estimate allowance did not need a finished experiment.
  - Fix: `analyze_experiment` refuses while any design block is unfinished. Evidence: `test_a_running_design_is_never_analyzed`.
- Finding (round 3, minor): `--full` had no client timeout. Fix: 7200 s per column.
- Finding (round 3, minor): the run time was close to the wrapper's 1000 s limit. Fix: 6 workers and 1500 s; measured 27-38 s.
- Finding (round 3, minor): the strip function does not parse JSON kept as a string. Fix: the comment says so; the sweep still flags it.
- Finding (round 3, minor): "(n rows)" was really a count of matches. Fix: the label now says "matches".

- Round 2 code review (subagent), six findings, all fixed:
  - A failed sweep section could be credited to the next column, because the error went to stderr and the marker sat in the stdout buffer. Fix: each section now ends with `\if :ERROR` and an `@@end i ok|err` line on stdout. A section counts only on `ok`. Test: `test_the_sweep_finds_a_nested_or_renamed_arm_key_and_keeps_the_allowed_ones`.
  - An unswept column passed silently, and names went into the script unquoted. Fix: unswept now fails (`reason=unswept`), and names are built with `format('%I.%I')` and `quote_ident`.
  - On athena, a missing sql-db container read as an expected skip. Fix: the check uses `this_host_runs_sql_db()`, so only a host without sql-db in its deploy list skips.
  - Only the last day of rows was swept. Fix: it also takes a whole-table sample (`TABLESAMPLE SYSTEM (1)`), and `--full` reads every row.
  - Arm keys inside JSON stored as a string were missed, and so were column-level grants. Fix: the key pattern allows a backslash before each quote, and the sweep selects columns by `has_column_privilege`. JSON kept in plain text columns is still not swept (noted in the gate's docstring).
  - The grant parser could read past a `;` into the next statement. Fix: it stops at `;` and skips block comments. Test: `test_the_grant_parser_stops_at_each_statement_and_skips_comments`.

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
- Severity: low. Concern: the content sweep does not read JSON kept in plain text columns. Mitigation: arm columns are also checked by name. Noted in the gate.
- Severity: low. Concern: another session's branch (`fix/orion-readonly-attention-grant`) granted `substrate_attention_self_model` and `substrate_goal_provenance_streak` live before it merged. The check reports them as unnamed until that branch lands on main. Its first live run caught this, which is what the check is for.
- Issues closed: #4190, #4085, #4123, #4278, #4279, #4280, #4302, #4303. Opened: none. Still waiting on Juniper: #4281 (re-minted dream hypotheses), #4039 (the treated-only cooling-act rows).

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/4238

🤖 Generated with [Claude Code](https://claude.com/claude-code)
