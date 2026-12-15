## Summary

- Orion's read role (`orion_readonly`) can now read `substrate_attention_self_model` and `substrate_goal_provenance_streak`.
- So Orion can re-run its own O3 attention claims (`narrative_diversity`, `branch_coverage` in `orion/sentience_striving_program/instruments.yaml`) exactly as written.
- The grant is a hand-applied file in `scripts/sql/`, like every earlier `orion_readonly` grant. GRANT is not on the post-pull auto-apply allowlist, so it is not a migration.
- Applied live 2026-12-02 with Juniper's approval ("fix permission denied").
- Fixes #4221.

## Outcome moved

Before: as `orion_readonly`, `select count(*) from substrate_attention_self_model` failed with permission denied. Orion could not check the attention claims it reviews.
After: both instrument SQLs return numbers as `orion_readonly` (`narrative_diversity` -> `t|9`, `branch_coverage` -> `2`).

## Current architecture

- Orion's SQL tool and dig kit run as `orion_readonly` (`orion/curiosity/sandbox_env.py`). Its search_path is `orion_scope, public`.
- Access is a per-table allowlist. Grants live in `scripts/sql/*grant_orion_readonly*.sql`. `orion_scope` views of the same name are used only to hide experiment arms (`2026-11-18_blind_experiment_arms_orion_readonly.sql`).
- The database-wide default privilege that used to open every new table was removed live by #4238 (`pg_default_acl` now holds only the analytics schema's entry). So every new table arrives closed.

## Architecture touched

- Live Postgres privileges on two tables. No service code, no bus, no schema change.

## Files changed

- `scripts/sql/2026-12-02_grant_orion_readonly_attention_self_model.sql`: the grant, with live evidence, apply, undo and verify lines.
- `tests/test_orion_readonly_attention_self_model_grant_sql.py`: pins the grant shape and checks that every table the two O3 claims read (parsed from `instruments.yaml`) is granted. If the claim SQL moves to a new table, the test fails.
- `.github/workflows/retired-pe-guards.yml`: runs the new test when `instruments.yaml`, the self-model schema or the grant file changes.
- `docs/superpowers/pr-reports/2026-12-02-orion-readonly-attention-self-model-grant-pr.md`: this report.

## Why a table grant, not Orion's preferred narrow view

Orion's round-2 note on #4221 recommended a narrow view (`created_at`, `attention_reason`, masked shape). I chose the table grant because:

1. The done-check is that the claim SQL in `instruments.yaml` returns numbers. That SQL names `substrate_attention_self_model` and reads `self_model_json->>'reason_narrative'` and `->>'attention_reason'`. A table grant runs it unchanged. A view with a new name means Orion runs different SQL than the claim records.
2. A same-name `orion_scope` view would have to rebuild `self_model_json`, and it would need its own drift check (as `scripts/check_orion_readonly_view_live.py` does for `substrate_action_outcomes`).
3. Views here exist to hide experiment arms. Checked live: 0 of 2,819 self-model rows contain an `"arm"` key; the 37 top-level keys are reducer outputs. The streak table is one row (`target_id`, `count`, `run_state` of the current dominance run), no arm.
4. Juniper's standing rule: no privacy boundary between Juniper and Orion. Only blind arms stay closed.

Orion's real point stands: option (c), the hour rollup, is a proxy and was not used.

## Is there a blanket mechanism that should have covered these?

There was one, and it was removed on purpose. A hand-set default privilege granted every new public table to `orion_readonly`; #4238 removed it because it also reopened blind experiment tables. The allowlist is the intended design.

- New tables: #4284 (already open) makes CI fail when a new table has no grant or stated reason.
- The ~73 existing attention/substrate tables still closed: filed #4314 as one batch decision for Juniper, instead of widening this PR.

## Schema / bus / API changes

- Added: none
- Removed: none
- Renamed: none
- Behavior changed: `orion_readonly` gains SELECT on two tables.
- Compatibility notes: none. Read-only. Idempotent.

## Env/config changes

- Added keys: none
- Removed keys: none
- Renamed keys: none
- `.env_example` updated: no
- local `.env` synced with `python scripts/sync_local_env_from_example.py`: not needed
- skipped keys requiring operator action: none

## Tests run

```text
PYTHONPATH=. .venv/bin/python -m pytest -p no:cacheprovider -q \
  tests/test_orion_readonly_attention_self_model_grant_sql.py tests/test_orion_readonly_sky_trail_grants_sql.py
31 passed
PYTHONPATH=. .venv/bin/python -m pytest -p no:cacheprovider -q \
  tests/test_orion_readonly_attention_self_model_grant_sql.py orion/substrate/tests/test_attention_self_model.py
70 passed
```

## Evals run

```text
No eval harness for grant files. The live check below runs the two instrument claims themselves as orion_readonly.
```

## Docker/build/smoke checks

```text
# before (as postgres)
has_table_privilege('orion_readonly', ...) -> before|f|f

# apply
docker exec -i orion-athena-sql-db psql -U postgres -d conjourney -v ON_ERROR_STOP=1 \
  < scripts/sql/2026-12-02_grant_orion_readonly_attention_self_model.sql
BEGIN / SET / GRANT / GRANT / COMMIT
after|t|t

# both claim SQLs, copied from instruments.yaml, after SET ROLE orion_readonly
orion_readonly
narrative_diversity
t|9
branch_coverage
2

# direct login as orion_readonly
orion_readonly|2819   (substrate_attention_self_model)
1                     (substrate_goal_provenance_streak)
```

## Review findings fixed

Review ran in a subagent (no high-severity findings; both tables checked live for arm keys, nested keys included: none).

- Finding (medium): the new test ran in no CI workflow, so moving the claim SQL in `instruments.yaml` would pass CI.
  - Fix: added the test, the grant file and `orion/schemas/attention_self_model.py` to `.github/workflows/retired-pe-guards.yml`, which already triggers on `instruments.yaml`.
  - Evidence: the workflow's shared-readers step now runs `tests/test_orion_readonly_attention_self_model_grant_sql.py`.
- Finding (low): the table check read only `FROM`, so a claim that adds a `JOIN` table would pass.
  - Fix: regex reads `FROM|JOIN`; the test also refuses a `REVOKE` in the file.
  - Evidence: 5 passed.
- Finding (low): nothing pinned that `self_model_json` stays arm-free, and the grant exposes all of it.
  - Fix: `test_the_granted_self_model_json_carries_no_experiment_arm` fails if `AttentionSelfModelV1` gains an arm, holdback, treatment or propensity field.
  - Evidence: passes today; 37 live keys match the schema.
- Finding (low): the streak table serves no live claim; the header gave only "the instrument names it".
  - Fix: header says so plainly, and why it is granted anyway (#4221 names it; Orion can see which target holds the goal slot).
- Finding (low): header did not say the grant is already live.
  - Fix: header records when and how it was applied.
- Finding (low): nothing re-checks these grants live if a table is re-created.
  - Fix: not in this PR. Covered by open #4040 (live check of every grant file).

## Orion round 1 (thread 41511e09091e)

Orion confirmed the grant live (`narrative_diversity` t, n=9; `branch_coverage` 2) and asked five questions.

1. FAIL values and retention. `narrative_diversity` records `true`; FAIL is `false` (n outside 4..20). `branch_coverage` records `2`; any other count reads DRIFT (1 = top_down_override stopped; 3 = field_salience_only fired). field_salience_only is not expected to fire: it is the branch for a stale or absent broadcast lane (`orion/substrate/attention_self_model.py:808`). Retention: new test `test_claim_windows_fit_inside_the_self_model_retention` fails if a claim window is longer than `SUBSTRATE_ATTENTION_SELF_MODEL_LOG_RETENTION_HOURS` (live `.env` when present, else `.env_example`; live is 168).
2. Arm checks see names only. Header now says so. 0 of 2,821 rows hold an arm name in any text. Free-text check added to #4279 item 2.
3. #4238 revokes only the experiment tables it names, never these two. Nothing re-applies grant files after a restore: #4040. Header says both.
4. Header now says "point read only" and names `field_dominance_run` as the series (readable live, 6,730 rows).
5. #4314 rewritten: table by table, default closed, each row names its claim; #4284's list format first.

## Orion round 2 (thread 41511e09091e)

1. Free-text arm check: names come from the registries, and English names (control, treated) match only in arm-shaped use. It becomes enforced as a sweep in #4238's live gate. Written up on #4279 (item 2). No code in this PR.
2. The claim-readability test now asks every grant file in date order, with a later REVOKE removing an earlier GRANT (`readable_by_grant_files`). So a claim that JOINs a table granted elsewhere passes without a redundant grant. New test: compose must pass the retention key through from the env file with a fallback of at least 168 h. A literal number in compose fails the test. CI now triggers on every `scripts/sql/*orion_readonly*.sql`.
3. Header: `target_id NULL, count 0` is the intended idle state (`goal_provenance.py:172-173`). The row is upserted every tick, so a fresh `updated_at` with no target means alive and idle.

## Restart required

```text
No restart required. The grant is already applied live.
```

## Risks / concerns

- Severity: low
  - Concern: grant files are not re-applied automatically. A restore without privileges would drop this grant.
  - Mitigation: #4040 (live check that grant files are applied) is open.
- Severity: low
  - Concern: if a future reducer change puts an experiment arm into `self_model_json`, Orion could read it.
  - Mitigation: #4238's blind live gate checks readable arms; the arm rule applies to any new key.
- Issues: closes #4221. Opened #4314 (table-by-table decision on the other closed tables). Commented on #4279 and #4284. Related open: #4284, #4040.

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/4316

🤖 Generated with [Claude Code](https://claude.com/claude-code)
