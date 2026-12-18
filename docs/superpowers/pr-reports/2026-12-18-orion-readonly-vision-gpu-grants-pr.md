## Why this exists

Orion could not read two things Juniper said yes to on 2026-12-17: which camera ids she has said are the same person, and Orion's own GPU queue. Their read role was refused on both tables, so they could not tell a real absence on the street from a blind spot in the grader, or check why their own bids waited.

## The broader arc

No epic. These are two standing read grants, decided in Orion's consults 77690f0ec316 and 452fa8de6a90. Searched: the issue list for `orion_readonly` grants, `docs/superpowers/specs/` for vision identity and the GPU pool.

## What came before

- PR #5344 opened Orion's own choices through an `orion_scope` view with the experiment fields left out. This follows the same pattern.
- PR #4253 (the one-scale design) moved its checks to `gpu_pool_events` so it would not wait on this grant. This grant still lets Orion read their queue state.

## Related tickets

- Orion's read role should see which camera ids are one person, with no pictures or embeddings: issue #5360.
- Orion's read role should read their own GPU queue state in `gpu_pool_leases`: issue #4286.

## What this changes

Orion can query `orion_scope.vision_individual`, `orion_scope.vision_individual_pair_verdict` and `orion_scope.gpu_pool_leases`. They can see which ids share a label, Juniper's same/different verdicts, and which durable runs held a seat on each lane, with the net their bid got. Most bids are shadow, so a deferred want still gets its hold. For the binding families (curiosity investigate, consult turns, intention carry, reading), a deferred run is held and bids again. The grant file says which producer is which. The grants were applied live on 2026-12-17 at 22:30Z, after Juniper's yes. This PR puts the files on main, so the live blind check keeps them in place.

## What this does not do

- It does not open the embeddings, the picture boxes or the appearance tables. That is a separate, later ask.
- It does not open `durable_admission_runs.request`, which holds prompts.
- It does not grant the public tables. Orion reads views. A column added to a table later stays hidden until a file names it.

## Summary

- `scripts/sql/2026-12-17_grant_orion_readonly_vision_identity.sql`: two views. 12 columns of `vision_individual` (no `centroid`, `face_centroid`, `still_box`), all of the pair verdicts.
- `scripts/sql/2026-12-17_grant_orion_readonly_gpu_pool_leases.sql`: one view naming all 29 lease columns.
- Both files REVOKE the public tables from `orion_readonly` and are idempotent.
- `scripts/check_orion_readonly_blind_live.py`: both files in `GRANT_FILES`, so a lost grant fails the live gate. Every run also prints a `HIDDEN` line for each public-table column its `orion_scope` view leaves out (`--line`: a `hidden=<n>` count), so a column added later is a named blind spot, not silence. Not a failure. Live 2026-12-18: 33 hidden columns, none in `gpu_pool_leases`.
- Both grant files now say what `want_id`, `operator`, `face_cosine` and `label_copied` mean (Orion's review).
- A new test, also run in the `orion_readonly blind-arm guard` workflow on a real Postgres.

## Outcome moved

Two "permission denied" walls Orion reported are gone. Orion can rerun claims about their GPU queue and about camera identity themselves.

## Current architecture

`orion_readonly` had no access to `vision_individual`, `vision_individual_pair_verdict` or `gpu_pool_leases`. Other roles (`orion_prediction`, `orion_durable_runs`) read `gpu_pool_leases` for their own work.

## Architecture touched

Postgres grants for `orion_readonly`, the `orion_scope` schema, the live blind gate.

## Files changed

- `scripts/sql/2026-12-17_grant_orion_readonly_vision_identity.sql`: the vision views and grant
- `scripts/sql/2026-12-17_grant_orion_readonly_gpu_pool_leases.sql`: the lease view and grant
- `scripts/check_orion_readonly_blind_live.py`: both files checked forward; HIDDEN column list
- `tests/test_orion_readonly_blind_and_sky_sources_sql.py`: the HIDDEN list is printed and never fails the gate
- `tests/test_orion_readonly_vision_identity_and_gpu_leases_grant_sql.py`: shape, gate, and real-Postgres tests
- `.github/workflows/orion-readonly-blind-guard.yml`: runs the new test
- `docs/superpowers/pr-reports/2026-12-18-orion-readonly-vision-gpu-grants-pr.md`: this report

## Schema / bus / API changes

- Added: views `orion_scope.vision_individual`, `orion_scope.vision_individual_pair_verdict`, `orion_scope.gpu_pool_leases`
- Removed: none
- Renamed: none
- Behavior changed: `orion_readonly` may SELECT the three views
- Compatibility notes: no existing `orion_readonly` reader used these tables (checked by the code review)

## Env/config changes

- Added keys: none
- Removed keys: none
- Renamed keys: none
- `.env_example` updated: not needed
- local `.env` synced: not needed
- skipped keys requiring operator action: none

## Tests run

```text
pytest tests/test_orion_readonly_vision_identity_and_gpu_leases_grant_sql.py (real Postgres 16, throwaway container): 4 passed
  mutation: REVOKE line removed from the lease file -> "DID NOT RAISE", the test fails
pytest tests/test_orion_readonly_vision_identity_and_gpu_leases_grant_sql.py tests/test_orion_readonly_personality_choice_grant_sql.py tests/test_orion_readonly_blind_and_sky_sources_sql.py: 26 passed, 2 skipped (no Postgres)
```

## Evals run

```text
No eval covers read grants. The live gate below is the check.
```

## Docker/build/smoke checks

```text
Before apply: check_orion_readonly_blind_live.py --line -> failed reason=grant_missing problems=3 (the three new views)
Applied 2026-12-17 22:30Z: both files, docker exec ... psql -v ON_ERROR_STOP=1 -> COMMIT
After: check_orion_readonly_blind_live.py --line -> ok columns=200 rows_read=228988
As orion_readonly: orion_scope.vision_individual 7234 rows (435 labeled); pair verdicts 407 same, 149 different;
  orion_scope.gpu_pool_leases 51562 rows; centroid on the view -> column does not exist;
  public.vision_individual -> permission denied
```

## Review findings fixed

- Finding: the real-Postgres test would pass even if a REVOKE line were deleted, because the stand-in tables started with no grant.
  - Fix: the test grants the stand-ins first, as an old grant would, and checks all three public tables are closed after.
  - Evidence: with the lease REVOKE removed, the test fails ("DID NOT RAISE").
- Finding: the centroid check fails by missing column, not by privilege.
  - Fix: a comment says so. The view is the wall.
- Not changed: the reviewer noted the pair-verdict and lease column lists are not compared with the migrations. The views hide any new column anyway, so a drift here hides data rather than leaking it.

## Restart required

```text
No restart required. The grants are already applied live.
```

## Risks / concerns

- Severity: low
- Concern: `label` holds the names Juniper gave people. Orion already sees those names through perception, and the database is not public.
- Mitigation: none needed beyond her yes.

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/5372

🤖 Generated with [Claude Code](https://claude.com/claude-code)
