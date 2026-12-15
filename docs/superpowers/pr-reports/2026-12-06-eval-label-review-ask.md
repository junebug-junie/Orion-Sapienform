## Summary

- Hub ask kind `eval_label_review`: modal spot-check for voice-mirror habit labels (Patch 1).
- Live clear of `contrast_not` gates from a closed ask overlay (no Hub `~/.orion` mount).
- Host opener inserts the pending 10-item review into Postgres.
- Issue #4486 closed: sole-user accept-risk for constant `by: juniper`.

## Outcome moved

Juniper can finish the pending voice-mirror spot-check in Hub; Orion can see agreement rates after submit without a git commit of quality JSON. Unblocks ticket #4338 evidence once she submits.

## Current architecture

Voice-mirror spot-check lived as markdown + agent chat. `contrast_not` stayed gated on `spot_check_status` / `spot_list_sha256` until a blind attestation landed in `voice_habits_quality.json`.

## Architecture touched

- Hub ask routes + `vision-asks.js` modal (`review_token` GET→submit).
- `orion/personality/voice_habits.py` pure overlay merge.
- SQL: `eval_label_review_state` / `eval_label_review_item` + readonly clear view.
- Host opener: `scripts/analysis/open_voice_mirror_spot_ask.py`.

## Files changed

- `services/orion-hub/scripts/eval_label_review.py`: helpers, token, close payload.
- `services/orion-hub/scripts/ask_routes.py`: items GET, submit, kind guards.
- `services/orion-hub/static/js/vision-asks.js`: card + modal.
- `services/orion-hub/scripts/curiosity_investigation.py`: overlay clear on closed ask.
- `orion/personality/voice_habits.py`: `apply_spot_overlay`.
- `orion/schemas/ask.py`: kind registration.
- `services/orion-sql-db/manual_migration_eval_label_review_v1.sql`: tables + view.
- `scripts/sql/2026-12-06_grant_orion_readonly_eval_label_review_clear.sql`: grants.
- `scripts/analysis/open_voice_mirror_spot_ask.py`: host opener.
- `services/orion-hub/tests/test_eval_label_review.py`: route/contract tests.
- `orion/personality/tests/test_voice_habits.py`: overlay tests.
- `docs/superpowers/plans/2026-12-06-eval-label-review-ask.md`: Patch 1 plan.

## Schema / bus / API changes

- Added: Hub `GET /api/asks/{id}/eval-label-review/items`, `POST .../eval-label-review` (submit).
- Added: Postgres `eval_label_review_state`, `eval_label_review_item`, readonly clear view.
- Removed: none.
- Renamed: none.
- Behavior changed: closed ask with matching `list_sha256` clears live `contrast_not` gate via overlay.
- Compatibility notes: ask answer text path blocked for this kind; modal-only submit.

## Env/config changes

- Added keys: none.
- Removed keys: none.
- Renamed keys: none.
- `.env_example` updated: no.
- local `.env` synced: n/a (no key changes).
- skipped keys requiring operator action: none.

## Tests run

```text
pytest services/orion-hub/tests/test_eval_label_review.py orion/personality/tests/test_voice_habits.py -q
49 passed in 0.19s
```

## Evals run

```text
No new eval harness for this seam; spot-check itself is the human eval surface.
```

## Docker/build/smoke checks

```text
Migration + grant applied live on Hub Postgres (2026-12-06).
Opener live: opened ask_id=b941b1fc-20a4-59cb-b7eb-8358016683b1
  source_ref=voice_mirror:f40ba1512ef4… habit=contrast_not items=10
Hub container rebuild/deploy still required for new routes + vision-asks.js (UNVERIFIED until deploy from main after merge, or interim rebuild).
```

## Review findings fixed

- Finding: opener `ModuleNotFoundError` (Hub `scripts` vs repo `scripts`).
  - Fix: importlib load of both modules by path.
  - Evidence: opener succeeded; ask open in Postgres.

## Restart required

```bash
# After merge to main, from primary checkout synced with origin/main:
scripts/safe_docker_build.sh orion-hub up
```

Until Hub is rebuilt, the ask row exists but the modal/routes will 404 on the live container.

## Risks / concerns

- Severity: medium (accepted).
- Concern: ask-rail has no route auth; Orion can POST submit. Constant `by: juniper` is an audit label only.
- Mitigation: Juniper closed issue #4486 with sole-user accept-risk (2026-12-06).
- Issues: closed #4486; #4338 remains open until she submits and quality evidence lands.

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/4507
