## Summary

- Patch 2 closes the “reveries that ask” seed set: **rehearse** (open thread with Juniper) goes to the focus slot; **body_change** and **contradiction** mint into the self-question pool.
- Backlog pause: when ≥ `ORION_REVERIE_WAITING_BACKLOG_MAX` (default 3) **focus-kind** questions are already `waiting`, only focus-bound seeds pause (pool kinds still mint). Waiting re-offers still run.
- Acceptance sample for issue #3984 written and commented; issue left open for Juniper’s lame/not verdict.
- Design doc Recommended next patch updated; inquiry ledger #3442 noted as out of scope for this close-out.

## Outcome moved

Reverie can now start from all six approved seed kinds, not only absence / lost_bet / far_memory. Curiosity is not hammered with new questions while a waiting backlog is already full.

## Current architecture

Patch 1+3 live: quiet gate, three world seeds → focus, waiting queue, dig outcomes. Patch 2 seeds were never built. No backlog pause existed, so minting continued even when several questions were already waiting for the one focus slot.

## Architecture touched

- Service: `orion-thought` (reverie worker, seed builders, store readers, settings)
- Shared: `orion/schemas/reverie.py` seed kinds; `orion/reverie/questions.py` display words
- Self-question mint: existing `INSERT_HELD_SQL` door path (same as self-monitor)
- Env: `services/orion-thought/.env_example` (+ local sync)

## Files changed

- `orion/schemas/reverie.py`: add rehearse / body_change / contradiction; FOCUS vs SELF_QUESTION kind sets
- `services/orion-thought/app/reverie_seeds.py`: backlog gate input; three Patch 2 pure seed builders; git log parser
- `services/orion-thought/app/reverie.py`: readers, self-question route, waiting_count into gate
- `services/orion-thought/app/store.py`: waiting_count on gate rows; loaders; mint helper; body git reader
- `services/orion-thought/app/settings.py` + `.env_example`: backlog + Patch 2 flags (body_change ships OFF until compose has git + sandbox bind)
- `orion/reverie/questions.py`: seed/route words for day letter / Hub
- `services/orion-thought/tests/test_reverie_questions.py`: gate + seed + parse tests
- `docs/superpowers/specs/2026-11-18-reverie-questions-design.md`: status / next patch
- `docs/superpowers/2026-12-06-reverie-ask-acceptance-sample.md`: #3984 sample

## Schema / bus / API changes

- Added: `ReverieSeedKind` values `rehearse`, `body_change`, `contradiction`; `FOCUS_SEED_KINDS` / `SELF_QUESTION_SEED_KINDS`
- Removed: none
- Renamed: none
- Behavior changed: accepted body_change/contradiction questions route to `self_question:<id>` (door held); quiet gate can shut with `backlog_waiting`
- Compatibility notes: DB has no CHECK on `seed_kind`; additive. No bus channel change.

## Env/config changes

- Added keys: `ORION_REVERIE_WAITING_BACKLOG_MAX`, `ORION_REVERIE_SANDBOX_REPO`, `ORION_REVERIE_REHEARSE_ENABLED`, `ORION_REVERIE_BODY_CHANGE_ENABLED`, `ORION_REVERIE_CONTRADICTION_ENABLED`
- Removed keys: none
- Renamed keys: none
- `.env_example` updated: yes
- local `.env` synced with `python scripts/sync_local_env_from_example.py --all-keys orion-thought`: yes
- skipped keys requiring operator action: none

## Tests run

```text
PYTHONPATH=services/orion-thought:. .venv/bin/python -m pytest \
  services/orion-thought/tests/test_reverie_questions.py \
  services/orion-thought/tests/test_reverie_threads.py -q
→ 98 passed
```

## Evals run

```text
No new eval harness for Patch 2. Existing reverie question check / cite-replay evals unchanged.
```

## Docker/build/smoke checks

```text
Live smoke (host): body_change git parser against /mnt/orion-fcc/repo → SHAs + orion|/services paths.
Postgres seed loaders for rehearse/contradiction need container DNS (orion-athena-sql-db); verified earlier via docker exec for #3984 sample.
No deploy from this PR.
```

## Review findings fixed

- Finding: body_change lookback used `git --since` (committer date); sandbox reset rewrites those.
  - Fix: capped `git log -n 200` + pure `filter_body_commits_by_author_lookback` on `%ad`.
  - Evidence: `test_body_change_lookback_filters_by_author_date_not_committer_since`
- Finding: no poll-level tests for backlog pause or self-question routing.
  - Fix: `test_waiting_backlog_pauses_mint_with_no_model_call`, `test_body_change_poll_routes_to_self_question_not_focus`
  - Evidence: both in `test_reverie_questions.py`; 98 passed
- Finding (Orion round 1): live thought container has no `git` and no `/mnt/orion-fcc/repo` bind, so body_change would warn forever.
  - Fix: default `ORION_REVERIE_BODY_CHANGE_ENABLED=false` until a compose follow-up lands.
  - Evidence: `docker inspect orion-athena-thought` (one bind only); settings/env default + test assert
- Finding (Orion round 1): `-n 200` under-covers a 3-day author lookback under busy sandbox churn.
  - Fix: `log_n = max(200, days * 120)` in `load_body_change_commits`.
- Finding (Orion round 1): contradiction seed did not require the two texts to differ.
  - Fix: skip when `is_near_duplicate(definition, track)`.
- Finding (Orion round 1): `FOCUS_SEED_KINDS` had no runtime consumer.
  - Fix: route via positive FOCUS set (unknown kinds refuse); partition assert in tests.
- Finding (Orion round 2): waiting backlog paused *all* minting, including pool kinds that never wait.
  - Fix: count only `FOCUS_SEED_KINDS`; pause only those readers/threads; pool kinds keep minting.
- Finding (Orion round 2): `mint_reverie_self_question` returned success on `ON CONFLICT DO NOTHING` and stamped sent.
  - Fix: named `INSERT_HELD_SQL_NAMED` + rowcount → `minted` / `already` / `failed`; offer_status=sent only on minted.
- Finding (Orion round 2): Jaccard 0.6 missed short-cue restatements inside a long definition.
  - Fix: containment ≥ 0.85 near-duplicate guard; semantic disagreement still follow-up #4600.
- Finding (Orion round 2): body_change lookback used host/`date.today()` (UTC in the container) vs Denver author dates; silent `-n` truncation.
  - Fix: `today_iso_in_tz(ORION_REVERIE_TIMEZONE)` + `reverie_body_change_log_truncated` warning.
- Finding (Orion round 3): focus backlog pause still nulled *all* continuations (`thread = None if focus_paused`), so a body_change/contradiction thread could not continue while 3 focus rows waited.
  - Fix: skip continuation only when `seed_kind in FOCUS_SEED_KINDS`; pool-kind threads keep going.
  - Evidence: `test_waiting_backlog_still_continues_pool_kind_thread`, `test_waiting_backlog_halts_focus_kind_continuation`.

## Restart required

```bash
# After merge, from clean primary main synced with origin/main:
scripts/safe_docker_build.sh orion-thought up
# No new SQL grants in this PR.
```

## Risks / concerns

- Severity: low
- Concern: contradiction seed needs a non-empty track-record cue; if the cue is empty, that kind silently has no material.
- Mitigation: kill switch `ORION_REVERIE_CONTRADICTION_ENABLED`; other kinds still rotate.
- Severity: low
- Concern: body_change can see many sandbox commits/day; picker takes one least-recent kind’s first unspent SHA.
- Mitigation: spent_refs + 14-day lapse; optional lookback days already 3.
- Issues opened from Orion round 1: #4586 (compose git+sandbox bind), #4587 (pool age/cap), #4588 (anatomy share intent, needs-juniper), #4589 (verify-live after deploy).
- Issues opened from Orion round 2: #4600 (contradiction disagreement check), #4598 (rehearse vs owed-intent, needs-juniper), #4599 (postgres mint/waiting integration test), #4601 (dup of #4598, closed), #4602 (verify-live grants, closed).
- Issues opened from Orion round 3: #4604 (contradiction opposition bar), #4605 (thought runs as postgres superuser, needs-juniper).
- Issues left open for Juniper: #3984 (acceptance verdict), #4588, #4598, #4605.
- Issues closed: #4601 (dup of #4598), #4602 (live SELECT proof; role is postgres).

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/4558
