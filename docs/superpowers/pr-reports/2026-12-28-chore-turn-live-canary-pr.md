## Why this exists

Issue #5450 asked for manual proof that Orion's daily chore turn works end to end in production because no automated canary existed. This pull request records that live verification (run on 2026-12-28) and adds `scripts/check_chore_turn_live.py`, a repeatable read-only canary (with an opt-in, gated `--board-write` round-trip) so the same three checks can be run anytime without hand SQL or manual log grepping.

## The broader arc

This belongs to the Orion chores arc (`docs/superpowers/specs/2026-12-18-orion-chores-design.md`): Prime is offered one open GitHub issue per Denver day, may decline it, and a yes gets up to two hours to produce a draft pull request while Hub's chores board tracks the card through Open, Chosen, Working, In review, Blocked, and Done.

## What came before

- PR #5425 built the daily chore offer, Postgres chore event logging, and the Hub chores board.
- PR #5603 fixed the missing `requests` import in `orion/chores/now_read.py` that blocked live offers inside `orion-mind`.
- PR #5937 was the first chore turn to complete all the way through merge (`done`) on issue #5526.
- PR #6000 was the second live chore turn (`review`) on issue #4040.

## Related tickets

- Prove the first live chore turn runs end to end across `orion-mind` logs, Postgres (`orion_scope.temporal_self_event` + `orion_scope.grammar_acts`), and Hub's chores board (`PUT /api/chores/order`), since no automated canary existed: issue #5450.

## What this changes

- Operators and agents on the hub host (athena) can run `make check-chore-turn-live` to verify `orion-mind` logs, Postgres chore chains + Prime `grammar_acts` attribution, and Hub board/Redis agreement in one command (exit `0` pass, `1` check failed, `2` lane unreadable).
- Adding `BOARD_WRITE=1` (`--board-write`) tests a live `PUT /api/chores/order` swap and restores Juniper's saved order in `try/finally`, refusing to run before today's Denver offer is settled (unless `--force-board-write` is passed) so it does not race Prime's 15-minute poll.
- CI now runs `tests/test_check_chore_turn_live.py` in `.github/workflows/letter-chore-tests.yml` whenever the canary or its tests change.

## What this does not do

- It does not schedule a cron job or change any running Orion organ, schema, or bus channel.
- It does not mutate live state unless `--board-write` is passed explicitly.
- Live verification of issue #5450 ask #3 used an API `PUT /api/chores/order` round-trip rather than browser UI drag-and-drop.
- It does not merge itself or close issue #5450 automatically.

## Summary

- Recorded the 2026-12-28 live verification answering issue #5450 across `orion-mind` logs, Postgres (`orion_scope.temporal_self_event` and `orion_scope.grammar_acts`), and Hub's `/api/chores` + Redis keys.
- Added `scripts/check_chore_turn_live.py` implementing all three checks with strict `0`/`1`/`2` exit codes, no pass-by-emptiness, post-restart offer-tick awareness, `orion_scope.grammar_acts` qualification, host-first `ORION_READONLY_PG_DSN` / `.env` resolution, and `try/finally` + offer-settled gating on `--board-write`.
- Added `make check-chore-turn-live` using `$(METRIC_PYTHON)`.
- Added unit and control-flow tests in `tests/test_check_chore_turn_live.py` and wired them into `.github/workflows/letter-chore-tests.yml`.

## Outcome moved

Replaces one-off manual verification for issue #5450 with a repeatable host-side canary (`make check-chore-turn-live`) and closes the CI gap by running its test suite on every chore pull request.

## Live verification record (2026-12-28)

1. **`orion-mind` logs (10 h container uptime):** `chore_now_read` x1, `prime_chore_offered` x1, `prime_chore_offer_failed` x0, `No module named 'requests'` x0.
2. **Postgres (`orion_scope.temporal_self_event`, `source_kind='chore'`):** 16 rows at PR open (18 rows by 08:28 Denver after issue #5450 reached `review`; 0 when issue #5450 was filed on 2026-12-18).
   - First full chain: 2026-12-25 issue #5526 (`offered` 00:06 -> `taken` 03:00 -> `review` 06:03 -> `done` 11:32 Denver). The `offered` row carries `concern_id`/`seated` and no `act_id` (by design in `orion/chores/experience.py`); the three post-offer rows (`taken`, `review`, `done`) carry `payload_json->>'act_id' = act_3ecd700166a24d44b1431575`, matching `orion_scope.grammar_acts` (`actor='prime'`, `verb='make'`, `object_ref='intention:5db2a08e63dd6404'`).
   - Second chain: 2026-12-27 issue #4040 (`offered` -> `taken` -> `review`, `act_66876e491298682d038f381a`, PR #6000).
   - Third chain: 2026-12-28 issue #5450 (`offered` 00:10 -> `taken` 07:00 -> `review` 08:28 Denver, `act_eb273b21a5414104088146fa`).
3. **Hub board:** `GET /api/chores` 200; every card column in `orion:chores:board:progress` matched the rendered board (issue #5526 `done` / PR #5937, issue #4040 `review` / PR #6000, issue #5450 `working` -> `review`). `PUT /api/chores/order` returned 200 for a swap of the first two issues while `orion:chores:board:progress` and `orion:chores:board:orion` stayed byte-identical, and a second `PUT` restored Juniper's order.

## Current architecture

No automated canary existed for the daily chore turn; verifying the end-to-end flow required hand-running `docker logs`, `scripts/orion_sql_read.py`, `redis-cli`, and `curl` against Hub.

## Architecture touched

- Operator tooling (`scripts/check_chore_turn_live.py`, `Makefile`)
- CI test wiring (`.github/workflows/letter-chore-tests.yml`)
- Unit tests (`tests/test_check_chore_turn_live.py`)
- No Orion service code, schema, bus channel, or `.env_example` changed.

## Files changed

- `scripts/check_chore_turn_live.py`: live canary for `orion-mind` logs, Postgres chore chains + Prime `orion_scope.grammar_acts`, Hub `/api/chores` + Redis board agreement, and gated `--board-write` round-trip.
- `tests/test_check_chore_turn_live.py`: unit + control-flow tests covering pure helpers, exit codes `0`/`1`/`2`, pass-by-emptiness prevention, post-restart log window, `try/finally` restore, and `--board-write` gating.
- `Makefile`: added `check-chore-turn-live` target using `$(METRIC_PYTHON)`.
- `.github/workflows/letter-chore-tests.yml`: added `scripts/check_chore_turn_live.py` and `tests/test_check_chore_turn_live.py` to trigger paths and pytest step.
- `docs/superpowers/pr-reports/2026-12-28-chore-turn-live-canary-pr.md`: this report.

## Schema / bus / API changes

- Added: none
- Removed: none
- Renamed: none
- Behavior changed: none (operator canary reads existing endpoints/tables/keys)
- Compatibility notes: none

## Env/config changes

- Added keys: none
- Removed keys: none
- Renamed keys: none
- `.env_example` updated: not needed (reads existing `ORION_READONLY_PG_DSN`, `ORION_CURIOSITY_PG_DSN`, `ORION_BUS_URL`, and optional operator override `ORION_HUB_URL`)
- local `.env` synced with `python3 scripts/sync_local_env_from_example.py --all-keys <service>`, and `--check` exits 0: not applicable (no `.env_example` changed)
- skipped keys requiring operator action: none

## Tests run

```text
PYTHONPATH=. /mnt/scripts/Orion-Sapienform/.venv/bin/python -m pytest tests/test_check_chore_turn_live.py -q -p no:cacheprovider
21 passed
```

## Evals run

```text
No eval harness applies (operator canary script with deterministic unit and fake-lane tests).
```

## Docker/build/smoke checks

```text
No Docker service images changed. Live production verification ran on 2026-12-28 (see record above).
```

## Review findings fixed

- Finding: Pass-by-emptiness on 0 Postgres rows, empty Redis `progress.cards`, or `<2` issues in `--board-write`; final pass line printed "end to end" even when chains stopped at `review` (Orion 1/3 Q2, Q3; Round 1 #1; Round 3 #4).
  - Fix: Fail on 0 rows and empty `progress.cards`; return unreadable (`exit 2`) when `<2` issues prevent a swap; distinguish `"verified through done"` from `"through review/blocked (no merged done chain yet)"` and add `--require-done`.
  - Evidence: `test_main_exits_1_on_zero_postgres_rows_no_pass_by_emptiness`, `test_main_exits_1_on_empty_progress_and_issues_error`, `test_main_review_only_does_not_claim_verified_through_done`, `test_board_write_refuses_when_fewer_than_two_issues`.
- Finding: `--board-write` lacked `try/finally` restore, ran when other lanes were unreadable, and could race Prime's 15-minute `GET /api/chores` poll before today's offer settled (Orion 1/3 Q8; Round 2 #1, #2).
  - Fix: Wrapped swap/verify in `try/finally` that always restores Juniper's order; gated `--board-write` on `not (fails or unreadable)` and `today_offer_settled()` (with `--force-board-write` override); refused lists over `STORED_ORDER_LIMIT=200`.
  - Evidence: `test_board_write_restores_in_finally_on_mid_swap_error`, `test_board_write_refused_before_today_offer_settled`.
- Finding: Missing binaries (`FileNotFoundError`) and timeouts crashed with exit `1` instead of exit `2`; HTTP 4xx/5xx from Hub misclassified as exit `2`; `issues_error`/`order_error` ignored on HTTP 200; misleading `ok:` lines printed on failure (Orion 1/3 Q4; Round 1 #4, #5; Round 2 #3, #4).
  - Fix: Catch `FileNotFoundError`/`TimeoutExpired` in `_run()` as `LaneUnreadable` (exit `2`); catch `HTTPError` into `fails` (exit `1`); fail on `issues_error`/`order_error`; gate `logs ok:`, `acts ok:`, and `board ok:` on zero errors in their section.
  - Evidence: `test_main_exits_2_on_missing_binary`, `test_main_http_500_on_board_exits_1_not_2`, `test_main_exits_1_on_empty_progress_and_issues_error`.
- Finding: Log uptime clamping (`int(hours)`) truncated logs, and post-restart runs after today's 00:05 Denver offer tick falsely failed on 0 offers (Orion 1/3 Q5; Round 1 #3).
  - Fix: Removed `int(hours)` clamp; detect `restarted_after_offer_tick()` and skip the `>=1` offer assertion when the container started after today's 00:05 Denver tick while still failing on `prime_chore_offer_failed` or the `requests` bug.
  - Evidence: `test_restarted_after_offer_tick_detection`.
- Finding: Only latest chain's `act_id` was checked, `grammar_acts` was unqualified, `actor_sql()` did not re-validate `ACT_RE`, `not_prime` double-reported missing rows, and unknown verdicts crashed `VERDICTS.index` (Orion 1/3 Q7; Round 1 #2, #8; Round 2 #6, #7).
  - Fix: Check every unique `act_id` across all complete chains against `orion_scope.grammar_acts`, validate `ACT_RE` inside `actor_sql()`, exclude `None` from `not_prime`, restrict `parse_event_id` to known `VERDICTS`, and use `json_build_object` in `rows_sql()`.
  - Evidence: `test_actor_sql_qualifies_orion_scope_and_validates_act_id`, `test_unknown_verdict_is_rejected_by_parse_event_id`.
- Finding: `today_offer_settled()` checked a nonexistent per-card `day` key and top-level `day` key instead of matching `orion/chores/turn.py:progress_from_raw` (Orion 2/3 Q1).
  - Fix: Removed the dead per-card `day` loop and top-level `day` check so `today_offer_settled()` checks only `board.get("taken_today")` and the real top-level keys (`offered_day`, `refused_day`, `taken_day`), leaving card `done_day` (a merge date) out so merging an older PR does not falsely settle today's offer.
  - Evidence: `test_today_offer_settled_uses_real_progress_keys`.
- Finding: Host env mismatch (`ORION_READONLY_PG_DSN` / `.env` not read), `Makefile` used bare `python3`, CI never ran `tests/test_check_chore_turn_live.py`, PR description failed `pull-request-brief`, and report inaccurately claimed `offered` rows carry `act_id` (Orion 1/3 Q1, Q6, Q9; Round 2 #5, #12; Round 3 #1, #3, #6, #7).
  - Fix: Added `resolve_pg_dsn()` (`ORION_READONLY_PG_DSN` -> `ORION_CURIOSITY_PG_DSN` -> `.env`), switched `Makefile` to `$(METRIC_PYTHON)` and named the hub host, wired tests into `.github/workflows/letter-chore-tests.yml`, corrected the `offered` row `act_id` record, and updated the PR brief and report to full template compliance.
  - Evidence: `pytest tests/test_check_chore_turn_live.py -q` and `pull_request_brief_gate.py`.

## Restart required

```text
No restart required.
```

## Risks / concerns

- Severity: Low
- Concern: `--board-write` mutates live `orion:chores:board:juniper` briefly when invoked manually.
- Mitigation: Opt-in only, gated on all read checks passing and today's Denver offer already settled, and restores Juniper's order in `try/finally`.

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/6012
