## Why this exists

Orion's `now` feed currently hard-caps `NOW_MAX_ITEMS` at `24`, which is already too tight for all 23 existing emitting organs plus 3 pinned concern rows (`23 + 3 > 24`) and leaves no seat for Feeling when Patch 2 opens. Raising the schema ceiling to `32` while keeping `orion-durable-runs` capped at `TEMPORAL_SELF_NOW_MAX_ITEMS=24` gives readers and tests headroom today without altering Prime's live frame during the open attention winner test `2026-12-b`.

## The broader arc

This completes item 1 of the Feeling Patch 2 exit checklist (issue #5637) under `docs/superpowers/specs/2026-12-21-feeling-appraisal-quadrant-design.md`, clearing the pre-existing `tests/test_now_seats_per_organ.py` capacity failure ahead of Feeling Patch 2 while respecting the live-frame freeze during attention winner test `2026-12-b`.

## What came before

- PR #5635 shipped Feeling Patch 1 in shadow mode (`feeling_transition` excluded from `now` via `SHADOW_NOW_EXCLUDED_KINDS`) and opened issue #5637 listing the Patch 2 exit checklist, starting with raising `NOW_MAX_ITEMS` reader-first.
- Pre-existing `tests/test_now_seats_per_organ.py::test_a_reader_that_pins_rows_still_seats_every_other_organ` was already failing on `origin/main` because 23 emitting organs exceeded `24 - 3 = 21` unpinned seats.

## Related tickets

- Completes step 1 of the Feeling Patch 2 exit checklist (raise `NOW_MAX_ITEMS` reader-first so every emitting organ has a seat alongside pinned rows), issue #5637.

## What this changes

- Raises `NOW_MAX_ITEMS` in `orion/schemas/temporal_self.py` from `24` to `32`, making `tests/test_now_seats_per_organ.py` green across all 24 emitting organs (including Feeling).
- Adds `TEMPORAL_SELF_NOW_MAX_ITEMS=24` (clamped `1..NOW_MAX_ITEMS`) to `orion-durable-runs` so live `GET /temporal-self/now` stays at 24 items while attention winner test `2026-12-b` is open.
- Fixes Prime's `now` footer (`orion/prime/thought.py`) so it reports the actual effective cap (`len(lines)` when `dropped_total > 0`, i.e. `24 in all` while capped at 24) rather than claiming `32 in all`.
- Not yet verified on the running system (service deploy waits for merge and Juniper's approval; `TEMPORAL_SELF_NOW_MAX_ITEMS` stays `24` until `2026-12-b` closes).

## What this does not do

- Does not change Prime's live frame size or contents during `2026-12-b` (`TEMPORAL_SELF_NOW_MAX_ITEMS=24` holds the effective limit unchanged).
- Does not remove `feeling_transition` from `SHADOW_NOW_EXCLUDED_KINDS` or retire any Patch 1 shadow scaffolding (those stay for Patch 2 under issue #5637).
- Does not raise `services/orion-dream/evals/test_dream_carry_now_eval.py`'s `MAX_PROMPT_CHARS=7000` budget (currently 6,786 chars at 24 items; noted on issue #5637 as a prerequisite before flipping `TEMPORAL_SELF_NOW_MAX_ITEMS` from `24` to `32`).

## Summary

- Raised `NOW_MAX_ITEMS` from `24` to `32` in `orion/schemas/temporal_self.py` and added explicit `max_items` parameter support to `orion/temporal_self/now.py`.
- Added `TEMPORAL_SELF_NOW_MAX_ITEMS=24` (`ge=1, le=NOW_MAX_ITEMS`) in `services/orion-durable-runs/app/settings.py`, `.env_example`, local `.env`, `docker-compose.yml`, and `GET /temporal-self/now` in `services/orion-durable-runs/app/main.py`.
- Updated `orion/prime/thought.py` (`_now_lines`) so the truncation footer prints `len(lines)` (e.g. `24 in all`) when `dropped_by_total_cap > 0`, preventing a false `32 in all` footer while durable-runs holds the cap at 24.
- Updated `orion/prime/evals/run_prime_frame_eval.py` (`NOW_FRAME_CHAR_CAP = 18000`, `candidates = 60`), `tests/test_now_seats_per_organ.py`, and added `test_now_route_enforces_temporal_self_now_max_items_cap` in `services/orion-durable-runs/tests/test_experience_now.py`.

## Outcome moved

- `tests/test_now_seats_per_organ.py` moves from failing on `origin/main` (23 organs > 21 unpinned seats) to 100% green across all 24 emitting organs, while keeping live `GET /temporal-self/now` strictly at 24 items during `2026-12-b`.

## Current architecture

Before this patch, `NOW_MAX_ITEMS = 24` in `orion/schemas/temporal_self.py` was both the schema ceiling and the unconfigurable runtime limit in `orion-durable-runs`, and `orion/prime/thought.py` hardcoded `{NOW_MAX_ITEMS} in all` in the truncation footer.

## Architecture touched

- Shared schema & selector: `orion/schemas/temporal_self.py`, `orion/temporal_self/now.py`.
- Prime frame renderer & eval: `orion/prime/thought.py`, `orion/prime/evals/run_prime_frame_eval.py`.
- Durable-runs API & config: `services/orion-durable-runs/app/settings.py`, `app/main.py`, `.env_example`, `docker-compose.yml`, `README.md`.

## Files changed

- `orion/schemas/temporal_self.py`: raises `NOW_MAX_ITEMS` from `24` to `32` and adds `NOW_DEFAULT_MAX_ITEMS = 24`.
- `orion/temporal_self/now.py`: accepts bounded `max_items` override in `select_now` / `build_now` and updates docstrings.
- `orion/prime/thought.py`: keeps exact pre-PR truncation footer wording during `2026-12-b` (`max(NOW_DEFAULT_MAX_ITEMS, len(lines))` on total-cap drops, `NOW_DEFAULT_MAX_ITEMS` on organ-cap-only drops).
- `orion/prime/evals/run_prime_frame_eval.py`: keeps the live 24-item `< 14000` char regression guard alongside a 32-item `< 18000` char headroom check.
- `services/orion-durable-runs/app/settings.py`: adds `temporal_self_now_max_items: int = Field(default=24, ge=1, le=NOW_MAX_ITEMS)`.
- `services/orion-durable-runs/app/main.py`: passes `max_items=_settings.temporal_self_now_max_items` into `build_now` on `GET /temporal-self/now`.
- `services/orion-durable-runs/.env_example` & `docker-compose.yml`: exposes `TEMPORAL_SELF_NOW_MAX_ITEMS=24`.
- `services/orion-durable-runs/README.md`: documents `TEMPORAL_SELF_NOW_MAX_ITEMS`.
- `tests/test_now_seats_per_organ.py`: updates docstring/expectations for 32-item ceiling.
- `services/orion-durable-runs/tests/test_experience_now.py`: adds `test_now_route_enforces_temporal_self_now_max_items_cap` verifying 24-item cap, truthful `"24 in all"` footer, and 32-item ceiling when raised.

## Schema / bus / API changes

- Added: Env-configurable `max_items` cap on `GET /temporal-self/now` (`TEMPORAL_SELF_NOW_MAX_ITEMS`, default `24`, max `32`).
- Removed: None.
- Renamed: None.
- Behavior changed: Schema `NowResponseV1.items` max length increases from `24` to `32` (reader-first compatible); live `GET /temporal-self/now` remains at `24` by default.
- Compatibility notes: Deploy readers (`orion-prime` / `orion-durable-runs`) before ever raising `TEMPORAL_SELF_NOW_MAX_ITEMS` above `24`.

## Env/config changes

- Added keys: `TEMPORAL_SELF_NOW_MAX_ITEMS=24` in `services/orion-durable-runs/.env_example` and `services/orion-durable-runs/docker-compose.yml`.
- Removed keys: None.
- Renamed keys: None.
- `.env_example` updated: Yes (`services/orion-durable-runs/.env_example`).
- local `.env` synced with `python3 scripts/sync_local_env_from_example.py --all-keys orion-durable-runs`, and `--check` exits 0: Yes (`check.log` recorded ok).
- skipped keys requiring operator action: None.

## Tests run

```text
PYTHONPATH=. .venv/bin/pytest -q tests/test_now_seats_per_organ.py orion/temporal_self/tests/test_now.py orion/prime/tests/
-> 768 passed in 23.65s

PYTHONPATH=.:services/orion-durable-runs .venv/bin/pytest -q services/orion-durable-runs/tests/test_experience_now.py
-> 18 passed in 3.08s

.venv/bin/python3 scripts/check_service_env_compose_parity.py orion-durable-runs
-> OK -- all 225 .env_example keys are exposed via environment:

.venv/bin/python3 scripts/check_attention_test_reads.py --base origin/main
-> ok: test 2026-12-b, open=True, Prime reads 49 named things

.venv/bin/python3 scripts/sync_local_env_from_example.py --all-keys orion-durable-runs --check
-> exited 0 (recorded ok for this HEAD)
```

## Evals run

```text
PYTHONPATH=. .venv/bin/python3 orion/prime/evals/run_prime_frame_eval.py
-> ALL PASS (including: PASS now: 16889 chars (cap 18000); 32 ids shown=True; cites kept 3 of 6)
```

## Docker/build/smoke checks

Not yet deployed or smoke-tested on live containers (`UNVERIFIED` live until merge and Juniper's deploy approval).

## Review findings fixed

- Finding (MAJOR-1): `orion/prime/thought.py` printed `{NOW_MAX_ITEMS} in all` (`32 in all`) whenever `dropped_by_total_cap > 0`, even while `orion-durable-runs` holds the cap at `24`.
  - Fix: Changed `_now_lines()` to report `effective_cap = len(lines)` when `dropped_total > 0`.
  - Evidence: `test_now_route_enforces_temporal_self_now_max_items_cap` asserts `"at most 2 per organ, 24 in all)" in frame` and `"32 in all" not in frame` (18/18 passing).
- Finding (MAJOR-2): No route-level test verified that `GET /temporal-self/now` enforced `TEMPORAL_SELF_NOW_MAX_ITEMS=24` and lifted to `32` when configured.
  - Fix: Added `test_now_route_enforces_temporal_self_now_max_items_cap` in `services/orion-durable-runs/tests/test_experience_now.py`.
  - Evidence: 18/18 tests passing in `test_experience_now.py`.
- Finding (MINOR-3, MINOR-4, MINOR-5): `settings.py` hardcoded `le=32` instead of `le=NOW_MAX_ITEMS`; stale `24` comments remained in `now.py`, `main.py`, `README.md`, and `run_prime_frame_eval.py`; `test_dream_carry_now_eval.py` sits at 6,786 / 7,000 chars for 24 items.
  - Fix: Bound `le=NOW_MAX_ITEMS` in `settings.py`, updated stale docs/eval fixture, and documented the `test_dream_carry_now_eval.py` budget check on issue #5637 before `TEMPORAL_SELF_NOW_MAX_ITEMS` is ever raised to `32`.
  - Evidence: `run_prime_frame_eval.py` passes (all checks PASS); 768/768 + 18/18 tests pass.

## Orion Round 3 review (keep-up run, 2026-12-22)

- Q1 footer after the flip: the now body now carries `max_items` (the cap it was cut to). `build_now` sets it; `coerce_temporal_now` sets it to the reader's own ceiling when it cuts. Prime prints it; with no field (older server) it prints 24. Wording during `2026-12-b` is unchanged. Tests: organ-cap-only drop at 32 says "32 in all"; a body without the field says "24 in all".
- Q2 offline replays: `build_now`'s default is now `NOW_DEFAULT_MAX_ITEMS` (24, the served cap), not the 32 ceiling, so the four offline reads match live with no per-call change. The durable-runs setting defaults to the same constant.
- Q3 over-long now: it does not blank. `tests/test_now_over_long_reader.py` feeds 40 items: coerce keeps 32 and counts 8 more in `dropped_by_total_cap`; Prime's frame shows 32 lines and its "N more" line counts the 8 it cut. The schema comment that said "an older reader blanks a longer now" was wrong since 2026-12-09 (commit 3afc8527ac) and is corrected.
- Q4 live gate: not built here; ticketed.
- Q5 seat census: 24 organs registered, all with kinds; 23 emit into the now today, Feeling is shadow-only.

## Restart required

Reader-first rollout order (every `TemporalNowV1` consumer before ever raising `TEMPORAL_SELF_NOW_MAX_ITEMS` above `24` after `2026-12-b` closes):
1. `orion-mind` (Prime runs there: `services/orion-mind/app/prime_loop.py` + `orion/prime/thought.py`)
2. `orion-thought` (`services/orion-thought/app/temporal_self_cue.py`)
3. `orion-hub` (`services/orion-hub/scripts/curiosity_now.py` & `orion/curiosity/`)
4. `orion-dream` (`services/orion-dream/app/carry.py`)
5. `orion-durable-runs` (`dream_carry_graph.py`, `reminiscence_now.py`, `dream_day_store.py`, `GET /temporal-self/now`)

For this PR (keeps live cap pinned at `TEMPORAL_SELF_NOW_MAX_ITEMS=24` during `2026-12-b`), after merge and Juniper's explicit deploy approval:

```bash
docker compose -f services/orion-durable-runs/docker-compose.yml up -d --build orion-durable-runs
```

## Risks / concerns

- Severity: Low
- Concern: Raising `TEMPORAL_SELF_NOW_MAX_ITEMS` from `24` to `32` later (after `2026-12-b` closes) could push `services/orion-dream/evals/test_dream_carry_now_eval.py` over its `MAX_PROMPT_CHARS=7000` ceiling (currently 6,786 chars at 24 items).
- Mitigation: `TEMPORAL_SELF_NOW_MAX_ITEMS` remains `24` in this PR; the `dream.carry` prompt budget check is logged on issue #5637 as a prerequisite before lifting the env cap.

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/5640
