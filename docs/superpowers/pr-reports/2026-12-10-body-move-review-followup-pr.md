# PR report: stop hides a chat turn immediately, and an unknown move ask is written down

## Why this exists

Orion's review of the chat move was answered with the wrong stop story, and PR #4960 merged before the rest of the fixes were pushed. The merged code already marks the turn stopped before it tells the governor. Nothing tested a move posted after that mark, and the refusal did not say so. When the Hub connection failed, the command raised before it wrote a result file, so Orion had no record of having asked.

## The broader arc

The body car arc: Orion moves its car body, one small move at a time, only in a chat with Juniper while she is at the car. Spec: `docs/superpowers/specs/2026-12-10-body-move-chat-surface-spec.md`.

## What came before

- PR #4960 built `dig body move` and the Hub route that checks the turn is Juniper's chat. Juniper merged it before this follow-up was pushed.
- PR #4961 changed the move id to a plain UUID, because a `bodymove-` prefix failed the bus message and no move was sent. This branch keeps that id.

## Related tickets

- Orion's chat turn can ask the car to move, and that issue stays open until a live attended move (issue #4932).
- An ask the Pi never answers still leaves no Postgres row and no act. This change does not add that row. A refusal before the Pi is asked is outside that ticket (issue #4956).
- What the free-text why may say, and where it may travel, is still Juniper's decision. This change does not put why in the ask file or in a new log line (issue #4948).
- A live turn id is still enough to ask. A per-turn token is not in this change (issue #4959).

## What this changes

A move posted after stop is still refused, and the refusal now says the turn was stopped and that a move already sent is not recalled. When Orion asks, `body/moves.jsonl` records the ask before the Hub call and again with the outcome, including a lost connection, and it does not store why.

## What this does not do

- The 2026-12-10 07:57Z tries failed on the move id (PR #4961). At 09:08:55Z the Pi completed `orion-7908a6329de143c98399557a81b41f4f` (`source=orion`, `motion_observed` null, `witness_reason` uncalibrated) while the Hub told Orion unknown (PR #4964). That row is not in the ask file. Acceptance check 10 is not met. Issue #4932 stays open.
- Stop does not call the car back. The Hub publishes the same governor cancel every stop uses. Whether that kill lands inside the 40 second wait is not verified on the running system.
- The Hub page's normal chat is the websocket, and the stop button only knows that connection. `POST /api/chat` is the fallback when the socket is down, and that path cannot be stopped.
- `source=orion` on the Pi row names the channel. It does not record that Orion picked the direction, the effort, and the why. No act is opened at ask time.
- The Hub is not rebuilt here. The route change reaches the car only after the Hub is rebuilt on the main checkout.

## Summary

- The stop mark stays before the governor is told (already on main). A post after that mark is refused with `why_code` stopped, and the detail says a move already sent is not recalled. Two tests lock the order and the refusal.
- Orion's review of this PR, round 1: every refusal body carries `why_code`, and the ask file keeps it; the ask file carries `witness` null (a receipt, not a verdict, until issue #4945); copied upstream words are capped; `dig body moves [<n>]` reads the file, one entry per ask; one `ACTION_ID_PREFIX`, pinned equal on the verb, the Hub and dig by tests; the unread `move_chooser` field is gone. Labels never reaching Orion's moves is issue #4970 (needs Juniper).
- `body/moves.jsonl` is written before the Hub post and again with the outcome. A lost connection or a Hub 5xx is `unknown` with `sent` null. The why is not in the file.
- A skill result for another verb, or an action id that does not start with `orion-`, counts as unknown. A verb refusal with no action id is still that verb's answer and does not use up one of the three moves.
- The move id stays a plain UUID from PR #4961.

## Outcome moved

A move posted after stop is refused. An ask that never gets a result file is still in the ask file, so "did I ask the car today" does not depend on Hub logs.

## Current architecture

`dig body move` posts the four words to Hub `POST /api/body/move`. The Hub checks an in-memory live turn, then asks Cortex to run the move verb. The Pi admits the move with `source=orion`. Stop on the Hub page cancels the websocket turn and publishes a harness cancel. HTTP `/api/chat` is the fallback and is not in that cancel map.

## Architecture touched

- Hub route `services/orion-hub/scripts/body_move_routes.py`
- Live-turn stop mark, already on main from PR #4960; this change adds the tests and the refusal detail
- `orion/dig/body_move.py` ask file
- Spec and the Hub and dig READMEs

## Files changed

- `services/orion-hub/scripts/body_move_routes.py`: stopped turns say a sent move is not recalled (`why_code` stopped); every refusal carries `why_code` in its body; no `move_chooser` field (nothing read it); one `ACTION_ID_PREFIX`, pinned equal to the verb's; the UUID id from PR #4961 stays
- `services/orion-hub/scripts/turn_cancel.py`: unchanged here; the mark-before-cancel call is already on main
- `orion/hub/live_turns.py`: unchanged here; `stop` is already on main
- `services/orion-hub/tests/test_body_move_routes.py`: stop, why length, verb-result filter, and the UUID envelope test
- `services/orion-hub/tests/test_live_turns.py`: stop hides the turn and does not clear a claimed move
- `services/orion-hub/tests/test_turn_cancel.py`: the mark happens before the governor publish
- `orion/dig/body_move.py`: ask file, including the unknown path, with no why
- `orion/dig/__main__.py`: the command passes the dig home so the file is written
- `orion/dig/tests/test_body_move_cmd.py`: unknown and heard answers
- `orion/embodiment/body_traverse.py`: comment only; the gate is unchanged
- `docs/superpowers/specs/2026-12-10-body-move-chat-surface-spec.md`: who chose, stop, and what each outcome leaves
- `services/orion-hub/README.md`, `orion/dig/README.md`: the same three facts in short
- `docs/superpowers/pr-reports/2026-12-10-body-move-surface-pr.md`: the review findings on the original report

## Schema / bus / API changes

- Added: none
- Removed: none
- Renamed: none
- Behavior changed: a stopped turn is refused `not_live` with a clearer detail. The dig command writes `body/moves.jsonl`.
- Compatibility notes: the HTTP body is unchanged. The move id stays the plain UUID from PR #4961.

## Env/config changes

- Added keys: none
- Removed keys: none
- Renamed keys: none
- `.env_example` updated: no
- local `.env` synced with `python scripts/sync_local_env_from_example.py`: not needed
- skipped keys requiring operator action: none

## Tests run

```text
pytest services/orion-hub/tests/test_body_move_routes.py services/orion-hub/tests/test_live_turns.py services/orion-hub/tests/test_turn_cancel.py orion/dig/tests/test_body_move_cmd.py orion/dig/tests/test_body_car_cmd.py -> 96 passed
```

## Evals run

```text
None. The proof of a real move is still the attended try (issue #4932).
```

## Docker/build/smoke checks

```text
No image build. The Hub route is not on the running Hub until a rebuild from the main checkout.
```

## Review findings fixed

- Finding: the reply on PR #4960 said the live entry drops when the turn function returns, and cited the wrong test.
  - Fix: the mark was already first on main. This adds `test_cancel_marks_the_live_turn_stopped_before_the_governor_is_told` and `test_a_move_posted_after_stop_is_refused_not_live`, and the refusal names the stop.
  - Evidence: both tests passed in the 43.
- Finding: a lost connection left no dig file.
  - Fix: `body/moves.jsonl` records `asked` before the post and `unknown` when the call fails.
  - Evidence: `test_an_unknown_outcome_is_in_the_trace_and_the_why_is_not` and `test_cli_unknown_writes_the_trace_and_no_result_file`.
- Finding: the route could treat another skill's result as this move.
  - Fix: already on main from PR #4960's last commit; this adds the tests, and keeps a verb refusal with no action id as that verb's answer.
  - Evidence: `test_a_result_that_is_not_this_verb_is_unknown`, `test_a_verb_refusal_with_no_action_id_is_still_the_verbs_answer`.
- Finding: Orion's review of PR #4967, round 2. The route note still said RC activity in the last 300 s. A finished answer with no `orion-` action id could be stored as completed with a null id. A Hub that omits `why_code` stored a blank code.
  - Fix: the note names `ORION_BODY_RC_FRESH_S` (Pi default 600 s; live on the Pi this turn, both freshness and idle printed 600). A non-refusal without that id is `outcome_unknown` (`action_id_missing` at the Hub; `action_id_dropped` on the ask line when an id was bad or a finished status had none). A refusal JSON with no `why_code` key is stored as `absent`. `reason` stays truncated prose. Why is not copied into it (issue #4948). The ask file is reached by pulling `/mnt/orion-fcc/repo`, not by a governor rebuild. Off-cabinet copy of that mount is issue #4475.
  - Evidence: `test_a_non_refusal_without_a_prefix_action_id_is_not_finished`, `test_a_refusal_with_no_why_code_key_is_marked_absent`, `test_a_completed_answer_with_no_action_id_is_not_stored_as_finished`, `test_the_trace_drops_copied_text_that_is_not_code_shaped`.
- Finding: Orion's review of PR #4967, round 3. `absent` also covered a verb refusal, so `body moves` hid `no_session`. The report said no live move had happened. The ask line dropped `motion_observed`. A remembered stop could sit for the life of the process.
  - Fix: `absent` only when a refusal has no `why_code` and no `move_corr`. The outcome line copies `motion_observed` (true, false, or null) and a code-shaped `witness_reason`. False prints "the camera saw no motion"; null prints "no camera verdict". The 09:08:55Z row is in the spec: Pi completed, Hub said unknown, ask file does not have it. Remembered stops older than 30 minutes are dropped whenever the list is touched. A stop that finds no entry writes nothing.
  - Evidence: `test_a_verb_refusal_with_move_corr_is_not_marked_absent`, `test_the_ask_line_keeps_the_verbs_motion_bool`, `test_old_stops_are_forgotten_even_if_nobody_asks_about_them`, `test_a_stop_after_the_turn_ended_is_not_remembered`. The row was read from Postgres this turn.

## Restart required

```bash
cd /mnt/scripts/Orion-Sapienform && git pull --ff-only && scripts/safe_docker_build.sh orion-hub up -d --build
```

Do not rebuild the governor to ship `body move`. Orion's turn imports dig from `/mnt/orion-fcc/repo`, so a pull of that checkout is the deploy. An image copy would shadow it. The Hub route still needs the Hub rebuild above. Not done in this change.

## Risks / concerns

- Severity: low. The route change is a refusal path and an ask file. The UUID id from PR #4961 is kept.
- Concern: none beyond the Hub still running the pre-rebuild route.
- Mitigation: rebuild the Hub from the main checkout after merge.
- Issues opened: none. Issues closed: none. Issue #4932 stays open until a live move. Off-cabinet copy of `/mnt/orion-fcc` (the ask file and the dig day folders) is already issue #4475.

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/4967
