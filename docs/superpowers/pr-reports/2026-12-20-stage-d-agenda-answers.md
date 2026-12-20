## Why this exists

Between December 17 and December 20, Prime woke 8 times specifically for ready explorer threads (and thought 88 times overall with the Stage D processes section in its frame), yet answered 0 threads and made 0 look or steer moves (`prime_agenda_item`: 100 open, 78 closed as `no_room`, 0 answered). Live read-only inspection of `orion-mind`, `conjourney`, and `orion-llm-gateway` showed the plumbing was on and not dropping answers — Prime literally emitted `"threads": []` and wrote in its Dec 19 20:33 reading (`7e97a4b7215f46c4`) that its *"only available move type (curiosity focus)"* was blocked. Three prompt and frame defects caused this: `WHAT CHANGED SINCE YOUR LAST THOUGHT` printed `(nothing)` on agenda wakes, `SYSTEM_PROMPT` still told Prime *"The one move you have today"* while omitting thread answering from its numbered checklist and hiding the 5 thread actions in the JSON template, and `orion/prime/processes.py` stamped `(its work closed before any answer)` onto 100% of open findings (178/178 live) because explorer chains finish in ~0.4 seconds before Prime's ~90-minute cadence.

## The broader arc

Epic issue #5159 builds Orion's persistent presence and mesh-wide thinking across four stages (design: `docs/superpowers/specs/2026-12-15-prime-presence-mesh-design.md`, sections 7 to 9). Stage D (issue #5158) closes the loop so explorer findings reach Prime, Prime answers or steers them, and the next explorer look changes because of that answer.

## What came before

- PR #5316 (merged, live since 2026-12-17 04:58 UTC) shipped Stage D end to end: the agenda table, thread ripening, agenda wakes, `WHAT YOUR PROCESSES ARE DOING`, Prime's thread answers and `commission_look`/`steer` moves, and explorer obedience. This patch fixes the prompt and frame framing bugs uncovered by the first three live days of PR #5316.
- PR #5333 (merged, live since 2026-12-17 16:09 UTC) preserved full wake fields (`wake_road`, `wake_reason`, `wake_ref`) in `temporal_self_event`, which let this investigation confirm all 8 live agenda wakes.

## Related tickets

- Build Stage D so explorer findings reach Prime and Prime steers the next look, and verify the live loop closes: issue #5158.
- Build the full persistent presence and mesh-thinking architecture in four stages: issue #5159.
- Rerun the agenda support replay on 2026-12-26 to measure whether multi-source thread support separates signal from chance: issue #5315.

## What this changes

- On an agenda wake (when `pending_changes` is empty), Prime now sees the waking `thread_id` right at the top of the frame under `WHAT CHANGED SINCE YOUR LAST THOUGHT:` instead of `(nothing)`, without adding any new section header or changing `prime_reads`.
- In `THREADS FORMING`, open findings whose explorer chain closed before Prime saw them are no longer stamped `(its work closed before any answer)` (the stored `prime_answer = "none_before_close"` audit field and Hub/dig `closed_unanswered` view are unchanged).
- When `processes` or other extra move kinds are enabled, Prime's system prompt no longer claims `curiosity_focus` is `"The one move you have today:"`, lists the active move kinds in step 3, adds step 5 to check and answer ready threads in `WHAT YOUR PROCESSES ARE DOING` (while explicitly keeping `"threads": []` valid), and spells out the valid thread actions in the JSON reply template (`keep | set_aside | join | split`, adding `accept` only when at least one shown finding has a `region_id`).
- When a thread answer is refused or malformed, `_answer_threads` now writes up to 5 per-refusal capped slots (`<action> <thread_id>: <why>`, 80 chars each, plus `; +N more` if more than 5) onto the durable `prime_thought` act close note (`orion_scope.grammar_acts.outcome_note` / `temporal_self_event.label`) after `threads ... not_carried_out=<N>`, sized so all 5 slots survive `PrimeRuntime._thought_close_note`'s `base[:500]` cut.
- The golden replay prompt contract is now checked in CI by `test_golden_replay_system_prompts_match_exact_prompt_contract` (verifying every golden `system_prompt` matches `system_prompt(...)` for its scenario flags and mapping `regulate_and_settle` back to `SYSTEM_PROMPT + REGULATE_PROMPT` with 0 other diffs); live prompt text is not persisted, so this guards accidental code/fixture drift rather than comparing against live gateway traffic.

## What this does not do

- This does not force Prime to answer any thread or make any move: `"threads": []` and `"move": null` remain normal, valid answers.
- This does not change the stored `prime_answer = "none_before_close"` audit value on `prime_agenda_item`, the `take_up` / `OPEN_ITEMS_MAX` rules (follow-up filed as issue #5561), or `prime_reads` (the running attention winner test is untouched).
- This does not fix the separate `circe-worker-chat` / `strata_json_rejected` `upstream_http_5xx` failure rate on `route=prime` (bug filed as issue #5560).
- Live behavior after this patch is UNVERIFIED until deployed and observed on a subsequent agenda wake.

## Summary

- Remove the misleading `(its work closed before any answer)` mark from open finding lines in `orion/prime/processes.py` while keeping `prime_answer = "none_before_close"` intact in stored data.
- Add `FrameInputs.woke_thread` in `orion/prime/thought.py` and populate it from `services/orion-mind/app/prime_agenda.py` when the waking thread is shown, so `WHAT CHANGED SINCE YOUR LAST THOUGHT:` names the waking thread instead of `(nothing)`.
- Update `system_prompt` in `orion/prime/thought.py` so active extra moves replace `"The one move you have today:"` and appear in step 3, `processes=True` adds step 5 for `WHAT YOUR PROCESSES ARE DOING` and lists the applicable thread actions in `_REPLY_THREADS` (advertising `accept` only when `accept_threads=True`, i.e., a shown finding carries a `region_id`), and import-time assertions guard each replaced anchor.
- Carry per-refusal capped slots (up to 5 slots at 80 chars each, plus `; +N more`) onto the durable thought close note returned by `AgendaSide._answer_threads` in `services/orion-mind/app/prime_agenda.py` so `orion_scope.grammar_acts.outcome_note` preserves every refusal reason (up to 5) inside `PrimeRuntime._thought_close_note`'s `base[:500]` cut and distinguishes refusals from silence.
- Add deterministic regression tests replaying the live closed-chain agenda-wake shape, conditional `accept` advertisement, and single + multi-refusal slot persistence in `orion/prime/tests/test_prime_processes.py` and `services/orion-mind/tests/test_prime_agenda_loop.py`, keep `orion/prime/tests/test_prime_reads.py` in sync, re-record `services/orion-mind/tests/fixtures/prime_replay_golden.json` (1 scenario changed: `regulate_and_settle.llm_calls`), and add `test_golden_replay_system_prompts_match_exact_prompt_contract` in `services/orion-mind/tests/test_prime_replay.py`.

## Outcome moved

- Live failure mode targeted: 0 of 8 agenda wakes (and 0 of 88 Stage D thoughts) produced a Prime thread answer or `commission_look`/`steer` move, with Prime echoing `"my only available move type (curiosity focus)"` and ignoring the waking thread in its reading.
- Verified in unit and loop tests; live impact is UNVERIFIED pending deploy and live observation on issue #5158.

## Current architecture

- `orion/prime/thought.py` builds `SYSTEM_PROMPT` with a 4-step top checklist and `"The one move you have today:"`, appending `REGULATE_PROMPT`, `TAKE_ON_PROMPT`, and `PROCESSES_PROMPT` at the bottom (chars 7,900–9,973), and renders `WHAT CHANGED SINCE YOUR LAST THOUGHT:` solely from `state.pending_changes`.
- `orion/prime/processes.py` renders `WHAT YOUR PROCESSES ARE DOING`, appending `(its work closed before any answer)` whenever `item.prime_answer == "none_before_close"` (true for 178/178 live rows because explorer chains finish in 0.4s median).
- `services/orion-mind/app/prime_agenda.py` passes `self._thought_thread` to `ProcessInputs.woke_thread` but does not surface it on `FrameInputs`.

## Architecture touched

- `orion/prime/processes.py` (frame rendering for `THREADS FORMING`)
- `orion/prime/thought.py` (`system_prompt`, `FrameInputs`, `frame_sections`)
- `services/orion-mind/app/prime_agenda.py` (`AgendaSide._read_processes`)
- No schema, bus, env, or `prime_reads` contract changes.

## Files changed

- `orion/prime/processes.py`: stop stamping `(its work closed before any answer)` on open findings in `_thread_line`.
- `orion/prime/thought.py`: add `FrameInputs.woke_thread`, surface waking thread under `WHAT CHANGED SINCE YOUR LAST THOUGHT:`, replace `"The one move you have today:"` and list active move kinds in step 3 when extra moves are enabled, add step 5 and explicit action names in `_REPLY_THREADS` / `PROCESSES_PROMPT` when `processes=True` (gating `accept` on `accept_threads=True`), and assert replaced anchors exist once.
- `services/orion-mind/app/prime_agenda.py`: set `inputs.woke_thread` when `self._thought_thread` is shown in `THREADS FORMING`, add `_shows_region`, and format per-refusal capped slots (`_compact_refusal`, `_refusal_note_tail`, `_tell_problems`) onto `_answer_threads`'s act close note and `_tell` output.
- `services/orion-mind/app/prime_loop.py`: pass `accept_threads=self._shows_region(processes_shown)` to `system_prompt(...)`.
- `orion/prime/tests/test_prime_processes.py`: add live-shaped regression test `test_agenda_wake_frame_and_prompt_do_not_hide_ready_threads_or_moves` (covering both `accept_threads=False` and `accept_threads=True`).
- `orion/prime/tests/test_prime_reads.py`: classify `woke_thread` under `INSIDE` and verify setting it does not change `prime_reads`.
- `services/orion-mind/tests/test_prime_agenda_loop.py`: add end-to-end loop regression tests for waking-thread surfacing, conditional `accept` advertisement, and single + multi-refusal slot persistence in `grammar_acts.outcome_note`.
- `services/orion-mind/tests/fixtures/prime_replay_golden.json` and `services/orion-mind/tests/test_prime_replay.py`: re-record golden replay for `regulate_and_settle.llm_calls` and enforce the prompt contract + back-mapping check as `test_golden_replay_system_prompts_match_exact_prompt_contract`.

## Schema / bus / API changes

- Added: none (`FrameInputs.woke_thread` is an internal Python dataclass field with default `None`).
- Removed: none.
- Renamed: none.
- Behavior changed: Prime's system prompt and frame text on thoughts with `processes=True` / extra moves / agenda wakes.
- Compatibility notes: fully backward-compatible; `prime_reads` output is unchanged, stored `prime_agenda_item` rows and Redis state schemas are unchanged, and `system_prompt(None) == SYSTEM_PROMPT` is preserved.

## Env/config changes

- Added keys: none.
- Removed keys: none.
- Renamed keys: none.
- `.env_example` updated: not needed (no env keys changed).
- local `.env` synced with `python3 scripts/sync_local_env_from_example.py --all-keys <service>`, and `--check` exits 0: `--check` ran and exited 0 (0 keys added or changed by this branch).
- skipped keys requiring operator action: none.

## Tests run

```text
PYTHONPATH=. /mnt/scripts/Orion-Sapienform/.venv/bin/pytest orion/prime/tests -q
-> 715 passed in 30.61s

PYTHONPATH=.:services/orion-mind /mnt/scripts/Orion-Sapienform/.venv/bin/pytest services/orion-mind/tests -q
-> 657 passed in 21.51s

git diff --check -> exit 0
python scripts/sync_local_env_from_example.py --check -> exit 0
python scripts/check_integration_seam.py -> OK
python scripts/check_cortex_routing.py -> ok
```

## Evals run

```text
PYTHONPATH=. /mnt/scripts/Orion-Sapienform/.venv/bin/python orion/prime/evals/run_prime_frame_eval.py
-> 14/14 PASS (processes: 8181 chars, cap 9000; now: 13337 chars, cap 14000; bounded: 2387 chars, cap 12000)
```

## Docker/build/smoke checks

```text
No Docker image was built and no live container was restarted (deploy requires Juniper's approval). Live behavior is UNVERIFIED.
```

## Review findings fixed

- Finding: `system_prompt` replaced `_STEP_3`, `_STEP_4_END`, and `_ONE_MOVE` in `SYSTEM_PROMPT` without import-time assertions, unlike `_REPLY_MOVE`, so a future wording edit to `SYSTEM_PROMPT` could silently turn those swaps into no-ops.
  - Fix: added `assert SYSTEM_PROMPT.count(...) == 1` for `_STEP_3`, `_STEP_4_END`, and `_ONE_MOVE` in `orion/prime/thought.py`.
  - Evidence: all 715 tests in `orion/prime/tests` and all 656 tests in `services/orion-mind/tests` pass after the guard.
- Finding (Orion Round 1 Q3): `accept` was advertised unconditionally in `_REPLY_THREADS`, step 5, and `PROCESSES_PROMPT` even though 0/181 live items have a `region_id` and a refused `accept` still consumes the wake via `take_up`.
  - Fix: added `accept_threads: bool = False` to `system_prompt(...)` and `AgendaSide._shows_region(...)` in `services/orion-mind/app/prime_agenda.py`, so `accept` is advertised only when at least one shown finding has a `region_id`.
  - Evidence: `test_agenda_wake_frame_and_prompt_do_not_hide_ready_threads_or_moves` and `test_accept_is_advertised_only_when_a_region_finding_is_shown_and_refusals_land_in_act_note` pass.
- Finding (Orion Round 1 Q4 & Round 2 Q3): `agenda.refused` lived only in Redis `PRIME_AGENDA_KEY`, `grammar_acts.outcome_note` carried only `not_carried_out=<N>` without action/thread/reason, and a single `[:180]` truncation over verbose refusal strings could barely hold 1.5 refusals.
  - Fix: replaced the single `[:180]` tail in `AgendaSide._answer_threads` (`services/orion-mind/app/prime_agenda.py`) with per-refusal capped slots (`_compact_refusal` stripping the repeated `"the answer ... was not carried out: "` wrapper into `<action> <thread_id>: <why>`, up to `REFUSAL_NOTE_SLOTS = 5` slots at `REFUSAL_SLOT_CAP = 80` chars each, plus `; +N more`), so 2–5 refusals all survive `PrimeRuntime._thought_close_note`'s `base[:500]` cut into `orion_scope.grammar_acts.outcome_note` (and `self._tell` similarly gives up to 5 capped slots within 600 chars).
  - Evidence: `test_accept_is_advertised_only_when_a_region_finding_is_shown_and_refusals_land_in_act_note` and `test_multiple_thread_refusals_each_get_a_capped_slot_in_durable_act_note` pass.
- Finding (Orion Round 1 Q8): the golden replay back-mapping check appeared only as a docstring comment in `services/orion-mind/tests/test_prime_replay.py`, not as an assertion.
  - Fix: added `test_golden_replay_system_prompts_match_exact_prompt_contract` in `services/orion-mind/tests/test_prime_replay.py` asserting every golden `llm_calls[*].system_prompt` matches `system_prompt(...)` and mapping `regulate_and_settle` back to `SYSTEM_PROMPT + REGULATE_PROMPT` with 0 diffs.
  - Evidence: `services/orion-mind/tests/test_prime_replay.py` passes.

## Post-deploy live check (read-only SQL, durable rows — no container log grep)

After deploy on issue #5158, verify from durable Postgres tables rather than rolling container logs or Redis (`orion:prime:readings` is a rolling 400-item Redis list via `LTRIM`, durable per-day snapshot lives in `orion_day_letter.material -> 'prime_day'`):

```sql
-- 1. Durable Prime thoughts since deploy: agenda wakes, thread answers, or per-slot refusals
SELECT act_id, opened_at, outcome_value, outcome_note
FROM orion_scope.grammar_acts
WHERE actor = 'prime'
  AND verb = 'infer'
  AND object_ref LIKE 'prime_thought:%'
  AND opened_at >= '<deploy_utc>'
  AND (outcome_note LIKE '%thread:%' OR outcome_note LIKE '%threads %')
ORDER BY opened_at DESC
LIMIT 20;

-- 2. Agenda item state distribution: state='answered' rises off 0 and open items move off the 100 cap
SELECT state, outcome, count(*) AS items,
       count(*) FILTER (WHERE direction IS NOT NULL) AS with_direction
FROM prime_agenda_item
GROUP BY state, outcome
ORDER BY state, outcome;

-- 3. Recent Prime-authored answers on prime_agenda_item
SELECT item_id, thread_id, state, outcome, closed_at,
       direction->>'action' AS action,
       direction->>'by' AS by_who,
       direction->>'reason' AS reason
FROM prime_agenda_item
WHERE state = 'answered'
ORDER BY closed_at DESC
LIMIT 20;
```

Note on scope of the live check: the sentinel-to-finding / `accept` lane is dark until weekly scout calibration runs (0/185 `prime_agenda_item` rows carry a `region_id`, 0/834 `exploration_finding` rows carry a `look_id`, 218/218 `orion_scope.scout_look` rows are inconclusive). Stage D's closed loop will be verified through `keep`/`set_aside`/`commission_look`/`steer` and the rows above, never claimed through `accept` (recorded on issue #5158).

## Restart required

Wait for Juniper's approval and merge to `main`, then rebuild and restart `orion-mind` from the clean primary `main` checkout:

```bash
scripts/safe_docker_build.sh orion-mind up -d --build
```

## Risks / concerns

- Severity: low
- Concern: `qwen3.8-flash-next-iq3_s` on `route=prime` could still choose `"threads": []` if it judges the current explorer connection findings not worth acting on; prompt and frame clarity removes the structural blockers, not Prime's right to pass.
- Mitigation: verify on the next live agenda wake after deploy (tracked on issue #5158) via the read-only SQL check above on `orion_scope.grammar_acts.outcome_note` and `prime_agenda_item`.

- Severity: medium
- Concern: `route=prime` hits ~50% `upstream_http_5xx` / `strata_json_rejected` (`Expecting ',' delimiter`) on `circe-worker-chat` (and the same missing final `}` defect hits `route=operator` and `route=agent`), which retries recover without losing thoughts but burns extra GPU work and delays thoughts.
- Mitigation: PR #5548 does **not** claim to fix issue #5560 — that defect belongs in `orion-llm-gateway` (tracked on issue #5560, updated with Orion's gateway evidence). Preserving the exact `"id": "..."}]}}` closing of the JSON reply template (issue #3425 protection) and shrinking net prompt+frame size by ~73 tokens on full 18-item wakes only avoids making issue #5560 worse.

- Severity: low
- Concern: `prime_agenda_item` sits at `OPEN_ITEMS_MAX = 100` and evicts ~35 open findings/day as `no_room` (median 40.9 h < 72 h TTL) across 25 open threads while `THREADS_SHOWN = 6` leaves non-ripe threads outside the window.
- Mitigation: opened follow-up issue #5561 to track agenda cap / single-support expiry / triage once Prime begins answering threads on issue #5158.

- Issues opened: issue #5560, issue #5561.
- Issues closed: none (issue #5158 stays open until live post-deploy proof).

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/5548
