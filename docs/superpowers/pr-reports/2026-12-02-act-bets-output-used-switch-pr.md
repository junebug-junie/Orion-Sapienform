# Act consequence bets, Patch 1b: three actors now bet that their output gets used

## Summary

- Two kinds of act now bet that another part of Orion uses what they made: paintings (`thought.painting`) and sleeps (`dream.cycle`). Before, they bet only that they finished. Retro watch looks (`hub.retro_watch`) were in the first list and were unlisted in round 3 until #4317 lands.
- One helper decides the bet for every act: `act_signal_for(verb, actor)` in `orion/grammar/output_used_families.py`. It reads a short list, `config/grammar/output_used_families.yaml`. A listed actor gets the `output_used` bet and a 24 h deadline. Every other actor is unchanged.
- Every place that opened an act with the word `"artifact_produced"` now calls the helper (25 call sites, 14 files). A test fails if anyone writes that word at an act open again.
- Two of the five planned actors are held back. `hub.retro_leisure` had no credited use in 14 days. `hub.world_pulse_read` passed the timing gate, but code review found it could never be credited (its only experience appears after the act closes). Ticket #4258.
- The body economy keeps pricing production, as the spec promised. An `output_used` act stays open until it is used or 24 h pass. Without a fix, hunger would have run a day late. Appetite and the Tier 1 lane share now read the producer's own finish time.
- A read-only gate prints each actor's use lag and fails if a listed actor's slowest use is 12 h or more.

## Outcome moved

About 700 acts a fortnight (170 paintings, 599 looks, 38 sleeps) stop being graded "did it run" (almost always yes) and start being graded "did anyone use it" (4% to 20% today). The grade can now be wrong, so it can teach Orion something.

## Current architecture

Patch 1a (#3994) already shipped the `output_used` signal and its resolver. The resolver closes an `output_used` act as "used" when a different organ cites an experience of the act's own organ on the act's turn, or its downstream-use row reads used. It closes it as "unused" at the deadline when the output was observable, and as void when nothing could ever have been seen. No producer opened an `output_used` act, so the resolver had nothing to do. Patch B (#4103) made act surprise `-ln p`. Patch C (#4100) made the self-monitor hold a faculty's old grade until a new bet key has 30 graded answers.

## Architecture touched

- New config file `config/grammar/output_used_families.yaml`, read once per process by the helper.
- Producers: Hub (`scripts/act_emit.py`), thought (`visual_steps.py`), dream (`act_emit.py`), durable-runs (`run_acts.py`; dream.day runs open as `dream.cycle`), and the unchanged-behaviour sites in Prime, curiosity replica, dig, actions, topic-foundry, embodiment.
- Images: hub, thought, dream and durable-runs now COPY the file. A test fails if a listed actor's producer image lacks it.
- Body economy: `orion/physiology/appetite.py` `ActRecord.done_at` / `production_grade`; `orion/physiology/choice.py` Tier 1 lane share.
- No schema, bus channel, env key or migration change.

## Files changed

- `config/grammar/output_used_families.yaml`: the list (three actors), with why two candidates wait.
- `orion/grammar/output_used_families.py`: parser (rejects verbs, duplicates, unknown keys, `durable.session_roundup`) and `act_signal_for`.
- `orion/grammar/evals/output_used_rollout_gate.py`: read-only per-actor gate; reports produced and used apart.
- 14 producer files: call the helper instead of writing the literal.
- `orion/physiology/appetite.py`, `orion/physiology/choice.py`: keep pricing production for `output_used` acts.
- `services/orion-{hub,thought,dream,durable-runs}/Dockerfile`: COPY the file.
- Tests: `tests/test_output_used_families.py` (new), `orion/physiology/tests/test_appetite_output_used.py` (new), `orion/self_monitor/tests/test_self_monitor_output_used_switch.py` (new), and updates in hub, dream, thought and durable-runs tests.
- CI: `orion-sql-writer-tests.yml` runs the new test and `orion/grammar/tests/test_output_used.py` (it ran nowhere before); `orion-durable-runs-tests.yml` runs `test_dream_cycle_act.py` (it ran nowhere before); eight workflows also trigger on the helper and the config folder.

## Schema / bus / API changes

- Added: none. `output_used` was already in `ActSignal` (1a).
- Removed: none.
- Renamed: none.
- Behavior changed: the three listed actors open `output_used` acts with an 86,400 s horizon. Their basis text keeps the producer's own deadline.
- Compatibility notes: readers already parse `output_used` (1a, live since 11-26).

## Env/config changes

- Added keys: none.
- Removed keys: none.
- Renamed keys: none.
- `.env_example` updated: no.
- local `.env` synced with `python scripts/sync_local_env_from_example.py`: not needed.
- skipped keys requiring operator action: none.

## Per-actor gate (live Postgres, read-only, 14 days to 2026-12-02 12:01Z)

`python -P -m orion.grammar.evals.output_used_rollout_gate --days 14`. Bar: slowest credited use under 43,200 s (half the 24 h deadline). "produced 1" and "producer 0" are the producer's own closes; "used" is the resolver's test, run over the same acts.

| actor | listed | acts | produced 1 | producer 0 | observable | used | lag p50 / p95 / max (s) | gate |
|---|---|---|---|---|---|---|---|---|
| thought.painting | yes | 170 | 170 | 0 | 170 | 33 | 1,655 / 5,075 / 5,435 | pass |
| hub.retro_watch | yes | 599 | 505 | 94 | 599 | 6 | 3,039 / 12,624 / 12,624 | pass |
| dream.cycle | yes | 38 | 10 | 28 | 21 | 3 | 1,691 / 1,984 / 1,984 | pass |
| hub.world_pulse_read | no | 718 | 551 | 141 | 716 | 20 | 2,019 / 10,731 / 33,336 | pass, held back (#4258) |
| hub.retro_leisure | no | 17 | 10 | 6 | 16 | 0 | none | fail: no use seen |

Produced and used are separate. A producer's 0 stays a graded 0. A producer's 1 waits for the use grade. `dream.cycle` has many producer zeros: 20 of 28 are sleeps that completed with 0 hypotheses, 4 are "no lasting trace", 3 are dream.day failures. Those are real "nothing made" grades, and they stay apart from use.

## Tests run

```text
PYTHONPATH=. pytest tests/test_output_used_families.py orion/physiology/tests orion/self_monitor/tests orion/prime/tests \
  orion/curiosity/tests orion/dig/tests orion/grammar/tests tests/test_act_ledger_contract.py \
  services/orion-dream/tests/test_dream_cycle_act.py                       1817 passed, 29 skipped
services/orion-durable-runs: pytest tests                                  1207 passed, 162 skipped
services/orion-thought: pytest tests                                       641 passed, 31 skipped
services/orion-dream: pytest tests                                         330 passed, 9 skipped
hub act tests (act_ledger_producers, retro_prime_attention_hub, retro_memory_export)  50 passed
sql-writer unit step (as CI) + orion/grammar/tests/test_output_used.py + new test     1464 passed, 316 skipped
services/orion-actions, orion-embodiment: pytest tests                     315 passed; 160 passed
static: test_no_personal_terms, test_organ_names_partition, test_check_integration_seam, check_integration_seam.py   35 passed; OK
Hub full folder locally: 5442 passed, 1 failed + 4 errors (fcc model label default reads the local env; consult belief
  store SQL needs a Postgres). Neither touches acts. Left to CI.
topic-foundry: local venv lacks joblib/sklearn; its act_emit change is call-shape only (covered by the sweep test).
```

## Evals run

```text
python -P -m orion.grammar.evals.output_used_rollout_gate --days 14    exit 0 (table above)
python -P -m orion.self_monitor.series_replay --days 7 --step-hours 24
  59158 bets read; faculties with two or more belief keys in a window: 0
  (no switch has happened, and the tool replays stored bets only; it cannot simulate one)
orion/self_monitor/tests/test_self_monitor_output_used_switch.py: per listed actor, real adapter + real reduce_bets:
  status, share and graded count stay the old key's at 1, 15 and 29 new graded answers; void (unobservable) closes
  never count; at 30 the grade reads the new key only.
Mutation: listing hub.world_pulse_read makes test_every_listed_actor_has_an_experience_that_exists_before_its_act_closes fail.
services/orion-sql-writer/evals/promise_acts_mutations.py needs a throwaway Postgres: CI only. This branch does not touch
  act_ledger.py, so its string match on close_act holds (the reviewer checked all five anchors).
```

## Docker/build/smoke checks

```text
No image built here. The four Dockerfile edits add one COPY line each; tests/test_output_used_families.py checks them.
```

## Review findings fixed

- Finding (material): `hub.world_pulse_read` could never be credited. Its only experience, `reading_turn`, is built from a closed act, and its downstream path is `no_link_path`. Every read would expire unused, and readings would reach Orion's now a day late.
  - Fix: removed it from the list. Ticket #4258. New test: every listed actor's organ must have an experience kind that does not read closed acts.
  - Evidence: the test fails when the actor is listed (mutation run above).
- Finding (minor): the gate's "produced" column would read 0 after a switch, since a producer's 1 now defers.
  - Fix: the gate counts a deferred close from `cost_json.seconds`, the same reading as appetite.
  - Evidence: `test_gate_passes_only_under_half_the_horizon_and_reports_produced_and_used_apart`.
- Finding (minor): the sweep test skipped files that failed to parse, and missed a module constant holding the word.
  - Fix: parse errors now fail; `signal_id=<NAME>` bound to the word at module level is flagged.
  - Evidence: `test_the_sweep_check_catches_each_shape`.
- Finding (minor): the sql-writer job did not trigger on the new test or the four Dockerfiles it reads.
  - Fix: added to both path lists.
- Finding (minor, kept): a producer finishing after its own deadline is no longer graded 0 by appetite (the defer runs before the late check).
  - Kept: live 30 days, 0 late closes for all three listed actors (`outcome_note LIKE 'late:%'`).
- Finding (minor, moot): the reading GPU-cost backfill only reads closed acts. Moot while `hub.world_pulse_read` is not listed; #4258 must handle it.
- Found by me before review (material): the switch would move the body economy. Appetite's hunger clock and the Tier 1 lane share read `closed_at`, which an `output_used` act only gets at use or at 24 h. Fixed with `ActRecord.done_at` and `production_grade`; `test_appetite_is_the_same_before_and_after_the_switch` and `test_tier1_lane_share_counts_slot_seconds_when_the_work_ended`.

### Orion review round 1 (keep-up stand-in run, 2026-12-02)

- Q1 (retro_watch near-constant 0): kept switched, per the spec's approved gate. Live check found the cause is wider (chat-only use path for all three actors): #4295.
- Q2 (ledger proof of a used close): exact queries on #4259; the painting-to-cite join was run live on a pre-switch act.
- Q3 (missing file is silent): rollout gate `stale_opens` detector, with a test. Code review (subagent): no bugs; fixed its one concern (a fixed image held the gate red for the whole `--days` window; now only the last 24 h counts).

## Restart required

Deploy order: the body-economy reader first, then the producers. Do not reorder: if a producer goes first, the first day of its acts reads as "not done yet" in appetite.

```bash
# After merge, from the clean primary main checkout synced with origin/main.
scripts/safe_docker_build.sh orion-durable-runs up -d   # appetite/choice fix + dream.day acts
scripts/safe_docker_build.sh orion-thought up -d        # thought.painting
scripts/safe_docker_build.sh orion-hub up -d            # hub.retro_watch
scripts/safe_docker_build.sh orion-dream up -d          # dream.cycle
```

orion-sql-writer needs nothing: the resolver is live since 1a. Prime, curiosity replica, dig, actions, topic-foundry and embodiment changed only how they call the helper; their behaviour is the same, so they can wait for their next routine rebuild.

## Risks / concerns

- Severity: medium
  - Concern: live path UNVERIFIED. No `output_used` act has opened yet.
  - Mitigation: #4259 (verify-live) holds the checks: only `output_used` opens for the three actors after deploy, the resolver closes them, the gate's produced column is not zero, and the series replay holds the old grades.
- Severity: low
  - Concern: `hub.retro_watch` is used rarely (6 of 599 in 14 days). Its new grade will read mostly 0. That is the true consequence today, and the self-monitor holds its old grade until 30 graded answers.
  - Mitigation: the series break (Patch C); the old grade stays visible during the hold. Appetite still prices production, so a low use grade does not starve the family.
- Severity: medium
  - Concern (Orion r1 Q1, checked live): every credited use of all three switched actors in 14 days came through one path, the chat stance citing an arc (`act_downstream_use`, `thought_decision.day_citations`). The `experience_use` path credited 0. So a 0 can mean "Juniper did not chat", not "nobody used it".
  - Mitigation: #4295 (design, needs-juniper): void mask by reply base rate, or a non-chat reader. Not a blocker: the spec already accepts low use rates (look ~4%).
- Severity: low
  - Concern: a service whose image lacks the file opens `artifact_produced` for a listed actor, with one info log line.
  - Mitigation: test checks each listed actor's producer images; a per-actor map in the test must name new actors. Orion r1 Q3: the rollout gate now also reads the ledger and fails a listed actor that opened `artifact_produced` after its first `output_used` act in the last 24 h (`stale_opens`).
- Not done on purpose: `salience_magnitude` for `action_outcome` in `organs.yaml` waits until 1b is live (spec).
- Issues opened: #4258 (follow-up: reading lane needs a producer-time experience), #4259 (verify-live: this switch; Orion r1 Q2 ledger queries added as a comment), #4295 (design, needs-juniper: use depends on Juniper chatting).
- Issues closed: none. Part of #3953.

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/4263

🤖 Generated with [Claude Code](https://claude.com/claude-code)

## Orion round 2 (keep-up run, 2026-12-02)

- Hunger holds output_used acts out of the surprise need until Patch 3's citing-organ gate (>= 3 citing organs, none
  over 70%). Today every credited use comes from one site, so a use priced near the 0.01 floor (~4.6 nats) would
  wake Prime on one reader's habit. SQL `_HUNGER_HELD_OUTPUT_USED`, predicate `is_held_output_used_act`, log
  field `skipped_output_used`, replay eval mirrors it. Real-Postgres test extended.
- Rollout gate: a listed actor fails when it opened acts in the last 24 h but none output_used ("not switched"), or
  opened none ("dark"). `--before-switch` skips the not-switched check for the pre-deploy listing decision.

## Orion's review round 3 (keep-up run, 2026-12-03)

- **Q1** Nothing schedules the rollout gate; the deploying session runs it and quotes it on #4259. A dark listed actor after the switch now reads UNVERIFIED and exits 3, not 1 (before the switch it still fails). hub.retro_watch is unlisted (see Q3).
- **Q2** The used note names the path that credited the use: "used: another organ cited this act's experience" (experience_use) or "used: a later record cited this act's output" (act_downstream_use, e.g. the day-letter citations). The verdict word stays "used". A test pins the hunger hold to the "nobody has used it yet" wording: lifting the hold fails it until the wording changes.
- **Q3** hub.retro_watch unlisted until #4317 (its look experience carries no correlation_id). Merge order: the #4317 fix before or with this PR, so painting and dream.cycle's new keys do not fill on a half-broken join.
- **Q4** The hunger hold fails closed: an act row that names no signal is held too (Python predicate and SQL; real-Postgres test row).
