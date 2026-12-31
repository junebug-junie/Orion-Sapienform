# Missed finding bets wake Prime in Orion's own words

## Why this exists

When Orion's curiosity run bets "95% sure" on a measurement and the bet misses, Prime should wake and think about it. Reading the code showed this was already wired by PR #4711: hunger picks finding-bet rows by their payload flag. But the line Prime reads said the chance came from "the act ledger's estimate", which is false. Orion stated that chance. A long "why" could also cut the cite off the end of the line.

## The broader arc

Motive from the mesh, design PR #4603 (`docs/superpowers/specs/2026-12-07-motive-from-the-mesh-design.md`), step A.4: "a miss can become a need". Partner design PR #4696 (needs-not-cost drive).

## What came before

- PR #4711 built swing A: bet clause, parser, grader, and the `finding_bet` experience. Merged and deployed 12-08.

## Related tickets

- Grading has not happened live yet; the first bet's deadline is 2026-12-11 23:01Z. Tracked in the PR #4711 report (verify after the deadline).

## What this changes

- A surprise line for a finding bet now says "your own bet in a curiosity run gave what happened a 5.0% chance".
- A long finding "why" is shortened so the `[experience:...]` cite always stays on the line.
- The label no longer says "finding bet: finding bet".
- Tests now prove the whole chain: placed, graded, experience, stored column, hunger SQL on real Postgres, `compute_needs`, `pick_wake`.

## What this does not do

- No change to what hunger reads. `OUTCOME_SURPRISAL_KINDS` and `NeedV1` (shared with session f7) are unchanged.
- No horizon-origin guard. That is guard 1 in the needs-not-cost design, Patch 5, owned by f7.
- No live proof. No finding bet has been graded yet: 0 rows in `prediction_turn_self_bet` with faculty `curiosity.finding` at 04:24Z 12-09. **UNVERIFIED live** until after 2026-12-11 23:01Z.

## Summary

- `orion/prime/hunger.py`: new `STATED_BET_KINDS` (`finding_bet`), read only by `chance_words`. f7 asked to keep it a set that relief bets (design M6) will extend.
- `orion/prime/hunger.py` `surprise_needs`: the label gives way, never the cite.
- `orion/temporal_self/sources.py` `finding_bet`: label without the repeated kind word; `stated_p` rounded to 6 digits.
- CI: `orion-prime-tests.yml` also runs when the finding-bet source, grader or organ registry changes.

## Outcome moved

A confident wrong theory wakes Prime with a line that tells the truth about where the chance came from, and always carries the cite.

## Current architecture

Grader (orion-prediction) writes `prediction_turn_self_bet`. The durable-runs chronicle joins it with Hub's `curiosity_finding_bet` into a `finding_bet` `temporal_self_event`, with `surprise_nats` and `surprise_kind='surprisal'` in the payload. `HUNGER_SURPRISES_SQL` picks rows at or above ln 10 by that flag. `GET /temporal-self/hunger?organ=prime` hands them to Prime; `surprise_needs` turns each into a content line.

## Architecture touched

orion-prime (pure hunger logic, runs in orion-mind), durable-runs chronicle query. No bus, schema or env change.

## Files changed

- `orion/prime/hunger.py`: truthful chance words; cite-safe label budget.
- `orion/temporal_self/sources.py`: label wording; `stated_p` rounding.
- `services/orion-durable-runs/app/main.py`, `orion/prime/evals/run_prime_hunger_surprisal_replay.py`: compare with `SURPRISE_BAR_FLOOR`.
- `orion/prime/tests/test_finding_bet_wakes_prime.py`: new lifecycle tests.
- `services/orion-durable-runs/tests/test_prime_hunger_sql_postgres.py`: two real-Postgres tests.
- `.github/workflows/orion-prime-tests.yml`: trigger paths.
- this report.

## Schema / bus / API changes

- Added: none. Removed: none. Renamed: none.
- Behavior changed: the text of a finding-bet surprise line and of the `finding_bet` label.
- Compatibility notes: no `finding_bet` event exists live yet, so no stored label changes.

## Env/config changes

None.

## Metric quality gate (finding-bet surprisal as an input to hunger)

1. **Provenance.** `orion/temporal_self/sources.py` `finding_bet` sets `surprise_nats = bet_surprisal(stated_p, hit)` = `orion/prediction/surprisal.py` `outcome_surprisal` = -ln q(outcome). The column is written by `stored_payload_surprise` in `event_row` (`temporal_self_store.py`).
2. **Independence.** The p is the curiosity run's own stated chance. The outcome is a read of a table the curiosity or intention lanes did not write (self-graded bets are void). No other hunger input shares this sensor or computation: `prediction_surprise` is a forecast over a series, and act closes use the act ledger's family rate.
3. **Theory anchor.** Shannon surprisal of the observed outcome under a stated probability; the same ln 10 bar the B0 patch set for every kind (Juniper, 11-26).
4. **Live data.** No graded finding bet exists yet (0 rows, 04:24Z 12-09). Rest point: a hit at a stated p of 0.9 or more scores at most -ln 0.9 = 0.105 nats, far under the bar, so a calibrated Orion reads calm. A 70% miss (the live bet's own p) scores 1.20 nats and wakes nothing. **UNVERIFIED live** until the 12-11 deadline.
5. **Existing mechanism.** Reuses the existing surprise need, bar and payload flag. No new need or detector.
6. **Reversibility.** Remove `finding_bet` from `STATED_BET_KINDS` and the words change back. To stop the input entirely, drop `surprise_kind` from the reader's payload. No schema to unwind.

## Tests run

```text
pytest orion/prime orion/temporal_self/tests orion/curiosity services/orion-durable-runs/tests/test_prime_hunger_sql_postgres.py
  (ORION_ADMISSION_TEST_DSN = throwaway postgres:16 container)
1316 passed, 29 skipped
pytest services/orion-durable-runs/tests -k "temporal_self or hunger or finding or source"
125 passed (1 unrelated collection error: tests/test_admission_review_regressions.py cannot import orion when run from the service folder)
scripts/check_integration_seam.py: OK; scripts/check_cortex_routing.py: ok
Regression checks: without the chance_words branch, 2 lifecycle tests fail; without the rounding, the raw-float unit test fails.
```

## Evals run

```text
orion/prime/evals/run_prime_hunger_surprisal_replay.py not run: there are no finding_bet rows to replay yet.
```

## Docker/build/smoke checks

```text
No build. No runtime config change.
```

### Orion review, round 2

- The lifecycle test read hunger with the strict bar, while production passes the floor. Fix: the test helper uses `SURPRISE_BAR_FLOOR`. A new Postgres test stores 5e-11 nats under ln 10 (read) and 1e-9 under (not read). Evidence: with the strict bar swapped back in, that test fails.
- A clamped chance was printed as if Orion stated it. Fix: the chronicle query reads `curiosity_finding_bet.clamped`. The label says "at 98% (the most a bet can state; you wrote more)", and the payload carries `stated_p_clamped`. Evidence: `test_a_clamped_chance_is_said_as_the_bound_not_as_orions_own_number`.
- A long line could drop the label (the need's only subject) and keep the stock phrase. Fix: "nobody has used it yet" goes first, then the label, never the cite. Evidence: `test_the_stock_phrase_gives_way_before_the_subject`.

### Orion review, round 3

- The 1e-10 floor cannot absorb a 4-byte stated_p (0.8999999761581421 misses ln 10 by 2.4e-7). Fix: the chronicle reads the clause's own float8 `b.stated_p` first (`COALESCE(b.stated_p, s.stated_p)`). `round(p, 6)` stays as a second guard. Evidence: the end-to-end Postgres test gives the graded row a different stated_p; with `s.stated_p` read instead, it fails.
- At the bound, the tail still said Orion gave a 2.0% chance. Fix: for a stated bet at the bound, the tail says "a 2.0% or smaller chance". Evidence: `test_a_clamped_chance_is_said_as_the_bound_not_as_orions_own_number`.

## Review findings fixed

- Finding: a 90% miss could fall just under the ln 10 bar, because `prediction_turn_self_bet.stated_p` is `real` (0.9 is stored as 0.8999999761581421).
  - Fix: the query prefers the clause's double-precision p, and the reader rounds to 6 digits.
  - Evidence: measured on real Postgres. psycopg reads a `real` column through its shortest text form, which is 0.9, so the live chain passed even before the fix. The guards cover a binary or `float8` read. The new end-to-end test covers p = 0.9.
- Finding: a why of about 85 characters or more pushed the `[experience:...]` cite past the 300-character cap.
  - Fix: `surprise_needs` shortens the label to fit, never the tail.
  - Evidence: `test_a_long_why_never_pushes_the_cite_off_the_wake_line`.
- Finding: the "finding bet: finding bet" label wasted space.
  - Fix: the label starts "stated ...".
- Finding: CI did not rerun the lifecycle test when the source, the grader or `organs.yaml` changed.
  - Fix: added those three paths to `orion-prime-tests.yml`.
- Orion's review round 1 (PR #4819): bar compared with a 1e-10 nats tolerance (`SURPRISE_BAR_FLOOR`, in Python and in hunger's SQL); the untested `coalesce` removed (only `round(p, 6)` is load-bearing, and it is tested); the cite survives even when head and tail pass the cap; the Postgres test imports the bar; `orion-durable-runs-tests.yml` reruns on `orion/prime/hunger.py`.
- Not fixed (low): a chance stated below 2% or above 98% is clamped, so the line says 2.0% where Orion wrote 1%. The clamp is the bet rules' own floor; the line reports the chance that was scored.

## Restart required

```text
After merge: orion-mind (Prime's hunger) and orion-durable-runs (the chronicle query). Ask Juniper before deploying.
```

## Risks / concerns

- Severity: low. Concern: live proof waits for the first graded bet (12-11 23:01Z), and that bet's p is 0.7, so it will not wake Prime even if it misses. Mitigation: the test chain covers p 0.9 and 0.95; live proof needs a bet at p 0.9 or more.
- Cross-session: f7 confirmed no collision on `hunger.py`. Session 62 confirmed by code search that act-consequence code never reads `prediction_turn_self_bet` (no live query).
- Issues opened: issue #4853 (verify-live: grading and a confident-miss wake), issue #4854 (Orion's read role cannot read its own bets and experience; needs Juniper). Issues closed: none.

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/4819

🤖 Generated with [Claude Code](https://claude.com/claude-code)
