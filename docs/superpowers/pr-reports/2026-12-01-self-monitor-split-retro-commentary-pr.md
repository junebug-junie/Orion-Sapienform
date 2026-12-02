# Self-monitor: grade game lines to Juniper alone; delivered guest lines are a counted receipt (#4098)

Stacked on #4100 (branch `feat/c-faculty-series-break`). Merge #4100 first. Fixes #4098.

## Summary

- Orion's track record for its game lines now holds one bet, not two. Before, one number mixed "did Juniper react to my line" (about 10% yes) with "was a guest's line delivered" (always yes).
- The split uses the act's signal column, not note text. A line to Juniper bets `juniper_replied`. A line to a guest, or to nobody named, bets `artifact_produced`.
- A delivered guest line is not graded at all. Its act opens and closes in one step, so it can never miss (live 30 days: 19 of 19 closed 0.0 s after opening). Grading it would hand out a perfect record for nothing. Its rows are left out and counted on the Juniper-line faculty: "left out 13 of 157 settled rows: lines to a guest or nobody named".
- The act gate maps each ledger row with its own signal, so it counts the same attempts the grade reads. `ActGate.decide` takes `signal_id`.
- The Juniper-line faculty's plain name says what is graded: "tries to get a thumbs-up or a reply from Juniper to a game line".

## Outcome moved

Read-only report on live Postgres, main and branch run on the same DB at the same minute (2026-12-02 06:26Z, 7 days):

```text
main    act.hub.retro_commentary.say   157 graded  unreliable  works 15%
branch  act.hub.retro_commentary.say   144 graded  unreliable  works 9%   reason: left out 13 of 157 settled rows (guest lines)
```

Full faculty diff, main vs branch (status, n_graded, reliability) over all faculties: only two ids differ. One is the retro line above. The other is `juniper.reachable`, added by #4100 (168 graded, reliable). No other faculty moved.

Who the page was told (30 days of `retro_line`, joined to the act): 183 lines to Juniper in 25 sittings, 14 to a guest in 2 sittings, 1 with nobody named. Since the split shipped (2026-11-25) every line with an act sits on the right side. The 6 mis-bucketed lines are all from 2026-11-24, before `juniper_replied` existed, and are out of the window. `player_stated` can only be `juniper`, `guest` or null (`PlayerStated` literal; the Hub route answers 422 to anything else).

## Current architecture

The self-monitor organ reads closed acts from `grammar_acts` and groups them into faculties by `act.<actor>.<verb>[.<name>]`. The faculty key had no signal in it. Patch C (#4100) separates a family that switches signal, but leaves two families that run side by side blended.

## Architecture touched

Only `orion/self_monitor`. No service code, no schema, no bus channel, no env key. The gate's ledger SQL gains one selected column (`signal_id`); every caller reads rows by name.

## Files changed

- `orion/self_monitor/adapters.py`: `act_faculty` takes an optional `signal_id`; `SIGNAL_FACULTY_NAMES` lists the split; `RECEIPT_SPLITS` masks the delivered side.
- `orion/self_monitor/collect.py`: "left out N of M" counts that faculty's rows, not every row of the source.
- `orion/self_monitor/gate.py`: ledger SQL selects `signal_id`; rows are mapped with it; `decide(signal_id=...)`.
- `orion/self_monitor/replay.py`: gate replay reads and maps the signal too.
- `orion/self_monitor/names.py`: the plain name.
- `orion/self_monitor/record.py`, `tests/test_self_monitor_series_break.py`: comments point at the split.
- `orion/self_monitor/tests/test_self_monitor_retro_line_split.py`: regression tests.

## Schema / bus / API changes

- Added: none
- Removed: none
- Renamed: none
- Behavior changed: delivered guest lines leave the `act.hub.retro_commentary.say` grade and are counted on its reasons. `ActGate.decide` gains an optional `signal_id`.
- Compatibility notes: the faculty id is unchanged and its status stays `unreliable`, so no status-change event fires from the split.

## Env/config changes

- Added keys: none
- Removed keys: none
- Renamed keys: none
- `.env_example` updated: no
- local `.env` synced with `python scripts/sync_local_env_from_example.py`: not needed
- skipped keys requiring operator action: none

## Tests run

```text
pytest orion/self_monitor/tests orion/grammar/tests/test_output_used.py orion/prime/tests/test_promise_one_clock_one_bet.py   195 passed
pytest orion/mindloop orion/temporal_self orion/physiology                                762 passed
orion-actions tests/test_self_monitor_journal_gate.py tests/test_act_emit.py             28 passed
orion-thought tests/test_self_track_record_cue.py evals/test_self_track_record_truth_eval.py   16 passed
orion-hub --noconftest tests/test_self_monitor_questions.py                             4 passed
orion-hub tests/test_retro_leisure_self_start.py                                        32 passed
orion-mind tests/test_prime_self_monitor_gate.py tests/test_prime_consent_responder.py  36 passed
orion-embodiment tests/test_town_self_start.py                                          19 passed
Mutation: RECEIPT_SPLITS entry removed -> 2 of 6 split tests fail; gate row signal dropped -> 2 of 6 fail.
```

## Evals run

```text
python -P -m orion.self_monitor.report --json on main and on the branch (live Postgres, read-only): diff above
orion-thought truth eval (every number shown resolves to its record)  passed
```

## Docker/build/smoke checks

```text
None. Pure library change in orion/self_monitor; no compose, Dockerfile or dependency change.
```

## Review findings fixed

- Finding (Orion r1 Q1): the delivered faculty could only read 100%.
  - Fix: masked as a receipt, counted on the Juniper faculty's reasons.
  - Evidence: `test_a_delivered_line_is_a_counted_receipt_not_a_bet`, `test_juniper_lines_are_graded_alone_and_the_receipts_are_counted`.
- Finding (Orion r1 Q3): the gate read the Juniper-only status but counted both families' attempts.
  - Fix: the ledger read selects `signal_id` and maps each row with it; `decide` takes `signal_id`.
  - Evidence: `test_a_gate_on_the_split_doer_reads_one_population` (fails without the fix).
- Finding (Orion r1 Q5): "game lines I say to Juniper work 9%" read as line quality.
  - Fix: the name says what is graded (thumb up or reply inside 5 minutes).
  - Evidence: `test_the_cue_says_what_the_grade_measures`.
- Earlier review: long lines rewrapped (6b749844c).

## Restart required

```text
After #4100 and this PR merge: rebuild the services that bake orion/self_monitor (orion-durable-runs runs the organ, orion-thought prints the cue, orion-hub mints self-questions; orion-actions, orion-mind, orion-embodiment hold the act gate) through the normal post-pull rebuild from the primary main checkout. Nothing to restart by hand.
```

## Risks / concerns

- Severity: low
- Concern: UNVERIFIED live: the deployed organ's state, cue text, status-change rows and self-question mints after the change. Verified only through the read-only report on live data.
- Mitigation: #4181 lists the exact checks for the first 24 h after deploy.
- Severity: low
- Concern: the cue's "I expect Y%" for act faculties is the ledger's stamped p, not a chance Orion stated. Not shown for this faculty today (it reads unreliable).
- Mitigation: #4178.
- Issues: closes #4098. Opened #4178 (stamped-p wording), #4179 (hourly bets treated as independent), #4180 (other receipt-shaped act families), #4181 (verify live). Commented on #4167 (cross-check served against fit.arm) and #4129 (exemptions re-check).

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/4137

🤖 Generated with [Claude Code](https://claude.com/claude-code)
