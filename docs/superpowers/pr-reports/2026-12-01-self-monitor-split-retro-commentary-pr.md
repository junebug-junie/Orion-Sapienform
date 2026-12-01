# Self-monitor: grade game lines to Juniper apart from delivered guest lines (#4098)

Stacked on #4100 (branch `feat/c-faculty-series-break`). Merge #4100 first. Fixes #4098.

## Summary

- Orion's track record for its game lines now holds one bet, not two. Before, one number mixed "did Juniper react to my line" (about 10% yes) with "was a guest's line delivered" (always yes).
- The split uses the act's signal column, not note text. A line to Juniper bets `juniper_replied`. A line to a guest, or to nobody named, bets `artifact_produced`.
- Lines to Juniper keep the old faculty id, `act.hub.retro_commentary.say`. Delivered guest lines get a new one, `act.hub.retro_commentary.say.delivered`.
- Both get plain names for the cue: "game lines I say to Juniper" and "game lines delivered to a guest or an unnamed player".
- The split is one table, `SIGNAL_FACULTY_NAMES` in `orion/self_monitor/adapters.py`. Every other doer reads exactly as before.

## Outcome moved

The live report (`python -P -m orion.self_monitor.report`, read-only, 7 days to 2026-12-01):

```text
before
unreliable  act.hub.retro_commentary.say            157 bets  works 15%  stated 19%  (belief keys open side by side, blended)
after
unreliable  act.hub.retro_commentary.say            144 bets  works 9%   stated 13%
reliable    act.hub.retro_commentary.say.delivered   13 bets  works 100% stated 96%
```

Raw ledger check, same window: `juniper_replied` 144 acts, mean outcome 0.097; `artifact_produced` 13 acts, mean 1.000.
Every other faculty line in the report was unchanged except for new bets that landed between the two runs.

The cue Orion reads now says "My game lines I say to Juniper (act.hub.retro_commentary.say) work 9% of the time" instead of a 15% number built from two bets. The delivered faculty reads `reliable`, and the cue only prints broken, unreliable or miscalibrated faculties, so it stays out of the cue.

## Current architecture

The self-monitor organ reads closed acts from `grammar_acts` and groups them into faculties by `act.<actor>.<verb>[.<name>]`. The faculty key had no signal in it. Patch C (#4100) separates a family that switches signal, but on purpose leaves two families that run side by side blended, because cutting over would drop one.

## Architecture touched

Only `orion/self_monitor`. No service code, no schema, no bus channel, no env key.

## Files changed

- `orion/self_monitor/adapters.py`: `act_faculty` takes an optional `signal_id`; `SIGNAL_FACULTY_NAMES` lists the one split; `grammar_act` passes the row's signal.
- `orion/self_monitor/names.py`: plain names for both faculties.
- `orion/self_monitor/gate.py`: docstring says the gate reads a split doer unsplit (its ledger read has no signal).
- `orion/self_monitor/replay.py`: comment, replay mirrors the gate.
- `orion/self_monitor/record.py`, `tests/test_self_monitor_series_break.py`: comments point at the split; the side-by-side blend stays as the fallback for unlisted families.
- `orion/self_monitor/tests/test_self_monitor_retro_line_split.py`: new regression tests.

## Schema / bus / API changes

- Added: none
- Removed: none
- Renamed: none
- Behavior changed: a new faculty id, `act.hub.retro_commentary.say.delivered`, appears in the self-monitor state.
- Compatibility notes: the old id keeps the Juniper lines (144 of the 157 bets), so its Temporal Self arcs carry on. Its status stays `unreliable`, so no status-change event fires from the split. The new faculty starts its own arc. Grades are rebuilt from the window each run, so no history is lost.

## Env/config changes

- Added keys: none
- Removed keys: none
- Renamed keys: none
- `.env_example` updated: no
- local `.env` synced with `python scripts/sync_local_env_from_example.py`: not needed
- skipped keys requiring operator action: none

## Tests run

```text
pytest orion/self_monitor/tests                                    177 passed (CI job "Self-monitor organ / record")
pytest services/orion-thought tests/test_self_track_record_cue.py evals/test_self_track_record_truth_eval.py   16 passed
pytest services/orion-hub --noconftest tests/test_self_monitor_questions.py   4 passed
pytest orion/temporal_self                                         366 passed
pytest orion/mindloop orion/prime/tests/test_prime_consent.py orion/dig/tests/test_look.py orion/grammar/tests/test_promise_acts.py orion/physiology   471 passed
Mutation: with the SIGNAL_FACULTY_NAMES entry removed, 3 of the 4 new tests fail.
```

## Evals run

```text
python -P -m orion.self_monitor.report   (live Postgres, read-only)   before/after above
orion-thought truth eval (every number shown resolves to its record)  passed
```

## Docker/build/smoke checks

```text
None. Pure library change in orion/self_monitor; no compose, Dockerfile or dependency change.
```

## Review findings fixed

- Finding: the gate docstring said the gate and the grader always agree on faculty names. For a split doer they no longer do.
  - Fix: the docstring now names the exception and says no gate caller gates `hub.retro_commentary`.
  - Evidence: `orion/self_monitor/gate.py` docstring; `test_the_gate_still_reads_the_unsplit_faculty`.
- Finding: gate replay maps rows without the signal.
  - Fix: kept on purpose (replay mirrors the gate) and said so in a comment.
  - Evidence: `orion/self_monitor/replay.py`.
- Finding (nit): the delivered faculty can only read 100%, so it could be an empty line in the cue.
  - Fix: none needed. The cue prints only broken, unreliable or miscalibrated faculties.
  - Evidence: `NOTABLE` in `orion/self_monitor/cue.py`.
- Finding (nit): a few new lines ran past 120 characters.
  - Fix: rewrapped.
  - Evidence: commit 6b749844c.

## Restart required

```text
After #4100 and this PR merge: rebuild the services that bake orion/self_monitor (orion-durable-runs runs the organ, orion-thought prints the cue, orion-hub mints self-questions) through the normal post-pull rebuild from the primary main checkout. Nothing to restart by hand.
```

## Risks / concerns

- Severity: low
- Concern: the act gate still reads hub.retro_commentary as one faculty, because its ledger read has no signal. Nothing gates that doer today.
- Mitigation: written in the gate docstring; adding `signal_id` to the gate's ledger read is the fix if a gate ever covers it.
- Severity: low
- Concern: UNVERIFIED live: the deployed organ's state, the cue text and the Temporal Self arcs after the split. Verified only through the read-only report on live data.
- Mitigation: after deploy, run `python -P -m orion.self_monitor.report` and read the self-monitor state for both ids.
- Issues: closes #4098. None opened.

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/4137

🤖 Generated with [Claude Code](https://claude.com/claude-code)
