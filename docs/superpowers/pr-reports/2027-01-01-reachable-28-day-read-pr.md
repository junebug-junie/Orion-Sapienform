## Why this exists

The hourly forecast of whether Juniper will message Orion was supposed to get a final live read after 28 days: did the Hub-open inputs help? That read was due about 2026-12-30 and was not written down. Until it is in the spec, nobody can say whether those inputs may be cited as helping.

## The broader arc

The reachable forecast is family B, item 1, of the prediction-error suite (`docs/superpowers/specs/2026-11-08-prediction-error-suite-rebuild-design.md`). The live Hub test is issue #3945: store a no-Hub arm, then read it at 14 and 28 days. The 28-day read is the final one. The Hub inputs stay in either way. The read only decides whether they may be cited as helping.

## What came before

- PR #4099 stored the no-Hub arm live and set the 5-minute spill gap. This records the 28-day read that pull request owed.
- PR #4539 stopped the outreach mask from dropping pokes stored under `orion_outreach`. This records the 28-day `no_outreach` numbers under both the old filter and the new one.
- PR #5806 saved Juniper's message at send time. This records the send-time replay beside the stored grade, as issue #4124 asked.

## Related tickets

- The live no-Hub arm still needed its 28-day read written into the forecast spec: issue #4124.
- The live Hub test asked for that 14-day and 28-day read, with P below 0.5 meaning the Hub inputs may not be cited as helping: issue #3945.
- Message times were late by minutes to hours, so the stored grade had to be read beside a send-time replay: issue #5797.
- The old outreach filter missed pokes in session `orion_outreach`, so the 28-day read had to show both filters: issue #4582.

## What this changes

The forecast spec now holds the 28-day Hub read, dated 2027-01-01. On all hours, P(Hub better) is 0.67, so the bar is not failed. The gap is smaller than its SE, so the read does not show that the Hub inputs help. A reader of the spec can see that without rerunning the grade.

Most of those days were graded on late message times. The spec now also grades the same forecasts on the times she really sent: P is 0.57, so the verdict is the same. The replay prints this grade from now on.

## What this does not do

- It does not change the forecast, the Hub inputs, or outreach timing.
- It does not close issue #4124 until this pull request merges and the spec on main holds the read.
- It does not claim cold-hour skill on send times. That P is 0.46 over the service's 1,175 hours, and 0.38 in the 28-day hours. Nearly all of that drop is one hour (2026-12-14 14:00Z), which the forecast gave 0.002 and in which she did write.
- It does not refit both Hub arms on send times. The replay can now print that grade, but nobody has run it.

## Summary

- Records the 28-day `hub_vs_no_hub` read on the first 28 full Denver days.
- Records `no_outreach` under the new filter and the old filter.
- Records the outreach extras issue #4124 asked for, and the send-time replay.
- Marks the 28-day acceptance check done.

## Outcome moved

The final live Hub read is written in the spec. Before this, the last recorded read was the late 14-day read of 2026-12-22.

## Current architecture

orion-prediction stores one reachable row per hour, with `p` and `p_no_hub`. `GET :8132/reachable` grades `hub_vs_no_hub`. The spec is where the pre-registered 14-day and 28-day reads live.

## Architecture touched

The spec, and the replay script `run_reachable_replay_eval.py` with its tests. The running service's code, schema, bus and env do not change.

## Files changed

- `docs/superpowers/specs/2026-11-10-juniper-reachable-forecast-design.md`: the 28-day read, and the acceptance line that asked for it.
- `services/orion-prediction/evals/run_reachable_replay_eval.py`: grades the Hub bar on send times, counts which way outcomes flipped, and finds the first step of replies that run under their own id.
- `services/orion-prediction/tests/test_reachable.py`: tests for those three.
- `docs/superpowers/pr-reports/2027-01-01-reachable-28-day-read-pr.md`: this report.

## Schema / bus / API changes

- Added: none
- Removed: none
- Renamed: none
- Behavior changed: none
- Compatibility notes: none

## Env/config changes

- Added keys: none
- Removed keys: none
- Renamed keys: none
- `.env_example` updated: no
- local `.env` synced: not needed
- skipped keys requiring operator action: none

## Tests run

```text
git diff --check
pytest -q services/orion-prediction/tests/test_reachable.py
# 54 passed
```

## Evals run

```text
# stored 28-day grade, first 28 full Denver days, origins 2026-12-02 07:00Z to 2026-12-30 07:00Z
# hub_vs_no_hub on 672 hours / 28 days
# all: gap -0.005, SE 0.012, P 0.67
# no_outreach (new filter): 342 h, gap -0.005, SE 0.011, P 0.68
# no_outreach (old filter): 374 h, gap -0.005, SE 0.010, P 0.70

POSTGRES_URI=<prediction DSN rewritten to 127.0.0.1:55432> \
  .venv/bin/python services/orion-prediction/evals/run_reachable_replay_eval.py \
  --days 60 --until 2026-12-30T07:00:00+00:00 --send-times /tmp/reachable-28/send-times.json
# exit 0
# service rows 1175; as stored: all P >0.999, cold P 0.994
# on true send times: 39 outcomes flipped; all P >0.999, cold P 0.46

# keep-up run, 2027-01-01, rows read through scripts/orion_sql_read.py (orion_readonly), graded with the eval's own functions
# reproduces all six service grades above to the last digit
# Hub bar, 672 h, stored forecasts on send-time outcomes: gap -0.002, SE 0.010, P 0.57
# UNVERIFIED: the full replay with both arms refitted on send times (hub_bar.replay_*); orion_readonly cannot read its inputs
```

## Docker/build/smoke checks

```text
GET :8132/reachable
# missing_hours n=3, last 2026-11-24 18:00Z
# live hub_vs_no_hub now has 29 full days; that rolling grade is not the frozen 28-day read
```

## Review findings fixed

- Finding: a leftover sentence said the numbers below it used the old outreach filter, which would have covered the new 28-day read.
  - Fix: the sentence now says the 14-day read used the old filter, and the 28-day read records both.
  - Evidence: spec lines around the outreach-filter note.
- Finding: the 28-day span said 673 settled rows for an origin range that holds 672.
  - Fix: the span now names 672 settled hours, and names the dropped 06:00Z stub beside them.
  - Evidence: 342 + 330 = 672 under the new filter.

- Finding (Orion's review): the send-time grade covered other hours than the 28-day read, and the bar had never been graded on send times.
  - Fix: the spec grades the same 672 hours on send times and labels both windows; the replay prints it as `hub_bar`.
  - Evidence: P 0.57 on 672 hours, 28 days.
- Finding (Orion's review): 0.46 had no counts beside it.
  - Fix: the spec gives the flips by direction, and the replay prints them.
  - Evidence: 19 to silent, 20 to message; in cold hours 0 and 9.
- Finding: the replay's query found no first step for any chat turn since 2026-12-24 09:00Z, because replies now run under their own id.
  - Fix: join on `coalesce(reply_turn_id, correlation_id)`.
  - Evidence: turns with a first step went from 464 to 518 of 531. No service grade changed.
- Finding (code review): the spec said nine hidden messages lowered cold P to 0.46. One of them does nearly all of it.
  - Fix: the spec names the hour and gives the grades without it. The grades themselves stay.
  - Evidence: without 2026-12-14 14:00Z, cold P is 0.993 (1,175-hour window) and 0.990 (28-day window).
- Finding (code review): part of the new `hub_bar` output counted a one-hour partial day as a full day.
  - Fix: `hub_bar` uses full local days only, and its test now has a partial day.
  - Evidence: `pytest -k send_time`, 4 passed. No number in the spec came from the wrong figure.

## Restart required

```text
No restart required.
```

## Risks / concerns

- Severity: low
- Concern: the 28-day gap on all hours is -0.005 with SE 0.012. The bar is not failed, and the read does not show that the Hub inputs help.
- Mitigation: the spec says both. Outreach timing still reads `p_no_outreach`, and still needs its own bar before it cites a number.

- Severity: low
- Concern: the Hub bar with both arms refitted on send times is UNVERIFIED.
- Mitigation: the spec says it was not run, and names what it needs.

## Issues opened and closed

- Opened: none
- Closed by this pull request after merge: issue #4124, once the spec on main holds the read

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/6128
