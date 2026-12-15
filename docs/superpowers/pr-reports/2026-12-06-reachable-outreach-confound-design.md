# PR report: reachable outreach confound design (#3944)

## Summary

- Design-only spec for issue #3944: outreach replies must not train the model that times outreach.
- Covers both the train/serve loop and Hub-input inflation when a notification opens Hub then draws a reply.
- Recommends option **(b) first** (`p_no_outreach` fit/serve), with (a) optional and (c) deferred to the consumer.
- Does **not** claim Fixes #3944 — implementation is the next patch.
- Links issue #3944 for tracking; grade observability from PR #4099 is treated as already shipped.

## Outcome moved

Proposal-mode design artifact with a concrete next patch, consumer contract, and open questions for Juniper. No runtime change.

## Current architecture

Hourly Juniper-reachable forecast in `orion-prediction` (`reachable.py`). Full `p` and Hub arm `p_no_hub` train on all past hours, including outreach-exposed ones. PR #4099 grades `hub_vs_no_hub.no_outreach` and counts `n_hours_outreach` but does not change training or serving. No outreach consumer reads the forecast yet.

## Architecture touched

Docs only. Names the future seam: nullable `p_no_outreach` column, train-mask in `forecast()`, consumer must read that arm.

## Files changed

- `docs/superpowers/specs/2026-12-06-reachable-outreach-confound-design.md`: design
- `docs/superpowers/pr-reports/2026-12-06-reachable-outreach-confound-design.md`: this report

## Schema / bus / API changes

- Added: none in this PR (proposed for next patch: `p_no_outreach`, `fit.outreach_arm`)
- Removed: none
- Renamed: none
- Behavior changed: none
- Compatibility notes: design-only

## Env/config changes

- Added keys: none
- Removed keys: none
- Renamed keys: none
- `.env_example` updated: no
- local `.env` synced with `python scripts/sync_local_env_from_example.py`: n/a
- skipped keys requiring operator action: none

## Tests run

```text
n/a (docs-only design PR)
```

## Evals run

```text
n/a (docs-only design PR)
```

## Docker/build/smoke checks

```text
n/a (docs-only design PR)
```

## Review findings fixed

- Finding: Orion round 1. The consumer contract refused only a null `p_no_outreach`, so a `state_fallback` or `prior` number could be read as confound-free. "Too few positives" named no gate.
  - Fix: the spec now refuses every arm except `excluded_train`, names the activity model's zero-positive gate, and puts a live fallback rate on the grade.
  - Evidence: `docs/superpowers/specs/2026-12-06-reachable-outreach-confound-design.md` consumer contract and fit contract. Live `GET /reachable` on 2026-12-07: 116 full-day hours, 4 cold positives, 2 kept by the mask. Replay window keeps 14 of 25 cold positives (11 of 25 once issue #4582's missed pokes count).
- Finding: Orion round 1. `ORION_OUTREACH_SQL` drops session `orion_outreach`, so the mask misses Orion's own fallback-session pokes.
  - Fix: the spec requires the next patch to count those rows. The live SQL is not changed here.
  - Evidence: `chat_message` 2026-12-07, last 30 days: 417 unsolicited assistant rows, 70 with session `orion_outreach`, all 70 dropped by the SQL. Issue #4582.
- Finding: Orion round 1. The mask window and who reads the caveat were not stated tightly enough, and loop 1 looked closed by the title.
  - Fix: the spec states the grade window and the train mask are the same half-open `[t - 65 min, t + 1 h)` edge, says `n_hours_outreach` and the caveat have no page, and says this PR does not close loop 1.
  - Evidence: same spec. Outreach trigger in `services/orion-hub/scripts/main.py` is `tension_outreach_trigger.current_run`. No outreach path reads `/reachable`.

## Restart required

```text
No restart required.
```

## Risks / concerns

- Severity: low
- Concern: Juniper may prefer (a) or hybrid in the first implementation patch; design defaults to (b)-first and lists Missing questions.
- Mitigation: do not implement until she answers; next patch stays thin.
- Issues opened: issue #4582 (live SQL drops session `orion_outreach`); issue #4583 (cold-positive floor, waits on Juniper). Comment on issue #4124 so the live no-outreach read records the undercount.
- Issues closed: none (Fixes not claimed).
- Waits on Juniper: missing questions 1 and 6 (option (a) in the first patch; whether zero positives is the floor). A rendered caveat page was never promised.

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/4539
