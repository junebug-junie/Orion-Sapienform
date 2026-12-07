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

- Finding: n/a pre-review design PR
  - Fix: n/a
  - Evidence: n/a

## Restart required

```text
No restart required.
```

## Risks / concerns

- Severity: low
- Concern: Juniper may prefer (a) or hybrid in the first implementation patch; design defaults to (b)-first and lists Missing questions.
- Mitigation: do not implement until she answers; next patch stays thin.
- Issues opened: none (issue #3944 already open).
- Issues closed: none (Fixes not claimed).

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/4539
