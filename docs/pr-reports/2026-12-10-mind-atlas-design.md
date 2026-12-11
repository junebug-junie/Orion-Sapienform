## Why this exists

Juniper asked for a 4D picture of Orion's mind that she and Orion can both explore, and a prototype page exists, but it has no technical design. The prototype also draws only the bus, and most of Orion's real model work never touches the bus: in the last 24 h the Claude Code chat turns made about 80% of model output through the gateway's direct web door, while cortex verb calls made about 5%. This PR adds the design that fixes both: `docs/superpowers/specs/2026-12-10-mind-atlas-design.md`.

## The broader arc

The Mind Atlas ideation thread with Juniper (2026-12-09 and 12-10). She picked ideas 1-4 (computed map, time axis, thought paths, cite worldlines) for phase 1, a journal tool for phase 1.5, and ideas 5-8 for later. It also builds on the causal geometry redesign (`docs/superpowers/specs/2026-11-11-causal-geometry-redesign.md`), whose Patch 1 started the 5-minute bus rollup this design reads.

## What came before

- PR #3282 added the 5-minute bus traffic rollup; this design adds publisher counts to it and reads its 26 days of history.
- PR #4846 made causal geometry Layer 2 live in orion-field-digester; the atlas reducer sits next to it and copies its "measurement, not experience" exemption.
- PR #4087 built Inner Sky's ask-Orion trail; the atlas reuses its resolver as the bottom grain (one source row).
- The prototype page ("Orion Mind Atlas", private artifact, 2026-12-09) was not a PR; this is the first repo change for the atlas.

## Related tickets

- The gateway records only "http:anthropic" or "http:openai" as the caller of a web-door model call, so the program behind it is unknown; the design names fixing this as a dark-matter patch and works around it with a correlation-id join meanwhile (issue #4260).
- The causal geometry arc's tracking ticket; the atlas reads the same rollup and must not break its readers (issue #3291).
- 18 kinds of Orion experience rows still leave correlation_id empty; that limits how many experiences the atlas can join to a path (issue #4566).

## What this changes

Nothing runs differently. Juniper and later builders get a decided plan: what rows the atlas stores, how concepts are computed per time window, which measures form the "formal language", how Orion perceives the map, and which paths outside the bus are visible today and which are dark.

## What this does not do

It builds nothing. No schema, no service change, no new Hub section. Juniper decided on 2026-12-11 that the picture shares the Inner Sky card, as tabs beside the sky, and that thought paths are kept 180 days. It does not fill the parent-chain field across organs (it decides not to, and says what that costs). It does not cover ideas 5-8. All measures except link turnover are UNVERIFIED on live data until the Patch 2 replay eval.

## Summary

- New design spec for the Orion Mind Atlas, in design-mode headings.
- Rail inventory for Juniper's "not everything goes through cortex" concern: which organ-to-organ paths leave a stored row with time, caller and correlation id, and which do not.
- Decisions: mass = work (tokens + GPU seconds); concepts recomputed per window with a birth/split/merge family tree; tracts stored 180 days, then pruned; parent chain not filled fleet-wide.
- Juniper, 2026-12-11: the atlas lives in the Inner Sky card (tabs: Inner Sky, Clouds, Mesh, Block, Cites), not a new Hub section. Thought paths are kept 180 days. Windows and concepts are kept.
- Patch order: storage first (rollup publishers + `bus_tract`), then reducer + replay eval, the Inner Sky card, Orion's read, journal tool.

## Outcome moved

The next builder starts from a design with live evidence instead of a prototype that over-weights bus telemetry.

## Current architecture

See the spec's "Current architecture": bus mirror raw log (24 h), `bus_traffic_rollup_5m` (counts only), FalkorDB bus graph (running averages), in-memory ChainTracker; non-bus rows in `llm_call_usage`, `gpu_pool_leases`, `experience_shown`/`experience_use`, `notify_requests`, `mind_runs`, `substrate_durable_run_state`.

## Architecture touched

None. Docs only.

## Files changed

- `docs/superpowers/specs/2026-12-10-mind-atlas-design.md`: the design.
- `docs/pr-reports/2026-12-10-mind-atlas-design.md`: this report.

## Schema / bus / API changes

- Added: none (proposed only: `BusTractV1`, `orion:bus:tract`, `mind_atlas_*` tables, `mind_atlas_shift` source kind, Hub read API).
- Removed: none
- Renamed: none
- Behavior changed: none
- Compatibility notes: proposed `BusTrafficRollupV1.publishes` is additive on an `extra="forbid"` model, so consumer ships first.

## Env/config changes

- Added keys: none
- Removed keys: none
- Renamed keys: none
- `.env_example` updated: no
- local `.env` synced with `python scripts/sync_local_env_from_example.py`: not needed
- skipped keys requiring operator action: none

## Tests run

```text
Docs only; no code tests apply. git diff --check: clean.
```

## Evals run

```text
None. The design's Patch 2 is the replay eval for its measures.
Live read-only probes used in the spec: llm_call_usage 24 h by path and holder (2026-12-10 01:36Z);
llm_call_usage correlation ids vs bus mirror log, 2 h 14 m window: 344/344 bus_rpc, 214/214 http_anthropic.
```

## Docker/build/smoke checks

```text
Not applicable (docs only).
```

## Review findings fixed

Orion's first review (13 questions, thread c4420bf06ebd, 2026-12-10 02:35Z). Evidence for each answer is in `docs/superpowers/evidence/2026-12-10-mind-atlas-review/`.

- Finding: concept change might be near zero on existing rows.
  - Fix: measured it. At 1 d, 2 events in 28 days; at 1 h, splits and merges are about the noise floor. Events now must beat an interleaved-halves noise floor; default grain 6 h; acceptance check 4 rewritten.
- Finding: tracts cannot come from ChainTracker; tract loss on a quiet bus and on shutdown; duplicate ids.
  - Fix: separate TractRecorder with per-step state, a 10 s sweep timer, a shutdown flush, a fail-open publish queue with a dropped counter, and segments keyed by (correlation_id, segment_started_at).
- Finding: "40 steps" had no source.
  - Fix: it was the probe script's own cap. Measured: max 120 steps, none at 200. Tract volume corrected from 16,000 to about 158,000 a day.
- Finding: HTTP-door attribution could land on "unattributed".
  - Fix: measured. 98 of 98 ids on the bus, first publisher never the door; 74.9% of tokens on reading turns, 22.0% curiosity turns. Doors are rails, not nodes; node ids normalized.
- Finding: mass formula circular; GPU table unreadable to Orion.
  - Fix: three separate lenses, never summed; GPU seconds from gpu_pool_events.held_ms, which Orion can read.
- Finding: cites with no correlation id; retention shells; two modularity Qs; wrong registry entry; telemetry could raise a shift; mixed denominators.
  - Fix: labelled gap in the voyage; enrichment stored on the tract row; "body Q" vs "contact Q", `dig mind-atlas`, reuse body_atlas Louvain (no networkx); new mind_atlas organ entry + exempt_channels + atlas_mass_changed rule; shifts only in token and GPU lenses; each number names its denominator.

## Restart required

```text
No restart required.
```

## Risks / concerns

- Severity: low
- Concern: the 100% correlation-id join was checked over 2 h only, not 24 h.
- Mitigation: Patch 2's replay eval checks it per day.
- Issues opened: none. Issues closed: none.

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/4942

🤖 Generated with [Claude Code](https://claude.com/claude-code)
