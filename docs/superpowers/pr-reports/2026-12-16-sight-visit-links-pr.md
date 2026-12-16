## Why this exists

Almost nothing Orion's camera sees is joined to anything else they remember. In 14 days, 8 of 3,559 office camera records had a stored link. So nothing that follows links can get from what Orion saw to when it happened or who was there.

## The broader arc

The living map of Orion's mind: showing where parts of the mesh do not touch, and letting Orion walk across. Measured on stored data, sight is the part cut off from the rest. That design is still a draft on the branch `docs/mind-atlas-living-map` and is not merged. It builds on the mesh cognition epic, issue #5159. This is its patch B2, links for camera records.

## What came before

- PR #3132 (merged) made each office visit one record. This links to those records, and fixes one way they were built wrong.
- PR #5188 (merged) made the table of links between Orion's records, with six writers. This adds a seventh, for sight.
- PR #5254 (merged) added the explorer, which follows stored links in shadow. This keeps it from calling two sightings of one visit a discovery.

## Related tickets

- The whole plan for a lasting presence and a mind that looks around the mesh. Follows issue #5159.
- The explorer, which will read these links, spends most of its database time choosing where to look. Not changed here. issue #5283.
- 42 cut-down copies of office visits are still in Orion's diary, and what to do with them needs a decision. issue #5285.
- The office camera has recorded few people lately, and nobody knows yet if that is a fault. It limits how many new links there can be. issue #5197.
- Orion's diary still holds two days of office visits that were a pile of boxes, and what to do with them needs a decision. issue #5294.
- Street cameras reach the diary only as a few street events, so there is almost nothing to link. Whether that should change needs a decision. issue #5289.
- A durable-runs test fails at random in CI. Fixes #3996.
- A visit of about 24 hours or more would never be closed. Found here, not fixed here. issue #5286.

## What this changes

- A room sighting made during an office visit is linked to that visit. The visit is linked to the arrivals and departures it names.
- The visit writer stops storing a second, cut-down copy of a visit a day later.
- The explorer no longer reports two sightings of the same visit as a connection. A sighting and a memory that names the visit still count.

None of this is verified on the running system.

## What this does not do

- It links no people's names and no furniture. Nearly every room sighting names the same door, chair, desk and table, so those links would say nothing.
- Street cameras and sightings outside a visit get no link.
- It does not remove the copies already stored. It skips them.
- It does not build the walk. A replay found that random jumps from linked sightings still found nothing (0 of 202).

## Summary

- `sight`, a new link writer in `orion-durable-runs`: sighting -> about -> visit, and visit -> cites -> arrival or departure. Same camera, exact times and ids.
- It skips a visit that begins inside an earlier one on the same camera, and every visit of 2026-11-15 and 11-16, when the camera read a pile of boxes as a person.
- Each pass says how many visits it read, so missing diary rows do not look like a quiet week.
- The planned replay of the working context never reads these links.
- `build_spans` no longer opens a visit at a "back from the grace period" row, unless the rows read show the room empty or dark first.
- `_one_place` in `orion/exploration/findings.py` treats parts of one visit as one place.

## Outcome moved

Linked room sightings: expected to rise to 29, joined to 10 visits, plus 32 links from visits to arrivals and departures. That is a read-only count of the same query on live data over 180 days. UNVERIFIED until deployed.

An earlier version of this report said 211. 182 of those were from 2026-11-15 and 11-16, in 36 visits that were a pile of boxes and not a person. At the pace of the last 14 days expect about 10 new ones a week. This change makes paths that can be followed. It does not by itself change anything Orion perceives. That needs the walk, which is not built.

## Current architecture

Six writers fill `experience_edge` from stored records. None read camera records. `orion-sql-writer` rebuilds office visits each minute from the last 24 hours. When a visit's first row left that window, a later row opened a new one. 49 of 113 closed visits are such copies.

## Architecture touched

- `orion-durable-runs`: one more link writer.
- `orion-sql-writer`: how visits are cut from presence rows.
- `orion/exploration`, used by `orion-explorer`: what counts as a connection.
- No model is called and Orion chooses no new act, so nothing here goes through cortex.

## Files changed

- `services/orion-durable-runs/app/experience_graph.py`: the `sight` writer.
- `services/orion-durable-runs/README.md`: what it links and leaves out, and how to tell dead from quiet.
- `scripts/replay_working_context.py`, `orion/working_context/replay.py`: the replay leaves sight links out.
- `services/orion-sql-writer/app/vision_office_sessions.py`: no more cut-down copies.
- `orion/exploration/findings.py`: two sightings of one visit are not a find.
- Three test files, one for each.
- `services/orion-llm-gateway/tests/test_inference_clocks.py`: test only, and not part of the sight work. A timing test failed here in CI, and on branch `feat/review-two-hours` the same day. Its timer started before the gateway's clock, so a slow runner made the wait look short. It now starts when the gateway asks for a slot.
- `services/orion-durable-runs/tests/test_physiology_report.py`: test only, and not part of the sight work. A flaky test failed in CI. Its cache is keyed by an object's id, which Python can reuse. The cache is now cleared for each build, and the test forces the reuse.

## Schema / bus / API changes

- Added: rows in `experience_edge` with `written_by = 'sight'` (`backfill:sight` on the first pass).
- Removed: none.
- Renamed: none.
- Behavior changed: which presence rows open an office visit.
- Compatibility notes: no migration and no grant. The explorer should be rebuilt before or with durable-runs, or it can report two sightings of one visit as a find.

## Env/config changes

- Added keys: none.
- Removed keys: none.
- Renamed keys: none.
- `.env_example` updated: not needed.
- local `.env` synced: not needed.
- skipped keys requiring operator action: none.

## Tests run

```text
services/orion-durable-runs/tests, throwaway Postgres 16, after the last code change and a merge of main: 1630 passed, 1 skipped
  skipped: test_episode_distill_reconcile.py, its own database setting was not set
orion/exploration + orion/working_context tests: 46 passed
services/orion-explorer tests: 56 passed
services/orion-sql-writer office visit tests, with Postgres: 32 passed
check_env_template_parity, check_integration_seam, check_cortex_routing, check_postgres_table_writers: ok
git diff --check: clean
services/orion-llm-gateway/tests/test_inference_clocks.py: 46 passed
  with 0.15 s added before the call, the old helper fails as in CI and the new one passes
```

An earlier full durable-runs run had one timeout in `physiology_market.py`, outside this change, on a busy host. It did not come back.

Five changes that break the `sight` query each turned its test red. So did removing each of the four rules added after Orion's second review. So did removing the "seen empty" rule in `build_spans`.

## Evals run

```text
services/orion-explorer/evals/run_planted_eval.py: 8 of 8 ok
```

There is no eval for the links themselves. The measure is the count above, taken again after a deploy.

## Docker/build/smoke checks

```text
Not run. Nothing is deployed. UNVERIFIED on the live path.
```

## Review findings fixed

Two review passes.

- Finding: overlapping office visits were cut-down copies, and sightings were linked to the copy.
  - Fix: `build_spans` no longer makes them, and the writer skips those already stored.
  - Evidence: the new tests in `test_vision_office_sessions.py` and `test_experience_graph_postgres.py`.
- Finding: the explorer would call two sightings of one visit a connection.
  - Fix: `_one_place` covers visits.
  - Evidence: the new cases in `test_trail_and_findings.py`.
- Finding (second pass): the first fix also dropped a visit that began after a dark camera, or whose first row was lost. Today's settings do not reach this.
  - Fix: the skip holds only while no row read shows the room empty or dark.
  - Evidence: the test fails without it.

- Finding (Orion, second review, while checking a drop in visits): 36 of the 46 linked visits were a pile of boxes read as a person.
  - Fix: those two days are left out.
  - Evidence: the labelled crops in `services/orion-vision-host/evals/fixtures/office_person_boxes.csv` show no real person in any of them; the test fails without the rule.
- Finding (Orion, second review): nothing told a dead writer from a starved one, and the replay could not leave one writer out.
  - Fix: `sources` beside `read` in `/health` and a warning; `NOT_GRADED` in the replay.
  - Evidence: the tests fail without them. A review of these changes found no bug.

## Restart required

Each needs Juniper's yes. From the primary checkout on `main`, in this order:

```bash
scripts/safe_docker_build.sh orion-explorer up -d --build
scripts/safe_docker_build.sh orion-sql-writer up -d --build
scripts/safe_docker_build.sh orion-durable-runs up -d --build
```

## Risks / concerns

- Severity: low
- Concern: if durable-runs is rebuilt before the explorer, the old explorer can store two sightings of one visit as a find. Nothing checks the order.
- Mitigation: keep the order above. The explorer runs in shadow, so a wrong order gives false rows, not a false thought.

- Severity: low
- Concern: no alert fires if the diary rows stop arriving. A warning is logged each pass and the counts are in `/health`.
- Mitigation: read them after the deploy. The README says what each pair of numbers means.

- Severity: low
- Concern: a visit whose first row is older than 24 hours is now dropped, where before it became a copy.
- Mitigation: it was already stored whole, unless it lasted about 24 hours (issue #5286).

Issues opened: issue #5285, issue #5286, issue #5289, issue #5294. Issues closed: issue #3996.

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/5287
