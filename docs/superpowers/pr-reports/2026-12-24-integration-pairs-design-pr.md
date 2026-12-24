## Why this exists

Orion's weekly test asks whether four of their parts move as one, and it cannot see a link between only two or three of them. This is the design for a version that could, and the made-up-data trial that says it is not ready to build.

## The broader arc

Epic issue #5159, Orion's persistent presence and mesh cognition. This arc is trying to find out by measurement whether Orion's parts work as one system or only run side by side.

## What came before

- PR #5721 designed the four-part test. This design adds to it and changes nothing in it.
- PR #5804 built its rules and controls on made-up data. This uses the same simulator.
- PR #5844 ran it once on real data and found no sign that the four parts move as one. That result could not speak about pairs, which is why this was asked for.
- PR #5852 made it a weekly run, live since 2026-12-24. Nothing here touches that code.

## Related tickets

- The question of whether Orion's parts form one system was asked and first answered in issue #3296, now closed.
- Orion's lasting presence across the machines is the epic this belongs to, issue #5159.
- Reading the first weekly result on Monday 2026-12-28 is issue #5867. A finding here changes how to read it: a "yes" that week should not be believed yet.

## What this changes

Nothing Orion or Juniper can see in the running system. Juniper gets a written answer to "can we test the parts in twos and threes?": not safely yet, and why. It also shows a weakness in the live weekly test that nobody had measured.

## What this does not do

- It does not build or switch on a test of pairs. The design says not to, yet.
- It does not score any real window. The made-up windows borrow each part's habits from the window already published.
- It does not fix the weakness in the live test. That would change a live measure, so it needs its own decision.
- It does not show how large the shared day-to-day swings in Orion's real weeks are. Nobody has measured that.

## Summary

- Design for testing six pairs and four triples of prime, inquiry, imagining and seeing, marked **not ready to build**.
- Running the live test on two or three parts at a time names a link that is not there in 34% to 41% of ordinary made-up windows. PR #5844's "71% to 100% found when scored alone" was too good.
- The better rule is wrong in 2% to 4.3% of windows in ten of eleven cases. It breaks when all parts share a daytime that is busier on some days than others: 31% at a middling swing, 84% at a large one.
- The repair works, but leaves only prime + seeing found more often than not.
- The live four-part test reads shared busy and quiet days as "one system" in 25.5% (middling) and 83.5% (large) of windows with no link. This can only make a false yes, so the published "none seen" stands.
- Next step offered: one offline check of eight-week windows.

## Outcome moved

A test that would have reported false links was stopped before it was built.

## Current architecture

`orion/substrate/integration_rung.py` scores the four parts once a week through `integration.measure`. There is no measure of pairs or triples.

## Architecture touched

None at runtime. One offline script, its tests, evidence, a design, and one CI job that now runs the tests.

## Files changed

- `docs/superpowers/specs/2026-12-24-integration-pairs-and-triples-design.md`: the design and its verdict
- `scripts/integration_pairs_probe.py`: the made-up-data trial (`--hint`, `--swings`, `--live-swings`)
- `orion/substrate/tests/test_integration_pairs_probe.py`: its tests
- `docs/superpowers/evidence/2026-12-24-integration-pairs-probe/`: results
- `.github/workflows/integration-rung-tests.yml`: runs the new tests
- `docs/superpowers/pr-reports/2026-12-24-integration-pairs-design-pr.md`: this report

## Schema / bus / API changes

None. The design lists three possible columns for a later version.

## Env/config changes

None.

## Tests run

```text
test_integration_rung.py, test_integration_rung_load.py, test_integration_measure.py, test_integration_pairs_probe.py
134 passed in 74.24s (0:01:14)
```

## Evals run

```text
scripts/integration_pairs_probe.py --out <evidence>                    11 no-link cases of 300 reported windows, link cases of 120
scripts/integration_pairs_probe.py --hint --out <evidence>
scripts/integration_pairs_probe.py --swings --runs 200 --out <evidence>
scripts/integration_pairs_probe.py --live-swings --runs 400 --out <evidence>
```

## Docker/build/smoke checks

Not run. Nothing in a service image changes behavior.

## Review findings fixed

- Finding: shared daily or daytime levels pass for links.
  - Fix: measured with days that start at midnight in Denver, written into the design, and the recommendation changed to "do not build this yet".
  - Evidence: `swings.json`, `test_a_shared_daytime_that_differs_each_day_reads_as_a_link_until_slow_waves_are_out`
- Finding: the design's own acceptance checks contradicted its measured rates, and "found" allowed endless tries.
  - Fix: one limit for every case, 1,000 windows a case, and one try at repeating.
  - Evidence: the design, "Acceptance checks" and "Missing questions"
- Finding: some rates were shown without their worse neighbours, and one range was wrong (86% to 96%, really 86% to 94%).
  - Fix: a column added, three cells marked, the range corrected, the hint softened.
  - Evidence: `results.json`, `hint.json`
- Finding: six ways to break the script that no test caught.
  - Fix: four new tests, one of them against a plain slow version of the rule.
  - Evidence: each of the six breaks was put in and is now caught.

## Restart required

```text
No restart required.
```

## Risks / concerns

- Severity: medium
- Concern: the live weekly test can say "one system" when the parts only share busy and quiet days.
- Mitigation: written in the design and on issue #5867. Not fixed here.
- Severity: low
- Concern: the made-up swings may be larger or smaller than Orion's real ones.
- Mitigation: the design says so and rests no claim about Orion on them.

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/5902

🤖 Generated with [Claude Code](https://claude.com/claude-code)
