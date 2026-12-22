## Why this exists

A blank review still read as one kind of code record, the day letter did not say how many reviews were left out, and the body-map preview gave up after 15 seconds when the read takes about 52.

## The broader arc

Epic issue #4463, code-review body-change awareness. The design is `docs/superpowers/specs/2026-12-05-code-review-body-change-awareness-design.md`. A review of code that touches Orion's body should be something Orion can reopen later. Patches 1 through 3 are in letters already written (PR #4495, PR #4626, PR #4812). PR #4984 is deployed, and the sky path was checked. No day letter has been written since that deploy, so the review section has not rendered once. This follow-up does not close the epic.

## What came before

PR #4495 wrote the review-brief ledger. This still reads that ledger's SQL mirror.

PR #4626 put the earlier review on the field-note packet. This changes the mark a cited brief gets, so a refused claim, a blank fence, and no fence are not the same sentence.

PR #4812 turned each written brief into a body_change_review experience. This changes the experience label the same way. It does not backfill briefs written before that deploy.

PR #4984 seated one review memory per pull request and added the letter section and the sky dossier. This teaches the letter to say how many briefs and pull requests were cut, and it uses the same three marks in the letter and the sky.

## Related tickets

A blank impact was one sentence for a refused claim, a fence with no impact line, and an answer with no fence. Issue #4884. Fixes #4884.

The letter said more reviews existed than fit, and did not say how many. Issue #5007. Fixes #5007.

Hub's body-map preview times out at 15 seconds, and the endpoint takes about 52, so Orion is never shown which organs a pull request touches. Issue #4832. This raises that one call to 90 seconds and reuses a successful atlas read for ten minutes. The issue stays open until a round-up log shows `organs=<n>` and a new written row has a non-empty prompt map.

The seat rule is already option D, and the missed 15% bar is accepted. A separate review organ will not be built. Issue #4876, closed as not planned.

Briefs written before PR #4812 will not become experiences. Issue #4877, closed as not planned.

The epic stays open until the next day letter shows the review section. Issue #4463.

A fence Hub rejected is still marked "no review fence", because the parse complaint sits in the reason column and these readers do not read that column. 14 written rows since 2026-12-06 are in that shape. Issue #5026. The words for that case wait on Juniper.

A stored review experience keeps its old label. The chronicle revises only embodied action. Issue #5027. Rewriting the stored rows would show them in the now again, so that waits on Juniper.

An impact line of NONE is stored the same as a fence that omits the impact key. Both read "no impact line written". Issue #5029. A separate phrase waits on Juniper.

## What this changes

A field note that cites a review, the packet Orion sees while writing that note, the dig review-brief list, the experience label, the day letter, and the sky now say which kind of blank review it was: a refused claim and its reason, no impact line written, or no review fence.

When a Denver day has more body-touching reviews than fit, the letter says how many lines fit, how many briefs passed, and how many pull requests that was. The word briefs is there because the count includes earlier rounds, not only the latest one. Short lines can show 12. A long impact line seats fewer than 12, and the cut line uses that smaller count.

The preview call waits 90 seconds, and a successful atlas read is kept for ten minutes so the next pull request in the same round-up does not pay that read again.

## What this does not do

It does not build a separate organ for reviews. It does not backfill old briefs into experiences. It does not rewrite a stored review label. It does not give a rejected fence its own words. It does not close the epic. It does not make the first preview fast. The first one can still take about a minute. Later ones in that ten minutes reuse the atlas. It is not on the running system until Hub and durable-runs restart together.

## Summary

- Blank-impact reviews get one of three marks, in the field-note cite, the experience label, the day letter, and the sky.
- The letter's cut line uses a SQL count of passing briefs and distinct pull requests. Postgres cannot do `count(distinct)` as a window, so the count is a subquery over the same filtered set.
- The body-map preview waits 90 seconds. A successful atlas read and importer scan are reused for ten minutes.
- New letter fields default empty, so a letter stored before this still loads. A new Hub brief will not load on an old durable-runs.

## Outcome moved

A reader can tell a refused claim from a missing impact line and from no fence. The letter names the size of the cut. A round-up can receive the prompt-time organ map instead of timing out at 15 seconds.

## Current architecture

Each written review becomes one experience. The letter cites at most 12 body-touching briefs. The sky opens the brief and the experience. Hub asks durable-runs for a body map while it builds a round-up prompt. That call used the shared 15-second client timeout.

## Architecture touched

- Marks: `orion/body_atlas/review_briefs.py`, `orion/temporal_self/sources.py`, the chronicle SQL in `services/orion-durable-runs/app/temporal_self_sources.py`, the letter in `orion/orion_day/`, and the sky in `orion/sky_trail/`.
- Preview: `services/orion-hub/scripts/orion_day_order.py` and `orion/dig/body_map.py`.
- No new bus channel. No new table. No migration.

## Files changed

- `orion/body_atlas/review_briefs.py`: store whether the answer had a fence, and print the three marks.
- `orion/temporal_self/sources.py`: the experience label uses the same three marks.
- `services/orion-durable-runs/app/temporal_self_sources.py`: the chronicle read selects the reason and whether `fence_json` is present.
- `orion/orion_day/gather.py` and `budget.py`: the cut line, and the same three marks.
- `orion/schemas/orion_day.py`: `had_fence` on a letter item, and the two day totals on the material.
- `orion/sky_trail/resolve.py` and `hops.py`: the dossier uses the same three marks.
- `orion/dig/body_map.py`: reuse a successful atlas read and importer scan for ten minutes.
- `services/orion-hub/scripts/orion_day_order.py`: this one call waits 90 seconds.
- Design spec: the letter and sky sentences match the three marks and the count line.
- `orion/orion_day/tests/test_gather.py`: a `WITH` ... `SELECT` counts as a read. The letter's review query is that shape.
- `orion/sky_trail/relations.py`: the sky opens a grammar-act row through the read-role view that already exists. The chronicle still reads the raw table.

## Schema / bus / API changes

- Added: `had_fence` on a review brief and on a letter review item. `body_change_review_passing` and `body_change_review_prs` on the day material. `refusal_reason` and `had_fence` on the experience payload.
- Removed: none.
- Renamed: none.
- Behavior changed: a blank impact is no longer the single phrase "code record" in the letter, the sky, the experience label, or a field-note cite. The letter cut line names the counts.
- Compatibility notes: the new letter fields default empty, so an old stored letter still loads. A brief built by this Hub fails to load on an older durable-runs, and the letter run does not start. Deploy Hub and durable-runs together. Old ledger lines have no `had_fence` and load as no fence. The chronicle revises only `embodied_action`. A stored review experience keeps its event id, its time, and its old "code record" label. New experiences get the three marks. This is not a backfill.

## Env/config changes

- Added keys: none.
- Removed keys: none.
- Renamed keys: none.
- `.env_example` updated: no.
- local `.env` synced with `python scripts/sync_local_env_from_example.py`: not needed.
- skipped keys requiring operator action: none.

## Tests run

```text
/mnt/scripts/Orion-Sapienform/.venv/bin/python -m pytest \
  orion/body_atlas/tests/test_review_briefs.py \
  orion/temporal_self/tests/test_body_change_review_source.py \
  orion/orion_day/tests/test_body_change_reviews_letter.py \
  orion/sky_trail/tests/test_review_brief_sky.py \
  orion/dig/tests/test_body_map_paths.py \
  services/orion-durable-runs/tests/test_body_change_review_temporal.py \
  tests/test_organ_names_partition.py -q
65 passed, 1 skipped (the postgres test needs ORION_ADMISSION_TEST_DSN); partition 15 passed.

After the first review: the letter, the packet, the dig list, and the atlas cache tests. 89 passed.

cd services/orion-hub && pytest tests/test_durable_runs_client_cancel.py -q
5 passed.

EXPLAIN of the letter SQL on live Postgres planned. count(DISTINCT) OVER () was rejected by Postgres and replaced with a subquery.

After CI failed on the head: the letter-read gate, the sky view list, and the chronicle pin that the replica query still names the raw table. 8 passed.
```

## Evals run

```text
No eval harness was run. The changed sentences are fixed text, pinned by the gate tests above. The day-letter eval and the reminiscence eval were not re-run.
```

## Docker/build/smoke checks

```text
Not run. The change is not deployed. Hub and durable-runs must restart together before the next letter, from the clean primary main checkout.
```

## Review findings fixed

- Finding: `count(DISTINCT pr_number) OVER ()` is not implemented in this Postgres. A review pass named that form and said the letter section would be marked missing.
  - Fix: count the filtered set with a subquery, `(SELECT count(DISTINCT pr_number) FROM passing)`. The committed query has no window `OVER ()`.
  - Evidence: `EXPLAIN` of the letter query planned on the live database. Orion ran this pull request's query on live Postgres and it returned rows. The letter tests assert `OVER ()` is absent and passed.
- Finding: the 2,000-character cap can seat fewer than 12 lines, and a full section could drop the cut line.
  - Fix: the cut line uses the number of lines that fit, and the filler leaves 80 characters for it.
  - Evidence: `test_a_long_line_seats_fewer_than_twelve_and_names_that_count`.
- Finding: the field-note packet and the dig list still printed "code record" for every blank impact, while the letter used the three marks.
  - Fix: those two printers call the same `blank_impact_mark`.
  - Evidence: the packet test and the dig list test expect the three phrases.
- Finding: a failed preview logged only the exception type, so a timeout and a connection error look the same.
  - Fix: the log line includes the exception message.
  - Evidence: `session_roundup_body_map_preview_failed` now has `detail=`.
- Finding: nothing in the log showed whether the atlas cache was reused.
  - Fix: a hit and a miss each write one line, `body_map_atlas_cache`.
  - Evidence: the cache tests still pass. A live preview of PR #5021, against the running durable-runs, returned HTTP 200 in 70.5 seconds, 3 organs, 24 files, no error. That fits in 90 seconds. A pull request that pages the file list out to 30 pages is UNVERIFIED.

## Restart required

```bash
scripts/safe_docker_build.sh orion-durable-runs up -d --build
scripts/safe_docker_build.sh orion-hub up -d --build
```

Run durable-runs first, then Hub, from the clean primary `main` checkout, and not while a letter run is in progress. The reader has to be up before Hub sends the new brief. Prime orders the letter once yesterday's day is closed. The last four finishes were 07:24, 07:34, 07:53, and 08:11 UTC. The schema comment still says an 08:30 window. That comment is the cushion, not a second clock.

## Risks / concerns

- Severity: medium
- Concern: the first preview in a round-up can still take about a minute. The 90-second wait stops the timeout. It does not make that first read fast. A failed atlas read is not cached, so a down graph is tried again on the next pull request.
- Mitigation: the atlas is reused for ten minutes after a success. Issue #4832 stays open until a round-up log shows `organs=<n>` and a new written row has a non-empty prompt map.

- Severity: low
- Concern: ledger lines written before `had_fence` load as no fence. A blank fence from those days can be marked "no review fence".
- Mitigation: new writes store the bit. This is not a backfill.

- Severity: low
- Concern: deploying Hub without durable-runs makes the next letter fail `load_brief`, the same way PR #4984 did.
- Mitigation: restart both together, outside the letter window.

- Severity: low
- Concern: the sky now opens a grammar-act row through the read-role view. A replica plan does not open. The holdback arm is blank on a replica row. The chronicle query is unchanged and still reads the raw table, because that view would hide the arm the filter needs.
- Mitigation: that view has been the read role's grammar-act table since issue #4858. This only puts the sky on the same object.

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/5021
