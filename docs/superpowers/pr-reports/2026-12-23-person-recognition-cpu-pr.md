## Why this exists

A nightly check of how well Orion recognises people used about 46 processor cores for almost twelve hours. It is `run_person_recognition_eval.py`. The live service that saves camera sightings (`orion-sql-writer`) has a smaller form of the same fault: each time it refreshes who it thinks people are, person matching waits: 18 to 24 minutes on 2026-12-23 while the check ran, and still about 105 seconds after the check had ended. Juniper asked for a cheaper way.

## The broader arc

Camera person learning: Orion learns who people are from Juniper's answers. Design: `docs/superpowers/specs/2026-10-20-walkway-person-learning-design.md`; the current plan is `docs/superpowers/specs/2026-12-23-face-teaches-body-person-learning-design.md`. This change adds no learning. It makes the existing scoring affordable.

## What came before

- PR #3068 made the check run every night. It cost about 20 minutes of processor time then. The albums and the street have grown since.
- PR #2984 fixed the thread fault in `orion-heartbeat` and `orion-vector-host`. This uses the same one-line cap.

## Related tickets

- The camera's person-model pass stops person matching for about 21 minutes and takes up to 60 cores: issue #5800. Most of the 21 minutes was the two jobs fighting over the machine: the wait fell to about 105 seconds when the check ended. This should remove most of the rest. The ticket stays open until the live service shows its one-minute pace through a pass.

## What this changes

The nightly check takes about 5 minutes on one core. (2.4 minutes measured on live data, plus about 2.7 for checking the bars, timed on made-up data of the live size.) The live refresh costs about a fifth of the processor time on the same data. Orion's guesses about people stay the same.

## What this does not do

- It does not make Orion better at recognising people. The check still finds no confident name for anybody.
- It does not change the nightly schedule.
- The live service is not faster until this is merged and `orion-sql-writer` is rebuilt.

## Summary

- New `Scorer` in `app/vision_person_model.py`: scores many pictures per matrix product, each at most once per album. `fit_all`, `fit_bar` and `attribute` use it; the live pass shares one between fitting and guessing.
- The eval shares one `Scorer` over all ~390 held-out albums. It keeps every score a held-out group cannot change, and remembers each picture's 32 nearest album pictures, so leaving some out is a look-up. When too few of the 32 are left, the score is computed in full.
- One OpenBLAS thread in the `orion-sql-writer` image and in the eval. The eval sets it before numpy loads and overrides a value the shell or cron exports.
- Scores are rounded to 12 decimals. The accept bar is one street group's own score and the test is "above it", so the last bits of a product must not decide that group.

## Outcome moved

| | before | after |
|---|---|---|
| Nightly check, live data | over 15 days of processor time; finished after 11 h 54 min (09:23Z to 21:16Z) | 2 min 22 s, 137 s of processor time; with the later bar check about 5 minutes (estimate) |
| Live pass (fit and guess), live data, one thread | 74.0 s of processor time | 13.8 s |
| One held-out group, live data, one thread | 51 to 61 s | 0.3 to 0.5 s (11 s for the first, which builds the look-up) |

The "before" of the first row is the 2026-12-23 09:23Z run with the default threads; the processor time was last read an hour before it ended. The live service pass after deploy is UNVERIFIED.

Live pace, from `tick_complete` lines on 2026-12-23 (gap between two lines, less the 60 s sleep): a cycle without the pass takes 7 s (median, 146 cycles). With the pass it took 870 to 1,413 s while the nightly check ran, and 101 to 180 s after it ended.

The once-a-minute person and vehicle matching uses the same maths library. 200 look-ups in a table of 1,000 (1,152 numbers each): 2.7 s and 114 s of processor time at the default threads, 0.12 s and 0.12 s at one. For 6,000 rows: 2.1 s and 0.95 s.

Threads, new code, one live-size pass on made-up street data: 1 thread 19.5 s wall and 19.2 s processor time; 4 threads 12.9 s and 37.2 s. One thread is chosen: 7 seconds are not worth twice the processor time on a shared host. The default thread count was not timed; I stopped that run because the host was overloaded.

## Files changed

- `services/orion-sql-writer/app/vision_person_model.py`: `Scorer`; `_score_one` and the `sides` argument are gone.
- `services/orion-sql-writer/evals/run_person_recognition_eval.py`: one shared scorer, thread cap.
- `services/orion-sql-writer/Dockerfile`: `ENV OPENBLAS_NUM_THREADS=1`.
- `services/orion-sql-writer/tests/test_vision_person_scorer.py`: new.
- `services/orion-sql-writer/README.md`: the cost of the check.
- `services/orion-sql-writer/app/vision_individuals_loop.py`: `cycle_sec` in the `tick_complete` line. The pass adds `person_model_sec`, `person_scoring_sec`, `person_scores_batched` and `person_clusters_scored_alone`.

## Schema / bus / API changes

None. `MODEL_VERSION` is unchanged, because the guesses are.

## Env/config changes

None in any `.env_example`. The stored eval row gains `run` (time, processor time, cores used, threads) and `scorer.self_check.bars`. The cap is a fixed image value.

## Tests run

```text
# throwaway Postgres with the camera and person tables
pytest test_vision_person_scorer.py test_vision_person_model.py test_vision_individuals*.py
172 passed   (with the zones and body-match tests)
# the new tests fail without their fix
rounding off:                 2 failed
old cache rule in genuine():  1 failed
```

The new test file compares every score a bar is made of with the plain rule, one picture at a time, for the full album and a third of the held-out albums.

## Evals run

- Every scorable held-out group on live data (372 groups, 27,142 bars), look-up against full products: difference 0. Of 11.6 million crop scores, 1% needed the full product; none was scored alone.
- 48 held-out groups chosen at random, old code against new, live data: same bars, bands and guesses; largest score difference 5e-13.
- The check now scores every held-out group a second time by the plain rule and fails its gate on a difference over 1e-9. Live: 10,416 scores, largest difference 1e-12.

- The check now also verifies what every bar is made of. Real vectors with a made-up street of the live size (398 held-out groups): 67 full-album bars by the plain rule (53,597 scores) and 398 held-out bars by full products (311,154 scores); largest score difference 1e-12, largest bound difference 0. 287 s on one core. Not yet run on live data: UNVERIFIED there until the first night after the pull.
- The check itself on live data, read-only (no `--write`): gate passed, 391 groups, 0 wrong accepts, 372 unsure, 19 with no album.
- Old against new code on live data, read-only: 73 bars, 491 street guesses and 4 held-out groups. Same bars, bands and guesses; largest score difference 5e-13.
- Old against new, the whole check on six small sets made from real vectors: same outcome and guess for every group, same bars. The separation number moved by 0.0001 in one of six, because near-ties now count as ties.

## Docker/build/smoke checks

The image builds. Inside it, a large matrix product runs in a process with one thread, and the person model imports. Nothing was deployed.

## Review findings fixed

- Found while comparing: a picture listed twice in one album was counted once by the look-up (scores moved by up to 0.017). Fixed, and the test album now holds one. Live albums hold none today.
- From the code review (subagent): the kept "own pictures" scores ignored that a cluster's days also come from pictures without that channel. No caller reaches it today. Fixed, with a test.
- From the code review: the rounding test passed with rounding off. Rewritten; it now fails without it.
- From the code review: the rounding comment claimed too much, and the Makefile still said 20 minutes. Both corrected.

- From Orion's review: a self-check for every held-out group, timing and counts in the live log line, and the timings above.

- From Orion's second review: tests for a person with no visit or one, for the street counting on every channel, and for a finished pass freeing its scorer. No fault found.

- From Orion's third review: the eval kept a thread count that the shell or cron had already set; now it overrides it, and the row records the cores used. The self-check now covers the scores the bars are made of. Found on the way: a missing score was recorded as infinity, which the table refuses, so the row about the fault would have been lost. Fixed. Each has a test.

## Restart required

`orion-sql-writer` must be rebuilt for the live half. The nightly check runs from the primary checkout, so the pull is enough for it.

## Risks / concerns

- Low: a shared scorer trusts that albums and street lists do not change while it is in use. It is built once per pass, and refuses crops or a street it was not built with.
- Low: the street grows the pass. With made-up data of the live size, 550, 1,100 and 2,200 street clusters took 14, 22 and 34 s and 320, 403 and 572 MB on one thread. The live street is about 550 unnamed people, newest 20 pictures each; vehicles are not in it.
- Low: a bar row does not say which code wrote it. Its `fitted_at` against the container's start time does. Every pass deletes and rewrites all bars, so a revert and a rebuild repair them within about ten minutes.
- Low: the rounding can turn two scores that differed only in the 16th digit into a tie. The check's separation number (AUC) can move by one in its last printed digit.

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/5846
