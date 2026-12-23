## Why this exists

A nightly check of how well Orion recognises people used about 46 processor cores for almost twelve hours. It is `run_person_recognition_eval.py`. The live service that saves camera sightings (`orion-sql-writer`) has a smaller form of the same fault: each time it refreshes who it thinks people are, person matching stops for about 21 minutes. Juniper asked for a cheaper way.

## The broader arc

Camera person learning: Orion learns who people are from Juniper's answers. Design: `docs/superpowers/specs/2026-10-20-walkway-person-learning-design.md`; the current plan is `docs/superpowers/specs/2026-12-23-face-teaches-body-person-learning-design.md`. This change adds no learning. It makes the existing scoring affordable.

## What came before

- PR #3068 made the check run every night. It cost about 20 minutes of processor time then. The albums and the street have grown since.
- PR #2984 fixed the thread fault in `orion-heartbeat` and `orion-vector-host`. This uses the same one-line cap.

## Related tickets

- The camera's person-model pass stops person matching for about 21 minutes and takes up to 60 cores: issue #5800. This should fix it. The ticket stays open until the live service shows its one-minute pace through a pass.

## What this changes

The nightly check takes about 3.3 minutes on about one core. The live refresh costs about a fifth of the processor time on the same data. Orion's guesses about people stay the same.

## What this does not do

- It does not make Orion better at recognising people. The check still finds no confident name for anybody.
- It does not change the nightly schedule.
- The live service is not faster until this is merged and `orion-sql-writer` is rebuilt.

## Summary

- New `Scorer` in `app/vision_person_model.py`: scores many pictures per matrix product, each at most once per album. `fit_all`, `fit_bar` and `attribute` use it; the live pass shares one between fitting and guessing.
- The eval shares one `Scorer` over all ~390 held-out albums. It keeps every score a held-out group cannot change, and remembers each picture's 32 nearest album pictures, so leaving some out is a look-up. When too few of the 32 are left, the score is computed in full.
- One OpenBLAS thread in the `orion-sql-writer` image and in the eval (set before numpy loads).
- Scores are rounded to 12 decimals. The accept bar is one street group's own score and the test is "above it", so the last bits of a product must not decide that group.

## Outcome moved

| | before | after |
|---|---|---|
| Nightly check, live data | over 15 days of processor time; finished after 11 h 54 min (09:23Z to 21:16Z) | 3 min 19 s, 150 s of processor time |
| Live pass (fit and guess), live data, one thread | 74.0 s of processor time | 13.8 s |
| One held-out group, live data, one thread | 51 to 61 s | 0.3 to 0.5 s (11 s for the first, which builds the look-up) |

The "before" of the first row is the 2026-12-23 09:23Z run with the default threads; the processor time was last read an hour before it ended. The live service pass after deploy is UNVERIFIED.

Threads, new code, one live-size pass on made-up street data: 1 thread 19.5 s wall and 19.2 s processor time; 4 threads 12.9 s and 37.2 s. One thread is chosen: 7 seconds are not worth twice the processor time on a shared host. The default thread count was not timed; I stopped that run because the host was overloaded.

## Files changed

- `services/orion-sql-writer/app/vision_person_model.py`: `Scorer`; `_score_one` and the `sides` argument are gone.
- `services/orion-sql-writer/evals/run_person_recognition_eval.py`: one shared scorer, thread cap.
- `services/orion-sql-writer/Dockerfile`: `ENV OPENBLAS_NUM_THREADS=1`.
- `services/orion-sql-writer/tests/test_vision_person_scorer.py`: new.
- `services/orion-sql-writer/README.md`: the cost of the check.

## Schema / bus / API changes

None. `MODEL_VERSION` is unchanged, because the guesses are.

## Env/config changes

None in any `.env_example`. The cap is a fixed image value.

## Tests run

```text
# throwaway Postgres with the camera and person tables
pytest test_vision_person_scorer.py test_vision_person_model.py test_vision_individuals*.py
130 passed
# the new tests fail without their fix
rounding off:                 2 failed
old cache rule in genuine():  1 failed
```

The new test file compares every score a bar is made of with the plain rule, one picture at a time, for the full album and a third of the held-out albums.

## Evals run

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

## Restart required

`orion-sql-writer` must be rebuilt for the live half. The nightly check runs from the primary checkout, so the pull is enough for it.

## Risks / concerns

- Low: a shared scorer trusts that albums and street lists do not change while it is in use. It is built once per pass, and refuses crops or a street it was not built with.
- Low: the rounding can turn two scores that differed only in the 16th digit into a tie. The check's separation number (AUC) can move by one in its last printed digit.

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/5846
