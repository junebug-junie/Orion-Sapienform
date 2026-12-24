# The one real run, 2026-12-23

`results.json` is what the code wrote at the time. It is not edited, and the window is not scored again. It is the reference for the
four parts together. Three things to know when reading it:

- **It speaks about all four parts together.** Its sentence does not say so. A link between only two or three of them, even a strong one, reads
  the same. See `../2026-12-23-integration-rung-limits/results.json`.
- **It does not hold the shifted copies' own sizes.** `size_corrected` and `null_size_corrected` count every size below zero as zero, so here they
  are all zero. "Above" could only have meant "greater than zero", and `p_real` 0 says no more than that. `bits_per_step` is the size itself.
- **Its sentence says the version with outreach is printed beside it.** That version could not be measured. Its entry says so.

Three facts about how it was made:

- **Code.** Commit `32f31ab0e`, the faster scorer, with 4 workers. So the recorded number already came from the fast road.
  It was compared with the plain road on 960 simulated scores: `../2026-12-23-integration-rung-scorer-check/results.json`.
- **Coverage.** `missing.missing_hours` is 0, but only 219 of 648 hours could be checked in full and 28 in part. 401 could not be checked at all.
  "0 missing" here means "none found", not "none happened". Compare a later window with this one only with that in mind.
- **Controls.** At 1 hour none failed, and 20 say nothing, 14 of them pairs: they ran, but the cause showed in under half of the
  simulated windows, so taking it out proves nothing. The lists are under `failures` and `not_tested`.

No side check may be reported as a finding. There are seven, each read alone, with no shared false-alarm limit. Only the conversation check has had its
false-alarm rate measured. A side check that looks interesting needs its own design, its own control and a new window first.

The controls that gated the score ran in the same process and are in the same file, under `versions.*.controls`. Numbers under `network`,
`comparison_arm` and `checks_beside_the_score` have no control behind them, and none of them decides anything.
