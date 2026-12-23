# The one real run, 2026-12-23

`results.json` is what the code wrote at the time. It is not edited, and the window is not scored again. It is the reference for the
four parts together. Three things to know when reading it:

- **It speaks about all four parts together.** Its sentence does not say so. A link between only two or three of them, even a strong one, reads
  the same. See `../2026-12-23-integration-rung-limits/results.json`.
- **It does not hold the shifted copies' own sizes.** `size_corrected` and `null_size_corrected` count every size below zero as zero, so here they
  are all zero. "Above" could only have meant "greater than zero", and `p_real` 0 says no more than that. `bits_per_step` is the size itself.
- **Its sentence says the version with outreach is printed beside it.** That version could not be measured. Its entry says so.

The controls that gated the score ran in the same process and are in the same file, under `versions.*.controls`. Numbers under `network`,
`comparison_arm` and `checks_beside_the_score` have no control behind them, and none of them decides anything.
