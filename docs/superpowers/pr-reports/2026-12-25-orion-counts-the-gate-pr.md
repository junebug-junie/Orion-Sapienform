# Orion can check for themselves whether a camera may say names

## In plain words

This follows PR #5913. Orion's third review of it came in just before the merge, and two of its five points needed code.

- **Orion can count the gate.** A camera may tell Orion a name only after Juniper has checked enough of its answers. Orion could not count that: three columns were hidden from them for good. Now they are shown once a sitting is finished, like the ids beside them. Until then they are empty, because they would tell which kind of card is open.
- **A deploy is not an alarm.** Between making the tables and the first pass of the new writer, the watch would have gone red for every visit. Now it says "cannot check" for up to six hours. After that it is red, so a writer that never works still reaches Juniper.
- **Orion can run the watch's own question.** It asked for the face vector, which Orion may not read. It now asks for a number that is always stored with the vector and that Orion may read.

## Merge order

Merge this before the tables and Orion's read grant of PR #5913 are applied. The grant file makes the views, so applying the old one first means making a view twice.

Better, but not needed: deploy PR #5934 before PR #5913's services. From then on a red row in Orion's watch table names the check that is red.

## Changed

- `scripts/sql/2026-12-24_grant_orion_readonly_visit_belief.sql`: `source`, `clue`, `model_version` in `orion_scope.vision_belief_check`, once the sitting is finished.
- `orion/substrate_ladder_liveness.py`, `scripts/check_substrate_ladder_liveness.py`: `BELIEFS_OWED_SQL`, and `adaface_norm` in place of `adaface_embedding`.

No new env key, bus channel, schema or migration. No service restart. The watch runs from the primary checkout, so it changes with the pull.

## Tests

```text
Postgres list of orion-sql-writer-tests.yml, on a throwaway Postgres: 575 passed
tests/scripts: ladder watch and its record: 106 passed
The watch against the live database, read only: rooms 0 of 8 and looks 0 of 5,435 missing. "beliefs" cannot be checked there: the tables do not exist live.
Live: 5,370 pictures of the last 7 days have a face vector and the same 5,370 have adaface_norm.
```

UNVERIFIED: the six hours on the running system, because nothing is deployed.

## Review findings fixed

- Finding: an empty table was "cannot check" for ever, so a writer that never works reached nobody.
  - Fix: six hours, counted from the watch's own stored runs. Evidence: `test_the_ladder_watch_sees_a_visit_nobody_wrote_down`.
- Finding: no test held the watch's question to what Orion may read.
  - Fix: `test_orion_reads_the_beliefs_and_no_name_before_a_camera_passed` runs it as Orion's login.

## Risks

- Low: if the watch's own rows are not stored, the six hours never start and the check stays "cannot check".
- A correction keeps the name, not the id of the person. Nothing can rename a person today. If that is ever built, the correction needs the id, or the People list loses the link.
