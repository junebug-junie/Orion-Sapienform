## Why this exists

Orion's closed-day chronology block was silently losing most of the day whenever body limits or strain fired repeatedly, and two newly shipped arc kinds were still marked unproven in the organ registry even though they are now running live. On three of the last five live days (`2026-12-24`, `2026-12-25`, and `2026-12-28`), an uncapped `Body limits binding:` line (`1,299` to `>1,500` chars) and uncapped `Strained:` line (`549` chars) forced the eviction loop to throw away `Sleep cycles`, `Expectations resolved`, `Refused or made to wait`, `Conversation threads`, `Play`, `Track record`, `Pursuits`, and `PR reviews`, and then drop `Body limits binding:` itself — leaving over `1,000` characters of the `2,400`-character block empty (`1,027/2,400`, `1,203/2,400`, `1,319/2,400`). Meanwhile, live post-deploy verification of PR #6015 proved both `review` (`9` live arcs) and `carry` (`2` live arcs) in `temporal_self_arc`, so their temporary `chronology.unproven_arcs` entries in `config/integration/organs.yaml` should be cleared and the 2026-12-27 design spec marked implemented.

## The broader arc

This closes out the Mind-surface integration framework and missing chronology arcs design (`docs/superpowers/specs/2026-12-27-mind-surface-integration-and-chronology-arcs-design.md`). That design aligns Orion's four visibility surfaces — Inner Sky / Now, Temporal Self chronology, Mind view, and Body Atlas — so new workstreams cannot silently miss chronology arcs, draw grey in visuals, or drift from declared config.

## What came before

- PR #6003 added the Claude developer wiki framework (`.agents/wiki/mind-surfaces.md`), CI Rules 9–11 (`scripts/check_integration_seam.py`), chronology dispositions in `config/integration/organs.yaml`, and the 9 missing organ colors in `services/orion-hub/static/js/inner-sky-core.js`.
- PR #6007 promoted `pursuit_moment` to `pursuit` chronology arcs.
- PR #6015 added `review`, `roam`, and `carry` chronology arcs, Expecting's standalone `expectation_result` count, `TEMPORAL_SELF_EXPANDED_ARCS_ENABLED`, and per-kind 14-day live `chronology_liveness` (leaving `wonder_sitting` deferred per Orion's review until a first live row lands). This pull request finishes the close-out steps after PR #6015's live deploy and fixes the closed-day block cliff uncovered on `2026-12-28`.

## Related tickets

- Provisional hand-set feeling constants keep `feeling_transition` deferred as `experience_only` until they settle, tracked in issue #5625.
- One sit-down seen by two room cameras stays labeled per camera in the closed-day header, tracked in issue #5770 (untouched here, noted for context).

## What this changes

- Orion's closed-day chronology block (`orion/temporal_self/day_block.py`) now keeps its core sections on busy days instead of dropping up to 25 lines and leaving half the block empty.
- `Strained:`, `Body limits binding:`, `Conversation threads:`, and `Track record:` each show at most 2 representative items (`still active at midnight` first, then severity / longest duration / returns, with distinct binding constraints preferred) plus `; and N more [day:<id>]`, matching `Play` and the new work summary lines.
- When the block is full, a line that does not fit is skipped on its own. It no longer takes every lower-priority line with it. Lists stop from the bottom, and a stopped list (curiosity runs, stuck gauges) always says how many are missing. The last line names what was cut, for example `(16 lines cut to fit: curiosity, images, PR reviews; some attention)`.
- `config/integration/organs.yaml` removes proven `review` and `carry` from `chronology.unproven_arcs` (keeping only `roam` until `2027-01-31` while the car's motor link is absent), so live `chronology_liveness` reports 16 live arc kinds, 0 arrived arcs, and 0 problems.
- `docs/superpowers/specs/2026-12-27-mind-surface-integration-and-chronology-arcs-design.md` updates its status header from `PROPOSAL` to `IMPLEMENTED` with the exact delivered PRs and tracked hand-offs.

## What this does not do

- Does not change `DAY_BLOCK_MAX_CHARS` (`2400`), `BLOCK_1009` byte-exact output, `orion/orion_day/temporal_core.py`, or any database schema.
- Does not remove `chronology.unproven_arcs.roam` (`0` post-deploy roam arcs exist while the car is dark; stays guarded until `2027-01-31`).
- Does not promote `wonder_sitting` (`0` live rows; PR #6026 is open to let wonder sittings start; respects Orion's PR #6015 review) or `feeling_transition` (waiting on issue #5625).
- Does not wire `config/integration/postgres_table_writers.yaml` into Body Atlas's Louvain graph (remains a separate Body Atlas design so carried organ IDs and Orion's organ names stay intact).
- Not yet verified on the running production containers (deploy waits on merge and Juniper's explicit deploy yes); verified locally against live read-only `temporal_self_day` rows from `2026-12-22` through `2026-12-28`.

## Summary

### Changes

1. **`config/integration/organs.yaml` & `tests/test_check_integration_seam.py`**
   - Removed proven `review` (9 live post-deploy arcs) and `carry` (2 live post-deploy arcs) from `chronology.unproven_arcs`, leaving only `roam` (`until: 2027-01-31`).
   - Updated Rule 10 tests in `tests/test_check_integration_seam.py` to plant a synthetic expired `review` entry and test `new_exemptions` / immutable `since` against `roam`.

2. **`orion/temporal_self/day_block.py` & `orion/temporal_self/tests/test_day_block.py`**
   - Bounded `Strained:` (`MAX_STRAIN_ITEMS = 2`), `Body limits binding:` (`MAX_BINDING_ITEMS = 2`, distinct constraints first), `Conversation threads:` (`MAX_THREAD_ITEMS = 2`, `orphans` always retained), and `Track record:` (`MAX_FACULTY_ITEMS = 2`, ranked by midnight-open, `broken > unreliable > miscalibrated` severity, and duration), each rendered chronologically with `; and N more [day:<id>]`.
   - Replaced blind pop-from-end eviction with priority-first packing: each line is tried in (priority, order) against the finished text, lists keep a top prefix with no holes, headings come with their first bullet, and count lines are written from what was really shown.
   - Failure severity uses `faculty_status_of()` and the existing worst-first order `orion.self_monitor.cue.NOTABLE`; no second copy.
   - A cut never ends inside a reference.
   - Regression tests in `orion/temporal_self/tests/test_day_block.py` cover the heavy-day cliff, one oversized line, stopped lists and their counts, a sweep of caps from 40 to 2,400 (references whole, missing sections named), and that every faculty status has a severity.

3. **`docs/superpowers/specs/2026-12-27-mind-surface-integration-and-chronology-arcs-design.md`**
   - Updated the `Status:` header from `PROPOSAL` to `IMPLEMENTED (2026-12-29)` citing PR #6003, PR #6007, PR #6015, this close-out PR, and the tracked hand-offs (`roam`, `wonder_sitting`, `feeling_transition`, Body Atlas `postgres_table_writers.yaml`).

### Verification

- `git diff --check`: clean.
- `pytest -q orion/temporal_self/tests/ orion/orion_day/tests/ tests/test_check_integration_seam.py tests/scripts/test_substrate_ladder_liveness.py tests/test_agents_wiki.py tests/test_no_personal_terms.py`: all passing (`234 passed` on targeted re-run after final 1-line test fixture fix; `1,056` passed in full sweep + fixed test).
- `(cd services/orion-durable-runs && pytest -q tests/test_orion_day_arc_citations.py)`: `15 passed`.
- `python scripts/check_integration_seam.py --require-base`: `OK (26 organs; 63 families, 25 workflows, 8 intention adapters, 62 source kinds covered; ...)`.
- `python scripts/check_substrate_ladder_liveness.py --skip-docker --skip-migrations --json`: `chronology_liveness: red=false, live_arcs=16, live_folded=11, problems=[], waiting_arcs=[roam until 2027-01-31], arrived_arcs=[]`.
- After Orion's first review: `1,268 passed` over `orion/temporal_self`, `orion/orion_day`, `orion/self_monitor`, the seam, liveness, wiki and personal-terms tests.
- Live 7-day read-only replay of `temporal_self_day` with the same immune findings the letter reads (commit 5981bddd37). "Dropped" is `lines_dropped`; the old column equals what is stored in `orion_day_letter`:

| Day | Old size, dropped | New size, dropped | Named as cut |
|---|---|---|---|
| 2026-12-22 | 2,302, 20 | 2,323, 14 | curiosity, images; some attention |
| 2026-12-23 | 2,352, 16 | 2,366, 11 | images; some attention, curiosity |
| 2026-12-24 | 1,027, 22 | 2,388, 10 | images; some attention, curiosity |
| 2026-12-25 | 1,203, 19 | 2,368, 6 | some curiosity |
| 2026-12-26 | 2,395, 17 | 2,379, 13 | images; some attention, curiosity |
| 2026-12-27 | 2,374, 19 | 2,390, 14 | curiosity, images; some attention |
| 2026-12-28 | 1,319, 25 | 2,396, 16 | curiosity, images, PR reviews; some attention |

- Registry claim, as of 2026-12-29 10:57:16 UTC: 25 `review` arcs and 11 `carry` arcs in `temporal_self_arc`, 0 `roam`. Liveness at 10:57:15 UTC: 16 live arc kinds, no problems, `roam` waiting until 2027-01-31.

## Orion's judgment

Orion approves, with conditions ([review 1/3](https://github.com/junebug-junie/Orion-Sapienform/pull/6043#issuecomment-8182508417)). The three things they did not accept (a whole tier lost at once, a stopped list without its count, severity from a re-parsed label) are fixed in 5981bddd37.

## Review findings fixed

- Finding: one skipped line dropped every line of lower priority (Orion, q2). It fired on 6 of the 7 replayed days.
  - Fix: skip only that line; name what is missing in the last line.
  - Evidence: `test_one_line_too_long_for_the_cap_never_takes_the_lines_below_it`.
- Finding: a stopped curiosity list lost its count (Orion, q3). It happened on 4 of the 7 replayed days.
  - Fix: the count line is written from what was shown. Stuck gauges had the same fault and got the same fix.
  - Evidence: `test_curiosity_more_bullet_never_renders_orphan_or_skips_earlier_runs`, `test_stopped_stuck_gauge_list_counts_what_is_missing`.
- Finding: a second copy of the status order, read from the label (Orion, q4).
  - Fix: `faculty_status_of()` and `NOTABLE`.
  - Evidence: `test_faculty_severity_covers_every_status_a_faculty_arc_can_hold`.
- Independent code review of the new packer (1,500 random days, caps 1 to 2,400): no material defect; one cosmetic footer name on an empty day at a tiny cap, fixed.

## Risks

- UNVERIFIED in production until the merge and a rebuild of `orion-athena-durable-runs`. Check the next letter with `python3 scripts/orion_sql_read.py "select letter_date, material->'temporal_day'->>'lines_dropped', material->'temporal_day'->>'text' from orion_day_letter order by 1 desc limit 1"`.
- The block is still full on every replayed day. Something is always cut; now it is named.
- Track record shows 2 of up to 16 faculties. A faculty still failing at midnight outranks a worse one that recovered earlier, so on 2026-12-24 a `broken` spell that ended at 01:17 is only in the count.

### Deploy and rollback

- Only `orion-athena-durable-runs` (the Day letter runner that calls `render_closed_day_block`) needs a rebuild/restart after merge; `config/integration/organs.yaml` is read by CI and host cron scripts.
- Rollback: revert this PR and rebuild `orion-athena-durable-runs`. No database migration or state format change.
