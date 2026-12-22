## Why this exists

Orion reads articles every day, and none of those readings has been compared with what Orion already believes since 2026-11-17. That is 1,439 finished readings. The comparison stopped with an error every time, before it looked at a single belief.

## The broader arc

Reading resonance (`docs/superpowers/specs/2026-10-13-reading-resonance-design.md`): after a reading, look for the few beliefs, questions, memories and dreams it bears on, and let one judge decide whether there is a real connection. Accepted connections reach the daily letter, and a belief that a reading contradicts is offered for a new test.

## What came before

- PR #2642 is the design this path was built from.
- The commits for issue #3585 on 2026-11-17 (a2f89defd7, 7e8715baee) got the comparison running again by reading a question's words from a second key. That also let in one question that has no id. The last comparison was stored 27 minutes after the second commit.

## Related tickets

- The comparison crashes when a belief or question has no id: Fixes #4893 (issue #4893).
- Check the thread index end to end after the deploy: issue #5710.
- A reread can make an open-thread id point at different words: issue #5718.
- One stored question has no words, or keeps them under another key: issue #3592. It stays open, because this change does not edit Orion's records.

## What this changes

- New readings are compared with Orion's beliefs again.
- One belief or question without an id is left out and named in the log. It no longer stops the rest.
- A reading costs about two minutes of background work. Removing the crash alone would have left about 25 minutes of embedding per reading, because the open questions left by earlier readings grew to 17,252.

## What this does not do

- It does not go back over the 1,439 missed readings. Hub looks back six hours.
- It does not edit Orion's records. One belief (written 2026-12-18) keeps its id under `id` instead of `prior_id`. It can be cited now, but the curiosity line still cannot offer it for a new test.
- It is not verified on the running system. It was rehearsed there, read only.

## Summary

- `worldview_pool` reads a belief's id from `prior_id` or `id`, and drops and logs any belief or question with none.
- Open threads are embedded once into a new derived Chroma collection, `orion_reading_open_threads`, 200 per reading, newest first. A reading scores only the ones near it.
- If that index is empty or not built yet, the reading is still compared with everything else.
- Scoring runs in numpy, in steps, and gives the same numbers as the written definition.
- Those shortlisted threads are left out of the average used for centering, because they were picked for being near the reading.

## Outcome moved

Comparisons per day: 0 since 2026-11-17. After deploy it should follow finished readings (about 18 to 76 a day in December).

## Current architecture

Hub's reading loop calls `reconcile` on every tick. It builds a brief per finished reading (`resonance_retrieval.prepare_brief`) and hands it to orion-durable-runs for judging.

## Architecture touched

Hub's comparison step, and one new derived Chroma collection written through the existing index writer.

## Files changed

- `orion/world_pulse_read/resonance_records.py`: ids under either key; drop and log the rest
- `orion/world_pulse_read/resonance_retrieval.py`: thread index, nearest search, numpy scoring
- `orion/introspect/semantic_index.py`: `IndexNotBuiltError`, a kind of `SearchUnavailableError`
- `orion/memory/vector_collection_policy.py`: growth policy for the new collection
- `services/orion-hub/evals/run_reading_resonance_eval.py`: same average as production
- `services/orion-hub/README.md`, tests

## Schema / bus / API changes

- Added: Chroma collection `orion_reading_open_threads`
- Removed: none
- Renamed: none
- Behavior changed: `retrieval_basis` stores hub scores for the offered candidates only, plus pool size and thread counts. No code reads it.
- Compatibility notes: none

## Env/config changes

None.

## Tests run

```text
orion/world_pulse_read/tests, orion/introspect, the current-answer tests and the collection policy test: 550 passed, 1 skipped (the opt-in Chroma test, which passed when run by hand)
Hub stage 2 tests: 67 passed
```

## Evals run

```text
Read-only rehearsal inside the live Hub container on the newest finished reading (index writes stubbed, database session read only):
  brief built: 11,110 docs compared, 17 candidates, 39 KB
  scoring 0.4 s; loading the vectors about 30 s; longest event-loop stall 0.23 s, 0.36 s in a later run (22 stalls over 0.1 s each time)
  whole run 283 s, of which about 200 s was a one-time catch-up of 866 stale beliefs and 120 sample threads
Offer cutoff (0.25) rechecked on 200 beliefs and their own findings:
  related p10 0.283 (was 0.246), unrelated p95 0.282 (was 0.310). The cutoff still holds.
The full replay eval was not rerun: it would embed all 17,000 threads.
Effect of leaving threads out of the average (all 10,582 indexed beliefs, memories, findings, dreams and concepts; threads estimated from 500; 400 unrelated belief pairs):
  unrelated pairs over 0.25: 29 (threads out) against 31 (threads in); 2 newly over, 4 newly under
  random threads over 0.25: 0 of 500 either way
```

## Docker/build/smoke checks

```text
No image built. numpy 1.26.4 is already in Hub's requirements and its running container.
Chroma 0.4.24 answered a 200-nearest query, with and without a number filter.
Throwaway Chroma 0.4.24, real client code: missing collection, empty collection, store then query;
  a 61-day-old thread and one whose text changed were both left out, as intended.
```

## Review findings fixed

- Finding (Orion, round 3): an operator reread moves a reading's time, but the index kept the old one, so the 60-day search could miss it.
  - Fix: the time is now part of the hash, so a changed time is stored again. Nothing is indexed yet, so this costs nothing.
  - Evidence: `test_a_reading_finished_again_later_gets_its_new_time_stored`
- Finding (Orion, round 3): a belief with its id under the wrong key was read silently.
  - Fix: logged by id on every comparison. The repair is issue #5719.
  - Evidence: the live query finds exactly 1 of 1,256
- Finding (Orion, round 2): the stored hash and the check before offering were written separately, so a later change to one would hide every thread silently.
  - Fix: one setting feeds both, and dropped threads are counted and logged.
  - Evidence: `test_the_stored_hash_and_the_offer_check_use_one_rule`
- Finding (Orion, round 2): "few threads were searchable" and "nothing was related" looked the same.
  - Fix: the submit log names candidates by kind and how many threads were not indexed.
  - Evidence: `orion/world_pulse_read/resonance_submit.py`
- Finding (Orion, round 2): open concerns without words were skipped silently.
  - Fix: counted and logged. The missing words are issue #5705.
  - Evidence: second live rehearsal, 3 skipped
- Finding (Orion, round 2): the real Chroma check was not in the repo.
  - Fix: an opt-in test, skipped without a Chroma address.
  - Evidence: passed on Chroma 0.4.24
- Finding: a problem in the thread index alone would have stopped every comparison.
  - Fix: an index that holds nothing yet offers no threads; a real outage still fails and is retried.
  - Evidence: `test_only_an_unbuilt_thread_index_is_skipped`
- Finding: scoring held Hub's interpreter for 0.66 s in one block.
  - Fix: vectors become float32 arrays page by page, and scoring runs 1,000 docs at a time.
  - Evidence: longest stall 0.23 s in the second rehearsal, scoring 0.4 s
- Finding: the shortlist used another order than the final score.
  - Fix: every hit is scored; there is no second cut.
  - Evidence: diff
- Finding: the "not indexed" count left out threads just sent to the writer.
  - Fix: it counts what was missing when the reading asked.
  - Evidence: `test_new_threads_are_embedded_newest_first_within_the_budget`
- Finding: the replay eval averaged over threads and production did not.
  - Fix: the eval leaves them out too.
  - Evidence: diff
- Finding: the belief stored under `id` can be challenged but not offered for a new test.
  - Fix: not fixed here. The clean repair is to that one record, which is Orion's memory and needs Juniper's yes.
  - Evidence: `orion/curiosity/worldview.py` reads `prior_id` only

## Restart required

```bash
# with Juniper's yes, from the primary checkout after the merge; Hub is down for part of about 30 s and replies in progress are cut
scripts/safe_docker_build.sh orion-hub up -d --build
```

## Risks / concerns

- Severity: medium
  - Concern: the first readings after the deploy fail with "worldview index catching up" until about 860 stale beliefs are re-embedded, 50 per try. That is about 18 tries.
  - Mitigation: that rule is older than this change, and the tries repeat on every tick.
- Severity: low
  - Concern: open threads become searchable 200 per reading, so all 17,000 take about 86 readings.
  - Mitigation: newest first, and the log says how many are missing.
- Severity: low
  - Concern: each reading causes short stalls in Hub, up to about 0.4 s.
  - Mitigation: they are spread over about 30 s. The page load existed before.

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/5688

🤖 Generated with [Claude Code](https://claude.com/claude-code)
