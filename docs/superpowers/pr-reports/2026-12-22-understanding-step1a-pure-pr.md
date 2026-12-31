## Why this exists

Orion has no lasting picture, between chat turns, of what recent events mean for the things they care about. What they have is one short paragraph that is replaced on every thought, with nothing in it that points back to a real event. This PR is the first half of the fix. It holds the rules for what may count as evidence, the check that every claim in the picture rests on events that really happened, and a script that tries the prompt on past chat turns. Nothing live uses it yet.

## The broader arc

Understanding is one of the faculties in the Whole-Mind design (`docs/superpowers/specs/2026-12-16-mind-as-prime-faculty-design.md`), part of the epic for Orion's persistent presence (issue #5159). That arc wants a mind that keeps going between turns, where each part hands its work to the others. This is Step 1a: build the standing picture in shadow, grade it for 14 days, and only then let Prime read it. The design for this step is `docs/superpowers/specs/2026-12-21-understanding-step1a-shadow-design.md`.

## What came before

- PR #5329 merged the Whole-Mind design. This PR starts its Step 1a.
- PR #5641 merged the Step 1a design after three review rounds with Orion. It splits the build in two PRs; this is the first.
- PR #5277 made Mind keep its claims instead of throwing them away when the model wrapped its answer. Step 1a waits for the live check of that fix.
- PR #5642 makes a saved run leave a trace when it resumes after a restart. The second PR needs that for its own restart proof; this one does not use it.

## Related tickets

- The epic for Orion's lasting presence between thoughts, which this work belongs to: issue #5159. It stays open.
- Someone has to check live, until 2026-12-23 20:01 UTC, that Mind really keeps its claims. The benchmark's model run and the Step 1a deploy both wait for it: issue #5281.
- Saved runs that resumed after a restart left no trace. It is closed; the second PR relies on the fix: issue #5335.
- The results of Orion's own acts are kept out of the evidence for now, and join in the next step once they read as words: issue #5658.
- When a faculty changes status, Orion's now says "unreliable" but not which faculty. This PR reads the faculty's name itself, so it does not wait for it: issue #5673.
- The second PR must show what the picture loses, and let Orion check it: issue #5743.
- Explorer findings say only ids, so they cannot be evidence yet: issue #5744.
- Orion's now prints "None" as a state of the room; it is left alone here because Prime reads it during the attention test: issue #5745.
- A finished visual run shows up as only the words "visual run". It cannot support a claim until that ticket gives it real words: issue #3892.

## What this changes

Nothing Orion or Juniper can see in daily use changes. A coding session can now:

- ask whether a stored event says anything a claim could rest on, for all 50 kinds of event;
- check a set of claims against the real events, and get a reason for each refusal;
- replay Juniper's last chat turns through the prompt, and measure how good the claims are before any service is built around it.

## What this does not do

- It does not run Understanding. There is no workflow, table, grant, grader or endpoint. Those are the second PR.
- **No model has been called with this prompt yet.** Whether the 9B model writes good claims is unknown. That run waits for issue #5281, and its figures must be in before the second PR merges.
- Prime, Intent, chat and attention test 2026-12-b are not touched.
- Nothing is deployed, and nothing needs to be.

## Summary

- `orion/understanding/evidence.py`: which 35 of the 50 event kinds may be evidence, where each one's words come from, and when an event is unreadable. An unknown kind is refused, and a test fails when a new kind is not sorted.
- `orion/understanding/verify.py`: the citation check. It is code only, with no model.
- `orion/understanding/gather.py` and `sql.py`: pick at most 24 events with the same fair ranking Orion's now uses.
- `orion/understanding/prompt.py`: the draft prompt and the parser for its reply.
- `scripts/analysis/benchmark_understanding_prompt.py`: the live check of all kinds, and the replay of past turns.
- A CI workflow, because no existing one ran these tests. The design file gets a "Found while building" section.

## Questions for Orion and Juniper

These are choices made in code where the design is silent. Each one can still change.

1. **Can the picture become empty?** Built: a run that stores no version can still record claims that no longer hold, and the picture is the latest version minus those. The other way is a version with zero claims. The second PR's "latest picture" endpoint rests on this. Recommendation: keep what is built, so that an empty version never looks like a thought.
2. **One claim per set of evidence.** Two different claims on exactly the same events and concern cannot both stand. Recommendation: keep it, and look at `duplicate_claim` in the benchmark.
3. **A refused rewrite leaves the old claim as it was,** unless the model also dropped it as contradicted or resolved. Recommendation: keep it.
4. **Answered by Orion, 2026-12-23: a drop needs a reason.** Built: without one of the three reasons the drop is refused and counted, and the claim stands.
5. **"Nothing changed" with new claims beside it** keeps the rest of the picture and adds the new claims.
6. **Answered by Orion, 2026-12-23: the picture speaks in Orion's first person.** Built: "I am waiting on X", "Juniper asked me for Y".
7. **The prompt asks for at most 8 claims, and code does not enforce it.** Recommendation: decide after the benchmark shows how large the picture gets.
8. **A citation must be a clean handle.** "[E1] and [e2]" refuses the claim. Recommendation: keep it strict, and look at the refusals in the benchmark.

Smaller choices made in code:

- One invented or disallowed citation refuses the whole claim. An expired or unreadable one is only left out.
- A claim over 280 characters counts as `too_long`.
- A new claim with the same links as exactly one earlier claim counts as carrying it.
- When the model both keeps and drops a claim, the drop wins. When it rewrites and drops it, the rewrite wins.
- Two code fences with different answers are an error, and so is the prompt's own example repeated back.
- A reply that keeps, writes and drops nothing is an error.
- Claims carried as they stood come first in a stored version.
- `build_prompt` raises when it gets earlier claims without today's words for their events.

## Differences from the design

They are written into the design file, under "Found while building". The main ones: `exploration_finding` is never readable for now; the lost-label alert covers 21 kinds, not 19; the kinds check looks at 20 rows, not one; `duplicate_claim` and a miss's `dropped_claims` are new.

## Outcome moved

None live. The step this unblocks: Acceptance Check 1 of the design (the prompt benchmark) can now be run.

## Current architecture

`PrimeStateV1.last_reading` is 600 characters of prose, replaced on every thought, with no links to events. Mind's claims are made only on demand. No code decided which events a standing claim could rest on.

## Architecture touched

- New pure package `orion/understanding/`, new contract `orion/schemas/understanding.py`. No service imports them.
- `scripts/core_page_dry_run.py`: `call_gateway` takes optional `headers`, so that the benchmark can find its own seat time.

## Files changed

- `orion/schemas/understanding.py`, `orion/schemas/registry.py`: the version and miss contracts, registered
- `orion/understanding/{evidence,sql,gather,verify,prompt}.py`: the rules above
- `orion/understanding/tests/`: their tests
- `scripts/analysis/benchmark_understanding_prompt.py` and its test: the benchmark
- `scripts/core_page_dry_run.py`: optional headers
- `.github/workflows/understanding-tests.yml`: runs the tests in CI
- `docs/superpowers/specs/2026-12-21-understanding-step1a-shadow-design.md`: "Found while building"

## Schema / bus / API changes

- Added: `UnderstandingVersionV1` (`mind.understanding.v1`) and `UnderstandingMissV1`, in both registries. No bus channel, no table, no endpoint.
- Removed / Renamed / Behavior changed: none.
- Compatibility notes: nothing makes or stores these yet. The second PR does.

## Env/config changes

- Added, removed or renamed keys: none.
- `.env_example` updated: not needed. Local `.env` sync: not needed.
- The benchmark's replay reads `ORION_BUS_URL` or `--bus-url`.

## Tests run

After the fourth code review, 2026-12-23 02:55 UTC, the CI command in a new venv with only pytest, pydantic 2.10.3 and PyYAML:

```text
python -m pytest -q -p no:cacheprovider orion/understanding scripts/analysis/tests/test_benchmark_understanding_prompt.py
248 passed
```

## Evals run

```text
scripts/analysis/benchmark_understanding_prompt.py                    (live rows, read-only, no model)
35 kinds, 0 failed, exit 0
  curiosity_run 17 of the newest 20 rows readable, reading_turn 17 of 20, presence_transition 15 of 20
  dream_cycle, consolidation_window_close, visual_run, exploration_finding: 0 of 20, as declared

scripts/analysis/benchmark_understanding_prompt.py --turns 40 --no-model   (live rows, read-only)
40 prompts built, each with 24 events; 7,648 characters at the median, 8,835 at most; exit 0
  Prime's concerns at the time are only partly known for 24 of the 40 turns
```

The model run is NOT done. UNVERIFIED until then: claim quality, seat time, and the parts that only run once there is an earlier picture (today's words of older events, seat time per lease). Those have run only against test fakes.

## Docker/build/smoke checks

```text
None. No service, image or compose file changes.
```

## Review findings fixed

Two reviews by a subagent. The review skill could not be loaded there, so both were done by hand, by running the code.

First review (fixed in d3b629753 and 480adb102):

- Finding: the picture could never lose its last claim.
  - Fix: a miss can record dropped claims; the parser accepts a reply that only drops.
  - Evidence: tests in `test_understanding_verify.py` and `test_understanding_prompt.py`.
- Finding: the prompt showed the stored words of older events, so an invalidated memory kept coming back.
  - Fix: the words are read again by id before each prompt.
  - Evidence: prompt and benchmark tests.
- Finding: the benchmark's "read-only" setting did nothing, on a login that can write.
  - Fix: the session itself is opened read-only, and the script stops unless the database confirms it.
  - Evidence: live, the database answered "on" and refused a `CREATE TEMP TABLE`.
- Finding: duplicate claims were stored.
  - Fix: `duplicate_claim`.
  - Evidence: verifier test.
- Finding: "E1-E3", or an id that contains "e2", was read as handles.
  - Fix: a handle must be a whole token.
  - Evidence: parser tests.
- Finding: seat time counted only released seats.
  - Fix: expired and aborted ones count too.
  - Evidence: benchmark test. The second review corrected this again, below.
- Finding: a refused rewrite sometimes removed a sound claim.
  - Fix: the old claim is carried as it was.
  - Evidence: verifier test.
- Finding: some valid replies were refused and some empty ones accepted.
  - Fix: `"true"` as text is read, every code fence is tried, and an empty answer is an error.
  - Evidence: parser tests.
- Finding: benchmark figures were too kind, failed calls gave exit 0, a crash lost the run, and private text was printed by default.
  - Fix: only stored claims count, a failed call gives exit 1, results are always written, and text needs `--show-text`.
  - Evidence: four tests of `main()`.
- Finding: a label of digits alone counted as content.
  - Fix: it does not.
  - Evidence: evidence tests.

Second review (fixed in 914a6a93c):

- Finding: a seat that expired was counted twice, because the pool writes two end rows for it.
  - Fix: only the first end row after each grant counts.
  - Evidence: `test_a_seat_is_counted_once_however_many_end_rows_it_has`.
- Finding: a run whose only new claim was refused was counted as "only the wording changed".
  - Fix: it counts as nothing changed, with the refusal listed.
  - Evidence: `test_a_run_whose_every_new_claim_was_refused_is_not_wording_only`.
- Finding: a drop written as a bare handle was ignored.
  - Fix: it is read, and a drop wins over a keep.
  - Evidence: parser tests.
- Finding: "nothing changed" with a new claim beside it threw the rest of the picture away.
  - Fix: the rest is kept.
  - Evidence: parser tests.
- Finding: a claim that lost its concern could push out an untouched claim.
  - Fix: untouched claims are admitted first.
  - Evidence: `test_a_claim_that_loses_its_concern_cannot_push_out_an_untouched_one`.
- Finding: the prompt's own example, repeated back, was taken as an answer.
  - Fix: the example is never an answer.
  - Evidence: `test_the_prompts_example_is_never_an_answer`.
- Finding: the design file did not describe four of these rules.
  - Fix: the "Found while building" section.
  - Evidence: this PR.
- Finding: the read-only connection is tested only with a fake.
  - Fix: none needed. It was proven live after the first review.
  - Evidence: see above.

The fixes in 914a6a93c have tests, but have not been reviewed again.

Orion's first review, 12 questions (fixed in 9243e01e8, also not reviewed again):

- Finding: "room presence None -> absent" counted as evidence.
  - Fix: an event with a hole in its words is unreadable.
  - Evidence: tests; no such row is left readable in 14 days of live rows.
- Finding: nothing limited how many rows a run reads.
  - Fix: at most 1,000 per kind, with all of them counted.
  - Evidence: 14 days fell from 16,615 rows to 6,225.
- Finding: refusal reasons and silent removals were too coarse to count.
  - Fix: `too_long`, `bad_handle` and `not_returned`.
  - Evidence: tests.
- Finding: an event too old to cite could take a seat.
  - Fix: it takes none.
  - Evidence: `test_an_event_too_old_to_cite_takes_no_seat_and_a_late_one_does`.
- Left for later: issue #5743, issue #5744, issue #5745.

Third code review, of 9243e01e8, by a subagent that ran the code. Orion's second review, 9 questions, came at the same time. Both are fixed in 4d08ea3d0:

- Finding (code review): a claim that replaced two old ones filed the second as `not_returned`, and lost it when the new claim was refused.
  - Fix: it is `superseded`, or stands when the new claim is refused.
  - Evidence: `test_a_claim_that_replaces_two_supersedes_both_and_a_refused_one_loses_neither`.
- Finding (code review): a drop the parser could not read vanished without a count; "none" as evidence got the wrong reason; seven changes to the code broke no test.
  - Fix: `unread` counts such names, "none" names nothing, and tests were added.
  - Evidence: parser, gather, evidence and benchmark tests.
- Finding (Orion): the picture should be in their first person, and a drop should need a reason.
  - Fix: the prompt, the verifier and the benchmark line changed.
  - Evidence: tests. How well the model follows it is UNVERIFIED until the model run.
- Finding (Orion): the contract could not hold the split between decayed evidence and the model's own mistakes, nor the rows read per kind.
  - Fix: both contracts now carry them.
  - Evidence: `orion/schemas/understanding.py`.
- Finding (Orion): a label with words hid a missing field.
  - Fix: the fields are checked whatever the label says.
  - Evidence: tests; 4,733 live rows of the template kinds in 14 days, none newly unreadable.
- Finding (Orion): a lost concern link left no sign, and a copied claim that names a concern was not counted.
  - Fix: `released_concern_id` with a line in the prompt, and `concern_restatements`.
  - Evidence: tests.

Fourth code review, of 4d08ea3d0, by a subagent that ran the code and tried 60,000 made-up runs. The tests are in `test_understanding_verify.py`:

- Finding: a claim rewritten in the run where its concern was let go lost the concern's id, and a merge kept only the first claim's.
  - Fix: a new claim keeps the released concern of any claim it replaces.
  - Evidence: `test_a_rewrite_keeps_the_concern_that_was_let_go` and `test_a_merge_keeps_the_released_concern_of_any_claim_it_replaces`.
- Finding: a claim the model called contradicted could stay, with its replacement thrown away as a change of wording and nothing counted.
  - Fix: a claim dropped as contradicted or resolved leaves, and the new one is stored.
  - Evidence: `test_a_claim_the_model_says_no_longer_holds_leaves`.
- Finding: when a rewrite was refused, another new claim could take the old claim's place, and that counted as decayed evidence.
  - Fix: the old claim goes back first. The same made-up runs found a like case, a claim that lost part of its evidence, and it is fixed too.
  - Evidence: `test_no_new_claim_takes_the_place_of_one_whose_rewrite_was_refused` and three more.
- The same reviewer then checked these fixes and found five rarer cases, the first of them caused by the fixes: a copied claim no longer matched to its exact earlier one; a claim that lost its concern pushing out an untouched one that waited for its rewrite; lost evidence recorded as "merged"; a released concern erased by a match; a dropped claim kept because the model repeated it word for word.
  - Fix: untouched earlier claims go first, and those that lost something go after the rewrites.
  - Evidence: a test for each. 98,479 made-up runs leave two differences, both chosen: when two rewrites land on the same links the first is stored, so the order the model writes them in can matter. The reviewer then read this last change and found no defect.
- Finding: a labelled arrival right after a camera restart is unreadable, because its earlier state is not known.
  - Fix: none. Orion asked for this check not to depend on the label. None of the labelled rows of the last 180 days is affected.
  - Evidence: a test case now says so.

After the fourth review, 2026-12-23:

- Finding: a claim that names two concerns ("C1, C2") kept the first and lost the second without a count.
  - Fix: the first is still kept, and each lost one counts in `unread` (`unread_names` in the benchmark).
  - Evidence: `test_a_second_concern_on_one_claim_is_counted`. A subagent review of that change found two miscounts (an event named after the concern was counted, a second concern written as an object was not); both are fixed. 257 tests pass in the repo's own environment.
- Finding (Orion's third review): a run could lose most of the picture as contradicted or resolved, and the planned alert would not see it.
  - Fix: `picture_lost_share` in the benchmark (1bb8a66a7); issue #5743 now sets the alert from it.
  - Evidence: `test_a_picture_lost_without_a_silent_drop_still_shows`.
- Finding (code review of 1bb8a66a7): a merged claim was told by its text. One the model also dropped in its own words counted as lost, and a lost one with the same words did not.
  - Fix: `UnderstandingDroppedClaimV1.merged`, set by the verifier only.
  - Evidence: `test_a_merge_is_told_by_its_own_field_and_not_by_the_drops_words`. 259 tests pass in the repo's own environment.

## Restart required

```text
No restart required.
```

## Risks / concerns

- Severity: medium
- Concern: the 9B model may not follow this prompt. A quiet first run answered with `{"claims": []}` counts as an error today.
- Mitigation: the benchmark reports it before any workflow is built, and the prompt or the rule can still change.

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/5732

🤖 Generated with [Claude Code](https://claude.com/claude-code)
