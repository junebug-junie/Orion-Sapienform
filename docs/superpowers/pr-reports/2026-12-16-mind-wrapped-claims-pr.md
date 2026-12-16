## Why this exists

Mind often does its thinking on Juniper's typed messages, and our code throws the result away. The 9B model that serves those turns puts its claims inside an extra wrapper called `semantic_synthesis`. The reader (`services/orion-mind/app/synthesis.py`) looked only at the top level, found nothing, and recorded "empty" with no error.

## The broader arc

This is step 0 of a proposal to give Orion one standing picture of what is going on, instead of a fresh reading thrown away each turn (`docs/superpowers/specs/2026-12-16-mind-as-prime-faculty-design.md`, on branch `docs/mind-as-prime-organ`, not merged). That proposal sits beside the epic on Orion's persistent presence, issue #5159. Every later step needs Mind's work to survive. Nothing else from the proposal is in here.

## What came before

- PR #593 made Mind's claims survive evidence checks and gave "empty" its own name. This makes "empty" mean empty.
- PR #905 accepted a bare list of claims. This accepts two more wrappers and one nested form.
- PR #3283 stopped invented labels from sinking a whole reply. This keeps that path: a wrapped reply goes through the same checks.

## Related tickets

- Background turns got nothing from Mind because the model invented label names, closed in November: issue #3274. This is the same kind of loss with a different cause.
- The epic for Orion's persistent presence across turns and hosts: issue #5159. This does not close any part of it.
- I searched for a ticket about empty Mind claims and found none.

## What this changes

Once deployed, Orion gets Mind's reading on typed messages where it was being lost, mostly the longer ones. When a reply has no claims key at all, the Hub's Mind page shows a failure that names what the model sent.

## What this does not do

- It does not make chat faster. It makes long typed messages slower. A recovered run goes on to two more model steps that an "empty" run skipped, and chat waits for them: 24 seconds more in the middle case, 16 to 34 in all. Shorter messages that already worked pay this today.
- It does not prove that all 91 empty runs of the past week were wrapped. Their replies were not stored.
- It does not change the prompt, so the model will keep wrapping.
- It is not deployed. The effect on the running system is UNVERIFIED.

## Summary

- `unwrap_semantic_root` lifts claims from `{"semantic_synthesis": [...]}`, `{"semantic_synthesis": {"claims": [...]}}` and the same under `mind`.
- No claims key anywhere known: `semantic_schema_invalid`, with telemetry `claims_missing:root_keys=...`.
- An explicit empty list is still an allowed empty. A very short message can have nothing to claim.
- The Hub no longer says "guardrails removed all claims" for a reply that never passed the schema, or for one that held no claims.

## Outcome moved

Replay of real typed messages from the past 7 days through all three Mind steps, on the same 9B model, 2026-12-16. Every message of 300 characters or more (18 of 18), and 4 of the 54 shorter ones. The same reply was read by both versions.

| message length | runs | claims kept, origin/main | claims kept, this branch | all three steps finished | middle total time | longest |
|---|---|---|---|---|---|---|
| 800 to 1,476 | 6 | 0 | 6 | 6 | 43 s | 49 s |
| 300 to 800 | 12 | 6 | 12 | 12 | 31 s | 36 s |
| 200 to 260 | 4 | 4 | 4 | 4 | 31 s | 40 s |

- No step failed, timed out or was skipped. The longest single step took 24 s against a 60 s limit, and the longest run 49 s against 180 s.
- The 12 recovered runs filled the same stance fields as the 10 flat ones, and all 22 were authorized for use.
- The losses match an earlier count of live runs: 6 of 6 over 800 characters and 6 of 13 at 300 to 800 came back empty there. That count covered an earlier 7-day window, so its totals differ by one from the 12 here.
- The guardrails dropped 1 claim in the 22 runs (8 of 9 kept in one recovered run). Every recovered run kept at least 2.
- Left out of the replay: recalled memories, the situation line, and waiting for a GPU seat. Live runs can take longer. Each message ran once.

An earlier run with four made-up messages gave 3 of 12 and 12 of 12.

## Current architecture

`run_semantic_synthesis` asks for `SemanticSynthesisV1` JSON. `claims` defaults to `[]` and unknown keys are ignored, so a wrapped reply validated as an empty synthesis and the run fell back to `fallback_contract_only`.

## Architecture touched

The orion-mind semantic reader and one Hub display condition. One optional field added to the phase telemetry. No bus, route or env change.

## Files changed

- `services/orion-mind/app/synthesis.py`: the unwrap step and the missing-claims error
- `services/orion-mind/tests/test_wrapped_semantic_replies.py`: regression tests
- `services/orion-mind/tests/fixtures/wrapped_semantic_replies_2026-12-16.json`: three verbatim model replies to made-up messages
- `services/orion-mind/app/phase_telemetry.py`: the flag that marks a recovered run
- `services/orion-mind/README.md`: the shapes and the two outcomes
- `services/orion-hub/static/js/mind_provenance.js` and its test: the false guardrail card

## Schema / bus / API changes

- Added: `normalized_from_wrapped_root` (true or false) on the semantic phase inside the stored `mind.phase_telemetry`. Removed: none. Renamed: none.
- Behavior changed: a reply with no claims key is now `semantic_schema_invalid`, not `semantic_synthesis_empty`. Both take the same fallback.
- Compatibility notes: only the Hub page reads these codes.

## Env/config changes

- None. `.env_example` not changed. `sync_local_env_from_example.py --check` ok.

## Tests run

```text
services/orion-mind: pytest tests -q -> 573 passed
services/orion-hub: pytest tests/test_mind_provenance_normalizer.py -q -> all passed; the new test fails on the old JS
First version of the new Mind test file against origin/main's reader -> 17 failed, 6 passed
```

## Evals run

```text
orion-mind has no evals folder. The 12-reply comparison above ran through the GPU pool at operator priority.
```

The `{"semantic_synthesis": {"claims": [...]}}` form was seen once in an earlier replay that logged structure only. Its test is built from real claims, not a verbatim reply.

## Docker/build/smoke checks

```text
No image built. Python and static JS only, no dependency change.
```

## Review findings fixed

The code review skill was not available inside the review subagent, so it reviewed by hand: 66 input shapes through both versions, and five mutations.

- Finding: a key holding half an emoji escape turned the whole run into HTTP 500.
  - Fix: key names in the error are ASCII-escaped.
  - Evidence: `test_run_mind_reports_missing_claims_by_name` serializes the result.
- Finding: a bare single claim was lost if a junk wrapper sat beside it.
  - Fix: a bare claim at the root is never unwrapped.
  - Evidence: `test_bare_claim_survives_a_junk_wrapper_beside_it`
- Finding: the Hub showed a false "guardrails removed all claims" card.
  - Fix: that card is skipped when the schema failed.
  - Evidence: `test_schema_invalid_semantic_is_a_failure_not_a_guardrail_filter`
- Finding: the error named only the outer key.
  - Fix: it now shows one level inside, such as `semantic_synthesis>semantic_claims`.
  - Evidence: `test_reply_without_claims_is_an_error_not_an_empty_success`
- Finding: three mutations broke no test, and one README line was too broad.
  - Fix: added tests for root claims winning and for kept notes; corrected the README. Notes and suppressed items beside the wrapper are now kept, with tests (Orion's question 4).
  - Evidence: `test_claims_at_the_root_win_over_a_wrapper`, `test_unwrapping_keeps_the_notes_the_reply_already_had`

A second review, also by hand, covered the follow-up to Orion's questions:

- Finding: a broken character in a note beside the wrapper made the whole result impossible to send.
  - Fix: only siblings that can be encoded and stored are kept.
  - Evidence: `test_junk_beside_the_wrapper_does_not_sink_the_claims`
- Finding: the new "no claims" card was false for older rows, where the reader had lost the claims.
  - Fix: the card says that no claims reached the guardrails, and names that case.
  - Evidence: `test_a_reply_with_no_claims_is_not_blamed_on_the_guardrails`, `test_a_row_without_the_counts_keeps_the_guardrail_card`
- Finding: claims placed inside `mind` beside an empty `semantic_synthesis` were read as empty with no error. Never seen in a real reply.
  - Fix: they are kept.
  - Evidence: `test_claims_beside_an_empty_wrapper_under_mind_are_kept`

Orion's second round added a stored flag, `normalized_from_wrapped_root`, so that recovered runs can be counted. The Hub uses it too: an empty run from the old reader now says that claims may have been lost, and an honest empty list no longer shows the "failed open" error.

## Restart required

After merge, and only with Juniper's yes (each needs `ORION_DEPLOY_ASK`):

```bash
scripts/safe_docker_build.sh orion-mind up -d --build
scripts/safe_docker_build.sh orion-hub up -d --build
```

Orion Prime's loop runs inside orion-mind, so it pauses during that restart. On the last deploy, 2026-12-16 17:16 UTC, Prime started 7 seconds after the new container was created; stopping the old one is not counted. Two things can be cut, and nothing reports both:

- A Prime thought: `/presence` on orion-mind shows whether one is running.
- A Mind run, typed or background: no endpoint shows it. Read the log: if the last line of this command is a `POST`, no run is in progress at that moment. A new one can start a second later.

```bash
docker logs --since 10m orion-mind 2>&1 | grep -E "mind_llm_run_start|POST /v1/mind/run" | tail -1
```

A run that is cut is lost, and its turn goes on without Mind. From the code, not tested: a run that outlasts Docker's 10-second stop limit also stops Prime from saving the turns it heard since its last tick (up to 15 seconds).

 The Hub restart is only for the card text and can wait.

## Risks / concerns

- Severity: medium
- Concern: long typed messages wait about 24 seconds longer for Mind. Mind also runs one at a time: on 2026-12-16 background runs kept that slot busy at least 28% of a 95-minute window, and one typed message can wait behind a run of up to 180 seconds. That was so before this PR, and longer typed runs add to it. Background runs on the small 9B lane can get longer in the same way; their wrapped share was never measured. The runs in that window were all on the larger model, which already did all three steps.
- Mitigation: issue #5284 (opened by this PR) covers the waiting. Letting chat start without waiting for Mind is step 2 of the proposal and needs its own yes.
- Concern: the live check needs a read that Orion does not have.
- Mitigation: issue #5281 (opened by this PR) asks Juniper for a narrow view, and holds the 7-day check.

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/5277
