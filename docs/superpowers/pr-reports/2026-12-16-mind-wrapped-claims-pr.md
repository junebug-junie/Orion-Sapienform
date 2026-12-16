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

- It does not make chat faster. A recovered run goes on to two more model steps that an "empty" run skipped, so those turns may take longer. I could not measure this: `mind_runs` is closed to the read role.
- It does not prove that all 91 empty runs of the past week were wrapped. Their replies were not stored.
- It does not change the prompt, so the model will keep wrapping.
- It is not deployed. The effect on the running system is UNVERIFIED.

## Summary

- `unwrap_semantic_root` lifts claims from `{"semantic_synthesis": [...]}`, `{"semantic_synthesis": {"claims": [...]}}` and the same under `mind`.
- No claims key anywhere known: `semantic_schema_invalid`, with telemetry `claims_missing:root_keys=...`.
- An explicit empty list is still an allowed empty. A very short message can have nothing to claim.
- The Hub no longer says "guardrails removed all claims" for a reply that never passed the schema.

## Outcome moved

12 live replies from Qwen3.5-9B to four made-up messages of 826 to 929 characters, production prompt, same replies read by both versions:

| reader | replies with claims kept |
|---|---|
| origin/main | 3 of 12 |
| this branch | 12 of 12 |

Nine were wrapped: seven under `semantic_synthesis`, two under `mind`. This is a small sample of long messages, not a live rate.

## Current architecture

`run_semantic_synthesis` asks for `SemanticSynthesisV1` JSON. `claims` defaults to `[]` and unknown keys are ignored, so a wrapped reply validated as an empty synthesis and the run fell back to `fallback_contract_only`.

## Architecture touched

The orion-mind semantic reader and one Hub display condition. No contract, bus, route or env change.

## Files changed

- `services/orion-mind/app/synthesis.py`: the unwrap step and the missing-claims error
- `services/orion-mind/tests/test_wrapped_semantic_replies.py`: regression tests
- `services/orion-mind/tests/fixtures/wrapped_semantic_replies_2026-12-16.json`: three verbatim model replies to made-up messages
- `services/orion-mind/README.md`: the shapes and the two outcomes
- `services/orion-hub/static/js/mind_provenance.js` and its test: the false guardrail card

## Schema / bus / API changes

- Added: none. Removed: none. Renamed: none.
- Behavior changed: a reply with no claims key is now `semantic_schema_invalid`, not `semantic_synthesis_empty`. Both take the same fallback.
- Compatibility notes: only the Hub page reads these codes.

## Env/config changes

- None. `.env_example` not changed. `sync_local_env_from_example.py --check` ok.

## Tests run

```text
services/orion-mind: pytest tests -q -> 548 passed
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
  - Fix: added tests for root claims winning and for kept notes; corrected the README. Dropping fields beside the wrapper is still untested.
  - Evidence: `test_claims_at_the_root_win_over_a_wrapper`, `test_unwrapping_keeps_the_notes_the_reply_already_had`

## Restart required

After merge, and only with Juniper's yes (each needs `ORION_DEPLOY_ASK`):

```bash
scripts/safe_docker_build.sh orion-mind up -d --build
scripts/safe_docker_build.sh orion-hub up -d --build
```

Orion Prime's loop runs inside orion-mind, so it pauses during that restart. The Hub restart is only for the card text and can wait.

## Risks / concerns

- Severity: medium
- Concern: recovered runs add two model steps to longer typed turns, inside the existing time limit for the run.
- Mitigation: after deploy, compare Mind time and the empty rate on typed turns by message length, for a few days.

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/5277
