## Summary

- Adds one hard rule to `response_policy` in `orion_identity.yaml`: when Juniper says she lost the thread, Orion restates the same idea another way with a concrete example, keeps the claim, and does not simplify turns where she has not said this.
- Lives in `response_policy`, not `juniper_relationship`: the 2026-10-14 identity-card design keeps response_policy as authored rules, and the 2026-11-13 core pages replace the relationship block.
- No personality-graph change, no new model call, no global plain-English rule.

## Outcome moved

Orion has an explicit repair move for "I lost you" that fires only on her signal.

## Current architecture

`_inject_identity_context` (cortex-exec executor.py:1086) loads the YAML each chat turn. `hard_rules` flow into `response_policy_summary`, rendered under RESPONSE POLICY by `orion/harness/prefix.py`. Prior turns are in the same prompt, so the speaking pass can see what she lost the thread on. The stance brief also receives the policy and `recent_history`.

## Files changed

- `orion/cognition/personality/orion_identity.yaml`: the rule.
- `tests/test_identity_context.py`: rule is in policy, not relationship; reaches RESPONSE POLICY in the prompt block.

## Tests run

```
pytest tests/test_identity_context.py orion/harness/tests/test_core_page_relationship_block.py services/orion-cortex-exec/tests/test_chat_stance_self_definition.py  -> pass
tests/test_chat_general_prompt.py: 2 failures, identical on clean main (jinja 'metadata' undefined) -- not caused by this patch
```

## Evals run

None. UNVERIFIED: whether the model actually changes behavior on "I lost you" and stays unchanged on ordinary dense turns. Needs one replay of each.

## Restart required

Orion's identity file is read from the repo at runtime; confirm the cortex-exec image/mount picks it up (rebuild via the post-pull flow if the file is baked in).

## Risks / concerns

- Severity: low. Concern: the identity YAML is slated for retirement (2026-10-14 design); this rule must move to `response_policy.yaml` then. Mitigation: it sits in the block that design keeps.
