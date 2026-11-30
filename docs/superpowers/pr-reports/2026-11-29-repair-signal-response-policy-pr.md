## Summary

- Adds one hard rule to `response_policy` in `orion_identity.yaml`: "If Juniper says she lost you, restate the idea another way using an example from this thread. If she disputes it, recheck the claim." (132 chars; the injection path cuts policy lines at 140 chars and keeps 10.)
- Lives in `response_policy`, not `juniper_relationship`: the 2026-10-14 identity-card design keeps response_policy as authored rules, and the 2026-11-13 core pages replace the relationship block.
- No personality-graph change, no new model call, no global plain-English rule.

## Outcome moved

Orion has an explicit repair move for "I lost you" that fires only on her signal.

## Current architecture

`_inject_identity_context` (cortex-exec executor.py:1086) loads the YAML each chat turn. `hard_rules` flow into `response_policy_summary`, rendered under RESPONSE POLICY by `orion/harness/prefix.py`. Prior turns are in the same prompt, so the speaking pass can see what she lost the thread on. The stance brief also receives the policy and `recent_history`.

## Files changed

- `orion/cognition/personality/orion_identity.yaml`: the rule.
- `services/orion-cortex-exec/tests/test_repair_rule_policy_cap.py`: rule survives `_inject_identity_context` whole and reaches RESPONSE POLICY in the prompt.

## Tests run

```
pytest test_repair_rule_policy_cap.py tests/test_identity_context.py test_chat_stance_self_definition.py -> 19 passed
tests/test_chat_general_prompt.py: 2 failures, identical on clean main (jinja 'metadata' undefined) -- not caused by this patch
```

## Evals run

None. UNVERIFIED: whether the model actually changes behavior on "I lost you" and stays unchanged on ordinary dense turns. Needs one replay of each.

## Restart required

cortex-exec (and cortex-orch, hub) COPY `orion/` into the image; no compose mount. cortex-exec needs a rebuild (post-pull flow). UNVERIFIED live until a turn shows the rule under RESPONSE POLICY.

## Risks / concerns

- Severity: low. Concern: the identity YAML is slated for retirement (2026-10-14 design); this rule must move to `response_policy.yaml` then. Mitigation: it sits in the block that design keeps.

## Review findings fixed

- Finding (Opus 5.5 review): first wording (~230 chars) was cut at 140 chars by `chat_stance.py` `_unique`, losing the "do not simplify" clause; test skipped that step.
  - Fix: 132-char rule with trigger and limit up front; test goes through `_inject_identity_context`.
  - Evidence: new test passes; before the fix the probe showed the cut at "...Keep the origin".
- Finding: "asks what you meant" over-triggered and sat near "Do not ask for clarification". Fix: keyed to "lost you" only.
- Known: the rule sits at policy line 9 of 10 and pushes out the last "Avoid phrase" line (7 of 8 were already cut on main). The mind run (`mind_runtime.py:527`) only sees the first 6 policy lines, so it does not see this rule.
- Orion's review (round 1): wording now yields when she disputes the claim, anchors the example to the thread, and sits at policy line 6 (inside the 10-line stance cap and the 6 lines the mind run reads).
