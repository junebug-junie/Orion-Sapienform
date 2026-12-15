## Why this exists

Juniper sent Orion "implement this <PR link>", where the PR held a spec, and Hub treated it as a request to review that PR. Her message never reached Orion. Hub took any message with a `/pull/N` link, or with the word "review" plus any `#N`, as a review ask.

## The broader arc

Reviews that Juniper can start from Hub chat, designed in `docs/superpowers/specs/2026-12-08-chat-pr-review-claim-design.md`. That arc lets her type "review PR #N" and get Orion's review without waiting for the next round-up.

## What came before

- PR #4729 (merged) added the chat ask. Its matching rule is the one that was too loose.
- PR #4815 (merged) made the ask start the review at once, so a wrong match now costs a real review run.
- PR #4817 (merged) made the ask replace a dead or still-queued review. This PR changes only which messages count as an ask.

## Related tickets

- The chat review features from PR #4817 still need live proof: issue #4895. This PR does not close it.
- Other callers can also lift Orion's 3-round limit on a PR, when only Juniper's chat ask should: issue #4829. This PR does not change that.

## What this changes

"implement this <PR link>", "is this dated? <PR link>" and a bare PR link now reach Orion as normal chat. Hub starts a review only when the whole message is the ask, such as "please review PR #N" or "can you review <PR link>?". Not verified on the running system.

## What this does not do

- It does not recognise every way to ask. "give me a review of PR #N", "I need you to review PR #N" and "go ahead and review PR #N" worked before and now go to Orion as normal chat. Nothing says the shortcut was missed.
- It does not catch every non-ask. "will the review of PR #N start today?" and "do #N first, review next" still start a review, as they did before.
- It does not change the other chat workflow phrases, such as "dream cycle".
- It does not stop reviews that the old rule already started.

## Summary

- New `parse_pr_review_ask`: exactly one PR reference, and every other word must belong to a review ask. Messages over 400 characters are never an ask.
- Two different PR numbers in one message are not an ask. Links to another repo's PR are not an ask.
- The PR number comes from the link itself first, so `/pull/N#M` gives N.
- The memory intake gate treats a matched review ask as a command, so it is not kept as a memory.

## Outcome moved

A replay of 529 stored chat prompts from the last 90 days: the old rule matched 13, and none was a real review ask. The new rule matches 0. Messages that Hub caught are not stored in `chat_history_log`, so this replay says nothing about real asks. Only the tests cover those.

## Current architecture

Hub chat calls `match_pr_review_claim` before Orion's turn. A match starts the review and ends the turn there. Cortex-orch and memory-consolidation use the same resolver in `orion/cognition/workflows/registry.py`.

## Architecture touched

The shared workflow resolver, and the memory intake gate that reads its result.

## Files changed

- `orion/cognition/workflows/registry.py`: the whole-message rule
- `orion/memory/intake_junk.py`: a matched review ask is a command
- `tests/test_pr_review_claim_workflow.py`: asks, non-asks, number extraction, speed on long input
- `services/orion-hub/tests/test_pr_review_claim_loop.py`: the reported message, at Hub's matcher
- `services/orion-memory-consolidation/tests/test_intake_junk_gate.py`: ask against mention

## Schema / bus / API changes

- Added: none
- Removed: none
- Renamed: none
- Behavior changed: `resolve_user_workflow_invocation` returns `pr_review_claim` only for a whole-message ask. `matched_alias` is now always `pr_review_claim_pr_<N>`.
- Compatibility notes: the HTTP and bus review doors are unchanged.

## Env/config changes

None. No `.env_example` changed.

## Tests run

```text
tests/test_pr_review_claim_workflow.py + tests/test_chat_workflow_registry.py: 55 passed
services/orion-memory-consolidation/tests/test_intake_junk_gate.py: 100 passed
services/orion-hub/tests/test_pr_review_claim_loop.py: 15 passed, 14 skipped (need a Postgres test database)
services/orion-cortex-orch/tests -k workflow: 66 passed
```

Run with PYTEST_DISABLE_PLUGIN_AUTOLOAD=1, because a plugin in the local venv crashes pytest at startup.

## Evals run

```text
No eval harness for this matcher. The 90-day replay above was a one-time check and is not committed.
```

## Docker/build/smoke checks

```text
Not run. No Docker, dependency or boot config changed.
```

## Review findings fixed

- Finding: the first independent review (commit 6ee246641a) raised four findings.
  - Fix: commit eb3d9ce0d9.
  - Evidence: cases in `tests/test_pr_review_claim_workflow.py`.
- Finding: the second independent review (commit eb3d9ce0d9) found nothing blocking, and one medium finding: some natural asks no longer match.
  - Fix: not fixed, on purpose. Juniper's rule is not to patch misses by growing a word list. A missed ask still reaches Orion. A false match swallows her message and starts a review.
  - Evidence: the missed phrasings are listed under "What this does not do".

## Restart required

After merge, from the clean primary `main` checkout:

```bash
scripts/safe_docker_build.sh orion-hub up -d --build && scripts/safe_docker_build.sh orion-cortex-orch up -d --build && scripts/safe_docker_build.sh orion-memory-consolidation up -d --build
```

## Risks / concerns

- Severity: medium
- Concern: a naturally worded review ask can miss the shortcut without any notice.
- Mitigation: "review PR #N" and "review <PR link>" always work, and a missed ask still reaches Orion.
- Severity: low
- Concern: live behaviour is UNVERIFIED.
- Mitigation: after deploy, send "implement this <PR link>" in Hub chat and confirm a normal turn, not `chat_route=pr_review_claim`.
- Issues opened: none. Issues closed: none.

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/5120

🤖 Generated with [Claude Code](https://claude.com/claude-code)
