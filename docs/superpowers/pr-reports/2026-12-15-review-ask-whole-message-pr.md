## Why this exists

Juniper sent Orion "implement this <PR link>", where the PR held a spec, and Hub treated it as a request to review that PR. Her message never reached Orion. Hub took any message with a `/pull/N` link, or with the word "review" plus any `#N`, as a review ask.

## The broader arc

Reviews that Juniper can start from Hub chat, designed in `docs/superpowers/specs/2026-12-08-chat-pr-review-claim-design.md`. That arc lets her type "review PR #N" and get Orion's review without waiting for the next round-up.

## What came before

- PR #4729 (merged) added the chat ask. Its matching rule is the one that was too loose.
- PR #4815 (merged) made the ask start the review at once, so a wrong match now costs a real review run.
- PR #4817 (merged) made the ask replace a dead or still-queued review. This PR changes only which messages count as an ask.

## Related tickets

- An ask for a PR that is already being reviewed left no database row. Opened and fixed in this PR. Fixes #5133
- A spoken review ask often misses the shortcut: issue #5125. Opened from this PR, not fixed here.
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
- Hub logs each message that names a PR number but is not an ask, and says whether it held a link to one of our PRs.
- Hub stores her words with each ask that starts or queues a review. An ask that arrives while Orion is already reviewing that PR, or that intake refuses, is stored as a Hub line on the thread (`meta.review_ask_noted`). Round-ups never read those lines, so it starts no second review.
- "review the review on PR #N" is not an ask: the word "review" must appear once.
- Hub and cortex-orch take the PR number from the same rule that decides the message is an ask. Cortex-orch used to parse it again with a looser one.
- The workflow's five fixed phrases are removed. They could no longer match, and never matched without a PR number.
- The memory intake gate treats a matched review ask as a command, so it is not kept as a memory.

## Outcome moved

"implement this <PR link>" reaches Orion in tests, over both HTTP and the websocket. Live is UNVERIFIED.

A replay of 529 stored prompts does not prove the live behaviour. The old rule matched 13 of them and the new rule 0, but all 13 are from before PR #4729 merged on 2026-12-08. Messages that Hub caught after that are not in `chat_history_log`, so the replay says nothing about them. What will show correct behaviour after deploy: the ask records in `orion_session_turn`, which now hold her words; and `chat_history_log`, which keeps every unclaimed message as a normal turn. Running the parser over those prompts finds each one that names a PR number, without the Hub log. Someone must still read them to say which were meant as asks: 10 of the 247 prompts from the last 30 days name a number, and none is an ask under the new rule.

An ask that fails before Hub has a thread (no such PR, GitHub down, round-up off) still leaves only a log line.

## Current architecture

Hub chat calls `match_pr_review_claim` before Orion's turn. A match starts the review and ends the turn there. Cortex-orch and memory-consolidation use the same resolver in `orion/cognition/workflows/registry.py`.

## Architecture touched

The shared workflow resolver, and the memory intake gate that reads its result.

## Files changed

- `orion/cognition/workflows/registry.py`: the whole-message rule
- `orion/memory/intake_junk.py`: a matched review ask is a command
- `services/orion-hub/scripts/pr_review_claim_chat.py`: logs misses, passes her words on
- `services/orion-hub/scripts/session_roundup_loop.py`, `orion/session_threads/core.py`: the stored ask row keeps her words; asks with no ask row get a Hub line
- `services/orion-cortex-orch/app/workflow_runtime.py` and its new test `test_pr_review_claim_workflow_runtime.py`: one rule for the number
- `.github/workflows/session-threads-tests.yml`: runs the claim tests against Postgres, and the parser tests, which no job named before
- `services/orion-hub/tests/test_ws_unified_history_orion_replies.py`: an ask ends the turn, a mention reaches Orion (websocket)
- `tests/test_pr_review_claim_workflow.py`: asks, non-asks, number extraction, the 400-character limit, speed on long input
- `services/orion-hub/tests/test_pr_review_claim_loop.py`: the reported message, at Hub's matcher
- `services/orion-memory-consolidation/tests/test_intake_junk_gate.py`: ask against mention

## Schema / bus / API changes

- Added: none
- Removed: none
- Renamed: none
- Behavior changed: `resolve_user_workflow_invocation` returns `pr_review_claim` only for a whole-message ask. `matched_alias` is now always `pr_review_claim_pr_<N>`.
- `aliases` for `pr_review_claim` is now empty in `workflow_registry_payload`.
- Compatibility notes: the HTTP and bus review doors still send no words. Their ask records hold the time, PR, requester and correlation id.

## Env/config changes

None. No `.env_example` changed.

## Tests run

```text
tests/test_pr_review_claim_workflow.py + tests/test_chat_workflow_registry.py: 58 passed
services/orion-memory-consolidation/tests/test_intake_junk_gate.py: 100 passed
services/orion-hub/tests/test_pr_review_claim_loop.py + test_ws_unified_history_orion_replies.py: 36 passed, 16 skipped (need Postgres; session-threads-tests now runs them in CI)
services/orion-hub/tests/test_session_roundup_loop.py + test_session_thread_routes.py: 119 passed, 75 skipped (need Postgres)
services/orion-cortex-orch/tests -k workflow: 70 passed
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
- Finding: the round 3 review (commit 37765060ed) found one stale comment and no behaviour bugs.
  - Fix: the comment in pr_review_claim_chat.py is corrected.
  - Evidence: next commit.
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
- Issues opened: issue #5125 (voice asks), issue #5133 (no row for an ask during a review). Issues closed: issue #5133, when this merges.

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/5120

🤖 Generated with [Claude Code](https://claude.com/claude-code)
