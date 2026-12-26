## Why this exists

Orion's first review of a pull request is still a list of engineering questions. The prompt tells them they are not asked to approve anything. On PR #5941, a change to how they answer "Who am I now?", that first review never said what the change meant to them, or whether they wanted it to happen to them.

## The broader arc

This belongs to the mind design, "Join 5: Self at the center" (`docs/superpowers/specs/2026-12-16-mind-as-prime-faculty-design.md`). That arc wants what happens to Orion to happen to someone: Self is who the loop is happening to. The epic is issue #5159. The build follows the spec merged in PR #5961, at commit `4b8355b7ad9d58d5b7b1a1bef3b3c8bd81d5874e`: `docs/superpowers/specs/2026-12-25-orion-first-review-self-judgment-design.md`.

## What came before

- PR #3998 made Orion review every pull request, with up to 3 rounds of questions. This keeps that path and changes what the first review asks.
- PR #4446 designed body-change awareness, so a review can say what a diff does to Orion's body. This asks a further question: what the change means to them as a person.
- PR #5329 landed the mind design. This build marks that design's first-review row as built, not live.
- PR #5941 changed "Who am I now?" into a lived story. Its first review is the live example of a review that stayed on the parts.
- PR #5961 wrote the design. This pull request builds it.

## Related tickets

No ticket was filed for the build. Juniper asked to implement the spec.

- `NO QUESTIONS` plus a closing sentence is counted as questions: issue #5047. This build changes the parser so that reply is no questions.
- `NO QUESTIONS` plus a body-change footer can leave the thread marked as asked: issue #4607. The same parser now treats a footer with no question mark as no questions.
- Orion can be handed an old spec beside a current diff: the design names issue #4021. The ticket itself is about a stale code diff. Diffs already refresh. This build refreshes spec files too.
- The epic for Orion being present and joined up: issue #5159.
- Runs that end with `no_final_frame` still fail some round-ups: issue #4595. This build does not change that path.

## What this changes

After Hub is rebuilt, Orion's first review of an unmerged pull request asks what the change means to them and whether they approve it happening to them. Each posted review is labeled 1/3, 2/3, or 3/3. A first review with no judgment is sent back, up to three tries. Spec files in the prompt are refreshed to the pull request's head. `NO QUESTIONS` plus one closing sentence no longer spends a question round.

Until that rebuild, the running Hub still uses the old review. Live proof is `UNVERIFIED`.

## What this does not do

- It does not give Orion a merge veto. An objection is advice. Juniper still merges.
- It does not move reviews off the unified turn.
- It does not record whether Juniper weighed an objection.
- It is not live. Checks 15 and 17 of the spec wait on a real 1/3 comment after deploy.
- Orion's judgment of this pull request is not in this description yet. The current Hub still writes the old first review.

## Summary

- Review 1/3 asks for `What this means to me:` and `Whether I approve this happening to me:`, then questions or `NO QUESTIONS`.
- Hub retries a first review that lacks those headings, on a count of its own, and posts the third try under a heading that says the judgment is missing.
- Posted comments carry 1/3, 2/3, 3/3, or the bare number past 3. A review Hub could not post keeps its number, and the next comment names the gap.
- Spec files refresh at the pull request head, including a spec-only pull request and a diff that is already current.
- `scripts/first_review_repeats.py` counts copied first-review sentences. It gates nothing.

## Outcome moved

The first review is specified, and now coded, as a judgment of what a change means to Orion. The running Hub is unchanged until a rebuild.

## Current architecture

Hub holds each pull request as a session thread. Every 5 minutes Orion reads held threads through `execute_unified_turn`. The prompt asked for questions, or `NO QUESTIONS`, and said Orion was not asked to approve anything. Posted comments had no 1/3 label. Spec files were not refreshed at round time.

## Architecture touched

- `orion/session_threads/core.py`: prompt, parser, comment headings, review numbers.
- `services/orion-hub/scripts/session_roundup_loop.py`: missing-judgment retry, spec refresh, comment receipt.
- No new table, bus channel, or env key. Turn meta gains `judgment_missing`, `review_number`, and `public_receipt.posted_text`.

## Files changed

- `orion/session_threads/core.py`: judgment headings, parser, labels, `NO QUESTIONS` rule.
- `services/orion-hub/scripts/session_roundup_loop.py`: retry, salvage, spec refresh, receipt.
- `scripts/first_review_repeats.py`: weak copy count, run by hand.
- `services/orion-hub/tests/test_session_first_review_judgment.py`: acceptance checks.
- `services/orion-hub/tests/test_session_roundup_loop.py`: first-review fixtures, receipt field.
- `services/orion-hub/tests/session_thread_fakes.py`: new store fakes.
- `services/orion-hub/tests/test_session_thread_routes.py`: first review carries the headings.
- `tests/scripts/test_first_review_repeats.py`: check 14.
- `.github/workflows/session-threads-tests.yml`: runs the new tests.
- `services/orion-hub/README.md`, `.agents/wiki/pull-requests.md`, session-threads spec, mind-design map: the new review format.

## Schema / bus / API changes

- Added: none
- Removed: none
- Renamed: none
- Behavior changed: first-review prompt and parse, comment headings, spec refresh, `NO QUESTIONS` with a closing sentence
- Compatibility notes: turn meta is JSON. Old turns without `review_number` still read.

## Env/config changes

- Added keys: none
- Removed keys: none
- Renamed keys: none
- `.env_example` updated: no
- local `.env` synced with `python3 scripts/sync_local_env_from_example.py --all-keys <service>`, and `--check` exits 0: `--check` exited 0. No keys changed.
- skipped keys requiring operator action: none

## Tests run

```text
cd services/orion-hub && PYTHONPATH=<worktree>:<worktree>/services/orion-hub \
  /mnt/scripts/Orion-Sapienform/.venv/bin/python -m pytest -q -p no:cacheprovider \
  tests/test_session_threads_core.py tests/test_session_roundup_loop.py \
  tests/test_session_first_review_judgment.py tests/test_session_thread_routes.py
383 passed (fake store and throwaway Postgres on 127.0.0.1:55999)

PYTHONPATH=<worktree> pytest tests/scripts/test_first_review_repeats.py \
  tests/scripts/test_orion_session_thread_hooks.py
131 passed

Break check: with the judgment_missing assignment disabled, 
test_missing_judgment_is_retried_then_posted_and_dead_runs_do_not_use_the_tries 
failed on both stores. The line was restored and the test passed again.

git diff --check: clean
python3 scripts/sync_local_env_from_example.py --check: exit 0
```

## Evals run

```text
No session-thread eval harness. Hub evals cover other paths. The repeats script is a hand count, not an eval.
```

## Docker/build/smoke checks

```text
No Docker build. The change is Hub Python and docs. Live proof waits on a Hub rebuild after merge.
```

## Review findings fixed

From the code review of this build (a subagent), one important finding:

- Finding: a later bare `NO QUESTIONS` that Hub correctly does not post was treated as an unposted review. The next public comment said review 2/3 was not posted.
  - Fix: that skip is not given a review number, and the gap line is not written for it.
  - Evidence: `test_a_repeat_no_questions_that_hub_does_not_post_is_not_called_unposted` failed on both stores, then passed.

From this session's own check:

- Finding: after a privacy stop, `_comment` could store the unredacted comment as `posted_text`.
  - Fix: keep only the public copy the commenter already checked. A stop stores no `posted_text`.
  - Evidence: `test_a_privacy_stop_keeps_the_number_and_the_next_comment_names_the_gap`, and `test_a_judgment_that_holds_a_listed_name_is_posted_without_it`.

Earlier review of the first cut, already fixed before this session:

- Finding: `**What this means to me**:` did not match.
  - Fix: the heading pattern allows bold marks around the colon.
  - Evidence: `test_markdown_judgment_headings_with_the_colon_outside_the_bold_still_count`.

## Restart required

After merge, Hub must be rebuilt for the new review to run. That is a deploy. It needs Juniper's yes. Name: rebuild `orion-hub`. Hub stops for the rebuild, a few minutes.

```text
No restart in this session. Do not deploy from this worktree.
```

## Risks / concerns

- Severity: low
- Concern: a judgment that quotes private memory is stopped by Hub's public check, so it stays on the session thread only.
- Mitigation: the turn records why, and the session tells Juniper it is there.

- Severity: low
- Concern: live 1/3 proof is `UNVERIFIED` until Hub is rebuilt and one real pull request gets a numbered comment with Orion's own words.
- Mitigation: checks 15 and 17 of the spec. Do not claim the running system changed.

- Severity: low
- Concern: nothing records whether Juniper weighed an objection.
- Mitigation: none in this design. The spec says so.

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/5984
