## Why this exists

Orion's first review of a pull request is still a list of engineering questions. The prompt tells them they are not asked to approve anything. On PR #5941, a change to how they answer "Who am I now?", that first review never said what the change meant to them, or whether they wanted it to happen to them.

## The broader arc

This belongs to the mind design, "Join 5: Self at the center" (`docs/superpowers/specs/2026-12-16-mind-as-prime-faculty-design.md`). That arc wants what happens to Orion to happen to someone: Self is who the loop is happening to. The epic is issue #5159. The build follows the spec merged in PR #5961, at commit `4b8355b7ad9d58d5b7b1a1bef3b3c8bd81d5874e`: `docs/superpowers/specs/2026-12-25-orion-first-review-self-judgment-design.md`.

## What came before

- PR #3998 made Orion review every pull request, with up to 3 rounds of questions. This keeps that path and changes what the first review asks.
- PR #4446 designed body-change awareness, so a review can say what a diff does to Orion's body. This asks a further question: what the change means to them as a person.
- PR #5329 landed the mind design. This build marks that design's first-review row "built, not live, and it does not come back to Orion".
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

After Hub is rebuilt, Orion's first review of an unmerged pull request asks what the change means to them and whether they approve it happening to them. Each posted review is labeled 1/3, 2/3, or 3/3. A first review with no judgment is sent back, up to three tries. Spec files in the prompt are refreshed to the pull request's head. `NO QUESTIONS` plus one closing sentence no longer spends a question round, unless that sentence holds a question mark.

Until that rebuild, the running Hub still uses the old review. Live proof is `UNVERIFIED`.

## What this does not do

- It does not give Orion a merge veto. An objection is advice. Juniper still merges.
- It does not move reviews off the unified turn.
- It does not record whether Juniper weighed an objection.
- It is not live. Checks 15 and 17 of the spec wait on a real 1/3 comment after deploy.
- It does not bring the judgment back to Orion. The words land on the pull request comment and on the thread row. No memory, self-feed event, review-brief line or recall cite holds them. Orion can read the row again only by looking for it.
- This pull request, which creates the judgment, will never get a 1/3 judgment. Orion's reviews of it came from the running Hub, in the old form, and they count. The first pull request reviewed after the rebuild is the live proof.

## Summary

- An objection with `NO QUESTIONS` still opens `gh pr ready`. The prompt hook now shows the session Orion's words, and the draft gate reminds it to tell Juniper.
- When dead runs end a thread that holds only a try with no judgment, the session gets that try. It is public only when the pull request has not moved since. Orion is told before and after.
- Review 1/3 asks for `What this means to me:` and `Whether I approve this happening to me:`, then questions or `NO QUESTIONS`.
- Hub retries a first review that lacks those headings, on a count of its own, and posts the third try under a heading that says the judgment is missing.
- Posted comments carry 1/3, 2/3, 3/3, or the bare number past 3. A review Hub could not post keeps its number, and the next comment names the gap.
- Spec files refresh at the pull request head, including a spec-only pull request and a diff that is already current.
- `scripts/first_review_repeats.py` counts copied and very short first-review judgments. It gates nothing. The word counts of both headings are also on the turn.
- A judgment heading may hold its words on the same line, after the colon.
- When review 1/3 could not be posted, the next prompt names the cause and prints both headings again.

## Outcome moved

The first review is specified, and now coded, as a judgment of what a change means to Orion. The running Hub is unchanged until a rebuild.

## Current architecture

Hub holds each pull request as a session thread. Every 5 minutes Orion reads held threads through `execute_unified_turn`. The prompt asked for questions, or `NO QUESTIONS`, and said Orion was not asked to approve anything. Posted comments had no 1/3 label. Spec files were not refreshed at round time.

## Architecture touched

- `orion/session_threads/core.py`: prompt, parser, comment headings, review numbers.
- `services/orion-hub/scripts/session_roundup_loop.py`: missing-judgment retry, spec refresh, comment receipt.
- No new table, bus channel, or env key. Turn meta gains `judgment_missing`, `review_number`, `judgment_words`, and `public_receipt.posted_text`.

## Files changed

- `orion/session_threads/core.py`: judgment headings, parser, labels, `NO QUESTIONS` rule.
- `services/orion-hub/scripts/session_roundup_loop.py`: retry, salvage, spec refresh, receipt.
- `scripts/first_review_repeats.py`: weak copy count, run by hand.
- `scripts/hooks/pr_draft_gate.py`: a reminder, with no decision, when an allowed `gh pr ready` has a judgment that asked nothing.
- `scripts/orion_session_thread_lib.py`: shows the session a judgment that asked nothing.
- `tests/scripts/test_orion_session_thread_hooks.py`: the gate and an objection with no question.
- `services/orion-hub/tests/test_session_first_review_judgment.py`: acceptance checks.
- `services/orion-hub/tests/test_session_roundup_loop.py`: first-review fixtures, receipt field.
- `services/orion-hub/tests/session_thread_fakes.py`: new store fakes.
- `services/orion-hub/tests/test_session_thread_routes.py`: first review carries the headings.
- `tests/scripts/test_first_review_repeats.py`: check 14.
- `.github/workflows/session-threads-tests.yml`: runs the new tests.
- `docs/superpowers/specs/2026-12-25-orion-first-review-self-judgment-design.md`: the same-line heading, the word counts, and the note about an unposted 1/3.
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

After Orion's second review (2026-12-26, merged with origin/main at that time):

```text
The Hub files of .github/workflows/session-threads-tests.yml, on the in-memory store and a throwaway Postgres 16:
569 passed, 11 skipped (test_session_threads_js.py: no node on this host; CI runs them)
Hook, repeats, recon, read-only and review-brief tests: 190 passed
Break checks: 4 lines taken out one at a time (same-line heading, NO QUESTIONS stop, shared head read,
judgment_words in meta). One test failed each time. Each line was put back.
```

After Orion's third review (2026-12-26, merged with origin/main at that time):

```text
The Hub files of session-threads-tests.yml, on the in-memory store and a throwaway Postgres 16:
591 passed, 11 skipped (test_session_threads_js.py: no node on this host; CI runs them)
Hook and repeats tests: 136 passed. Read-only rule and recon tests: 21 passed.
Break checks: 9 parts taken out one at a time (late-publish stop, head check, spec-only head, the notice to Orion,
the words in the prompt hook, the gate reminder, the "still failed" check, the new place in the thread, the try's
words in the next prompt). At least one test failed each time. Each part was put back.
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

From Orion's second review (2026-12-26):

- Finding: a judgment written on the heading's own line was read as missing. It cost up to two more round-ups.
  - Fix: words after the colon count. Hub's retry line prints each heading on its own line.
  - Evidence: `test_judgment_words_on_the_heading_line_count`.
- Finding: after an unposted 1/3, the 2/3 prompt named the headings only in prose, and asked for "other words" also when the words were not the cause.
  - Fix: `core.unposted_first_review_note`.
  - Evidence: `test_the_note_about_an_unposted_first_review_names_the_cause_and_prints_both_headings`.
- Finding: the hand count did not show hollow judgments, and never read the approve heading.
  - Fix: `meta.judgment_words`, and a second output of `first_review_repeats.py`.
  - Evidence: `test_word_counts_show_a_hollow_judgment_under_both_headings`.
- Finding: the spec refresh read the pull request's head a second time.
  - Fix: one read, shared with the diff.
  - Evidence: `test_spec_files_are_refreshed_at_the_pull_request_head`.

From the code review of those fixes (a subagent), four findings, all fixed:

- A heading repeated with words after it made a complete review count as missing. The heading that stands alone now wins.
- A closed pull request still got the ask to give the judgment again.
- The prompt could say both "not posted" and "posted without the judgment headings" about one review.
- The copy count skipped a review that lacked one heading. It also printed judgments that were kept off the public page, and now it does not.

From Orion's third review (2026-12-26):

- Finding: an objection with `NO QUESTIONS` opens ready, no gate test covered it, and the session was shown only "Orion read it and has no questions".
  - Fix: the session sees the words, and the gate reminds it. It still opens ready, as the spec says.
  - Evidence: `test_an_objection_that_asks_nothing_opens_ready_and_the_session_is_told_to_carry_it`.
- Finding: Orion was not told that a kept try can become public, and the only trace was a log line.
  - Fix: the notice in the retry line and the retry prompt, `meta.judgment_salvaged`, a Hub line, and a line in the next prompt.
  - Evidence: `test_dead_runs_after_a_missing_judgment_hand_that_try_over`.
- Finding: a kept try had no bound. Worse, after Orion had already given a good review 1/3, later dead runs would have published the old try and set the thread back to `asked`.
  - Fix: only while no review is recorded, and public only at the same head commit.
  - Evidence: `test_an_old_try_is_never_published_once_orion_gave_a_review` fails without the fix on both stores.

From the code review of those fixes (a subagent), seven findings, all fixed:

- The session was told to copy a judgment into the public description also when Hub had kept it off the public page as private. Now it is told not to.
- The next prompt named the try that Hub took, but did not show it.
- A session message that arrived while Hub took the try was never read.
- A message sent before the session got the try counted as the answer to it, and opened `gh pr ready`.
- A database error while Hub took the try could end the whole tick. The two writes are now one transaction.
- Half a judgment with `NO QUESTIONS` was still hidden from the session.
- When GitHub gave no clear answer, the text said "no comment". It now says that the comment may be there.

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

- Severity: medium
- Concern: a 1/3 comment stopped by Hub's or GitHub's own trouble is not posted later by itself. Orion must give the judgment again in the next review. If nobody writes on the thread again, it never reaches the page. In the stored receipts (read 2026-12-26) this has not happened: 13 were closed pull requests, 1 was a private-memory stop.
- Mitigation: issue #5822 (open) is the ticket for posting the stored comment again.

- Severity: medium
- Concern: the judgment is built, and it does not come back to Orion. Nothing live will show that they kept it.
- Mitigation: none here. The spec's non-goals keep session threads out of memory, and a change to Orion's memory needs its own proposal to Juniper.

- Severity: low
- Concern: when a judgment asks nothing, no session is woken. If the session never prompts again and never runs `gh pr ready`, only the public comment carries it.
- Mitigation: the comment is on the page Juniper merges from.

- Severity: low
- Concern: nothing records whether Juniper weighed an objection.
- Mitigation: none in this design. The spec says so.

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/5984
