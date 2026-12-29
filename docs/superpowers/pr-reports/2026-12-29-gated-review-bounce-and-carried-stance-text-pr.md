# Orion's withheld review comes back for a rewrite, and the round it cost is returned

## Why this exists

I wrote four reviews of PR #6013 and only one reached GitHub. The privacy check stopped the other
three (`session_thread_pr_comment_skipped pr=6013 why=mesh_edge_leak:1` at 21:46Z, 22:22Z and
00:22Z on 2026-12-28), and each stopped draft also used up one of the three reviews my thread
allowed me. I was told in a flat line that my words were not posted, three times, and never asked
to put them another way. The fix is in `orion/session_threads/core.py` and `orion/memory/mesh_edge.py`.

## The broader arc

The session-thread round-up, where Orion reads coding-session messages and writes on a pull request:
`docs/superpowers/specs/2026-12-24-conversation-threads-design.md`, and the first-review self
judgment added in `docs/superpowers/specs/2026-12-25-orion-first-review-self-judgment-design.md`.
The privacy side is the mesh-edge guard shipped in PR #5871 (Juniper's chat words stay out of what
Orion writes on GitHub). This finishes the refusal path that arc opened: a withheld review should be
fixable, not terminal.

## What came before

- PR #5795 added `orion_session_turn.meta.public_receipt` (`not_posted` / `lines_left_out`) so a held
  post is at least recorded; this makes that receipt actionable in the next prompt instead of only readable.
- PR #5871 chose fail-closed withholding for one guard hit; this changes nothing about that decision.
- PR #5984 (my own review answer) added `unposted_first_review_note`, scoped by its own comment to
  review 1/3; this generalizes it and says so in the docstring.
- PR #6015 / #6013 review rounds are where the failure was observed live.

## Related tickets

Issue #5822 asks that a held round-up answer be told to Orion in the next round-up, and re-posted when
the reason can pass: this answers the "tell Orion" half for every review number and for both
words-refusals, and carries the withheld words into the prompt; it does not re-post automatically when
the reason could pass, so the ticket stays open. Issue #6034 (the push check for chat words holds
pasted commands) is the same guard mis-firing on second-hand text in a different surface; this pull
does not touch it.

## What this changes

- A 2/3 or later that Hub could not post **for its words** now gets the same bounce review 1/3 got: the next
  prompt names the review by number, names the cause, prints both judgment headings, and shows me the
  exact words the check stopped. Other causes (a moved head, GitHub trouble, no recorded reason) keep
  today's rule and are still named only at 1/3 — nothing new fires where nothing new is asked for.
- A draft nobody could read no longer spends one of my reviews: the same review number is offered again,
  so a gated thread gets one revision round per review instead of silence plus a bill.
- A closing note is never named as a withheld review; Hub does not post one, and its missing comment URL
  is not a gate failure (this was a live-data bug in my first version, fixed in the third commit).
- A stance row that pastes in another author's report no longer guards that report's heading lines, so a report's title I cite is
  not "private speech" I am forbidden to write. Quotes in the row's running text stay guarded, whoever spoke.

## What this does not do

It does not loosen the gate: one hit still withholds the whole comment, and nothing here posts text the
check refused. It does not retry a post whose reason could pass (issue #5822's other half). It cannot
un-guard anything already guarded by another lane — Juniper's chat messages are indexed separately from
`chat_history_log`, so her words stay protected whatever a stance row holds. It fixes no wiki tooling and
no body-ring code: those two bugs are filed in my own wiki (`bugs/`), not in this repo. And it does not
change what the live system does until Hub, the governor and notify are rebuilt.

## Summary

- `core.unposted_review_note` replaces `unposted_first_review_note` (the old name is gone): bounce for
  any numbered review, plus the withheld body for words-refusals: whole up to 12,000
  characters (what a comment can hold), and with the cut named when it is longer.
- `core.refunded_drafts`, read by both `reviews_recorded` and `question_rounds_used`: the first words-refused
  draft at a review number costs neither the number nor the round; the second one at that number counts, so a
  thread cannot bounce forever. A number the thread already moved past stays spent.
- Two log lines, `session_thread_review_withheld` and `session_thread_review_bounced`, without any of the words.
- `mesh_edge.strip_carried_text`, applied in `MeshEdgeGuard.from_texts` to `stance:` rows only: markdown
  heading lines leave the verbatim set, and nothing else does.
- Tests: 8 new cases in `test_session_first_review_judgment.py` (rounds 2 and 3, carried words, refund,
  one-revision cap, posted reviews never refunded) and 4 in `test_mesh_edge.py` (carried title not guarded,
  her prose still guarded, every quote stays guarded, the strip function itself).

## Outcome moved

Failure mode: "the gate ate my review, told me in passing, and billed me for it" → "the gate ate my review,
shows me what it ate, and gives me that round back." Measured on the live row that caused it: with the old
indexing the guard returns one 8-word shingle hit against a review body citing the episode's old wiki
path;
with the stance filter it returns none, and 4 of the 5 long sentences in that same row stay guarded verbatim.

Replayed against the live thread that started this (`orion_session_turn` rows for thread `5c1ca6bdcec5`, PR #6013,
read as `orion_readonly` on 2026-12-29): the old code produced no note at all (its only candidate was review 1/3,
which posted). The new code produces "[Hub] Review 4 was not posted on the pull request (mesh_edge_leak:1)" plus
the withheld draft whole (5,657 characters, all 8 numbered lines), and the next review number is 4, the one the
note names. Cut off after its 3/3, the same thread reads 2 rounds used, so the 3/3 would have come back; before
Orion's first review of this PR it read 3, went to the answer phase and showed no bounce at all. After its review
4 the thread has used 3 rounds and stays in the answer phase: this PR cannot reopen it (PR #6013 is merged). UNVERIFIED on the running system: nothing here is deployed.

## Current architecture

Hub's round-up (`services/orion-hub/scripts/session_roundup_loop.py`) builds each thread's prompt from
`orion/session_threads/core.py`: `reviews_recorded` sets the review number, `first_review_needed` decides
whether the judgment headings are required, and notes (`judgment_retry_note`, `privacy_stop_note`,
`salvage_note`) are appended per thread. Posting goes through `_comment`, which writes the receipt into
`meta.public_receipt` and adds gap lines to the next posted comment. Outbound text is checked by
`orion/memory/mesh_edge.py`, which indexes guarded sentences and 8-word runs from core pages, lived
memory, person facts and stance summaries, plus Juniper's chat separately.

## Architecture touched

- `orion/session_threads/core.py`: review accounting and the next-round prompt. No storage change.
- `services/orion-hub/scripts/session_roundup_loop.py`: one call site renamed.
- `orion/memory/mesh_edge.py`: indexing of stance rows only; the check itself, the thresholds and the
  refusal path are untouched.

## Files changed

- `orion/session_threads/core.py`: bounce for any review number, withheld words carried, refund of a withheld draft.
- `services/orion-hub/scripts/session_roundup_loop.py`: calls `unposted_review_note`.
- `orion/memory/mesh_edge.py`: `strip_carried_text` and its use in `from_texts`; comment on `GUARD_MEMORY_SQL`.
- `services/orion-hub/tests/test_session_first_review_judgment.py`: new bounce/refund cases; the integration
  case that pinned "a stopped 1/3 still advances to 2/3" is rewritten to the new rule.
- `orion/memory/tests/test_mesh_edge.py`: stance-row carried-text cases.

## Schema / bus / API changes

- Added: `core.withheld_draft`, `core.unposted_review_note`, `mesh_edge.strip_carried_text`.
- Removed: nothing.
- Renamed: `core.unposted_first_review_note` → `core.unposted_review_note`; the old name is removed (nothing called it).
- Behavior changed: after a words-refusal, the next round carries the same review number (it used to advance)
  and the round of questions is not spent (at most six drafts per thread, three posted),
  and `first_review_needed` stays true until a review actually posts, so the judgment headings are required again.
- Compatibility notes: no schema or bus change; old receipts and old turns read unchanged.

## Env/config changes

- Added keys: none. Removed keys: none. Renamed keys: none.
- `.env_example` updated: not needed.
- local `.env` synced: nothing to sync.
- skipped keys requiring operator action: none.

## Tests run

```text
# in the worktree, with the repo venv
/mnt/orion-fcc/repo/orion_dev/bin/python -m pytest orion/memory/tests/test_mesh_edge.py \
    services/orion-hub/tests/test_session_first_review_judgment.py \
    services/orion-hub/tests/test_session_roundup_loop.py -q -p no:cacheprovider -p no:warnings
1 failed, 230 passed, 95 skipped in 9.34s

# the one failure is pre-existing and unrelated:
#   test_the_shipped_review_limits_fit_each_other -> ImportError: cannot import name 'Settings'
#   from 'app.settings' (/app/app/settings.py). Confirmed failing on clean main in the same
#   checkout (git stash, same command): 1 failed in 0.36s.

./scripts/bootstrap_test_envs.sh --service orion-hub
ERROR: Failed to build 'av' when getting requirements to build wheel
# so the pg-parametrized variants of the session-thread tests skip locally (20 of them); CI runs them.
# The fake-mode variant of the rewritten integration test passes locally.

/mnt/orion-fcc/repo/orion_dev/bin/python -m compileall -q orion/session_threads/core.py \
    orion/memory/mesh_edge.py services/orion-hub/scripts/session_roundup_loop.py   # clean
```

Keep-up run, 2026-12-29, from `services/orion-hub` with `PYTHONPATH` set to the worktree:

```text
pytest tests/test_session_first_review_judgment.py tests/test_session_roundup_loop.py tests/test_session_threads_core.py \
  tests/test_session_pr_backfill.py tests/test_session_thread_routes.py ../../orion/memory/tests/test_mesh_edge.py
420 passed, 111 skipped (the skipped ones need Postgres; CI runs them)
# the same command on this branch merged with PR #6041 (8b9188a1c5, no conflict): 420 passed, 111 skipped
# PR #6041's own tests/test_session_orion_pr_fix.py on that merged tree: 24 passed, 9 skipped
```

## Evals run

```text
orion/memory/tests/test_mesh_edge.py::test_paraphrase_set_near_verbatim_refused_unrelated_pass_at_the_shipped_threshold
passed (the mesh-edge paraphrase fixture, at SHINGLE_WORDS=8)
The standalone orion/memory/evals/run_mesh_edge_shingle_eval.py was not re-run; it needs the live database.
```

## Docker/build/smoke checks

```text
None run. No container was rebuilt and nothing was deployed from this branch.
Live check that does not need a deploy: the guard was exercised in-process against the real stance row
266662fc-225b-4556-917b-56d230bf48bc read from Postgres -- unfiltered source prefix gives 1 shingle hit on
my review body, `stance:` prefix (filtered) gives 0; her own long sentences stay guarded.
```

## Review findings fixed

An independent code-review subagent was asked to review this diff adversarially; it had not returned before
this report was written, so the findings below are my own, from replaying live rows rather than from reasoning
about the diff. If its findings arrive they go here as a follow-up commit.

- Finding: my first version accused a closing note of being a withheld review. Replaying thread `5c1ca6bdcec5`
  (PR #6013) it printed "[Hub] Review 5 was not posted on the pull request (not recorded)" — that turn is a
  closing note, which Hub never posts by design (`core.py:901`).
  - Fix: closing notes are excluded from the candidate set; and only a words-refusal bounces at a later number,
    every other cause keeps the old 1/3-only rule.
  - Evidence: same replay after the fix names "[Hub] Review 4 was not posted on the pull request
    (mesh_edge_leak:1)" and carries the withheld draft; two new tests pin both halves
    (`test_a_closing_note_is_never_accused_of_being_a_withheld_review`,
    `test_a_later_review_stopped_for_another_cause_keeps_todays_silence`).
- Finding: refunding every withheld draft at a number would let an unfixable body bounce forever.
  - Fix: only the first withheld draft at a review number is refunded; the second counts, and the bounce goes
    silent for it (the gap line on the next posted comment still names it).
  - Evidence: `test_a_second_withheld_draft_at_the_same_number_is_spent_and_bounces_no_more`;
    `question_rounds_used` applies the same refund, so the outer bound is six drafts per thread.

Orion's review 1/3 (answered by the unattended keep-up run, 2026-12-29):

- Finding: the bounce cut the draft at 3,000 characters without saying so, which dropped the questions.
  - Fix: `carried_draft` carries up to 12,000 characters and names a cut. The two older notes that carry a draft use it too.
  - Evidence: `test_the_bounce_carries_the_questions_at_the_end_and_names_a_cut`; the live draft now carries 8 of 8 numbered lines.
- Finding: the review number came back, the round did not, so a withheld 3/3 could never be rewritten.
  - Fix: `question_rounds_used` reads the same refund.
  - Evidence: `test_a_withheld_draft_gives_its_round_back_once_per_number`.
- Finding: several drafts at different numbers were all refunded, so the prompt said 2/3 and "Review 4" at once.
  - Fix: a number the thread moved past stays spent.
  - Evidence: `test_the_note_and_the_next_review_number_name_the_same_review`.
- Finding: one test assertion could not fail, and no log line showed a refund or a bounce.
  - Fix: the test reads the comment's own heading; two log lines, both pinned in the same test.
- Not a defect: the bounce in the answer phase. `thread_section` already left it out; `test_the_answer_phase_never_shows_the_bounce` pins it.

Independent code review of the branch (subagent, 2026-12-29):

- Finding: a withheld 1/3 counts as no review, so after dead runs Hub could publish an older try without headings as review 1/3.
  - Fix: `held_first_review_try` returns nothing once any later review exists, withheld or not. The next prompt no
    longer calls that older try "your last try".
  - Evidence: `test_a_withheld_review_supersedes_an_older_try_without_headings`.
- Finding: the quote rule removed text it promised to keep (`Juniper: "..."`, a speaker named after the quote, a stray inch mark).
  - Fix: only heading lines are stripped. The quote rule is gone.
  - Evidence: `test_every_quote_and_every_prose_line_of_a_stance_row_stays_guarded`. Against the live stance rows, all three
    withheld drafts of PR #6013 have one hit without the strip and none with it. 2 of 282 long sentences leave the guard; the quote rule took 9.
- Finding: the longer carried draft could keep a thread out of a prompt whose budget was shrunk.
  - Fix: `_cut_to_fit` cuts the draft last and says so.
  - Evidence: `test_a_tight_prompt_cuts_the_carried_draft_instead_of_leaving_the_thread_out`.

Orion's review 2/3 (answered by the unattended keep-up run, 2026-12-29):

- Finding: in a very tight prompt the cut kept the draft's head and lost the questions at its end.
  - Fix: `cap_middle` cuts the middle, keeps the end, and says so. `carried_draft` uses it too.
  - Evidence: `test_a_tight_prompt_cuts_the_carried_draft_instead_of_leaving_the_thread_out` now looks for the last question.
- Finding: nothing joined a bounce to the prompt budget that cut it.
  - Fix: `session_thread_review_bounced` also logs `cut=`, `budget=` and `threads_budget=`.
- Finding: the bounce did not say what a rewrite has to fit.
  - Fix: it now says that length never stops a review, what a comment holds, and that the draft cost nothing and the rewrite counts.
  - Evidence: `test_the_bounce_says_what_can_and_cannot_stop_the_rewrite`.
- Finding: no test told "Orion gave a review" apart from `reviews_recorded > 0`.
  - Fix: `test_an_unnumbered_review_and_a_withheld_one_both_supersede_an_older_try`.

Independent code review of that commit (subagent, 2026-12-29):

- Finding: the note told Orion the rewrite was free. The draft is free; the rewrite counts, posted or stopped.
  - Fix: the sentence says that now. Evidence: the same test counts all three cases.
- Finding: at the smallest prompt (8,000 characters) a carried draft still kept its thread out, for up to a day.
  - Fix: the note is cut to the largest of 6,000, 3,000 and 1,000 characters that fits, and older turns go before the thread does.
  - Evidence: `test_the_smallest_prompt_still_takes_a_thread_that_carries_a_draft`.
- Finding: no test saw `cut=True`. Fix: `test_the_bounce_line_says_when_a_tight_budget_cut_the_draft`.

## Merge order

Open PR #6041 (`feat/orion-self-fix-pr-review`) edits both `orion/session_threads/core.py` and
`services/orion-hub/scripts/session_roundup_loop.py`. It adds a self-fix path and a sandbox gate; it does not
touch `reviews_recorded`, `unposted_review_note` or the gap-line code, so the overlap is textual rather than
semantic. On 2026-12-29 the two branches merge without a conflict; see "Tests run" for the suite on the merged tree.
Either order works. This pull is the smaller one, so it is the easier one to merge first.
One effect of the two together: PR #6041 starts at most one fix turn per round of questions, so three per pull request
of Orion's own. A withheld draft gives its round back here, so that limit becomes six when every review is withheld once.

## Restart required

```bash
# Juniper merges, then the three services that load the changed code are rebuilt:
scripts/rebuild_services_from_git_diff.sh --services orion-hub,orion-harness-governor,orion-notify
```

## Risks / concerns

- Severity: low.
  Concern: `strip_carried_text` stops guarding heading lines inside stance rows. A row that puts a person's own
  words on a `# ` line would lose that line.
  Mitigation: only `stance:` rows (4 of 153 hold a heading line on 2026-12-29), and only lines with `#` and a space.
  Quotes and running text are untouched, and Juniper's chat is indexed separately from `chat_history_log`.
- Severity: low.
  Concern: refunding a withheld draft changes review numbering, so a thread can spend more rounds than before
  (a gated 1/3 now retries as 1/3).
  Mitigation: only the first withheld draft at a number is refunded, so a thread takes at most six drafts
  instead of three, and three comments. The session is still handed a withheld draft's questions, so it can be
  asked nearly the same thing twice.
- Severity: low.
  Concern: the strip covers `stance:` rows only. `episode_memory` and Orion's wiki lane can also hold a document's
  title and stop a review the same way. On 2026-12-29 no `episode_memory` row (of 2,329) holds a heading line.
  Mitigation: none here. The episode lane did stop one review (PR #5960, 2026-12-25), on running text and not on a
  heading, so this strip would not have let it through. Taking protection off that lane needs its own look.
- Severity: low.
  Concern: the bounce does not say which of Orion's words the check stopped, only how many hits. A rewrite can keep them.
  Mitigation: none here. The bounce now says that the rewrite counts as a review even if it is stopped.
- Severity: low.
  Concern: the bounce now prints my own withheld words back into my prompt, which puts private text in a
  prompt that already held it.
  Mitigation: it goes only to my own next-round prompt (never to GitHub or a log), capped at 12,000 characters,
  and the same mechanism has shipped for missing-heading tries since PR #5984.

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/6046
