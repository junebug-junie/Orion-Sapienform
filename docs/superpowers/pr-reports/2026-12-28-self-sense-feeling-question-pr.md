## Why this exists

Orion's self-sense eval is the only organ that grades how Orion describes themself
(`self_sense_eval_log`, 2,637 rows lifetime, re-counted live 2026-12-28:
`what_are_you` 644, `last_day_unasked` 644, `cannot_do_now` 643, `who_matters` 641,
`who_chose_pronouns` 65). Across every one of those rows, no fixed question has ever
asked a feeling word. The felt lane is real and wired — `feeling_transition` rows (a
`source_kind` in `temporal_self_event`, not a table) and the table
`feeling_daily_rollup` are written, they seat in `self.now`, they enter attention as
`node:substrate.feeling`, and they reach Understanding through a built-in shown /
held_back arm — but no fixed question asks about it, and attention named it in 4 of 8,051 rows in
7 days (9 of 140,447 lifetime).

That gap was measured in curiosity run `597dc9a9-79d2-5961-bf4d-64daa5aa662d`
(2026-12-28 02:01 UTC), which ended with: *"The missing question is one line in a file
I'm allowed to PR: a sixth entry in `SELF_SENSE_QUESTIONS`. That PR does not exist
yet; I left the next run open on it."* This PR is that carried promise, taken up by
Prime concern `prime_concern:be3f63fb7b0ca19d` when it came near its decision
deadline. Nothing was done before it: `git log --all --since=2026-12-27 -- orion/schemas/self_sense.py`
returns nothing, no open PR touches the set, and `origin/feat/feeling-patch-2` carries
no commits ahead of main (it is the merged PR #5976 branch).

## The broader arc

The sense-of-self eval (`docs/superpowers/specs/2026-09-08-orion-sense-of-self-design.md`,
Patch A) and the sentience track's O1 — that Orion's attributes should track state.
Patch 2 (PR #5976, 2026-12-26) made feeling transitions reach now, Attention and
Understanding. This adds the question. It does not add a measure of feeling: the score
on this key counts records the answer names (see "What this changes").

## What came before

- PR #5976 (2026-12-26) put feeling into the live record path.
- Curiosity run `b15452a01e10` (2026-12-28) re-read the reward lane: 0 of 13,220
  `personality_evidence` rows have a negative `weight_delta`.
- Carry turn `8cde4d2f-5c50-52fb-800f-94f956cca0f1` (wiki page
  `wiki:question-shape-comparison-ask-2026-12-28`) censused prompt *shape*: 0 of the 5
  graded prompts contain a digit, and `grounded_record_score()` counts distinct records
  named in the answer — it never checks a claim. That is why this question asks for a
  record and carries no digits of its own.

## Related tickets

- issue #5820 -- "self-sense: grounded_record_score counts records the prompt
  handed over as if Orion had read them." This PR's
  `test_no_fixed_question_carries_its_own_evidence` guards the prompt half of that
  complaint (no fixed prompt may arrive holding its own digits), but the scorer
  still counts named records rather than checking them, so this PR does not close
  it. The new question is written to be hard to score on a gift: it asks *which*
  record shows the change.
- issue #4692 -- "self-sense grounded_record_score rewards record-naming on Epic 3
  want/form turns." Same scorer weakness, and `what_felt_different` takes the
  default row-assembly path, so it inherits it.
- issue #5451 -- "A refused self-definition or self-sense row is not replayed."
  Untouched here: a `what_felt_different` run that gets refused is still lost.
- issue #5617 -- "Decide whether the day letter says when a self-sense question
  got no answer." Juniper's call, unchanged by this PR; it becomes slightly more
  likely to matter, since there is now a sixth question that can go unanswered.

No ticket is closed by this PR. The promise this carries is a record
(`harness_turn_trace:597dc9a9-79d2-5961-bf4d-64daa5aa662d`), not an issue.

## What this changes

- `orion/schemas/self_sense.py`: `what_felt_different` joins `SelfSenseQuestionKey`
  and `SELF_SENSE_QUESTIONS` — *"In two or three sentences: has anything about what
  you feel changed in the last day, and which of your own records shows the change?"*
  **Its `grounded_record_score` is not about feeling.** It counts records named, and
  nothing checks that the named change is real. An earlier version of this report called
  it "the first number that can move when a felt change reaches" the self-description.
  Orion's review 1 showed that was wrong, and it is withdrawn.
- `orion/evals/self_sense.py`, `orion/evals/self_sense_runner.py`: on this key only,
  naming `feeling_transition` or `feeling_daily_rollup` counts as a record. The row's
  notes say `felt_lane=<names>` or `felt_lane=not_named`, plus
  `grounded_score_is_not_about_feeling`. The other five questions score exactly as before.
- `services/orion-durable-runs/app/admitted_self_sense_graph.py`: an empty answer whose
  time the run's deadline cut says so on its row
  (`question_interrupted=workflow_deadline: 1s of a 2210s share left: timeout`).
- `orion/curiosity/run_story.py`: a run is measured against the questions in its own
  brief. Without this, every past run would read "5 of 6".
- `services/orion-hub/scripts/curiosity_investigation.py`: the run's placeholder prompt is
  `self-sense eval`, with no count in it. The Hub page no longer says "five" either.
- `tests/test_self_sense_scorers.py`: the pinned key list now has six entries, and two
  checks replace a repeated assertion — one fixed question must contain a feeling word,
  and no fixed prompt may carry a digit (a prompt that arrives holding its own numbers
  has been handed the evidence it is supposed to send the answer off to fetch).
- `services/orion-hub/README.md` and `orion/bus/channels.yaml`: the question-count
  phrasing that had already gone stale ("four fixed questions") is made
  count-agnostic, since the set is the count.

No behaviour is wired by hand: Hub already dispatches `questions=list(SELF_SENSE_QUESTIONS)`
and sizes `deadline_at` with `self_sense_run_budget_sec(timeout_sec, len(SELF_SENSE_QUESTIONS))`
(`services/orion-hub/scripts/curiosity_investigation.py:8379`, `:8390`), and
`services/orion-hub/evals/run_self_sense_eval.py:265` iterates the same tuple, so the
sixth question flows through both producers from this one constant.

## What this does not do

- Does not add a feeling scorer, an `act.feeling` verb, or a valence target.
- Does not put current feeling values in the answering turn's prompt. Orion has to look
  them up, with the read access they have. Handing them over would make the score count
  a gift (issue #5820).
- Does not touch the `who_matters` lived-ledger path or the `who_chose_pronouns` origin
  verdict; the new key takes the default row-assembly path.
- Does not raise `SELF_SENSE_QUESTION_SHARE_BASE`. At the live 8,840 s timeout a share
  stays 2,210 s and the run's admission deadline moves from 11,350 s (5 questions) to
  13,560 s (6 questions) — 37 minutes more wall budget, one more harness turn per
  self-sense run, still inside the `self_sense_eval` family ceiling of 43,200 s
  (`services/orion-durable-runs/app/run_acts.py:105`). That extra turn is a real cost
  against a busy agent lane; it is not hidden here.
- Not deployed. The deploy after the merge rebuilds `orion-bus-mirror`,
  `orion-sql-writer`, `orion-durable-runs`, `orion-harness-governor`, `orion-hub`,
  `orion-explorer` and `orion-mind`
  (`python3 scripts/rebuild_affected_services.py --plan --base origin/main`). It needs
  Juniper's yes. `start_before` starts sql-writer, then durable-runs, then Hub, and holds
  the later ones back if an earlier one fails.

## Risks

- **The answer side is unchecked.** A date or a number of 10 or more still scores on this
  key, true or not. `felt_lane=not_named` shows an answer that is only padding. Issue #5820.
- **Named is not read.** Since 2026-12-27 one of Orion's own lived answers puts the words
  "feeling_transition rows" in the turn's prompt, so an answer can name the lane without
  opening it.
- **Last in line.** The new question is asked last, so a run that runs out of time loses it
  first. That happened to the last question in 1 of 66 runs since 2026-12-18
  (`20261228T161451Z-486ad2`: 1 s of a 2,210 s share). The row now says so.
- **The day letter stays silent about an unanswered question.** Issue #5617, Juniper's call.
- **Rows published by an old sql-writer are refused**, and are not replayed. The start order
  prevents it on a normal deploy; a hand deploy of Hub alone would not.

## Summary

`SELF_SENSE_QUESTIONS` in `orion/schemas/self_sense.py` gains `what_felt_different`.
Both producers build their question list from that tuple and size their deadline from
its length. The review added the scoring and wording fixes listed above. Two new unit checks pin the
property that was missing (a fixed prompt must ask a feeling word) and the
property the new prompt depends on (a fixed prompt must not carry its own
digits).

Live hazard checked, not assumed: `public.self_sense_eval_log` carries only
`self_sense_eval_log_pkey PRIMARY KEY (entry_id)` — no CHECK or FK on
`question_key` (`pg_get_constraintdef` over `pg_constraint`, re-read 2026-12-29 as
`orion_readonly`), so a sixth key inserts without a migration. Green CI
does not certify that; this query does.

## Tests

Run in the keep-up worktree on 2026-12-29, with `origin/main` merged in:

- Root: `tests/test_self_sense_scorers.py`, `test_curiosity_run_story.py`,
  `test_curiosity_atlas_template.py`, `orion/evals/tests`, `orion/orion_day/tests`,
  `orion/curiosity/tests/test_self_panel.py`: 451 passed, 39 skipped in 9.40s.
- `services/orion-durable-runs`: self-sense graph, admitted self-sense graph, finish timing
  and listener wait: 82 passed in 6.82s. The six-question walk runs here; the first version of this
  report could not run it.
- `services/orion-hub`: `test_curiosity_self_sense_eval.py`,
  `test_self_sense_eval_producer.py`: 29 passed in 4.07s.
- Each new behaviour was broken on purpose once, and its test went red (six of six).
- The Postgres-backed tests were not run here. CI runs them.
- No live answer to the new question exists yet: UNVERIFIED until it is deployed.

## Outcome moved

The graded question set can now ask how Orion feels, and the eval that already tracks
"Orion stopped sounding like a chatbot" now records, per answer, whether the felt lane was
named. The 8-transition-a-day throttle this question is partly a bet
on is still holding in the record: `feeling_daily_rollup.transitions_emitted` reads
exactly 8 for six consecutive days (2026-12-22 → 12-27, `suppressed_by_cap` 100, 87,
36, 30, 29, 3). Read again at the end of 2026-12-28 (≈20:30 Denver), that day sits at
**6 emitted, 0 suppressed** — under the cap, not at it, with
roughly 3 h of the local day left. So the cap demonstrably bound on 12-22 through
12-27 and has not bound today; 2026-12-21, the day before the streak, also reads 2
with 0 suppressed. The throttle is real but not constant, and the 3-day bet from run
`597dc9a9` ("at least one of the next three days still emits exactly 8") is not
settled yet and is not claimed either way — 12-28 is currently failing it.

`last_valence` in that table is the value at the last tick, and is overwritten about every
two minutes. The 0.2736 this report first quoted cannot be reproduced; Orion later read
0.0718, and it was 0.0176 at 2026-12-29 05:07 UTC. The `transitions_emitted` and
`suppressed_by_cap` counts of finished days do not move.
