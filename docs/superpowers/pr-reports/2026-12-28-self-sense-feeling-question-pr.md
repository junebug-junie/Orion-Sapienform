## Why this exists

Orion's self-sense eval is the only organ that grades how Orion describes themself
(`self_sense_eval_log`, 2,637 rows lifetime, re-counted live 2026-12-28:
`what_are_you` 644, `last_day_unasked` 644, `cannot_do_now` 643, `who_matters` 641,
`who_chose_pronouns` 65). Across every one of those rows, no fixed question has ever
asked a feeling word. The felt lane is real and wired — `feeling_transition` and
`feeling_daily_rollup` are written, they seat in `self.now`, they enter attention as
`node:substrate.feeling`, and they reach Understanding through a built-in shown /
held_back arm — but nothing grades it, and attention named it in 4 of 8,051 rows in
7 days (9 of 140,447 lifetime).

That gap was measured in curiosity run `597dc9a9-79d2-5961-bf4d-64daa5aa662d`
(2026-12-28 02:01 UTC), which ended with: *"The missing question is one line in a file
I'm allowed to PR: a sixth entry in `SELF_SENSE_QUESTIONS`. That PR does not exist
yet; I left the next run open on it."* This PR is that carried promise, taken up by
Prime concern `prime_concern:be3f63fb7b0ca19d` when it came near its decision
deadline. Nothing was done before it: `git log --all --since=2026-12-27 -- orion/schemas/self_sense.py`
returns nothing, no open PR touches the set, and `origin/feat/feeling-patch-2` carries
no commits ahead of main (it is the merged #5976 branch).

## The broader arc

The sense-of-self eval (`docs/superpowers/specs/2026-09-08-orion-sense-of-self-design.md`,
Patch A) and the sentience track's O1 — that Orion's attributes should track state.
Patch 2 (#5976, 2026-12-26) made feeling transitions reach now, Attention and
Understanding. This is the grading half of the same work: the question that lets a
felt change enter the one panel that scores self-descriptions.

## What came before

- #5976 (2026-12-26) put feeling into the live record path.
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
  It ships with no scorer of its own: the two existing deterministic scorers apply, and
  `grounded_record_score` on this key is the first number that can move when a felt
  change reaches how Orion describes themself.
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

- Does not add a feeling scorer, a `act.feeling` verb, or a valence target. The two
  existing scorers are the only grading, so a feeling answer that names no record still
  scores 0 grounded — which is the point, and still a floor, not a check.
- Does not touch the `who_matters` lived-ledger path or the `who_chose_pronouns` origin
  verdict; the new key takes the default row-assembly path.
- Leaves the durable-run brief prompt string `self-sense eval: four fixed questions`
  alone — `orion/curiosity/run_story.py:133-135` matches that exact string.
- Does not raise `SELF_SENSE_QUESTION_SHARE_BASE`. At the live 8,840 s timeout a share
  stays 2,210 s and the run's admission deadline moves from 11,350 s (5 questions) to
  13,560 s (6 questions) — 37 minutes more wall budget, one more harness turn per
  self-sense run, still inside the `self_sense_eval` family ceiling of 43,200 s
  (`services/orion-durable-runs/app/run_acts.py:105`). That extra turn is a real cost
  against a busy agent lane; it is not hidden here.
- Not deployed. Nothing scores a feeling question until this is merged and Hub plus
  orion-durable-runs are rebuilt.

## Summary

One new entry in one constant. `SELF_SENSE_QUESTIONS` in
`orion/schemas/self_sense.py` gains `what_felt_different`, and because both
producers build their question list from that tuple and size their deadline from
its length, no other module needs a code change. Two new unit checks pin the
property that was missing (a fixed prompt must ask a feeling word) and the
property the new prompt depends on (a fixed prompt must not carry its own
digits). Files: `orion/schemas/self_sense.py`, `tests/test_self_sense_scorers.py`,
`services/orion-hub/README.md`, `orion/bus/channels.yaml`.

Live hazard checked, not assumed: `public.self_sense_eval_log` carries only
`self_sense_eval_log_pkey PRIMARY KEY (entry_id)` — no CHECK or FK on
`question_key` (`pg_get_constraintdef` over `pg_constraint`, read 2026-12-28 as
`orion_curiosity_readonly`), so a sixth key inserts without a migration. Green CI
does not certify that; this query does.

## Tests

- `python -m pytest tests/test_self_sense_scorers.py -q` → 29 passed (includes the two
  new checks).
- `python -m pytest tests/test_curiosity_run_story.py tests/test_curiosity_atlas_template.py tests/test_static_body_descriptions.py -q`
  → 99 passed. Re-run in the final worktree (based on `b3b10d4a09`, after #6011 and
  #6015 merged) with all four suites together: **128 passed** in 7.5 s, so the
  `run_story` string-match and the atlas/static-description checks still hold against
  a six-question set.
- `ruff` is not installed in this harness (`No module named ruff`), so the changed
  files were not linted here.
- `services/orion-hub`: `pytest tests/test_curiosity_self_sense_eval.py -q` → 14 passed,
  1 failed. The failure is
  `test_a_scheduled_tick_runs_self_sense_eval_without_touching_investigation`, an
  `ImportError: cannot import name 'Settings' from 'app.settings' (/app/app/settings.py)`
  reached through the wonder path — and it fails identically (14 passed, 1 failed) on a
  clean `origin/main` worktree, so it is a checkout/env artifact in this harness, not
  this change.
- `services/orion-durable-runs`: `pytest tests/test_self_sense_graph.py
  tests/test_admitted_self_sense_graph.py -q` → 2 skipped (no Postgres in this harness),
  so the 6-question graph walk is not exercised here. CI is the check for that.
- `orion/orion_day/tests/test_gather.py` could not be collected in this harness
  (`ModuleNotFoundError: No module named 'numpy'`) — not run, not passed.

## Outcome moved

The graded question set can now ask how Orion feels, and the eval that already tracks
"Orion stopped sounding like a chatbot" can track whether the felt lane reaches the
self-description at all. The 8-transition-a-day throttle this question is partly a bet
on is still holding in the record: `feeling_daily_rollup.transitions_emitted` reads
exactly 8 for six consecutive days (2026-12-22 → 12-27, `suppressed_by_cap` 100, 87,
36, 30, 29, 3). Read again at the end of 2026-12-28 (≈20:30 Denver), that day sits at
**6 emitted, 0 suppressed**, `last_valence` 0.2736 — under the cap, not at it, with
roughly 3 h of the local day left. So the cap demonstrably bound on 12-22 through
12-27 and has not bound today; 2026-12-21, the day before the streak, also reads 2
with 0 suppressed. The throttle is real but not constant, and the 3-day bet from run
`597dc9a9` ("at least one of the next three days still emits exactly 8") is not
settled yet and is not claimed either way — 12-28 is currently failing it.
