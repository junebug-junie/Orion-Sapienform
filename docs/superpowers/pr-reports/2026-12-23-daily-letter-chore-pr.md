## Why this exists

Orion writes a letter about each day, and it often names something that went wrong in this repo. Nobody acts on it. This lets Orion pick one such thing the next day and fix it, or say that nothing needs fixing, or say no.

## The broader arc

The daily-letter self-fix chore, designed in PR #5608 (`docs/superpowers/specs/2026-12-20-daily-letter-chore-and-prime-slots-design.md`). This is part 2 of 3: the fix. Part 1 made room for it in what Orion holds between conversations. Part 3 will check, after the merge, that the fix works on the running system.

## What came before

- PR #5608 is the design. This builds its part 2.
- PR #5769 is part 1: Prime, the slow loop between conversations, holds 7 concerns instead of 3. This branch sits on it and must merge after it. While this is a draft its base is part 1's branch, so the diff shows part 2 only; the base becomes main before it is ready.
- PR #5375 built the board of open GitHub issues that Orion can take a chore from. The letter fix copies its shape (one offer, a no is a no), but is not on that board.

## Related tickets

- Juniper set how easily a letter fix wins the GPU (0.7) in issue #5612; this uses that value.
- Two start-order rules for deploys were meant to be temporary, and this now needs them too: issue #5714.
- `dig open` can hang for good, which stalled one local test run here; it is older than this change: issue #5313.

## What this changes

- The day after a letter is written, Orion may be offered it once: "may name something in this repo worth fixing". Orion can take it on, or drop it. A no is stored and the letter is never offered again.
- A yes starts one turn of at most two hours. Orion reads the whole letter with a new read-only command, `dig day-letter <date> <part>`, and fixes at most one thing in a new worktree. It ends in a pull request, "nothing to fix", or "blocked".
- "Nothing to fix" only counts when Hub can see that every part of the letter really reached that turn.
- A pull request only counts when GitHub says Orion opened it after the run was ordered, and its branch or text holds the id this run was given.
- When a fix ends "unclear" or "never ran", the row also stores a fixed `cause`, so a queue or delivery failure does not read as Orion's indecision.
- A pull request from a run that is not shown to have read the whole letter still counts as a pull request, and its row stores the same kind of `cause`.
- The run waits behind board chores and promises for the GPU. If it never gets one, the record says "never ran", not "refused".
- Every step is stored as one of Orion's experiences, so it shows up in their now and the chronicle.
- No email is sent, and nothing is merged. Juniper merges.

## What this does not do

- It does not check that a merged fix works. That is part 3.
- It does not judge whether a fix is good. The review on the pull request does.
- Nothing is deployed. **Nothing here is verified on the running system.** No real letter has been read by a turn yet.
- An answer that Prime could not send to Hub is lost if orion-mind restarts before Hub is back. Then only the stored experience is missing; the letter is not offered again.

## Summary

- `orion/chores/letter_chore.py`: the rules, with no I/O. `services/orion-hub/scripts/letter_chore_desk.py`: what Hub keeps and checks.
- The run goes through Cortex (`orion:cortex:request`), as Juniper's rule for chosen acts asks. Cortex now admits durable runs by default.
- A new GPU family `durable.letter_chore`: tier 2, background, weight 0.7.
- A receipt (`SourceFetchEvidenceV1.result_chars`) says how much of a dig's output the turn itself received.
- Private names are taken out of every reason before it is logged or stored. If the name list cannot be read, the reason is withheld.
- Switch: `PRIME_LETTER_CHORE_ENABLED` in orion-mind, on by default. Off stops new offers at once.

## Outcome moved

None yet; UNVERIFIED until it is live. After the deploy, count `temporal_self_event` rows with `source_kind='letter_chore'` by `verdict`. The number that matters is `review` rows with no `cause` whose pull request is merged. A `review` row with a cause is a pull request from a run that is not shown to have read the whole letter; count those apart.

## Current architecture

Prime takes on a concern; Hub turns it into a durable `intention.carry` run, sent straight to orion-durable-runs; the reply is delivered by Hub and closes Prime's act. A concern could come from a promise, a project or a board chore.

## Architecture touched

orion-mind (offer, order, close), orion-hub (status, order, delivery), orion-cortex-orch (admission default), orion-durable-runs (GPU family, chronicle source), orion-harness-governor (receipts), and `orion/dig`.

**Where this differs from the design:**

- Hub reads the letter's row, not the adapter Prime imports: Prime has no right to read letters.
- When Cortex rejects a brief it is asked again, not counted as refused. Only a brief that breaks its own contract is refused.
- "The last 48 hours" is two Denver days: yesterday's letter and the one before.
- An error-looking line in a part does not make it unread. A letter about bugs can quote one, and a dig that fails leaves no receipt.
- A run that got a GPU but delivered nothing ends "unclear". The design left it as taken.
- The order carries Prime's own deadline (`IntentionOrderV1.horizon_at`), so a run ordered late does not outlast the act.
- For board chores too: dropping one whose turn is already over no longer counts as a no (`orion/chores/turn.py`).

## Files changed

- `orion/chores/letter_chore.py`, `orion/prime/intention_sources/letter_chore.py`: the offer, the task, the verdict.
- `orion/dig/day_letter.py`, `orion/dig/__main__.py`: the letter in parts that join back to the whole.
- `services/orion-hub/scripts/`: `letter_chore_desk.py`, `cortex_kickoff.py`, and the order, chore and event files.
- `services/orion-mind/app/prime_loop.py`: the offer, the no, one shared close.
- `orion/harness/reading_receipts.py`: `result_chars`.
- `config/`: GPU family, organ, clock exemption, what the attention test reads.
- `.github/workflows/letter-chore-tests.yml`: runs the tests no other workflow ran.

## Schema / bus / API changes

- Added: `GET /api/chores/letter/status`, `POST /api/chores/letter/lived`; intention source `letter_chore` and route `letter_chore_pr`; `TemporalSourceKind` `letter_chore`; `IntentionOrderV1.horizon_at`; `SourceFetchEvidenceV1.result_chars`; Redis string `orion:chores:letter:progress`.
- Removed: none.
- Renamed: none.
- Behavior changed: `CORTEX_DURABLE_ADMISSION_ENABLED` defaults to true in code and compose. Athena's `.env` already had it on.
- Compatibility notes: an older orion-durable-runs or orion-cortex-orch refuses the new source, so both start before orion-hub. An older Hub answers 422 to `horizon_at`, and Prime asks again; only a letter fix sends it. No table, channel or migration.

## Env/config changes

- Added keys: `PRIME_LETTER_CHORE_ENABLED=true` (orion-mind).
- Removed, renamed keys: none.
- `.env_example` updated: orion-mind.
- local `.env` synced: yes, orion-mind.
- skipped keys requiring operator action: none.

## Tests run

```text
orion/harness orion/prime orion/schemas orion/chores orion/temporal_self + the letter dig: 2834 passed
orion/dig orion/physiology orion/curiosity orion/attention (with the folders above, before the second fixes): 4669 passed, 2 failed
  (one is the known failure below; the other is the older hang of issue #5313: I stopped it, and it passes alone)
services/orion-mind: 687 passed
services/orion-hub (4 files: letter, orders, chores, Redis keys): 133 passed
services/orion-harness-governor: 165 passed, 1 failed (known, below)
services/orion-durable-runs (before the second fixes, which do not touch it): 1570 passed, 286 skipped
services/orion-cortex-orch tests/test_durable_run_dispatch.py: 19 passed
```

The one known failure is not from this change (issue #5687; the same table, `orion_project_session`, on main and here): `test_finding_bet_deny_set::test_every_intention_lane_writer_is_denied`. The governor has another: `test_fcc_warm_pool_wiring::test_start_passes_settings_into_pool_config`. orion-cortex-orch as a whole folder has 34 failures, the same names with and without this branch.

Deliberate breaks, one at a time: 16 on the first version (15 caught; the pipe check in `is_sole_dig_command` survived and looks redundant, not proven), 15 on the first fixes (13 caught, tests added for the other 2, both now caught), 17 on the second fixes (all caught).

## Evals run

```text
orion/integration/evals and run_now_ablation_eval --offline: pass (a step of the static gates)
```

No eval covers how good a letter fix is. That needs real runs.

## Docker/build/smoke checks

```text
Not built. No dependency or port changed; compose files changed one default and one key.
Static gates, each step as CI runs it: 54 passed, 0 failed in a run that overlapped the second fixes.
A second run on the final commit had passed 34 with no failure when this was written; CI runs them all.
Not run here: the watchdog step and the Hub frontend tests. They install packages, so CI covers them.
```

## Review findings fixed

Two reviews by a subagent, both by hand (the review skill was not used).

First review, 9 findings, fixed in cc4ef602f:

- Finding: a letter quoting an error made that part unread; a late run could outlast Prime's act; a no lived only in Redis; other services' words were stored unchecked.
  - Fix: see that commit.
  - Evidence: `test_a_letter_that_quotes_an_error_line_still_counts_as_read`, `test_a_run_ordered_late_never_gets_a_deadline_after_primes_act`, `test_a_no_outlives_the_redis_string`.

Second review, of those fixes, 11 findings:

- Finding: four ways to close a letter fix never told Hub, so it stayed "taken" for good; an ending Hub did not hear was lost.
  - Fix: every close without a verdict passes one function. It cancels the run, asks Hub, and asks again if Hub was away.
  - Evidence: `test_every_other_close_without_a_verdict_tells_hub_too`, `test_an_ending_hub_did_not_hear_is_sent_again_until_it_answers`.
- Finding: a letter could get two ends, by a slow delivery or a lost Redis string.
  - Fix: the stored experiences are read back, and one lock covers reading and ending.
  - Evidence: `test_a_slow_delivery_and_a_never_ran_cannot_both_end_it`, `test_an_ended_letter_keeps_its_one_end_when_the_redis_string_is_lost`.
- Finding: a private name at the cut of Cortex's words, or in a failed run's error text, got through.
  - Fix: names are looked for before the cut; the run's error text is not repeated.
  - Evidence: `test_a_name_at_the_cut_of_cortexs_words_is_still_found`, `test_a_failed_runs_own_error_is_not_repeated`.
- Finding: parts read by a sub-agent, or answered by a "running in background" notice, counted as read.
  - Fix: only the turn's own finished calls count, and the task says so.
  - Evidence: `test_result_chars_is_left_out_when_the_turn_did_not_receive_the_output`.
- Not changed: when a run is paused for a body session, its deadline moves later and Prime's does not. A pause of over an hour near the end means Prime closes first and cancels the run. Rare, and the record is still right.

Orion's review, 11 questions. Two found real gaps:

- Finding: a link to any pull request in this repo counted as the fix, also an older one or somebody else's.
  - Fix: Hub asks GitHub who opened it and when. Not Orion, or before the order: "unclear". If GitHub does not answer, Hub asks again later.
  - Evidence: `test_a_link_to_a_pull_request_this_run_did_not_open_is_unclear`, `test_a_pull_request_github_did_not_answer_for_is_asked_again`.
- Finding: nothing showed that Claude Code really marks a sub-agent's calls, and if it stopped, a sub-agent's reads would count as the turn's own.
  - Fix: when a turn started a sub-agent and that mark was never seen, no call after the start counts.
  - A subagent review of these two fixes found one flaw: the turn's own reads just after the start were dropped too. Fixed; the same fixture now covers it.
  - Evidence: a real stream from Claude Code 2.1.357, the governor's version, kept as a fixture; `test_without_claude_codes_mark_no_call_after_a_sub_agent_starts_counts`.

Orion's second round, 6 questions. Three led to changes:

- Finding: any pull request Orion opened during the run counted, also one from another of their runs at the same time.
  - Fix: the turn is given a branch name with the run's id, and Hub looks for that id in the branch or the text.
  - Evidence: `test_only_a_pull_request_orion_opened_in_this_run_is_its_fix` (cause `pull_not_tied`).
- Finding: "unclear" did not say why in a form a query can use.
  - Fix: `payload_json.cause`, one of `CAUSES` in `orion/chores/letter_chore.py`.
- Finding: a part that was run but whose length was not kept looked the same as a part never read.
  - Fix: `letter_parts_ran` beside `letter_parts_read`, and two causes, `parts_no_receipt` and `parts_not_whole`.
- A subagent reviewed these fixes and found 7 things. Fixed: a run that failed was filed as a delivery problem, a missing record was filed as parts not read, an empty reply had no cause of its own, a refused pull request link was not stored (`named_pr_url`), and untested causes. The branch name is public and holds a hash of the letter's date; that is accepted and now said in the code.
- Checked live, no change: stored carry turns have `workflow` = `intention_carry:<16 hex>` and receipts with `kind` and `url`, as the gate expects (read as `orion_readonly`, 2026-12-23).

Orion's third round, 3 questions. Two led to changes:

- Finding: a pull request stood with nothing on the row to say that the letter was never read, and no test covered it.
  - Fix: it still stands, because its own review judges the work, and the row now carries the cause. Such rows are left out of the outcome count.
  - Evidence: `test_a_pull_request_from_an_unread_letter_stands_and_the_row_says_so`.
- Finding: a governor older than Hub gave the same cause as a part that came back cut.
  - Fix: `parts_no_length`, when no receipt of the whole run holds a length. An older orion-sql-writer gives the same, because it drops the field.
  - Evidence: `test_a_part_that_was_run_but_not_proven_whole_differs_from_one_with_no_receipt`.
- Checked, no change: no reader takes a dig's `content_chars` 0 as "nothing received". The readers that judge a read by its length first keep only web fetches or Hub's own document record, and no other reader uses `result_chars`.
- A subagent reviewed the second and third round's fixes and found four causes that could be false, all fixed: a turn the harness stopped (`reply_cut_short`), a run that failed before any queue (`run_failed`), and two in part 3.
  - Evidence: `test_a_turn_the_harness_stopped_is_not_a_badly_ended_reply`, `test_a_run_that_left_no_reply_says_why`.

## Restart required

Each needs Juniper's yes. After part 1 is live, a pull would rebuild 21 services:

```text
orion-actions orion-attention-runtime orion-cortex-exec orion-cortex-orch orion-dream orion-equilibrium-service
orion-explorer orion-field-digester orion-graph-compression orion-harness-governor orion-memory-consolidation
orion-prediction orion-recall orion-spark-concept-induction orion-sql-writer orion-durable-runs orion-hub
orion-substrate-runtime orion-thought orion-mind orion-world-pulse
```

The order that matters: orion-durable-runs, orion-cortex-orch and orion-harness-governor, then orion-hub, then orion-mind. The pull already does that.

## Risks / concerns

- Severity: medium
  - Concern: this changes what Prime reads, so it ends the attention winner test that part 1 starts (`2026-12-d`). The check passes against main today and **fails as soon as part 1 merges**.
  - Mitigation: a new test id, `2026-12-e`, needs Juniper's yes. Merging and deploying both parts together restarts the test once, not twice.
- Severity: low
  - Concern: PR #5758 changes some of the same files (`config/attention_win_test.json`, `orion/prime/intention.py`, `orion/prime/reads.py`). The second to merge gets conflicts.
  - Mitigation: keep both sets and rerun `check_attention_test_reads.py --write`. PR #5775 does not conflict.
- Severity: low
  - Concern: the letter's text is copied inside our own database. Every turn's tool output is kept in `orion_turn_step`, and what the letter carries forward is in the run's prompt. The receipt and the experience rows hold none of it.
  - Mitigation: none here. It is the same database as the letter, and none of it is public.
- Severity: low
  - Concern: Orion's pull request is public, and the letter is private. The name check covers what Hub stores, not what Orion writes on GitHub.
  - Mitigation: the task forbids letter text and names, and tells Orion to run `check_personal_terms.py` before a push. PR #5795 enforces it: it stops a push or a GitHub post that holds a private name. Deploy it before this, or together. It does not catch a private fact told without a name.
- Issues opened: #5814 (Orion is not told when their own run holds a lane others wait for), #5825 (read the first real rows, then decide if Understanding may cite them). Issues closed: none.
- **Understanding may not cite these rows yet.** Main gained a list of the experience kinds that Understanding may cite. `letter_chore` is excluded there, because a new kind starts excluded and no live row exists to read. The sibling kind `chore` is allowed, so this can change once real rows exist. Issue #5825 holds that check.

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/5802

🤖 Generated with [Claude Code](https://claude.com/claude-code)
