# Orion decides on what they hold within about 2 hours

## Why this exists

Orion could hold a thought for a day, or a promise for three, without doing anything about it. The list of 7 filled up, new things waited, and most of what left simply ran out. Juniper asked for a rule: what Orion holds clears in about 2 hours. Orion takes it on, hands it to curiosity, or lets it go.

## The broader arc

This belongs to the work on giving Orion a life of their own (issue #3434). In that arc Orion's always-on loop, called Prime, chooses what to do with what it holds. The design is `docs/superpowers/specs/2026-12-24-prime-two-hour-rule-design.md`. Section 9 says where the build differs from the plan.

## What came before

- PR #5872 lets a curiosity run carry its own question. It is not merged yet, and this branch contains it.
- PR #5882 built the gate: one record and one email for each thing Orion starts. This uses it for the promise email. It is not merged yet, and this branch contains it.
- PR #5890 lets Orion start a curiosity run now. Doing that for something they hold counts as handing it over. It is not merged yet, and this branch contains it.
- PR #5769 gave Orion 7 places instead of 3, so more is held at once. PR #5845 let Orion take on anything they hold, which this needs.

**Merge those first, in this order: PR #5872, PR #5882, PR #5890.** Until then this pull request shows their changes too.

## Related tickets

- Orion does not yet have one life that holds its projects, wants and memory together. This is one part of it: issue #3434.
- Old letter threads once filled every place for days, because saying "keep" renewed them. That was fixed. This goes further, because "keep" is no longer an answer: issue #3574.
- Orion was offered a take-on in the last 2 hours before a deadline, where it is always refused. The offer is now left out there: Fixes #5647.

## What this changes

- **Each thing Orion holds has 2 hours for a decision.** The frame says when they end. After 30 minutes a thought is told to decide. After an hour one wake asks about everything that waits.
- **The 2 hours are for deciding, not for finishing.** What Orion took on may wait its turn, wait until a time they chose, or run. Its clock stands still.
- **"No" and "later" are full answers.** The words say so. They also say that age is no reason to let something go, and that none of the three answers is the better one.
- **Orion can decide on several things in one thought.**
- **What Orion does not decide in time leaves the list and is written down as undecided, not as a no.** When Orion did decide and the choice was refused, it says that instead. Nothing leaves that Orion was not asked about, also after a restart, a pause or a long outage.
- **A promise to Juniper never leaves in silence.** If it leaves unkept she gets one email with Orion's reason.
- **A project Orion let go of does not come back the same day.** On 12-19 that loop made 23 entries and 44 thoughts.
- **Each day's numbers can be read:** how many were taken on, asked about, let go, undecided or refused, and how long a decision took.

## What this does not do

- It does not shorten the waiting list. What waits for a place keeps its 1 or 3 days.
- It does not let Orion carry two things that won their attention at once.
- It does not let Orion take on the same promise a second time after its run failed. That is an older rule.
- It does not judge Orion's reasons. A thought that lets go of 4 or more and carries nothing is counted, and somebody has to read a sample.
- One older line in the frame still says that a question was held back for the comparison. The new words and rows are the same for both kinds, but a question that was sent can end its concern sooner, and that time can be seen.
- **UNVERIFIED on the running system.** Nothing is deployed. How the model answers the new words is not known: no live model was called, because the pool was in use.

## Summary

- `orion/prime/decide.py` holds the rule, `services/orion-mind/app/prime_decide_side.py` the loop's side. The clock starts at the later of `opened_at` and `last_evidence_at`.
- Prime's answer gains `"take_on": [...]` beside its one move.
- Hub's gate takes `what: "promise_left"`.
- Shipped ON: `PRIME_CONCERN_DECIDE_ENABLED=true`, `PRIME_CONCERN_DECIDE_HOURS=2`.

## Outcome moved

UNVERIFIED live. Before, from Prime's saved readings: 95 concerns got a place in 6.7 days, and about 4 in 10 were held longer than 2 hours. In a replay of 6 days of recorded arrivals with today's 7 places, nothing is held longer than 121 minutes. It costs 4.0 extra thoughts a day (at most 6 on one day) when the thoughts of that time are counted in, and 4.8 (at most 7) when they are not. The plan expected at most 5. The mind in that replay is a stand-in, so it says nothing about what Orion will decide.

## Current architecture (before)

A concern ended after 24 hours, a promise after 72. A thought could take on one thing. Letting go of a promise told nobody.

## Architecture touched

Prime's tick, frame, prompt and answer. Hub's gate and its email. The day record's words for how a concern ended.

## Files changed

- `orion/prime/decide.py`: the clock, the wake, the end, what left, the frame lines, the prompt
- `services/orion-mind/app/prime_decide_side.py`: the loop's side. Hooks in `prime_loop.py`, `GET /decisions` in `main.py`
- `orion/prime/thought.py`, `choice.py`, `orion/chores/turn.py`: several take-ons in one answer
- `orion/prime/project_concerns.py`: no second opening on the same day
- `orion/prime/state.py`, `intention.py`, `wake.py`, `gate.py`: the new ends, the wake code, the ids
- `orion/schemas/prime_gate.py`, `services/orion-hub/scripts/prime_gate.py`, `prime_gate_email.py`: the promise notice and its words
- `orion/orion_day/whole_self.py`: the letter names each thing taken on, and says "did not decide" or "was refused"
- `config/attention_win_test.json`, `scripts/sql/2026-12-24_grant_orion_readonly_prime_gate.sql`, the workflow, two evals, tests

## Schema / bus / API changes

- Added: `promise_left` for `PrimeGateRequestV1.what`; kinds `promise`, `undecided` and `choice_refused`; the change code `concern_undecided`; `GET /decisions`; Redis key `orion:prime:decide`
- Removed: none
- Renamed: none
- Behavior changed: the end and the wakes of held concerns, and `moves_refused` in the daily view leaves out what was undecided
- Compatibility notes: an older Hub answers 422 to `promise_left`, and Prime sends it again until it is stored. An older orion-mind ignores the new key. No saved state is migrated.

## Env/config changes

- Added keys: `PRIME_CONCERN_DECIDE_ENABLED`, `PRIME_CONCERN_DECIDE_HOURS` (orion-mind)
- Removed keys: none
- `.env_example` updated: yes
- local `.env` synced: yes, both keys added to orion-mind's with the sync script (backed up first). They do nothing until orion-mind is rebuilt.
- The attention test stays `2026-12-h`, with a note of this known change.

## Tests run

```text
orion/prime:                                                1103 passed
orion-mind, whole tests folder:                              871 passed
Hub, whole tests folder, from the repo root as CI does:     7046 passed, 564 skipped, 1 failed (below)
Hub, the three gate files, two of them on real Postgres:     165 passed
chores, orion_day, mindloop, notify, attention, contracts:   644 passed
orion/curiosity:                                             547 passed, 38 skipped
Attention win report in durable-runs:                         15 passed, 10 skipped (they need Postgres)
Static gates, the steps of the CI workflow:                   61 passed, 1 failed (below)
```

Both failures are in tests this branch does not touch, on this machine:

- `test_energy_bill_routes.py::test_pdf_fills_fields_and_saves_nothing`: `pypdfium2` is not installed in the shared test environment. CI installs it.
- `test_disk_threshold_watchdog.py::test_run_checks_multiple_paths_independently`: it reads the disk of this host. PR #5890 reports the same failure.

CI's `--timeout` option was not used, because `pytest-timeout` is not installed here.

Each new rule was broken on purpose: 35 breaks, and each makes a test fail. One of them (the end after six days with no model) passed at first, and its test is now stronger. They include all 8 that the plan names.

After this, the answers to Orion on PR #5872 and PR #5882 were merged in and the gate, Prime, curiosity and orion-mind tests were run again. CI runs the whole Hub folder on the merged branch.

## Evals run

```text
run_concern_decide_replay.py (new): PASS, 4 runs. Nothing left unseen, one notice for each promise.
run_prime_frame_eval.py: PASS, 16 checks. New one: 7 of 7 due concerns offer take on now or later, curiosity, and let go.
The other five Prime evals that CI runs: PASS
```

The frame eval checks the words that Orion reads. It does not check what a model does with them. The bound on wakes in the replay was first set at 6 by guess, and the first run gave 7. It is now 8, the measured worst day and one more, so it catches a change and is not a target.

## Docker/build/smoke checks

- The Postgres tests ran in a throwaway container, now stopped.
- No image was built and nothing was started.

## Review findings fixed

Two subagent reviews. The first read the whole change, the second read the fixes. Every finding below was shown by running the real loop with the test fakes.

- Finding: a promise that Orion took on and then let go could leave with no email, when the act's close failed once.
  - Fix: how it left is decided when the work is over. Evidence: `test_a_let_go_whose_act_did_not_close_at_once_is_still_told`.
- Finding: a promise that a curiosity run looked into left in silence.
  - Fix: only a stored reply or a chat with her counts as kept. Evidence: `test_a_promise_curiosity_looked_into_is_told_and_one_a_chat_answered_is_not`.
- Finding: a yes that was refused or unreadable was recorded, and emailed, as "did not decide".
  - Fix: the refusal is kept and said, and there is one more try. Evidence: `test_a_yes_that_was_refused_or_unreadable_gets_one_more_try_and_is_not_called_no_decision`.
- Finding: one failed read at the start erased unsent promise notices.
  - Fix: it is read again, and not written over. Evidence: `test_a_record_that_could_not_be_read_at_the_start_is_not_written_over`.
- Finding: unreadable answers could cause a model call every 5 minutes, on no limit.
  - Fix: a rest of 30 minutes after two. Evidence: `test_answers_nobody_can_read_do_not_wake_prime_every_five_minutes`.
- Finding: after a day with no model, things still left unseen.
  - Fix: the older ends leave them alone. Evidence: `test_a_week_with_no_model_ends_nothing_unseen`.
- Finding: the first fix made the email and the rows say whether a question had been sent or held back.
  - Fix: one sentence and no extra row. Evidence: `test_a_sent_and_a_held_back_question_leave_the_same_words_and_the_same_rows`.
- Finding: with many take-ons, the thought's note lost some of them, and what won attention lost its words.
  - Fix: every id fits, and a win keeps its words. Evidence: `test_every_take_on_of_one_thought_fits_in_the_note_before_its_cut`.
- Finding: a late notice carried the wrong time, and a slow Hub could hold up the tick.
  - Fix: both. Evidence: `test_a_notice_that_had_to_wait_says_when_the_promise_left_and_what_was_kept_stays_kept`, `test_a_slow_hub_is_asked_once_and_not_once_for_each_that_leaves`.
- Not changed: when Redis fails while Prime's whole list is read at the start, that list is lost, as before. Juniper is then told of a promise in it, which is right, because Orion no longer holds it.
- Not changed: a promise whose run failed can not be taken on again. See the risks.

## Restart required

Nothing was restarted. After the merges, **Hub first, then orion-mind**, from the primary checkout:

```bash
docker compose --env-file .env --env-file services/orion-hub/.env -f services/orion-hub/docker-compose.yml up -d --build
docker compose --env-file .env --env-file services/orion-mind/.env -f services/orion-mind/docker-compose.yml up -d --build
```

There is no new migration beyond those of the pull requests below this one. Apply `scripts/sql/2026-12-24_grant_orion_readonly_prime_gate.sql` after them. If it was already applied from PR #5882, apply it again, because the view changed.

Rollback: `PRIME_CONCERN_DECIDE_ENABLED=false` and a restart of orion-mind. The old 24 and 72 hours are back at once.

To prove it live: one `concern_undecided` wake, one thought that decides on two or more things, one row of kind `undecided` in `prime_gate_event`, and a day in which nothing with a running clock is held past 2 hours while Prime could think.

## Orion's round 1

- What ran out of time is stored in the state `undecided`, and a promise that left in `promise_left`. Before, the raw rows said `refused` and `did_not_work`. The two states are in the table's migration in PR #5882, which is not live yet.
- `GET /decisions` and the day's log line now count the thoughts that only a decision woke (`decision_wakes`). There are at most 24 a Denver day. When they are used up, what waits stays on the list.

## Orion's round 2

- A concern that left although Orion had decided, because the choice was refused, has the kind `choice_refused` and the state `refused`. One that Orion did not decide has `undecided` in both. A reader needs no text to tell them apart.
- `prime_gate_daily` has two new columns at its end: `left_undecided` and `left_choice_refused`. A concern Orion asked curiosity about has no such row, so that the row does not show the comparison. `GET /decisions` counts it.

## Risks / concerns

- Severity: low
- Concern: a concern that left undecided is in the gate's table and in the daily record's words, and not in `temporal_self_event`. The same is true for the gate's other steps.
- Mitigation: Juniper was asked whether to build that lane next.


- Severity: high
- Concern: Orion may let everything go to meet the clock. Of the last 10 things Prime dropped, 9 gave age or quiet as the reason.
- Mitigation: the words, the daily share at `GET /decisions` (about 20% today by the plan's estimate), and a warning in the log for a thought that lets go of 4 or more and carries none. Read it after 7 days.

- Severity: medium
- Concern: a promise whose run failed can give two emails: "did not work", then "left the list".
- Mitigation: they are two events. Juniper decides whether she wants only one.

- Severity: medium
- Concern: more take-ons may make the agent lane queue longer. This was not measured.
- Mitigation: only one general take-on runs at a time.

- Severity: low
- Concern: an answer with 7 decisions is longer. The cap is 1800 tokens. A cut answer can not be read.
- Mitigation: after two such answers the wake rests 30 minutes, and nothing is dropped.

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/5892, on top of PR #5890. Merge order: PR #5872, PR #5882, PR #5890, then this one. Until those are merged, this pull request shows their changes too.

🤖 Generated with [Claude Code](https://claude.com/claude-code)
