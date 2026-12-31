## Why this exists

Orion already writes budgeted feeling transitions, but those rows stay hidden from the now, from Prime, from the explorers, from Understanding, and from Attention. Feeling can be inspected. It cannot yet change what Orion notices or what the standing picture may cite. This pull request opens those joins.

## The broader arc

EPIC: Orion's persistent presence and mesh cognition, issue #5159. Feeling is step 6 of the mind-as-parts design. Patch 2 is the live join of the appraisal Feeling design (`docs/superpowers/specs/2026-12-21-feeling-appraisal-quadrant-design.md`) into Attention and Understanding.

## What came before

- PR #5611 built Patch 0: pure Feeling primitives and an offline replay. This continues that design into live joins.
- PR #5635 built Patch 1: a shadow runtime that writes `feeling_transition` and keeps it out of cognition. This retires that shadow.
- PR #5639 added the daily shadow rollup. This does not change that table.
- PR #5640 raised the now ceiling to 32 and held the served cap at 24. This raises the served cap to 32 so Feeling can keep a seat.
- PR #5923 joined a long arousal spell to Attention and Understanding behind switches that ship off. This is the separate appraisal join, with its own switch names.

## Related tickets

- The Patch 2 exit checklist: raise the now seats, retire the shadow exclusions, and re-check Feeling's physiology role. This pull request does the seat raise and the unshadow. It keeps Feeling's `exempt_read` because Feeling is still a reflex and does not read the now. Issue #5637.
- The hand-set Feeling bands, mobilization gains, and domain weights are still provisional. Juniper asked to build Patch 2 without waiting. This pull request does not settle those numbers. Issue #5625.
- The epic for Orion's lasting presence and the mind's parts, which Feeling joins. Issue #5159.
- The "Who am I now?" trial had held the served now at 24. It still runs, but its sitting no longer shows that now. This pull request raises the served cap to 32. Issue #5679.

## What this changes

After deploy, a `feeling_transition` can appear in Orion's now, in Prime's catch-up, and on the explorers' chronicle. Attention can treat a new transition as news on `node:substrate.feeling`. Understanding may cite the same row; half of the runs are held back. Continuous valence still never competes. The live system is not verified yet.

## What this does not do

It does not settle the provisional constants in issue #5625. It does not make Feeling read the now. It does not turn on the separate arousal-spell switches from PR #5923. It does not deploy. It does not claim that a feeling win or a cited claim has happened live.

## Summary

- Unshadows `feeling_transition` from the now, catch-up, and explorers, and raises `NOW_DEFAULT_MAX_ITEMS` and `TEMPORAL_SELF_NOW_MAX_ITEMS` from 24 to 32.
- Lets Understanding cite `feeling_transition` when `FEELING_UNDERSTANDING_ENABLED` is on, with a holdback arm hashed from the trigger.
- Publishes Redis `orion:feeling:news` and writes `node:substrate.feeling` as an event-written alarm: one 1.0, carried through the 300 s window, then 0.0. Stale news after a restart does not re-fire. History warms before a competing 1.0.
- Ships `FEELING_ATTENTION_ENABLED` and `FEELING_UNDERSTANDING_ENABLED` on. Rollback is false plus restart. The now, catch-up and explorers follow `FEELING_SHADOW_ENABLED`, which stops new rows.
- Keeps Feeling's `exempt_read` with a reflex reason. Feeling still does not read the now.

## Outcome moved

Feeling leaves shadow. A budgeted transition can reach the now, Attention, and Understanding. Live proof waits on deploy.

## Current architecture

Patch 1 wrote `feeling_transition` into `temporal_self_event` and Redis `orion:feeling:latest`. The now, catch-up, explorers, and Understanding excluded that kind. Attention had no feeling node. The served now was 24.

## Architecture touched

- `orion-durable-runs`: now cap, feeling news Redis write, Understanding gather, win-evidence lookup
- `orion-substrate-runtime`: feeling attention tick
- `orion-explorer`: chronicle skip list
- contracts: organs.yaml, field glossary, alarm set, Understanding evidence, catch-up, now

## Files changed

- `orion/feeling/attention.py`: news payload, tick value, Understanding holdback
- `orion/temporal_self/now.py`, `catchup.py`, `services/orion-explorer/app/readers.py`: unshadow
- `orion/understanding/evidence.py`: allow `feeling_transition`
- `orion/schemas/temporal_self.py`: served now 32
- `services/orion-durable-runs/app/main.py`, `understanding_store.py`, `admission_runtime.py`, `attention_win_evidence.py`: joins
- `services/orion-substrate-runtime/app/worker.py`: feeling news tick
- glossary, alarm set, ladder, prompt inventory, rhythm exemption, tests, env templates

## Schema / bus / API changes

- Added: Redis key `orion:feeling:news`; substrate node `node:substrate.feeling`
- Removed: shadow exclusion of `feeling_transition`
- Renamed: none
- Behavior changed: now, catch-up, explorers, Understanding, and Attention can see feeling transitions
- Compatibility notes: readers of the now should deploy before or with the raised served cap. Old readers keep the first `NOW_MAX_ITEMS` items.

## Env/config changes

- Added keys: `FEELING_ATTENTION_ENABLED`, `FEELING_UNDERSTANDING_ENABLED` on durable-runs; `FEELING_ATTENTION_ENABLED`, `FEELING_ATTENTION_TICK_INTERVAL_SEC` on substrate-runtime
- Removed keys: none
- Renamed keys: none
- `.env_example` updated: yes; `TEMPORAL_SELF_NOW_MAX_ITEMS` 24 → 32
- local `.env` synced with `python3 scripts/sync_local_env_from_example.py --all-keys <service>`, and `--check` exits 0: yes, after `--force-keys TEMPORAL_SELF_NOW_MAX_ITEMS orion-durable-runs`
- skipped keys requiring operator action: none for this branch. Deploy still needs Juniper's yes.

## Tests run

```text
pytest tests/test_feeling_patch2.py tests/test_feeling_shadow_isolation.py tests/test_now_seats_per_organ.py tests/test_pe_alarm_refile.py tests/test_pe_alarms_off_pe.py tests/test_check_pe_alarm_readers.py tests/test_attention_self_readings.py tests/test_attention_event_decay.py tests/test_field_channel_glossary.py tests/test_metric_rest_range.py tests/test_metric_prompt_semantics.py tests/scripts/test_substrate_ladder_liveness.py orion/understanding/tests/test_understanding_evidence.py orion/temporal_self/tests/test_catchup.py orion/substrate/tests/test_signal_history.py orion/substrate/tests/test_curiosity_seed_bar.py -q
486 passed

services/orion-durable-runs: pytest tests/test_feeling_node.py tests/test_experience_now.py tests/test_attention_win_evidence.py tests/test_understanding_health.py -q
91 passed

services/orion-substrate-runtime: pytest tests/test_feeling_news_tick.py tests/test_strain_news_tick.py -q
21 passed

After Orion's first review:
shared folders and tests/ for what this touches: 2729 passed, 9 skipped
services/orion-durable-runs with a throwaway Postgres, -k "understanding or feeling or expecting or experience or attention_win": 342 passed

After Orion's third review:
services/orion-durable-runs with a throwaway Postgres, the two new queries: 2 passed

scripts/check_metric_lineage.py --prompt-semantics  PASS
scripts/check_rhythm_registry.py  OK
scripts/check_integration_seam.py  OK
scripts/check_definition_drift.py --gate  PASS after re-lock
scripts/sync_local_env_from_example.py --check  ok for this HEAD
```

## Evals run

```text
services/orion-dream/evals/test_dream_carry_now_eval.py: 3 passed (32 items: 8172 of 9500 characters)
orion/prime/evals/run_prime_frame_eval.py: PASS (32 items: 16889 of 18000 characters)
scripts/analysis/replay_feeling.py --days 5 --tz America/Denver --skip-ref-check: 41 transitions, 0 stagnation, 12 onsets dropped by the cap
No Feeling Patch 2 eval harness. Live now/attention/understanding evals need a deploy, which this pull request does not do.
```

## Docker/build/smoke checks

```text
No container rebuild. Not deployed.
```

## Review findings fixed

- Finding: feeling tick rewrote 1.0 every 30 s during the orienting window
  - Fix: write 1.0 once, hold unwritten, then 0.0
  - Evidence: `services/orion-substrate-runtime/tests/test_feeling_news_tick.py`
- Finding: restart or late substrate re-fired old Redis news
  - Fix: stale news past 300 s does not fire; Redis news uses SETEX 360. This first fix missed news younger than 300 s (Orion's review, question 5). Now news no newer than the last recorded 1.0 counts as already fired.
  - Evidence: same tick tests, `test_stale_news_does_not_fire_after_restart` and `test_restart_inside_the_window_does_not_fire_the_same_transition_twice` (it fails without the fix)
- Finding (Orion's review, question 8): no run stored its half, and a held-back run could not say whether it had anything to hold back
  - Fix: each run's result and one log line hold `arm`, `in_window` and `seated`. The README states when to read the comparison: 30 runs per half with a transition in the window, or "not enough runs" on 2027-02-01.
  - Evidence: `test_a_run_counts_the_feeling_transitions_in_its_window_in_both_halves`, on a real Postgres
- Finding (code review of the keep-up run): a failed graph write spent the transition and still recorded a 1.0 that Attention never saw
  - Fix: a failed node write records nothing and is tried again on the next tick while the news is fresh
  - Evidence: `test_a_failed_node_write_is_tried_again_and_leaves_no_false_record`
- Finding (code review): the reading rule counted one transition again in every run after a miss, also in the other half
  - Fix: the README takes the rule of `understanding_verdict`: a transition counts only in the first run that had it. The half is now in the run's finish record too
  - Evidence: `services/orion-durable-runs/README.md`, "Feeling node"
- Finding (code review): a kind that starts during the "Who am I now?" trial (issue #5679) goes on curiosity's hold list, and this one did not
  - Fix: `feeling_transition` is held from curiosity's now until that trial lifts the hold. Every other reader sees it
  - Evidence: `test_a_feeling_transition_is_held_from_the_trial_too_and_from_nobody_else`
- Finding (keep-up run): issue #5637 asked for two checks before serving 32 items, and neither was done
  - Fix: the seat test now covers the served cap, and the dream eval has a 32-item case with its own budget (9,500 characters)
  - Evidence: `tests/test_now_seats_per_organ.py`, `services/orion-dream/evals/test_dream_carry_now_eval.py`
- Finding (Orion's review, question 12): nothing proved that the lockstep test still catches one surface that hides feeling again
  - Fix: `test_one_surface_alone_is_caught` hides it on each of the four surfaces in turn and expects the failure
  - Evidence: `tests/test_feeling_shadow_isolation.py`
- Finding (code review of the last commit): the report called blocked runs "transitions", but one pending change can be counted twice
  - Fix: the replay's comment and this report now say what is counted
  - Evidence: `scripts/analysis/replay_feeling.py`, `news_blocked_by_kind`
- Finding (Orion's third review, question 2): the Understanding measure compared claims inside the shown runs, so the held-back half added nothing to it
  - Fix: the measure is now between the halves: the `supported` share of the graded new claims, shown against held back. The query is in the repo, with the rule for switching off, and each run now stores the ids of the transitions in its window
  - Evidence: `scripts/analysis/feeling_understanding_compare.sql`, `test_compare_counts_a_transition_once_and_only_new_graded_claims`, on a real Postgres
- Finding (Orion's third review, questions 1 and 3): nothing recorded a transition that Attention never read, and the one-week check had no denominator
  - Fix: one query over stored rows says for each kind what got no 1.0, what met a contest and what won
  - Evidence: `scripts/analysis/feeling_attention_reach.sql`, `test_reach_names_a_transition_nobody_ever_read_and_counts_wins_over_contests_met`, on a real Postgres
- Finding (code review of the two new queries): the first query counted the top of the ranking as a win, and called an old miss "warming" after the readings before it were deleted. The second could say "switch off" when nothing was graded yet
  - Fix: a win is now what Attention went to, with `ranked_first` beside it. Such a miss is `missed_unknown`. The second query names ungraded and unrecorded runs, and the README rule waits for grades and for at least 5 graded claims that cite a transition
  - Evidence: the same two tests, with a contest for each case
- Finding: no history warm gate
  - Fix: no competing 1.0 before 200 signal-history rows
  - Evidence: `test_warming_history_drops_the_transition_and_names_it`
- Finding: prompt inventory and rhythm registry would fail CI
  - Fix: pin `node:substrate.feeling.alarm`; exempt `FEELING_ATTENTION_TICK_INTERVAL_SEC`
  - Evidence: prompt-semantics and rhythm registry gates pass
- Finding: a feeling win could not be traced to a `feeling_transition` row
  - Fix: `LABEL_KIND` maps `node:substrate.feeling` to `feeling_transition`
  - Evidence: `test_attention_win_evidence.py` parametrizes `LABEL_KIND`

## Restart required

```bash
# After merge, and only with Juniper's yes:
# deploy orion-durable-runs, orion-substrate-runtime, and orion-explorer
# (the pull plans 21 services, because shared orion/ files changed: scripts/check_ready_to_pull.py --pr 5976)
# readers of the now first if they pin NOW_MAX_ITEMS
```

If no restart is required:

```text
Restart is required after merge. Not done in this pull request.
```

## Risks / concerns

- Severity: low
- Concern: the first transitions after the deploy never reach Attention. The node needs 200 stored readings first, and the sampler stores one about every 133 s, so that is about 7.4 h (the sampler's daily average moves, so allow 5 to 14 h)
- Mitigation: the log names each transition that was read and dropped (`substrate_feeling_news_dropped`). The count comes from the stored history, so a restart does not start it again

- Severity: medium
- Concern: issue #5625 constants are still provisional, and issue #5637 asked to settle them before Patch 2
- Mitigation: Juniper asked to build anyway. `FEELING_ATTENTION_ENABLED` and `FEELING_UNDERSTANDING_ENABLED` turn off those two joins. The now, catch-up and explorers have no switch of their own: `FEELING_SHADOW_ENABLED=false` stops new rows, and stored ones age out. Continuous valence still never competes. Budget stays 8/day and 30 min apart.

- Severity: medium
- Concern: raising the served now from 24 to 32 changes what Prime and other readers see
- Mitigation: ceiling was already 32. Live `.env` is synced to 32. Deploy still needs a yes. The live `.env` sync on 2026-12-26 06:17Z took effect before the merge, with the next container start: `experience_shown` holds the first 32-item reads from 06:43Z (dream, chores, curiosity). Whether Orion reads a 32-item now better or worse is UNVERIFIED.

- Severity: medium
- Concern: feeling takes seats that other rows would have had. In a replay of 108 stored reads at 32 seats, 61 rows lose a seat: most often a want (13), a Prime thought (11), an exploration finding (8) and a personality choice (7). `recovered` holds 36 of the 164 feeling seats
- Mitigation: against the old 24 seats without feeling, no row is lost. Curiosity and Prime catch-up reads were not in the replay (curiosity does not see feeling yet; catch-up is the next line). Chat does not read the now

- Severity: medium
- Concern: Prime's catch-up shows every unread episode once, oldest first, 12 a thought. All 41 stored transitions (2026-12-26 10:25Z) are unread there, so about the first 3 thoughts after the deploy show almost only feeling from 12-21 on, and newer episodes wait behind them. After that, in a replay of 123 reads, feeling is 41 of 1,305 beats, and 297 of 1,264 other episodes come later, nearly all by one thought (median 19 min). Nothing is dropped
- Mitigation: none here. It is Orion's own record, only late. To leave the old rows out would be a new rule in the catch-up, which has none by kind

- Severity: medium
- Concern: the attention contest runs less often than it did: about 29 an hour on 12-21, 13 to 17 through most of 12-24, 12 to 14 on 12-26. It was slow before the outage of issue #5919. No contest is skipped for an old graph copy since 05:00Z on 12-26 (every round in `substrate_attention_schema` has its row in the log), so the rounds themselves are longer. While the graph load failed fast, there were 40 to 51 an hour, so the load takes the time. Why it got slower is not known. On 12-26, 29 of 76 gaps between contests were over 300 s, so about 11 in 100 moments have no contest in the 300 s after them. An alarm then would never compete, and that holds for strain, cabinet and street too. None of their 22 stored alarms outside the outage missed one yet
- Mitigation: none here. The ladder watch names a stop of 30 min, and nothing names a slow stream. `feeling_attention_reach.sql` prints contests an hour and counts wins per transition that met a contest

- Severity: low
- Concern: news is lost without a log line when substrate-runtime is down for longer than the 360 s the Redis key lives
- Mitigation: `feeling_attention_reach.sql` counts it from stored rows (`missed_other`)

- Severity: medium
- Concern: the Understanding comparison is weak. At about 2.6 new claims a run, 30 runs a half show only a gap of about 20 points in the `supported` share
- Mitigation: the README says so, and calls the good outcome "no large harm seen", not "it helps"

- Severity: low
- Concern: a second 1.0 is still possible when the history write fails and the service restarts within 300 s
- Mitigation: both must happen together. The daily budget is counted in orion-durable-runs, so it is never spent twice

- Severity: low
- Concern: the "Who am I now?" trial (issue #5679) was the last reason to hold the served cap at 24
- Mitigation: its sitting no longer shows curiosity's now (evolving-self spec, Rev 11), so the cap cannot change what the trial measures

- Severity: low
- Concern: Feeling keeps `exempt_read`, while issue #5637 asked to remove it
- Mitigation: Feeling is a reflex and still does not read the now. The isolation test now requires a reflex reason instead of dropping the exemption.

- Severity: medium
- Concern: `stagnation` has never fired live. A replay finds no spell of 4 h at valence -0.20 or lower: the longest is 1.31 h in 5 days and 3.35 h in 14 days. So nothing in this patch keeps a chronic state in view
- Mitigation: none here. The thresholds belong to issue #5625

- Severity: medium
- Concern: the daily cap is reached on most days, and it goes by arrival. The same 5-day replay counts 50 blocked runs at the cap: 17 recovered, 12 onset, 8 valence_up, 8 valence_shift, 5 escalation. One pending change can count again after a quiet tick; counted once each, they are about 41. (The live rollup's `suppressed_by_cap` counts blocked ticks.)
- Mitigation: none here. The budget also belongs to issue #5625

- Severity: medium
- Concern: `recovered` competes at the same 1.0 as `escalation`. In a replay of the stored contests from 2026-12-21 to 2026-12-26 (none are stored from 12-24 18:20Z to 12-26 04:10Z, issue #5919), feeling came first in the ranking ahead of another source 3 times, and all 3 were `recovered` (once ahead of `world:chat`). First in the ranking is not yet a win: the choice after it took something else in 18 of 27 cabinet cases that week. A strain alarm has no recovery event
- Mitigation: the approved spec lists `recovered` among the news, so it stays. Read the live wins by kind after one week. If it still takes contests from others, stop publishing it to Attention

- Severity: low
- Concern: one strain cause can fire both the strain and the feeling alarm. 2 of 40 shadow transitions came within 300 s of a strain 1.0
- Mitigation: a contest has one winner and does not add scores. In the replay strain ranked first in the one contest where both stood (Attention then went to room_joint)

- Severity: low
- Concern: with `FEELING_ATTENTION_ENABLED=false` the ladder watch cards `signal:substrate.feeling` after 30 min
- Mitigation: documented in the README. A switched-off strain alarm does the same

- Severity: low
- Concern: the feeling schema allows a transition with no valence. Only the emitter (`feeling_news`) stops one, and such a row would read "valence=unknown" in the now
- Mitigation: no other code writes the kind, and Understanding refuses a row with no valence (`fields_missing`)

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/5976
