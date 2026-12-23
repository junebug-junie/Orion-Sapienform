# fix(tests): the tests that failed on main pass, and CI runs them

## Why this exists

Some tests failed on main for weeks and nobody was told, because no automatic check ran them. A few others passed or failed depending on the time of day or how busy the machine was, and blocked pull requests that had nothing to do with them. A test nobody runs hides the next real break: one of these had been pointing at a real bug since Orion's project sessions got their own table.

## The broader arc

No broader arc found. I searched `docs/superpowers/specs/` and the issue list. This is one group from the bug list Juniper approved working through by area.

## What came before

- PR #5690 found that the metric tests were red and that no job ran them.
- PR #5507 restored the signal gateway; Orion's review of it asked for the same metric test to be repaired.
- PR #4541 froze the clock in the stuck-worker test; this removes the last timing race in that test's setup.

## Related tickets

Fixed here:

- The metric lineage tests fail on main and no job runs them. Fixes #5697
- The same two failures, filed earlier. Fixes #4759
- Orion could be graded on a bet about their own project sessions. Fixes #5687
- Attention tests did not know about the room arrival alarm. Fixes #5169
- The "old attention ranking is unchanged" test failed. Fixes #3990
- A cortex-exec test read a trace message the wrong way. Fixes #4933
- A chat prompt test left out a value the real caller always sends. Fixes #4667
- Three topic foundry tests failed and CI never ran that folder. Fixes #4762
- Two recall tests failed after vector search was removed. Fixes #3713
- The same two recall tests, plus one that was already green and now runs in CI. Fixes #3569
- A memory test failed in the first two hours after midnight in Denver. Fixes #5423
- The stuck-worker test failed on slow machines. Most of the fix was already on main (commit fc229d68b); this branch removes the last race, and the test then passed 50 of 50 runs. Fixes #4728
- The same test, filed earlier. Fixes #4198

Partly done, stays open:

- issue #5510: the count and the CI job are done. Removing the 15 entries of the retired spark introspector is not.

Already fixed on main before this branch (evidence under Tests run):

- issue #5592: the database role file is back in step with its generator.
- issue #3476: both felt-state tests pass. This branch adds the one CI did not run.
- issue #5304 and issue #5280: the gateway wait test now starts its timer when the gateway asks.
- issue #4742: the hung-refresh test no longer times out its own setup.

## What this changes

A finding bet that reads `orion_project_session` is now refused, so Orion's bets cannot be graded on rows their own project lane writes. Everything else affects only tests and CI: these files now fail a pull request when they break.

## What this does not do

- It does not retire `spark_introspector`. That touches the live signal gateway's adapter, its layer map and the metric lock, about seven more files.
- It does not make the whole cortex-exec folder runnable in one go (issue #3621). That was not the cause of any ticket here.
- It changes no live service by itself. The bet rule takes effect after the two rebuilds below.

## Summary

- `orion_project_session` joins the tables a finding bet may not read.
- Recall's first pipeline is deleted. It could not be imported since 2026-07-07 and nothing called it.
- Stale expectations are corrected, each with the commit that made it stale.
- The memory test picks the time zone where it is noon, so no run straddles midnight.
- The metric test scans the repo once, not four times: 345 s before; now 73 s together with five other files.
- Every file that was red now runs in an existing CI job.

## Outcome moved

14 tests that failed on main at 58dda780e now pass, and all of their files are gated.

## Current architecture

Workflows name test files one by one, so a file nobody names never runs.

## Architecture touched

Tests, four workflows, one constant in `orion/curiosity`, and unreachable code in orion-recall.

## Files changed

- `orion/curiosity/finding_bet.py`: the deny list gains `orion_project_session`.
- `services/orion-recall/app/collectors.py`, `app/pipeline.py`: deleted. The `app/collectors/` package hid the first, so the second raised ImportError.
- `services/orion-recall/app/service.py`: keeps `chassis_cfg`, the only part `main.py` uses. The rest named an import that did not exist.
- `services/orion-recall/tests/test_recall_policy_harness.py`, `test_recall_vector_amputation.py`: vector is reported as removed; the import test covers `app.service`.
- `tests/test_metric_lineage.py`: floor 150 (208 today; 42 entries were retired on purpose), the attention contest named as the second reader, one shared scan.
- `orion/substrate/tests/test_signal_history.py`, `tests/test_attention_event_decay.py`: room arrival added.
- `tests/test_attention_world_first_parity.py` and its `golden.json`: the two retired body nodes are put back for the ranking comparison, and the field half of the golden is untouched. Three values changed in the broadcast half (the camera node is now called scene_change). One new test pins the real, empty membership.
- `services/orion-cortex-exec/tests/test_cognition_trace_verb_runtime.py`, `test_chat_general_stance_plumbing.py`: fixtures match the real call.
- `services/orion-topic-foundry/tests/test_drift_bands.py`, `test_chat_corpus_builder_stages.py`: fixtures match the real rows.
- `services/orion-memory-consolidation/tests/test_missed_turns_pg.py`: always noon, except one new test that keeps the America/Denver zone and checks that its midnight splits an episode.
- `services/orion-durable-runs/tests/test_physiology_market_replay_off_loop.py`: the 0.2 s limit starts after the healthy first read.
- `.github/workflows/orion-static-gates.yml`: six repo-wide files. No path filter, because any file can break them.
- `.github/workflows/self-state-reader-tests.yml`: two cortex-exec files and the lived-answers file.
- `.github/workflows/lived-memory-recall-tests.yml`: the two recall files.
- `.github/workflows/orion-gpu-pool-tests.yml`: topic foundry's whole folder, in its own venv, in place of two files.

## Schema / bus / API changes

- Added, removed, renamed: none.
- Behavior changed: a finding bet whose SQL reads `orion_project_session` is void (`self_graded`).
- Compatibility notes: none.

## Env/config changes

None.

## Tests run

Before, on 58dda780e:

```text
tests/test_metric_lineage.py                                  2 failed, 34 passed in 345.33s
orion/curiosity/tests/test_finding_bet_deny_set.py            1 failed, 3 passed
signal_history + world_first_parity + event_decay             4 failed, 26 passed
cortex-exec test_cognition_trace_verb_runtime.py              1 failed
cortex-exec test_chat_general_stance_plumbing.py              1 failed, 14 passed
orion-recall policy_harness + vector_amputation               2 failed, 6 passed
orion-topic-foundry tests (service image)                     3 failed, 216 passed
memory test_missed_turns_pg.py, midnight 1.5-2 h ago          3 failed, 11 passed (lines 125, 136, 210, as CI saw)
memory test_missed_turns_pg.py, midnight 0.5-1 h ago          1 failed, 13 passed (line 184, as CI saw)
stuck-worker test with a 0.15 s database read                 1 failed
```

After:

```text
static-gates step, its six files (only that job's packages)   90 passed in 72.82s
orion-topic-foundry tests (CI step as written)                219 passed
orion-recall tests, whole folder                              791 passed, 14 skipped
memory test_missed_turns_pg.py (Postgres 16)                  15 passed; also 14 of the first 14 with midnight set 0.5-1 h ago
cortex-exec stance / trace / felt-state reader                15 / 1 / 11 passed
orion/substrate/tests/test_felt_state_lived_answers.py        8 passed
stuck-worker test with a 0.15 s database read                 1 passed
orion/curiosity and orion-prediction, finding bets            47 and 19 passed
CI pip cache, service images, D1 roles, personal terms        26 passed
```

Already green on main:

```text
issue #5592   tests/test_d1_swing4_role_sql.py 9 passed; orion-static-gates succeeded on 58dda780e (fixed by 2b5472e3a)
issue #3476   both files pass: 8 and 11 (reader file fixed by d56dcf019)
issues #5304, #5280   5 of 5 runs pass with a 200 ms sleep between the hold and the request (fixed by 44ca5e59e)
issue #4742   20 of 20 runs pass (fixed by 9b6192a0d)
issues #4728, #4198   20 of 20 runs pass (fixed by fc229d68b)
```

On GitHub, commit 6243fd3c8 (2026-12-23 03:10Z), the four changed workflows passed:

```text
orion-static-gates           run 51235147809, with the new repo-wide pins step
orion-gpu-pool tests         run 51235147889, with the topic foundry folder step
lived-memory-recall-tests    run 51235147987
self-state-reader-tests      run 51235147928
```

## Evals run

None. No scored behavior changed.

## Docker/build/smoke checks

```text
Topic foundry's CI step, run as written in python:3.12-slim: 219 passed in 34.86s
```

## Review findings fixed

The code-review skill was called by name in a subagent, but it hung for 10 minutes and returned nothing. The subagent reviewed the diff by hand. It found nothing blocking.

- Finding: the lineage test named the substrate-runtime worker as the reader that feeds the self-model. That loop has had no domains since 2026-11-24.
  - Fix: the test now pins the attention contest (`orion/substrate/attention_broadcast.py`), which does read the key.
  - Evidence: static-gates step, 90 passed.
- Finding: three comments were wrong (what the 39 retired signals were, the length of the midnight window, the static-gates run time).
  - Fix: corrected.
- Finding: the recall removal leaves code only tests use (`scoring.py`, `fetch_sql_fragments`), `postprocessing.py` with no importer, and `RECALL_DEFAULT_MODE` with no reader.
  - Not fixed: it would pass the 20-file limit for this branch and changes an env key.

## Restart required

orion-prediction voids such a bet instead of grading it. It copies `orion/` into its image, so it needs a rebuild after merge. Until then a bet on that table would be graded; none of the 190 bet rows names it. The deploy needs Juniper's yes.

After that rebuild, one check is owed. Ask the running orion-prediction container whether `self_graded_tables` names `orion_project_session` for a query on it. UNVERIFIED live until then. No real void will show it soon, because no bet names the table.

orion-hub needs no rebuild for this. It lists only tables Orion's read role can read whole, and that role can read only some columns of `orion_project_session`, so Hub never offered it.

```bash
scripts/safe_docker_build.sh orion-prediction up -d --build
```

orion-recall needs no rebuild: the deleted code never loaded.

## Risks / concerns

- Severity: low
- Concern: orion-static-gates gets one to two minutes longer, because the lineage test scans the whole repo.
- Mitigation: the scan runs once per run.

- Severity: low
- Concern: any change under `services/orion-topic-foundry` now starts the gpu-pool workflow.
- Mitigation: the folder took 36 s; installing its packages is the larger part.

- Severity: low
- Concern: recall code that nothing live uses is still there: `scoring.py`, `fetch_sql_fragments`, `postprocessing.py` and the key `RECALL_DEFAULT_MODE`.
- Mitigation: none here. No ticket, because nothing is broken.

- Severity: low
- Concern: the field half of the attention golden checks the old ranking (`ATTENTION_WORLD_FIRST_ENABLED=false`), which is not what runs live. With that setting and no retired nodes put back, the contest has no winner.
- Mitigation: live runs with the setting on, and named a winner in 6,593 of 9,938 frames in the six hours before 2026-12-23 06:56Z.

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/5760
