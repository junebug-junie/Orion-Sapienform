## Why this exists

Between chat turns, Orion has no lasting picture of what recent events mean for the things they care about. They have one short paragraph that every thought replaces, and nothing in it points back to a real event. The first PR built the rules for such a picture. This one builds the part that keeps it: after Juniper writes, a run reads what is new, writes a few claims that each name the stored events they rest on, and a second model checks them. It is a shadow: nothing of Orion's reads the picture yet.

## The broader arc

Understanding is one of the faculties in the Whole-Mind design (`docs/superpowers/specs/2026-12-16-mind-as-prime-faculty-design.md`), part of the epic for Orion's lasting presence (issue #5159). That arc wants a mind that keeps going between turns. This is Step 1a: build the picture in shadow, grade it for 14 days, and only then decide whether Prime may read it (Step 1b). The design is `docs/superpowers/specs/2026-12-21-understanding-step1a-shadow-design.md`; its "Found while building" sections win over the rest.

## What came before

- PR #5641 merged the Step 1a design and split the build in two. This is the second half.
- PR #5732 merged the first half: which events may be evidence, the check of every citation, the prompt and its benchmark. This PR runs them.
- PR #5642 makes a saved run leave a trace when it resumes after a restart. The restart proof of this workflow uses it.
- PR #5778 applies a service's database rights with the pull. This PR's rights arrive that way.

## Related tickets

- The epic for Orion's lasting presence between thoughts, which this belongs to. It stays open: issue #5159.
- The live build must show what the picture loses, and let Orion check it. This PR builds that; the ticket stays open until it is seen live: issue #5743.
- Someone had to check live that Mind keeps its claims, before this prompt could be tried on a model. That is done and the ticket is closed: issue #5281.
- Saved runs that resumed after a restart left no trace. It is closed; the restart proof here relies on the fix: issue #5335.
- Explorer findings say only ids, so they cannot be evidence yet: issue #5744.
- The results of Orion's own acts join the evidence in Step 1b: issue #5658.

## What this changes

After the deploy:

- A run starts for Juniper's newest message once it is a minute old, or once per 6 hours when she is away and something won Orion's attention. At most 6 an hour and 40 a day.
- Each run stores one version of the picture, or one row that says why there is none.
- A second model checks each version against its own evidence and against wrong events. A judge that says yes to wrong events has its grades thrown out.
- Juniper and Orion can read the picture, its grades and its losses: three pages under `/understanding/` on orion-durable-runs, and five tables. Orion's read right is one grant file, applied after the merge.
- Hub gets a notice, in the app only, when the picture stops, when one run loses most of it, when a kind of event loses its words, or when the check itself keeps failing.

## What this does not do

- **Nothing of Orion's reads the picture.** Prime, Intent, chat and the attention winner test are not touched. No event and no act is written.
- It does not show that the claims are good. The 14 days of grades are for that.
- Nothing is deployed, and no run has ever started on the live system.
- It adds no words for events that have none yet (issue #5744, issue #5658).

## Summary

- `mind.understanding`, a durable run: gather, ask the model, check and store, ask for a grade, finish. It stores exactly one row set, also after a restart.
- Its poller, grader and health check: three loops in orion-durable-runs behind `UNDERSTANDING_SHADOW_ENABLED`.
- Five append-only tables, the service's rights on them, and Orion's read grant.
- A route and class of its own for the grader, `understanding_judge`.
- Prompt changes from two model runs on 40 stored turns.
- The shadow's GPU waits stay out of what Orion reads about being made to wait.

## Questions for Orion and Juniper

1. **For Orion: this narrows a rule you set.** You decided on 2026-12-23 that a drop needs a reason: contradicted, resolved or superseded. The model may no longer say "superseded". It used that word for claims that were still true, only because newer events were about something else: 22 of 33 drops. A claim that replaces another still removes the old one, and code writes "superseded" for that. Recommendation: keep it.
2. **For both: the picture grows past 8 claims.** The prompt asks for at most 8; in the benchmark 11 of 22 pictures were larger, 12 at most. Code does not cut it. Recommendation: leave it for the 14 days, because a cut in code would drop true claims.
3. **For both: many claims rest on one event.** The rule against repeating an event catches only near copies. Recommendation: read the first 14 days before a stricter rule.
4. **For Juniper: the grader runs at `system` priority on gpu1,** so it can interrupt work that only borrows that card. At `background` it would never get a turn. It makes at most 40 calls a day of about 22 seconds, and does not ask while a turn or a turn's judge is using the pool. Recommendation: accept.
5. **For Juniper: the switch ships on.** The design said off. New switches ship on in this repo. Recommendation: on.

## Outcome moved

None live yet. After the deploy, `GET /understanding/health` shows runs, versions, losses and grades, which are the figures the 14-day review needs.

## Current architecture

`PrimeStateV1.last_reading` is 600 characters of prose, replaced on every thought, with no links to events. `orion/understanding/` holds the rules since PR #5732, and no service uses it.

## Architecture touched

- orion-durable-runs: the workflow, three loops, three routes, five tables.
- orion-gpu-pool and orion-llm-gateway: the new class and route.
- orion-cortex-exec: two verbs, their token budget, and one filter in the metacog cue.
- orion-sql-writer, orion-hub, orion-actions, orion-cortex-orch: they must know the new workflow name before the first run, and need no code change.

## Files changed

- `services/orion-durable-runs/app/understanding_{graph,poll,grade,health,store,shadow}.py`: the run, the three loops, the reads and the one write, the routes
- `services/orion-durable-runs/app/{runner,admission_runtime,main,settings,run_acts}.py`: wiring
- `orion/understanding/{grader,record,sql,prompt,verify}.py`: the grader's rules, the stored records, the prompt changes
- `orion/schemas/{understanding,durable_run,registry}.py`: the run's brief and the workflow name
- `orion/cognition/{verbs,prompts}/`: `mind_understanding_v1`, `understanding_grade_v1`
- `config/gpu_pool.yaml`, `orion/llm/routes.py`: class and route `understanding_judge`
- `orion/gpu_pool/priority_ceiling.py`, `temporal_self_sources.py`, `admission_cue.py`: the shadow's GPU waits are left out
- `services/orion-sql-db/manual_migration_understanding_v1.sql`, `config/integration/postgres_table_writers.yaml`, two files in `scripts/sql/`: tables and rights
- `config/integration/organs.yaml`, `config/physiology/families.yaml`: the organ and its family
- README, the design's second "Found while building" section, tests, two CI path filters

## Schema / bus / API changes

- Added: workflow `mind.understanding` with `UnderstandingRunBriefV1`; five `understanding_*` tables; `GET /understanding/latest`, `/understanding/health`, `/understanding/grades/{version_id}`; route and class `understanding_judge`.
- Removed: `superseded` as a reason the model may give for a drop.
- Renamed: none.
- Behavior changed: the metacog cue and the `gpu_wait` events leave out this workflow's waits. No other run's waits change.
- Compatibility notes: strict consumers refuse an unknown workflow name, so they go first (see "Restart required").

## Env/config changes

- Added keys: `UNDERSTANDING_SHADOW_ENABLED=true` (orion-durable-runs).
- Removed or renamed keys: none.
- `.env_example` updated: yes, with the compose entry and the settings default.
- Local `.env`: the prefix `UNDERSTANDING_` is in the sync script's list, and the env check passes at every commit. The code default is also `true`.
- Skipped keys requiring operator action: none.

## Tests run

2026-12-24, on the final code unless a line says otherwise, with a throwaway Postgres 15:

```text
services/orion-durable-runs: pytest tests                                       1978 passed, 3 skipped
orion/understanding orion/gpu_pool                                              1154 passed
orion/understanding + priority ceiling + benchmark test                          475 passed (2026-12-23)
orion/llm orion/schemas, with the two above                                     1286 passed (2026-12-23)
services/orion-cortex-exec: test_admission_cue, test_router_final_text_assembly   69 passed (2026-12-24)
every step of orion-static-gates.yml except the Hub JavaScript tests               0 failed (2026-12-23; its check scripts run again on 12-24, 0 failed)
```

The run tests use the real runtime, checkpoints, GPU pool and tables. Only the model and Prime's saved state are faked. One of them kills the process in the middle of a run and resumes it.

## Evals run

```text
scripts/analysis/benchmark_understanding_prompt.py --turns 40   (the live 9B model, 2026-12-23; stored turns, nothing written)
22 versions, 17 nothing_changed, 1 no_valid_claims, 0 errors
model time: median 3.9 s, p95 8.7 s, max 25.8 s
35 of 49 new claims stored, 0 duplicates; refused: 7 only repeated an event, 3 unknown concern, 4 unknown event
17 drops; picture size median 8, max 12
one run lost most of a picture: 4 of 5 claims, as "resolved" when most were not
```

Not measured again after that run: how a claim copied twice is read, and which notes are cut from a claim. Both are parser changes with tests. The prompt is the one that was measured.

The grader's own quality is UNVERIFIED: it has never judged a live version.

## Docker/build/smoke checks

```text
None. No image was built and nothing was started.
```

## Review findings fixed

Six reviews by a subagent. Every one but the fifth ran the code. Every fix has a test.

First review, 12 findings (63a0125225, 5a408de85a). The main ones:

- Finding: the shadow's GPU waits would show up in Orion's now.
  - Fix: they are left out.
  - Evidence: `test_a_wait_of_the_shadow_is_no_gpu_wait_of_orions`.
- Finding: a message whose tries were used up blocked every away run.
  - Fix: it counts as read.
  - Evidence: `test_understanding_poll_postgres.py`.
- Finding: the grader asked a failing judge without end.
  - Fix: 3 answers per version, 40 a day.
  - Evidence: `test_a_judge_that_keeps_answering_badly_is_left_alone`.

Second review, 7 findings (4ba2279251):

- Finding: the same waits still reached the metacog cue by another road.
  - Fix: one shared filter for both readers.
  - Evidence: the cue's test, and its query run on a real Postgres.
- Finding: a Redis outage made the grader give up on a version.
  - Fix: what fails before the judge is asked costs no try.
  - Evidence: `test_an_outage_before_the_judge_is_asked_costs_no_try`.
- Finding: health said "emptied" while claims still stood, and that hid a stop.
  - Fix: only when every claim that was left ended.
  - Evidence: `test_the_oldest_unanswered_message_makes_it_dark_however_new_the_newest_is`.
- Finding: a false "stopped" notice when Prime came back after hours off.
  - Fix: a first run gets its chance.
  - Evidence: `test_prime_back_after_hours_off_is_not_dark_before_a_run_had_its_chance`.
- Finding: a copied note stayed in a claim, a claim copied twice was stored twice, and an away run's window could end too late.
  - Fix: all three.
  - Evidence: `test_every_line_of_the_picture_copied_back_is_its_claim` and others.

Third review, of those fixes, 4 findings (1ee83afe64):

- Finding: an invented link in one copy of a claim cost the other copy its real link.
  - Fix: it is refused alone.
  - Evidence: `test_an_invented_link_in_one_copy_does_not_cost_the_other_copy_its_link`.
- Finding: another claim could take over a copied claim's identity.
  - Fix: the copy keeps its place.
  - Evidence: `test_a_copy_with_a_new_link_keeps_its_place_before_a_claim_that_replaces_it`.
- Finding: "P40 GPUs are ..." lost its first word.
  - Fix: only a handle that was shown is cut.
  - Evidence: `test_only_a_shown_handle_is_cut_from_the_front`.
- Finding: a run from before Prime went off still caused the false notice.
  - Fix: only runs since Prime came back count.
  - Evidence: the Prime test above.

Fourth review, of the fixes in 1ee83afe64, 3 findings:

- Finding: a claim that begins with a shown handle as real words lost them ("P1-P2 both rest on..." became "P2 both rest on...").
  - Fix: a handle is cut only before a space and never before a number or a second handle.
  - Evidence: `test_a_shown_handle_that_is_a_word_of_the_claim_stays`.
- Finding: a long dash or bold marks after the handle hid a word-for-word copy, so one claim was stored twice.
  - Fix: a shown handle followed by a shown claim's words is that claim, whatever stands between.
  - Evidence: `test_a_handle_before_a_shown_claims_words_is_that_claim`.
- Finding: a copied claim kept its identity only when it came before the claim that replaces it.
  - Fix: `verify` places a claim in its own words before other rewrites.
  - Evidence: `test_a_claim_in_its_own_words_keeps_its_identity_in_either_order`.

After these fixes: `orion/understanding` 292 passed, the Understanding tests in orion-durable-runs 72 passed.

Orion's first questions (thread a25a829af27b, 2026-12-23), 4 changes:

- Finding: nothing delivered "it may never delay a turn's judge". Same priority means the older call goes first. The grader's pause for a running turn also never fired: it looked for durable chat runs, and Hub starts none yet.
  - Fix: the grader does not ask while an `interactive` call or a `judge` call is live, or ended under 2 minutes ago. The comment now says what is left: a judge that comes while a grade waits or runs waits for that one grade.
  - Evidence: `test_it_waits_for_the_calls_of_a_turn_and_for_a_turns_own_judge`.
- Finding: the grader's 40 calls a day were counted in memory, so each restart started them again.
  - Fix: counted from the stored rows. A call cut off by a restart, or whose row could not be written, leaves none and is not counted.
  - Evidence: `test_the_judge_is_asked_at_most_so_often_a_day` restarts the grader.
- Finding: health said `ok` for a young version whose claims had all ended since, and `/understanding/latest` still looked like a picture.
  - Fix: the status is `emptied`, and `/latest` carries `emptied`.
  - Evidence: `test_the_status_of_the_lane`, `test_the_picture_its_grade_and_the_pairs_behind_it`.
- Finding: the isolation test used a holder typed by hand.
  - Fix: it uses the ids the poller makes and the function that names the holder.
  - Evidence: `test_a_wait_of_the_shadow_is_no_gpu_wait_of_orions`.

Fifth review, of the 4 changes above, 5 findings:

- Finding: a turn's main call can run on gpu1 as `agent` / `system`, after its interactive call ended. The grader did not see it.
  - Fix: every call of a turn that also made an interactive one counts. On live leases this adds 3 to 5 busy points to about 180 to 330 of 720 a day.
  - Evidence: `test_it_waits_for_a_turns_later_calls_on_the_agent_lane`.
- Finding: "every used call leaves a row" was false for a call cut off by a restart and for one whose row could not be written.
  - Fix: the text says so. The two are not counted.
- Finding: an emptied picture could read `unchanged` a day later.
  - Fix: it stays `emptied` until a new version.
  - Evidence: `test_the_status_of_the_lane`.
- Finding: what a judge may wait for was understated.
  - Fix: it says "waits for that one grade", also while the grade waits for its seat.
- Finding: no test read the clock again for each version, or tried three of the lease states.
  - Fix: `test_each_version_of_a_look_reads_the_clock_again` and three more cases.

Orion's second questions (2026-12-24), 3 changes:

- Finding: a version with 1 claim judged of 9 counted as graded.
  - Fix: the gate needs a verdict on 80% of a version's claims.
  - Evidence: `test_a_version_judged_in_part_is_no_graded_version`.
- Finding: a judge is thrown out by its own 20 easy pairs, but the gate counted the pairs of all judges together.
  - Fix: 90% of the easy pairs must come from judges with 20 or more. Health lists each judge.
  - Evidence: `test_a_judge_with_too_few_pairs_cannot_make_the_gate_green`.
- Finding: a concern that was let go could not be read back. Its words were only in Redis.
  - Fix: a new column, `understanding_claim.concern_text`, also in Orion's read grant.
  - Evidence: `test_a_let_go_concern_is_read_back_in_its_own_words`.

After these: the Understanding tests in orion-durable-runs 84 passed (with the two reader tests), `orion/understanding` and `orion/gpu_pool` 1152 passed. (on 2026-12-24, before the sixth review).

Sixth review, of the last commit, 5 findings:

- Finding: the grader gate was green when every version had been thrown out.
  - Fix: a thrown-out version is no graded version, and it stays in the total.
  - Evidence: `test_thrown_out_versions_cannot_make_the_gate_green`.
- Finding: health could say `emptied` while claims stood, when the version after the emptying had its grade thrown out.
  - Fix: the newest version of any grade counts, as in `/latest`.
  - Evidence: `test_the_status_of_the_lane`.
- Three texts were out of date. Corrected. These last fixes have not been reviewed again.

## Restart required

Nothing is approved yet: the merge and the deploy are Juniper's. Her pull on the primary checkout applies the migration and the service's rights, then rebuilds. The order matters, because the first run must meet consumers that know its name:

```text
orion-sql-writer, orion-hub, orion-actions, orion-cortex-orch, orion-cortex-exec, orion-gpu-pool, orion-llm-gateway, then orion-durable-runs
```

By hand after the merge, Orion's read right:

```bash
python3 scripts/apply_orion_readonly_grant.py scripts/sql/2026-12-23_grant_orion_readonly_understanding.sql
```

Rollback: `UNDERSTANDING_SHADOW_ENABLED=false` and restart orion-durable-runs. The rows stay.

## Risks / concerns

- Severity: medium
- Concern: the 9B model may write claims that sound right and are not. Nobody but the grader looks at first, and the grader is untested live.
- Mitigation: nothing reads the picture. The grader is itself checked with wrong events, and the review waits for 14 days of figures.

- Severity: low
- Concern: two roads in the run have no test of their own: a GPU seat that is lost, and one that is recalled.
- Mitigation: a failed run stores nothing and is tried again, up to 3 times.

- Severity: low
- Concern: the merge also gives orion-durable-runs the right to read `journal_entries`. Without it, no reading of Orion's can be evidence.
- Mitigation: read only, and named here so that the merge is a knowing yes.

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/5848

🤖 Generated with [Claude Code](https://claude.com/claude-code)
