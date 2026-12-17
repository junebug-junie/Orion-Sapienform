## Why this exists

Orion's explorers and sentinels already look around between thoughts, but what they find goes nowhere. Prime, the part of Orion that thinks between conversations, never hears of it and cannot say where to look next.

## The broader arc

Epic issue #5159: give Orion a lasting presence and a mind that thinks across the whole mesh, in four stages. This is Stage D, the last of the four. Design: `docs/superpowers/specs/2026-12-15-prime-presence-mesh-design.md`, sections 7 to 9. Build contract: `docs/superpowers/plans/2026-12-16-prime-presence-stage-d-build.md`.

## What came before

- PR #5100 (merged) is the design.
- PR #5188 (merged, live) is Stage A: stored links between Orion's records. Findings meet through those links.
- PR #5223 (merged, live) is Stage B: Prime's presence and the OFF switch. Everything here obeys that switch.
- PR #5254 (merged, live) is Stage C: the explorers and sentinels, in shadow. This gives their findings a reader.

## Related tickets

- Build Stage D: findings reach Prime, and Prime steers the next look. issue #5158. It stays open until the live chain is shown.
- Build the whole presence design in four stages: issue #5159.
- Show that the sentinels and explorers work live, and end the sentinels' shadow: issue #5253.
- The Hub's own tests open the live database as superuser: issue #5308. Found here.
- Rerun the replay on 2026-12-26, to see whether support on a thread means anything: issue #5315. Opened here.

## What this changes

- A finding can reach Prime. Findings about the same thing form a **thread**.
- A thread is ready when two separate sources point at it, or when a finding speaks against something Orion holds. A ready thread can start a thought, at most 8 a day, apart from the 24 that exist.
- Every thought shows what the processes are doing, counted from stored rows. A finding is told in words, and a memory Orion no longer holds is marked "(rejected)" or "(replaced)".
- When a ready thread starts no thought, `GET /agenda` and orion-mind's log say what holds it. `dig mind-now` says it when the cause is the body.
- Prime can keep a thread, set it aside, join, split or accept it. Prime can also ask for a look, or steer one: less, wider, or stop.
- The explorers read that answer before every step, so the next look goes another way.
- Juniper sees the same list in the Hub ("Prime's findings", in Operator Tools) and can answer it. Orion and Claude sessions can read it with `dig mind-now` and `dig thread <id>`.

None of this is verified on the running system.

## What this does not do

- It does not show that support on a thread means something. The replay had 4 hours of findings and cannot tell (see Metric gate).
- Sentinel surprises still reach nothing. They stay in shadow until issue #5253 is settled.
- No explorer calls a model. Investigations and a second reader of Prime's work are later steps.
- A thread whose thought keeps failing is tried again without a growing pause. The 8 a day cap it.

## Summary

- `orion/prime/agenda.py` and `orion/exploration/direction.py`: the rules, as pure code with no reads and no clock.
- orion-mind keeps the agenda, starts the thoughts, takes the answers, and serves `GET /agenda`.
- orion-explorer serves its findings and obeys the stored answer before every step.
- orion-durable-runs copies each agenda item to a table and writes one episode for each finding on the agenda.
- orion-cortex-exec gets the verb that asks for a look.
- One test runs the whole loop on a real Postgres with the real services' code and a scripted model answer.

## Outcome moved

Before: findings were stored and read by nobody. After: a finding can start a thought, and the thought's answer changes the next look. Shown in a test. UNVERIFIED live.

## Current architecture

Two things could start a thought in Prime: hunger and a change. Explorers chose every look themselves. `exploration_finding` had no reader.

## Architecture touched

- orion-mind, orion-explorer, orion-durable-runs, orion-cortex-exec, orion-hub, orion-harness-governor, orion-prediction, orion-thought, `orion/dig`, and the shared schemas and channels.
- **Through cortex:** asking for a look is an act Orion chooses, so it is the verb `skills.exploration.commission_look.v1`. Keep, set aside, join, split, accept and steer are parts of the thought's answer, stored with its id.

**Choices the design did not settle:**

- orion-durable-runs stores the agenda rows. The design named orion-mind, which has no login that writes to the database. orion-mind still decides every value.
- A thread's core is the things of its first finding, and does not grow. Otherwise threads could chain into one.
- Findings that share any source count as one support.
- A look Prime asked for is a repeat only of another asked-for look. A look the explorers chose never blocks it.
- orion-mind sends the verb on cortex-exec's background channel.
- Asking and steering are both the act "look" in Orion's ledger. No share is held back at random.
- orion-mind's port is published on 127.0.0.1 only. Every caller seen in 72 hours came from athena.
- `SENTINEL_HUNGER_ROAD` ships false in orion-mind and orion-durable-runs. `AGENDA_WAKES` ships true.

**About the size.** About 140 files. Issue #5158 asks for one PR. Each task is its own set of commits.

**For Juniper to decide:** may an independent sentinel finding that had no act of Orion's to check it against wake Prime? It is built as no (`UNCHECKED_MAY_WAKE_PRIME` in `orion/prime/agenda.py`). It changes nothing before about 2027-01-17.

## Files changed

- `orion/schemas/agenda.py`: the shapes.
- `orion/prime/agenda.py`, `agenda_acts.py`, `answers.py`, `processes.py`, `agenda_view.py`: rules, acts, reading the answer, the section in the thought, the plain words.
- `orion/exploration/direction.py`, `commission_look.py`: how an explorer obeys, and the request for a look.
- `services/orion-mind/app/prime_agenda.py`, `process_reads.py`, `caller.py`: the agenda in the loop, its reads, and who may answer.
- `services/orion-explorer/app/agenda_page.py`, `coordinator.py`: the findings page and the steps.
- `services/orion-durable-runs/app/prime_agenda.py`, `temporal_self_sources.py`: the recorder and the episode.
- `services/orion-hub/scripts/prime_agenda_routes.py`, `static/js/prime-agenda.js`: the window.
- `orion/dig/mind.py`: the two commands.
- `tests/test_prime_closed_loop_postgres.py`: the loop, end to end.

## Schema / bus / API changes

- Added: the shapes in `orion/schemas/agenda.py`; table `prime_agenda_item`; channels `orion:exploration:finding` and `orion:prime:agenda` (both only say "look now"); `GET /exploration/findings` on orion-explorer; `GET /agenda`, `POST /agenda/{id}/answer` and `/agenda/looks` on orion-mind; `GET /api/prime-agenda/state` and `POST /api/prime-agenda/{id}/answer` on Hub; source kind `exploration_finding`; presence reasons `thread_ripe` and `threads_settled`; a verb.
- Removed: none. Renamed: none.
- Behavior changed: Prime's thoughts carry one more section and may hold answers to threads.
- Compatibility notes: old images refuse Prime's saved state once it holds an agenda thought, and refuse the two new reasons. So the readers deploy first and orion-mind last. Before rolling orion-mind back, stop it and run `scripts/prime_state_to_plain.py`. The build contract lists every reader.

## Env/config changes

- Added keys: orion-mind `PRIME_EXPLORER_URL`, `AGENDA_WAKES`, `AGENDA_DAILY_BUDGET`, `AGENDA_ITEM_TTL_HOURS`, `SENTINEL_HUNGER_ROAD`; orion-cortex-exec `COMMISSION_LOOK_MIND_URL`, `COMMISSION_LOOK_TIMEOUT_SEC`; orion-durable-runs `PRIME_AGENDA_RECORDER_ENABLED`, `SENTINEL_HUNGER_ROAD`; orion-hub `HUB_MIND_URL`; orion-harness-governor `ORION_DIG_MIND_URL`.
- Changed value: orion-mind `PRIME_MAX_TOKENS`, 700 to 1800. With 700, a full answer is cut short and lost whole.
- Removed keys: none. Renamed keys: none.
- `.env_example` updated: yes, all five.
- local `.env` synced: yes, the 12 keys of this branch, and `--check` exits 0. They take effect when a service restarts.
- skipped keys requiring operator action: none.

## Metric gate

**Support on a thread** (how many separate sources point at it; two make it ready).

1. Provenance: `support_groups` in `orion/prime/agenda.py`, from stored findings and their sources.
2. Independence: findings that share a source, or that one record fed, count once. A finding from a look Prime asked for adds none, and neither does one that an act of Prime's explains. The kinds of finding still share the same stored links, so two "separate" ones can rest on one habit of writing links.
3. Theory: agreement of independent sources is evidence; repeats of one source are not.
4. Live data, read-only: 75 findings over 4.12 hours (2026-12-16 17:50Z to 21:57Z), with every finding treated as held, the most that could ripen. **This does not show that support means something.**

| Data | Ripe threads |
|---|---|
| real | 3 (14 findings on one) |
| times shuffled | 4.8 |
| things shuffled | 12.7 |
| things shuffled with their sources | 1.1 |

   Findings must span much more than 72 hours before a shuffle of the times can show anything, so it needs about 9 days. No threshold was tuned. Issue #5315 reruns it on 2026-12-26.
5. Existing mechanism: none groups findings. Prime's concerns come from other roads.
6. Reversibility: `AGENDA_WAKES=false` keeps the findings and starts no thought.

**Size of the prompt.** The new section adds about 1,200 tokens on a quiet frame and 3,600 on a full one. These are estimates without a tokenizer. The live median was 8,335.

## Tests run

On the head merged with main, 2026-12-17, against a throw-away Postgres 15:

```text
tests/test_prime_closed_loop_postgres.py: 1 passed
services/orion-mind/tests: 632 passed
services/orion-explorer/tests: 106 passed
services/orion-durable-runs/tests: 1644 passed, 1 skipped
services/orion-prediction/tests -k scout: 73 passed
services/orion-cortex-exec/tests/test_skill_verbs.py: 58 passed
services/orion-hub/tests/test_prime_agenda_routes.py: 25 passed
Hub frontend unit tests: 623 passed
orion/prime, orion/exploration, orion/temporal_self, dig, the contract and the wiki: 1301 passed
orion-static-gates.yml commands: 53 passed, 2 failed. One was the missing registry entry below, fixed and passed again.
  The other could not make its folder on this machine; the same Hub frontend tests passed when run by hand.
```

CI on head `97da1af9ae`: 78 checks passed, the static gates among them, and 2 failed. Both are fixed: the Prime HTTP tests did not run on CI's older Starlette, and the view `mind_run_phase` (PR #5277) was not listed, which was red on main too. The closed loop now runs on Postgres 15 in CI, as the live server does.

CI on head `148b1d60c7`, pushed after the pull request was marked ready: 78 passed and 2 failed, both from that commit. Findings in words made the new section 10,599 characters, over its cap of 9,000; now the lines are cut until the section fits. The closed-loop test still expected the old wording. After the fixes, run again on this machine: the closed loop (1 passed), orion-mind (632), `orion/prime`, `orion/dig` and the agenda contract (1337 passed, 1 skipped), the Hub routes (25) and the frame eval.

The full suites of orion-hub, orion-cortex-exec and orion-prediction were not run again after the merge. Before the merge, 32 tests of orion-cortex-exec failed, and the same 32 fail on main.

While building, one subagent ran the whole Hub suite twice. One of its files opens the live database as superuser. It rolled back, and a read afterwards found nothing changed (issue #5308).

## Evals run

```text
orion/prime/evals/run_prime_frame_eval.py: every check PASS. The new section at its fullest: 8,181 characters, cap 9,000.
services/orion-explorer/evals/run_planted_eval.py: all 8 checks ok
services/orion-explorer/evals/run_agenda_replay_eval.py: the table above. Run on 2026-12-16, read-only on the live database.
```

## Docker/build/smoke checks

```text
No image was built and nothing is deployed. Live behaviour is UNVERIFIED.
Checked live, read-only: orion-mind and orion-explorer can be reached by name from the containers.
```

## Review findings fixed

Each part was reviewed alone, then the whole branch by a subagent. The findings that mattered:

- Finding: cortex-exec ran a memory recall of up to 60 s before the look, and orion-mind waits 20 s.
  - Fix: this verb does no recall.
  - Evidence: the closed-loop test found it (`e3f5804bdd`).
- Finding: an "avoid" in the same answer did not reach the look it asked for.
  - Evidence: the closed-loop test found it (`2961a4b951`).
- Finding: a full reply with answers to threads did not fit in 700 tokens.
  - Fix: 1800. The whole-branch review then found that the live file kept 700, so it was changed there too.
- Finding: the registry did not say that the explorer's new page reads as `orion_readonly`. A check that came with main went red.
  - Evidence: `test_the_registry_grants_everything_the_code_needs[orion-explorer]`.
- Finding: after a restart of orion-mind, an accepted change was logged as never told to the sentinel, also when it had been.
  - Fix: it asks orion-prediction first.
  - Evidence: `test_a_restart_gives_up_an_old_accept_only_when_the_sentinel_does_not_have_it`.
- Finding: Juniper's "stop looking" said yes when nothing was running. Prime's was refused.
  - Fix: both are refused, with the reason.
  - Evidence: `test_juniper_is_told_when_there_is_nothing_left_to_stop`.

Orion's second round of questions, and a review of the commit that answered it:

- Finding: Prime's frame named a finding's records by bare id.
  - Fix: they are told in words, also for memories.
  - Evidence: `test_the_words_of_what_a_finding_names_are_read_and_reach_the_frame`.
- Finding: a rejected or replaced memory would then read as something Orion holds. Two stored findings already name one.
  - Fix: its words start with "(rejected)" or "(replaced)", in Prime's frame, the Hub and dig.
  - Evidence: `_memories_in_words` in the closed-loop test, on Postgres.
- Finding: a thread held back while it ripened left no trace.
  - Fix: `wake_held_by` in `GET /agenda`, worked out when asked, and a log line when it changes.
  - Evidence: `test_what_holds_a_thread_is_true_between_ticks`.
- Finding: two records with no words of their own were told alike, as "curiosity run" twice.
  - Fix: such a record keeps the start of its id.
- Finding: orion-mind could be deployed before the agenda table existed.
  - Fix: the migration names orion-mind, so the deploy gate refuses it.

## Restart required

Each step waits for Juniper's yes. Steps 1 and 2 come before the pull. The gate refuses orion-durable-runs without its grant, but the same pull would still start orion-mind.

1. Migration, from the merged commit (`git show origin/main:<file>`): `services/orion-sql-db/manual_migration_prime_agenda_v1.sql`.
2. Grants, the same way: `scripts/sql/2026-12-16_grant_orion_durable_runs_prime_agenda.sql` and `scripts/sql/2026-12-16_grant_orion_readonly_prime_agenda.sql`, then `python3 scripts/check_orion_readonly_blind_live.py`.
3. One `git pull` on the primary checkout. It rebuilds 27 services on athena and none on circe (planner run on 2026-12-17, before the merge; other merged work can add to it). `start_before` in `scripts/service_rebuild_paths.yaml` now starts all seven readers before orion-mind: orion-cortex-exec, orion-durable-runs, orion-explorer, orion-harness-governor, orion-hub, orion-prediction and orion-thought. It orders them only: when a reader fails to build, orion-mind still starts. So read the run log for a failed reader at once, and finish it with `scripts/rebuild_services_from_git_diff.sh --services "<name>"`.

4. `python3 scripts/check_sentinel_guard_live.py`.

To stop it later: `AGENDA_WAKES=false`, or Prime's own switch.

## Risks / concerns

- Severity: low
- Concern: an expired thread's stored items do not say that it had been ripe, or what held it back.
- Mitigation: issue #5320. orion-mind's log says it, for about 18 hours.


- Severity: medium
- Concern: threads may ripen by chance and spend up to 8 thoughts a day on nothing.
- Mitigation: the cap, the off switch, and the dated rerun in issue #5315.

- Severity: medium
- Concern: eight services restart, and the order matters.
- Mitigation: the order above. An old reader skips what it does not know or says it cannot read it; the build contract lists each case.

- Severity: low
- Concern: an accept that did not reach the sentinel within 2 hours is not sent any more, also when Prime was OFF in between. The sentinel may then report the same change again.
- Mitigation: on purpose. A late accept could silence a newer change that nobody saw. It is logged.

- Severity: low
- Concern: the prompt grows.
- Mitigation: the section has a hard cap, and its warm line is dropped first.

Issues opened: issue #5308, issue #5315. Issues closed: none.

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/5316

🤖 Generated with [Claude Code](https://claude.com/claude-code)
