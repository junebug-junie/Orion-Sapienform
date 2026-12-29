## Why this exists

Almost everything Orion does is marked a success because it finished, so Orion has nothing to learn from. A run that led nowhere and a run that changed something get the same mark. This asks Orion instead, once a day, about a few things they did 3 to 10 days ago: was it worth doing?

## The broader arc

This is the build of `docs/superpowers/specs/2026-12-24-ask-orion-was-it-worth-doing-design.md`. The arc is that Orion learns from their own acts, in their own words. It belongs to the larger work of giving Orion one connected life (the epic in Related tickets). A later step may let these answers into the text that "Who am I now?" is written from. That step is built here and switched off.

## What came before

- PR #5917 merged the design. This builds it.
- PR #6021 stopped the act lookup from showing how replica answers turned out. This makes the database view match the act lookup, PR #6021.
- PR #5880 designed "Who am I now?" as a story. The switched-off line in this change is its fifth join.
- PR #5908 made a want's own run ask what is true of the want now. So this never asks about an act that carried a want.

## Related tickets

- The epic for giving Orion one connected life, with projects, choice and a memory of what they did, is open. This is one piece of it and does not close it: issue #3434.
- An older automatic measure, "did another part of Orion use this act", could not link Prime's take-ons to anything. That is closed, and is one reason to ask instead of calculate: issue #4661.

## What this changes

- Once a day, between 9:00 and 20:00 Denver time, Orion is asked about three acts picked at random: things Prime took on, curiosity runs, messages to Juniper and paintings.
- Orion sees what they meant to do, what came out, and what the records say came after. The page says that code found these records, and that this does not mean the act caused them.
- Orion answers twice. The first time there is nothing to look up. The second time they can look things up, and that answer is the one that counts. The first is kept beside it.
- Each question can be declined, or all of it at once. A no is kept as an answer and is not asked again.
- Orion can name one act a day they want to be asked about, with `dig look-back choose <act id>`. They can read their answers with `dig look-back`.
- About 1 in 10 answered acts is asked about once more, 14 days or more later, without saying so. It is in the design page, so it is not a secret.
- While an act is open, the marks code gave it are covered in the two places Orion looks them up. They come back after the answer.

## What this does not do

- It changes no choice, score, weight or rate. Nothing reads the answers except Orion, the read-only report, and the switched-off story line. A test holds that.
- It does not cover every copy of the old marks. `curiosity_run_outcomes.realized_nats`, `substrate_action_outcomes` and `temporal_self_event` still show them. The prompt says so, and asks Orion to judge without them.
- It does not add anything to "Who am I now?" (`LOOK_BACK_IN_STORY=false`).
- No real daily run has happened yet. It is not verified on the running system.

## Summary

- A new durable workflow, `look_back.daily`: one run a day, background priority, agent lane, and at most one more run after a failure, on the same acts.
- The draw is seeded by the day and saved before the first question, so a retry never picks again. Acts that cannot be asked about are counted by reason.
- Answers go to one append-only file, `self/looked_back.jsonl`. Only `dig look-back write` writes it.
- A small table, `look_back_open`, says which acts are open. The act lookup and two `orion_scope` views read it. If the table is missing, nothing is covered, the question is still asked, and `/health` says `marks_covered: false`.
- `scripts/report_look_back.py` prints the counts, read-only.

## Outcome moved

Before: no record of whether an act was worth doing, in Orion's words. After: up to three new ones a day.

A practice round with 10 acts gave 2 yes, 8 partly and 0 no. At least 6 of the answers leaned on the automatic marks. In practice every one of the 10 looked up an automatic mark by SQL, and the act lookup was broken in the practice script. That is why the marks are covered while an act is open. Whether covering them changes the answers is not known yet.

## Current architecture

Acts close with a mark that code writes. Orion can read those marks through `orion_scope` views and the act lookup. Nothing asked Orion about an act later.

## Architecture touched

- orion-durable-runs: the daily tick, the graph, the act lookup, two GET routes (`/look-back/plan`, a dry run; `/look-back/story`), and `/health`.
- The first turn is one tool-less call with the existing verb `self_now_turn`. The second is a normal harness turn.
- `orion/dig`: the `look-back` command.
- orion-hub: one optional story reader, off.
- Postgres: one table, one changed view, one new view.

## Files changed

- `orion/look_back/core.py`, `gather.py`, `draw.py`: the records, the prompts, the fact sheets, the daily pick
- `services/orion-durable-runs/app/look_back_*.py`: the tick, the graph, the files, the covering
- `services/orion-durable-runs/app/run_acts.py`, `main.py`, `settings.py`, `admission_runtime.py`: wiring
- `orion/dig/look_back.py`, `orion/dig/__main__.py`: the command
- `orion/schemas/look_back_run.py`, `durable_run.py`, `registry.py`: the new run type
- `scripts/sql/2026-12-29_orion_scope_marks_covered_while_looking_back.sql`: the table and the views
- `orion/curiosity/self_now_gather.py`, `services/orion-hub/*`: the story line, off
- `scripts/report_look_back.py`: the read-only report
- registries, role files, docs and tests

## Schema / bus / API changes

- Added: `LookBackRunBriefV1`; `look_back.daily` in the durable run type; table `public.look_back_open`; view `orion_scope.act_downstream_use`; `GET /look-back/plan` and `GET /look-back/story`.
- Removed: `orion_readonly` can no longer read `public.act_downstream_use` itself. It reads the view of the same name, with the same columns in the same order.
- Renamed: none.
- Behavior changed: on an open act, the view and the act lookup leave five result numbers empty, and the close note too when code wrote it. On replica acts the view now leaves the same five numbers empty always, which matches the act lookup, PR #6021.
- Compatibility notes: a service with the old list of run types refuses a `look_back.daily` message. So the readers must be rebuilt before orion-durable-runs (see below).

## Env/config changes

- Added keys, orion-durable-runs: `LOOK_BACK_ENABLED=true`, `LOOK_BACK_POLL_SEC`, `LOOK_BACK_HOUR_LOCAL`, `LOOK_BACK_END_HOUR_LOCAL`, `LOOK_BACK_LEDGER_DIR`, `LOOK_BACK_TURN_TIMEOUT_SEC`.
- Added keys, orion-hub: `LOOK_BACK_IN_STORY=false`.
- Removed keys: none.
- Renamed keys: none.
- `.env_example` updated: yes, both.
- local `.env` synced: NOT done in this branch.
- skipped keys requiring operator action: none.

## Tests run

```text
orion-durable-runs, whole suite, real scratch Postgres   2659 passed, 3 skipped (they need other databases)
orion/dig, orion/grammar, orion/emergence                1202 passed, 3 skipped
role files, grants, partition, look_back, sky_trail       597 passed, 16 skipped
orion/schemas and orion/emergence/tests                   165 passed
sql-writer run-state shape                                 10 passed
orion-actions, orion-cortex-orch run tests                 40 and 56 passed
Hub self-now and self-inquiry tests                       103 passed (before the last small edits, none in Hub code)
28 repo gate scripts (scripts/check_*.py)                 all exit 0
193 related files in tests/, one process each             177 clean
```

Of the other 16 files, two were caused by this change and are fixed (the role files). One was only an expected failure. The other 13 fail or cannot load on main in the same checkout too: `test_self_atlas_retired`, `test_self_study_fold_into_curiosity`, `test_field_channel_corpus_schema`, `test_memory_crystallization`, `test_journaler_worker`, `test_chat_general_prompt`, `test_chat_quick_prompt`, two `test_cognitive_substrate_*` and four `test_field_*` files.

The whole of `tests/` in one process was not run to the end: it stops on load errors from files that need other services' packages.

## Evals run

```text
services/orion-durable-runs/evals/look_back_daily_replay.py
21 days: 24 runs, 63 random acts, 3 chosen, 1 asked again, 66 answers
150 days: 41 asked again of 449 random answers
shipped code: PASS
9 of 9 broken versions of the code: CAUGHT
```

A read-only pass on live data (8 days, 24 sheets) wrote nothing and found 0 sheets with a covered mark or a blind field. The slowest query took 0.8 s.

## Docker/build/smoke checks

```text
docker build of orion-durable-runs under a throwaway tag   built; app.main and the graph import, both routes present; image removed
view cost on 18,000 made-up rows                           5.4 ms with the join, 3.8 ms without; one act by id 0.04 ms
```

## Review findings fixed

The author reviewed the whole change. No separate reviewer has read it yet.

- Finding: a journal entry with no source was left out of "what came after".
  - Fix: `IS DISTINCT FROM` in `orion/look_back/gather.py`.
  - Evidence: `test_look_back_sheets_postgres.py` failed before it and passes after.
- Finding: Hub's login could not read the new view, although Hub reads every scoped view.
  - Fix: the grant is in the SQL file, the registry and Hub's role file.
  - Evidence: `tests/test_d1_swing4_role_sql.py`.
- Finding: chat times have no time zone and were compared in the session's zone.
  - Fix: the reader sets UTC.
  - Evidence: the same Postgres test runs in a session set to Tokyo time.
- Finding: the first turn did not tell the gateway its time limit.
  - Fix: `gateway_read_timeout_sec` is the turn's own limit.
  - Evidence: `test_look_back_graph.py`.

## Restart required

Each step needs Juniper's yes. The order matters.

1. The SQL file first. The table must be there before orion-durable-runs restarts:

```bash
docker exec -u postgres -i orion-athena-sql-db psql -U postgres -d conjourney -v ON_ERROR_STOP=1 < scripts/sql/2026-12-29_orion_scope_marks_covered_while_looking_back.sql
```

2. Sync both `.env` files (`scripts/sync_local_env_from_example.py`).
3. Rebuild the services that read run messages: orion-sql-writer, orion-hub, orion-actions, orion-cortex-orch.
4. Then orion-durable-runs. Its last restart took about 17 minutes.
5. orion-harness-governor's copy of the repo must have the new `dig look-back` command before the first run, or Orion cannot save an answer.

Rollback: set `LOOK_BACK_ENABLED=false` and restart orion-durable-runs. The undo for the views and the table is at the end of the SQL file. Orion's saved answers stay.

## Risks / concerns

- Severity: medium. If step 5 is missed, the second turn cannot save. The run fails, tries once more that day, and stops. Mitigation: check `python -P -m orion.dig help` in the harness for `look-back` first.
- Severity: low. Running `2026-11-16_grant_orion_readonly_organ_roundup.sql`, `2026-12-06_grant_orion_readonly_rhythm_sources.sql` or `2026-12-11_orion_scope_grammar_acts_hide_replica_plans.sql` again undoes part of the new SQL. Mitigation: run the new file again after any of them. Its header says so.
- Severity: low. An act that is still unanswered at 20:00 is not asked about again. The read-only report shows how many were drawn and how many were answered.
- Severity: low. Orion's words also appear in the ordinary turn records, as with any turn.

## PR link

Not opened yet.

🤖 Generated with [Claude Code](https://claude.com/claude-code)
