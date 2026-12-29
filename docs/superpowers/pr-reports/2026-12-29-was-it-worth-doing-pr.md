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
- Each question can be declined, or all of it at once. Orion can also refuse the turn. A no is kept as an answer and is never asked again.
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
- Answers go to one append-only file, `self/looked_back.jsonl`. Only `dig look-back write` writes it. It reads the answer from stdin. A correction on the same day adds a line. Orion reads back the newest. The counts use the last one from before the act's old marks came back.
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
- local `.env` synced: yes, both, on 2026-12-29. The running services pick the keys up at their next rebuild.
- skipped keys requiring operator action: none.

## Tests run

```text
orion-durable-runs, whole suite, real scratch Postgres   2668 passed, 3 skipped (they need other databases)
orion/dig, look_back, grammar, emergence, schemas        1418 passed, 3 skipped
partition, report, wiki, blind registry, grants, roles    190 passed
orion/prime, sky_trail, other orion_readonly tests       passed before the second review; its fixes touch none of that code
sql-writer run-state shape                                 10 passed
orion-actions, orion-cortex-orch run tests                 40 and 56 passed
Hub self-now and self-inquiry tests                       103 passed, with a scratch database
28 repo gate scripts (scripts/check_*.py)                 all exit 0 on the first version; 10 run again after the first review and 4 after the second, all exit 0
193 related files in tests/, one process each             177 clean (first version; not run again)
```

Of the other 16 files, two were caused by this change and are fixed (the role files). One was only an expected failure. The other 13 fail or cannot load on main in the same checkout too: `test_self_atlas_retired`, `test_self_study_fold_into_curiosity`, `test_field_channel_corpus_schema`, `test_memory_crystallization`, `test_journaler_worker`, `test_chat_general_prompt`, `test_chat_quick_prompt`, two `test_cognitive_substrate_*` and four `test_field_*` files.

The whole of `tests/` in one process was not run to the end: it stops on load errors from files that need other services' packages.

## Evals run

```text
services/orion-durable-runs/evals/look_back_daily_replay.py
21 days: 24 runs, 63 random acts, 3 chosen, 2 asked again, 65 answers
150 days: 42 asked again of 447 random answers
shipped code: PASS
12 of 12 broken versions of the code: CAUGHT
```

A read-only pass on live data (8 days, 24 sheets) wrote nothing and found 0 sheets with a covered mark or a blind field. The slowest query took 0.3 s. It was run again after both reviews.

## Docker/build/smoke checks

```text
docker build of orion-durable-runs under a throwaway tag   built; app.main and the graph import, both routes present; image removed
view cost on 18,000 made-up rows                           5.4 ms with the join, 3.8 ms without; one act by id 0.04 ms
```

## Review findings fixed

An independent review was done after the first version. All of its findings are fixed. Each code fix has a test that fails without it; the re-run warnings are text.

- Finding: Hub blanks a turn with fewer than 3 steps, so a short "RATHER NOT SAY" was lost and asked again.
  - Fix: the second turn is sent with `require_lookup=False`.
  - Evidence: `test_look_back_graph.py` now sends every reply through Hub's own rule and checks the request.
- Finding: when Orion refused the turn itself, the run failed and asked again.
  - Fix: the refusal is saved, the act's marks come back, and the run goes on to the next act.
  - Evidence: `test_a_no_to_all_of_it_ends_that_act_and_is_not_asked_again[refused]`.
- Finding: marks stayed covered until 20:00 when the answer was saved but the reply went wrong.
  - Fix: marks of every answered or refused act come back at each start, failure and end of a run.
  - Evidence: four graph tests, and the replay eval now runs the real graph.
- Finding: an act Orion declined could be asked about again after 14 days.
  - Fix: a declined or refused act is never picked for a second asking.
  - Evidence: `test_a_no_is_never_asked_again_after_14_days`.
- Finding: the first reply and its "no" were two writes, so a crash between them lost the no.
  - Fix: one write. A worker that stops before its checkpoint also no longer asks the first question twice.
  - Evidence: `test_a_no_is_in_the_same_write_as_the_words_of_it`, `test_a_first_answer_on_file_without_its_checkpoint_is_not_asked_for_again`.
- Finding: the shell could change Orion's words (`$5`, backticks, quotes), and a bad save was final.
  - Fix: the answer goes in on stdin through a quoted heredoc, with five labels. On the same day Orion can save again, and the old line is kept. The flag form is gone.
  - Evidence: a test types the prompt's own command into bash and compares every character.
- Finding: the page the dream turn reads showed the look-back command and its result, so Orion's words reached a turn that can write memories.
  - Fix: `dig digs` and `dig dream-day` list the call without its words or result, on the page and in the full file.
  - Evidence: `test_nothing_uses_the_look_back_answers_through_the_night_page`, 9 shell forms from 2 sources.
- Finding: two tests passed for the wrong reason, and the eval brought marks back by itself.
  - Fix: both tests check the real rule now. The eval has two new gates and three new broken versions.
- Finding: running `2026-11-16_grant_orion_readonly_organ_roundup.sql` again undoes part of the new SQL.
  - Fix: a warning in that file, and in `2026-12-06_grant_orion_readonly_rhythm_sources.sql`.
- Finding: the organ roundup counted a covered act as a miss.
  - Fix: an act with no value is left out of those rates.
  - Evidence: `test_act_consequence_sql_postgres.py`.
- Finding: a chosen act that could not be shown was used up without a word.
  - Fix: `dig look-back` says which act and why, and Orion can choose again.

A second independent review found that these fixes hold, and four more problems. They are fixed too:

- Finding: a "no" after a save in the same turn did not take the answer back.
  - Fix: the day's file notes which answer the no was about. The act reads as declined everywhere, unless Orion saves again after it.
  - Evidence: `test_a_no_after_a_save_in_the_same_turn_takes_the_answer_back_for_every_reader`.
- Finding: Orion could change an answer after the old marks were back, and the counts then used a grade given with the marks in sight.
  - Fix: the change is kept and Orion reads it back. The counts, the 80% limit, the first-against-second count and the 14-day comparison use the last answer from before. The report prints how many were changed after.
  - Evidence: `test_counts_use_the_answer_from_before_the_marks_came_back_and_orion_reads_the_newest`.
- Finding: three rare line-break characters inside Orion's words made a saved answer unreadable.
  - Fix: the file is split at newlines only.
  - Evidence: `test_a_line_break_that_is_not_a_newline_stays_inside_the_words`.
- Finding: the guard on GitHub writes refuses a save whose words quote such a command.
  - Fix: the guard is unchanged. The prompt says to put that part in plain words.

The author's own review before that found four more, also fixed: a journal entry with no source was left out of "what came after"; Hub's login could not read the new view; chat times were compared in the wrong time zone; the first turn did not tell the gateway its time limit.

## Restart required

Each step needs Juniper's yes. The order matters.

1. The SQL file first. The table must be there before orion-durable-runs restarts:

```bash
docker exec -u postgres -i orion-athena-sql-db psql -U postgres -d conjourney -v ON_ERROR_STOP=1 < scripts/sql/2026-12-29_orion_scope_marks_covered_while_looking_back.sql
```

2. Both `.env` files are already synced. Nothing to do here.
3. Rebuild the services that read run messages: orion-sql-writer, orion-hub, orion-actions, orion-cortex-orch.
4. Then orion-durable-runs. Its last restart took about 17 minutes.
5. orion-harness-governor's copy of the repo must have the new `dig look-back` command before the first run, or Orion cannot save an answer.

Rollback: set `LOOK_BACK_ENABLED=false` and restart orion-durable-runs. The undo for the views and the table is at the end of the SQL file. Orion's saved answers stay.

## Risks / concerns

- Severity: medium. If step 5 is missed, the second turn cannot save. The run fails, tries once more that day, and stops. Mitigation: check `python -P -m orion.dig help` in the harness for `look-back` first.
- Severity: low. Running `2026-11-16_grant_orion_readonly_organ_roundup.sql`, `2026-12-06_grant_orion_readonly_rhythm_sources.sql` or `2026-12-11_orion_scope_grammar_acts_hide_replica_plans.sql` again undoes part of the new SQL. Mitigation: run the new file again after any of them. Its header says so.
- Severity: low. An act that is still unanswered at 20:00 is not asked about again. The read-only report shows how many were drawn and how many were answered.
- Severity: low. A line that is only `EOF` inside Orion's words would end the answer early. Orion can save again the same day.
- Severity: low. Orion's words also appear in the ordinary turn records, as with any turn.

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/6062

🤖 Generated with [Claude Code](https://claude.com/claude-code)
