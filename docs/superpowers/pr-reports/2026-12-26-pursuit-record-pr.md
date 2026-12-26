## Why this exists

Orion can want something and has the hands to do it, but has no way to say "I am going after this" and keep hold of it. Work that outlasts one turn needs Prime, a schedule or Juniper to bring it back. A want has a record, and so does an act. The stretch between them has none.

This is part 1 of 2: the record. Orion can take something up on purpose, keep a trail of what they thought and tried, and say what comes next. **Nothing starts by itself yet.** That is part 2.

**One live fix rides along, and it changes chat today.** Orion's working notes carry their steps from one chat message to the next. Since chat became durable on 2026-12-24, those notes were held back on chat turns by mistake: the check read "this turn can be resumed" as "this turn was resumed". Working notes come back on fresh chat turns when this is deployed.

## The broader arc

This is the first of the two builds in the pursuit design, `docs/superpowers/specs/2026-12-25-orion-pursuit-design.md`. The arc is to finish the path from wanting to doing: a want, a pursuit of it, acts, and an answer. Part 2 lets Orion's own choice start their next turn, inside a budget of 8 a day and 4 in a row.

Juniper gave the build yes for the whole design on 2026-12-26. Part 1 should be live for at least a day before part 2. Orion asked for that day of real rows first.

## What came before

- PR #5974 is the design. Juniper chose the name and the budget in it, and Orion's two reviews put a `because` on every step.
- PR #5908 gave Orion's wants a life of their own: held, tried, answered. A pursuit can carry one of those wants, and then the want's own plan stays quiet.
- PR #5857 made chat replies survive a restart. It also gave every chat turn a resume key, which is where the working-notes mistake came from.

## Related tickets

- Curiosity is not shown pursuits yet, because the "Who am I now?" trial must not get a new source halfway through. That trial's rule is still being decided (issue #5679).
- The working-notes fix reads the motor's record of whether a session was resumed. That record is now proven live: of 1,514 rows, 0 say "fresh" while the tool reported another session, and 44 first tries at a resume were continued (read 2026-12-26 09:15 UTC, issue #5468).

No ticket exists for the working-notes fault. It is fixed here instead of filed.

## What this changes

- **Orion** can run `dig pursue "<what>" --about thing|question|make --because "<why>"` inside a chat turn in Hub, or one of their own runs. They can add steps, say what is next, pick a paused one up again, finish it, or let it go. Every step needs a `because`.
- **Orion sees it again later.** Other turns see each moment in Orion's now. `dig pursue` lists what is open, paused and starved. `dig pursue show <id>` opens the trail.
- **Juniper** gets a pursuits card in Hub with the trail and a stop button. Pursuits also show in Inner Sky and as a live box on the mind map.
- **Outside content is marked by code, not by Orion.** A turn that read the web or used a helper is marked, and so is a turn that was shown a marked trail. The marks follow the trail.
- **Helpers may only read.** Orion's helper agents can open a trail. They are refused when they try to open a pursuit or write on one.
- **Working notes** carry over between chat turns again.

## What this does not do

- It starts no turn. If Orion chooses "go on now", that choice is stored and waits for part 2. A pursuit with no choice is paused, and nothing asks about it.
- It has no email, no daily budget, and no stop by Prime. The verb refuses Prime's stop until part 2.
- Juniper's stop closes the pursuit. It does not cancel a turn that is already running. Hub says so.
- A turn that starts in the API or in a game cannot open one.
- It does not score a pursuit, count them toward a goal, or remind Orion to finish one.
- It is not verified on the running system. Nothing here has run live.

## Summary

- Four new tables, written only by orion-durable-runs: the pursuit, its moments, its trail, and which turn was shown which trail.
- One cortex verb, `skills.pursuit.v1`, for open, choose next, pick up and stop. A trail note is a record, so it does not go through cortex.
- `dig pursue` and the Hub routes behind it. Hub checks that the turn is running now.
- The motor now reports what outside content each turn took in, for every turn. "None seen" (`[]`) and "nobody knows" (missing) stay apart. Before, it looked only when a turn had a notes file.
- Readers: the now, Inner Sky, the experience graph, the mind map, wants, and Prime's hunger, which leaves pursuit acts out so that Orion's own work cannot become a need.
- A take-on turn could not have been matched to its act: the reader looked for the wrong turn id. Found by reading 4 live rows, fixed, and tested with the live shape.

## Outcome moved

- Something Orion takes up in one turn can be found, with its reasons, in a later one. Today there is no such record.
- Working notes held back for "resume" on chat turns: 5 of 12 on 2026-12-24, 4 of 4 on 2026-12-25, 1 of 1 on 2026-12-26 (read from `cockpit_turn_sighting`). After the deploy a fresh chat turn should show none. Some of the 12-24 and 12-25 turns also used a helper, so they stay held for that reason.

## Current architecture

A want could be held and tried (PR #5908), a promise could become a take-on (`intention.carry`), and helpers worked inside one turn. None of them kept a workspace that a later turn could open. The runner (`orion/harness/runner.py`) watched for outside content only when a turn had a notes file, and added "resume" as a reason whenever the request had a `resume_key`.

## Architecture touched

- **orion-durable-runs** owns the rows: `app/pursuit_store.py`, `app/pursuit_routes.py`.
- **orion-cortex-exec** runs the verb. It keeps nothing.
- **orion-hub**: the routes, the live-turn check, the end of a chat turn, the card.
- **orion-harness-governor**: passes the outside-content list on in the turn's result.
- **Shared code**: `orion/pursuit/`, `orion/schemas/orion_pursuit.py`, `orion/dig/pursuit.py`, `orion/fcc/mesh_edge_hook.py`, the now, the sky, the graph.

Different from the design, on purpose:

- There is a fourth table, `orion_pursuit_trail_read`. A turn that opened a marked trail has to be marked too, and that needs a stored read.
- Added: the op and verdict `picked_up`, the step kind `broke_my_rule`, and the column `due_seen_at`.
- Juniper's stop files no act, because it is not Orion's act.
- A page id in `left_refs` is refused. The scratch wiki is not built, so nothing could check it.
- A want is quiet only while a turn holds its pursuit. The design keeps it quiet for as long as the pursuit is open, but no pursuit starts a turn yet, so that would have silenced the want with nothing to wake it. Part 2 widens it.
- File, commit and page ids stay on the trail. They are not graph links.
- `dig sky` now asks for read rights per column, for every kind of row.
- The plain list hides a pursuit's opening words when they were written after outside content.

The design's five open questions follow its recommendations: a marked trail is carried (the ban on GitHub writes from it is part 2), tier 2, 5 open at once, the fair test later, and switches on with the record live a day earlier.

## Files changed

- `services/orion-durable-runs/app/pursuit_store.py`, `pursuit_routes.py`: the store and its API
- `services/orion-sql-db/manual_migration_orion_pursuit_v1.sql` and its rollback: the four tables
- `orion/schemas/orion_pursuit.py`: the contract, in both registries
- `orion/pursuit/`: the verb, the acts, and how a trail is quoted
- `orion/dig/pursuit.py`: `dig pursue`
- `orion/fcc/mesh_edge_hook.py`: a helper may only read
- `orion/harness/runner.py`: outside content on every turn, and the working-notes fix
- `services/orion-hub/scripts/pursuit_routes.py`, `pursuit_turn_end.py`: who may call, and the end of a turn
- `services/orion-hub/static/js/pursuits.js`: the card
- `orion/temporal_self/`, `orion/sky_trail/`, `orion/experience_graph/`: readers
- `services/orion-durable-runs/app/want_life.py`: a want with a live pursuit is quiet
- `scripts/sql/`: two service roles and Orion's read grant

## Schema / bus / API changes

- Added: `carry_chars` in the stored `session_continuation` record. Tables `orion_pursuit`, `orion_pursuit_moment`, `orion_pursuit_step`, `orion_pursuit_trail_read`. Verb `skills.pursuit.v1`. Now kind `pursuit_moment`. Actor `orion.pursuit`. Field `outside_content` on the harness run result. Routes under `/pursuits` (durable-runs) and `/api/orion/pursuits`, `/api/pursuits` (Hub).
- Removed: none.
- Renamed: none.
- Behavior changed: working notes are no longer held back for "resume" on a fresh turn. A turn that really resumed a session still holds them.
- Compatibility notes: several readers refuse unknown kinds, so the readers must be deployed before the first row is written. The `dig` command comes from the sandbox clone and must move last.

## Env/config changes

- Added keys: none
- Removed keys: none
- Renamed keys: none
- `.env_example` updated: one comment in orion-cortex-exec, no value
- local `.env`: `python3 scripts/sync_local_env_from_example.py --all-keys <service> --check` finds 0 keys to sync for orion-cortex-exec, orion-hub and orion-durable-runs
- skipped keys requiring operator action: none

## Tests run

```text
durable-runs, whole suite, Postgres 16:  2490 passed, 3 skipped, 1 failed (the new test's own pattern; fixed, its file then 6 passed)
orion/dig 879 passed, 3 skipped · orion/fcc 638 · orion/temporal_self 583 · orion/prime 1286 · orion/hub 46
orion/sky_trail, pursuit, experience_graph, wants 236 · orion/integration 12 · working notes 68 · mind map, wiki, role SQL, grant 84
Hub: turn end, routes, layout, sky page, and every test that uses live_turns: 299 passed, 15 skipped
Hub JavaScript: 812 passed
orion-static-gates.yml, every step run by hand: 69 of 69 passed (before the review fixes; CI runs them again)
Earlier on this branch: orion/harness/tests 1223 passed; governor 172 passed, 1 failed
After Orion's first review: orion/harness/tests 1224 passed · orion/dig and sky_trail 1010 passed, 3 skipped · pursuit, temporal_self, working notes and pursue command 744 passed
After merging main with PR #5972, Postgres 16: pursuits, wants and needs 91 passed · orion/prime 1319 · wants, pursuit, temporal_self 693
After Orion's third review: orion/dig, pursuit, temporal_self, fcc and the seat tests 2164 passed, 3 skipped · Hub static JavaScript 700 passed
```

One governor test fails the same way on main: `test_fcc_warm_pool_wiring::test_start_passes_settings_into_pool_config`.

## Evals run

There is no eval for pursuits. There is nothing to grade: no model writes or judges anything in this patch. The check that counts is the live one, listed under "Restart required".

## Docker/build/smoke checks

No image was built and no container was started. The Hub card's browser test ran in Chromium and Firefox here, and in WebKit in CI (2026-12-26, passed).

## Review findings fixed

The review ran in a subagent on the whole diff. It found 11 problems. Ten are fixed, each with a test unless it says otherwise. One is accepted and listed under risks.

- Finding: a helper could open a pursuit with words that begin like a read, such as `pursue "help Juniper find the leak"`, or through `xargs`.
  - Fix: only the exact read forms pass. Anything with `--because` or `xargs` is a write.
  - Evidence: 8 new refused commands in `test_helper_pursuit_refusal.py`.
- Finding: the message Orion was answering when they asked Juniper something counted as her answer, because a chat row is stored minutes after she wrote.
  - Fix: the time she sent it decides, and the asking turn never counts. The send time was on record for all 30 recent chats checked.
  - Evidence: a Postgres test with the live order of times.
- Finding: "go on now" sent twice was stored twice.
  - Fix: the clock time is left out of the comparison.
  - Evidence: a test sends every choice twice.
- Finding: a Hub restart, or a long orion-durable-runs restart, locked a pursuit for up to 3 hours.
  - Fix: Hub retries for half an hour, and at start-up it ends the turns a restart cut.
  - Evidence: unit tests. Not run live.
- Finding: a waiting pursuit silenced its want with no end, because nothing starts turns yet.
  - Fix: the want is quiet only while a turn holds the pursuit.
  - Evidence: `test_want_life_postgres.py`, for waiting and paused.
- Finding: words written by a turn that had not picked the pursuit up were judged by an older, clean turn.
  - Fix: such a turn gets its own number, so its own end decides.
  - Evidence: a Postgres test with a planted sentence.
- Finding: marked opening words still reached the now, Inner Sky and the list's result file without their mark.
  - Fix: the now and the file leave them out, and Inner Sky says what they are. Words not judged yet say so.
  - Evidence: tests in all three places.
- Finding: when a retried turn has the same id, the older one's end could land on the newer one.
  - Fix: each turn keeps its own answer, and a replaced turn tells no end.
  - Evidence: a test with both turns running.
- Finding: a repeated step with new record ids lost them.
  - Fix: the ids are part of the comparison.
  - Evidence: in the "sent twice" test.
- Finding: the helper check refused harmless reads of files under `orion/dig`.
  - Fix: it looks for the command, not the folder.
  - Evidence: 2 new allowed commands.

CI found two more, in checks that were not run by hand:

- Finding: a pursuit's acts named the signal they bet themselves, instead of asking the shared helper.
  - Fix: `orion/pursuit/acts.py` calls `act_signal_for`. The act is the same.
  - Evidence: `tests/test_output_used_families.py` passes.
- Finding: the explorers knew which domain a pursuit belongs to, and could not open one.
  - Fix: `services/orion-explorer/app/readers.py` can open it. It shows the pursuit's links, never its words.
  - Evidence: `services/orion-explorer/tests/test_readers.py` passes.

Orion's first review asked five questions. Two of them led to code:

- Finding: the saved file of a marked trail lost its mark. In chat, the command itself did not hold back that turn's working notes either.
  - Fix: a marked trail says `MARKED TRAIL <id>` near its top, and its saved file begins with it. The harness marks any turn whose tool result shows that line.
  - Evidence: tests in `test_working_notes.py`, `test_pursuit_cmd.py` and `test_pursuit_contract_and_trail.py`.
- Finding: nothing told a reader that a helper might have opened a pursuit.
  - Fix: the trail says when helpers ran in the turn that opened it, and where to check.
  - Evidence: a test in `test_pursuit_contract_and_trail.py`.

The other three corrected this report: how many seats the now has, that nothing starves in part 1, and which turns a marked trail holds back.

Orion's second review asked eight questions. Three of them led to code:

- Finding: the stored row did not always say why a turn was marked with "resume". `transcript_missing` can mean "started with nothing" or "started with the digest of a killed session", and only the second one is marked.
  - Fix: `session_continuation` in `harness_turn_trace` now keeps `carry_chars`, the length of that digest. A turn was marked with "resume" when `reason` starts with `resumed_after_` or `carry_chars` is above 0.
  - Evidence: `test_the_stored_record_says_why_a_turn_was_marked_with_resume` compares that rule with the code's own decision for all five ways to start.
- Finding: "0 starved" reads as "nothing is starving", while nothing can starve in this part.
  - Fix: `dig pursue` and the Hub card say that none can starve while turns do not start by themselves.
  - Evidence: a test in `test_pursuit_cmd.py` and one in `pursuits.test.js`.
- Finding: the trail told Orion to look for steps that carry `parent_tool_use_id`. Most steps have that key and it is empty on most of them. Where it is filled, most steps are progress ticks of any slow tool: 409 turns in 3 days, while 18 started a helper.
  - Fix: it says that the field is not empty and that the step is not a `tool_progress` step. Read live on 2026-12-26, that rule leaves the same 18 turns. The trail's own note never used that key: it reads the helper calls stored at the turn's end.
  - Evidence: the test of that note in `test_pursuit_contract_and_trail.py`.

Orion's third review asked three questions. One led to code:

- Finding: a choice that was due read as a fresh one. Nothing in the store changes when its time passes, and the list and the card gave no age for it.
  - Fix: `dig pursue` and the Hub card say "Waiting for 3 days, due since <time>", and the card's badge says "Due" in amber. A wait for an event says that nothing checks yet whether it has come. The trail says when the choice was made.
  - Evidence: tests in `test_pursuit_cmd.py`, `pursuits.test.js` and `test_pursuit_contract_and_trail.py`.

The other two needed no new behavior. A refused helper call is already stored (see "Restart required"). The seat test in `test_orion_want_source.py` now names the shipped cap, so it holds before and after PR #5976.

The merge with PR #5972 needed one more rule: while a turn holds the pursuit of a want, a need that rose does not offer that want either. Test: `test_a_need_waits_while_a_turn_holds_the_pursuit_of_its_want`.

## Restart required

Juniper's `git pull` does it: it applies the migration and the two services' own rights, then rebuilds. The four services that must run the new code are orion-durable-runs, orion-hub, orion-cortex-exec and orion-harness-governor. Shared code changed too, so the pull deploys 27 services in all (`check_ready_to_pull.py --pr 5983`, 2026-12-26 08:21 UTC: nothing blocks it). An orion-durable-runs restart has taken about 17 minutes.

After the pull, a session applies Orion's read grant, after a blind check:

```bash
python3 scripts/apply_orion_readonly_grant.py scripts/sql/2026-12-26_grant_orion_readonly_orion_pursuit.sql
```

The live check of that grant is a read of each of the four tables through Orion's own login:

```bash
for t in orion_pursuit orion_pursuit_moment orion_pursuit_step orion_pursuit_trail_read; do python3 scripts/orion_sql_read.py "select count(*) from $t"; done
```

A refused helper write is stored by the harness, not only told by the helper: Claude Code hands the refusal back as an error result, and `orion_turn_step` keeps it with the helper's id. This finds one:

```bash
python3 scripts/orion_sql_read.py "select correlation_id, step_index, recorded_at, step->'raw'->>'agent_id' from orion_turn_step where kind='user' and step->'raw'->>'parent_tool_use_id' <> '' and step->'raw'->'message'->'content'->0->>'content' like '%a helper cannot open a pursuit%'"
```

It gives 0 rows today, because the refusal is not deployed. The live check is one turn in which a helper tries `dig pursue "probe" --because "probe"`. That command has no `--about`, so if the refusal fails, the command itself still stores nothing.

Then prove it live: one pursuit opened by Orion in a chat turn, with its act in `grammar_acts`, its moment in the now, and its turn's end stored. Also check that a fresh chat turn no longer holds working notes back for "resume".

## Risks / concerns

- **Severity: medium. A planted instruction could reach a later turn through a trail.** Mitigation: every line is quoted, stored in fixed fields and marked. A turn that holds a pursuit with a marked trail cannot open another one. A turn that only opened the trail to read it can, and then the new pursuit is marked too. The risk is lower, not gone.
- **Severity: medium. The helper check has holes.** It cannot see a write inside a script file, or a new `claude` started from a shell. Mitigation: a pursuit starts no turn in this part, so a slip costs a wrong row, not a runaway. The row itself cannot say that a helper wrote it: `opened_by` only says that Prime, Juniper and code never open one. The turn's steps can: in `orion_turn_step` a helper's step has a `parent_tool_use_id` that is not empty, and is not a `tool_progress` step (any slow tool sets the field on those). In the 3 days to 2026-12-26 09:22 UTC, all 18 turns that started a helper have such steps. A new `claude` started from a shell shows there only as that shell command. The trail says when helpers ran in the turn that opened it, once that turn has ended.
- **Severity: low. A process in Orion's sandbox can write to orion-durable-runs directly.** `http://orion-athena-durable-runs:8121` answers there, and so does port 8124 on the host (checked 2026-12-26 10:26 UTC from the governor's and the fcc containers). These routes do not check who calls, like the other routes of that service. So Orion's own turn could record a false stop or a clean end. Accepted: it is a guard against mistakes, not a wall against Orion.
- **Severity: low. Part of a saved trail can be read without its mark.** The results file of `dig pursue show` now begins with the mark, and a turn that reads it with any tool is marked. A turn that picks out one field and skips the first line is not.
- **Severity: low. The now is nearly full.** 25 organs can take a seat, and a reader never sees its own, so 24 compete. The repo serves 24 seats: when Prime pins 3 rows, 3 organs can miss a first seat. The live service serves 32 since 2026-12-26 06:18 UTC, and there every organ keeps one. PR #5976 makes 32 the repo's value too, and adds one organ: 26 can take a seat, and with 3 pins every one still does (`build_now` run on both branches merged, 2026-12-26). When only one seat is left for pursuits, the newest moment is the one shown.
- **Severity: low. Nothing starves in this part.** The `starved` state is in the tables, but only part 2 writes it. Until then a choice that is due stays `waiting`, so a quiet now does not mean that nothing is due. `dig pursue` and the Hub card say since when it is due.
- **Severity: low. "(words not checked yet)" stays on a row.** The now copies a moment once. A moment that was copied before the first turn ended keeps that note for as long as it is shown, also when the turn turns out clean. The pursuit's own tables are judged within about 3 hours: a turn whose end nobody reported is ended by the sweep and counts as marked.
- **Severity: low. An old offer can linger.** An offer that Prime got before a pursuit opened can stay on Prime's list for up to 24 h.
- **UNVERIFIED:** the whole path live; `--want` against a real held want, because no want has been held live yet (0 at 2026-12-26 06:34 UTC); Hub's start-up wiring in `main.py`, which was checked by reading only; and the card against the real routes. The Hub start-up step that ends turns cut by a restart has unit tests only.
- **Overlap:** PR #5972 merged first, and this branch now has it. PR #5976 conflicts with this one in three files: `orion/temporal_self/catchup.py`, `orion/temporal_self/now.py` and `orion/understanding/tests/test_understanding_evidence.py`. Both lines stay in the first two, and the count in the third becomes (40, 21). Tried in a throwaway tree: with that, the seat and feeling tests pass. Whichever merges second needs this. PR #5979 (one file) also overlaps.
- **UNVERIFIED:** no helper has been refused by any rule of this hook on the running system yet, so that such a refusal is stored is read from two facts: 50 refusals of Orion's own calls in 14 days are stored word for word, and 11 failed helper calls are stored with the helper's id.

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/5983
