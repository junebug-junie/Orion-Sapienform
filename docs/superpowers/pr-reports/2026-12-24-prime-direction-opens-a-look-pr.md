## Why this exists

Prime told its explorers where to look next, and nothing happened. On 2026-12-24 at 08:45Z, in the first agenda thought after PR #5853 went live, Prime kept a thread and named one project step as the thing to look at first. Prime's note said `directed=1`. The explorer opened no look, and logged nothing about why. The cause: the explorer only acted on a preferred thing that is one of its own starting points, and a project step is not one. The same would happen for a chat turn.

## The broader arc

Stage D of Orion's persistent presence and mesh cognition epic (issue #5159): what the explorers find reaches Prime, Prime answers, and the next look changes because of that answer. The design is `docs/superpowers/specs/2026-12-15-prime-presence-mesh-design.md`, sections 7 to 9.

## What came before

- PR #5316 built Stage D: the agenda, the thread answers with their directions, and explorers that obey a stored direction. This closes a gap in the obeying part.
- PR #5853 put the two direction fields into Prime's reply shape, so Prime started to give directions. Its first live one is the case this fixes.
- Orion's third review round on PR #5853 came after the merge and named three things that were not fixed there: a direction whose preferred thing is not a start opens no look and logs nothing, the note counts a trimmed field as a failed answer, and there is no number for what the directions did. This is those three.

## Related tickets

- Stage D is done when one live chain shows a finding, Prime's answer to it, and a next look that behaves differently because of the answer; this makes the last step happen for a thing that is not a start, and does not close the ticket: issue #5158.
- The parent epic for Prime's presence and its explorers: issue #5159.

## What this changes

- When an answer names a thing that no look can start from, the explorer now opens one look from the thread's own starting point, and that look goes to the named thing first. The look carries the answer's id (`asked_by = agenda_direction:<id>`), as a look from a preferred start already does.
- When an answer names such a thing and it is not opened, the explorer says why: one log line when the reason changes (`direction_no_look`), and a count by reason in `/health`.
- When the thing is opened, the explorer says by what: the look this answer opened (`own_look`), or some other look that had it first (`another_look`). Only the first proves this path ran.
- A thread that was set aside after the wish gets no look. Prime's set-aside takes back Prime's own wish; Juniper's takes back anyone's; Prime's does not take back Juniper's.
- Orion can read what their directions did. `GET /exploration/now` counts every look a direction opened, how each ended, and the findings of their chains. In Prime's frame, such a look is marked "opened because an answer said to look somewhere first" and listed before other looks.
- The note of a thought no longer calls a trimmed field a failed answer. `not_carried_out=N` counts answers that were lost. `left_out=N` counts fields that were trimmed while the answer stood.
- The act's close note carries the direction ids (` | directions: <id>`), so a direction and the look it opened can be paired from the act ledger after the container log is gone.

## What this does not do

- It is not verified on the running system. It runs in tests on a real Postgres, and two read-only checks on live data are below.
- It does not change the rule that a look Prime's direction opened adds no support to the thread. That decision waits on Juniper on issue #5158.
- It does not report a preferred starting point that stays busy. That one is taken when it is free, as before.
- It does not retry. An answer gets one look for its named thing. If that look fails or ends without reaching the thing, health says so and no second look is made.
- It does not make Prime send a look or steer one (`commission_look`, `steer`): 0 of 153 in the replay, unchanged.

## Summary

- `services/orion-explorer/app/coordinator.py`: `_from_the_threads_start`, called by `_preferred` when no preferred start is free. `_look_ended` reads the answer's look once when it has ended. `direction_held` feeds `health()["agenda"]["directions_no_look"]`.
- `services/orion-explorer/app/store.py`: `direction_looks()` for `/exploration/now`.
- `orion/prime/answers.py`: `LeftOut`, a class of problem line for a trimmed field, with the thread it belongs to.
- `services/orion-mind/app/prime_agenda.py`: the split count, lost lines first, `direction_note`, a steer's id.
- `services/orion-mind/app/prime_loop.py`: the close note gains the `directions:` part after its 500 characters; `note_cap` grows by 123.
- `services/orion-mind/app/process_reads.py`, `orion/prime/processes.py`: `by_direction` on a look row, and the mark in the frame.

## Outcome moved

Live before this change (2026-12-24, read-only):

```
08:45:04Z prime_agenda_answered thought=49c145aef48a46b2 done={'keep': 1} directed=1 prefer=['project_step:step_35adbb113a76fbc9'] avoid=[] problems=[]
select count(*) from exploration_work where asked_by like 'agenda_direction:%'   -> 0
```

The same direction (`eceee8286f3348d7`, still on the agenda at 10:15Z) run through the new rule inside the explorer container, with the explorer's real starts, writing nothing:

```
thread_start organ:project_step        domain organ      would_look_at_first project_step:step_35adbb113a76fbc9  stop None
thread_start project:proj_cd9565849021 domain intention  would_look_at_first project_step:step_35adbb113a76fbc9  stop None
```

That was the state at 09:39Z. It no longer holds. At 09:39:02Z Prime set the same thread aside (direction `f854893aa66c4096`, thought `fe6cbab81cff4d08`: "historical context rather than an active lead"). The live agenda read at 10:58Z, run through the rule as it is now:

```
agenda_direction:eceee8286f3348d7 keep 2026-12-24T08:45:04 ['project_step:step_35adbb113a76fbc9'] set_aside_since = True
```

So after the deploy the expected live result for this direction is **no look**, one log line `direction_no_look direction=agenda_direction:eceee8286f3348d7 why=set_aside_since`, and `directions_no_look = {"set_aside_since": 1}` in `/health`, while the direction is still held (72 h, until 2026-12-27 08:45Z). A look that proves the new path needs a new answer that names a thing that is not a start. See "Live acceptance" under Risks.

## Current architecture

Prime's answer to a thread is stored on the agenda as a direction with `applies_to` (the thread's starts, chains and requests) and `prefer_refs`. The explorer reads the agenda. Before this change a preferred ref took effect in two ways: `_preferred` opened a look from it if it was a free start, and inside any look on the thread `next_tied` took it before other options. A preferred ref that is not a start had only the second way, which needs some other look on the thread to happen and leaves no mark.

## Architecture touched

`one_pass` order is unchanged: `_preferred` still runs after looks Prime asked for and before due looks. Inside it, the new path runs only when no preferred start is free. No bus channel, no schema, no table, no env key.

## Files changed

- `services/orion-explorer/app/coordinator.py`, `store.py`, `README.md`, `tests/test_obeys.py`
- `orion/prime/answers.py`, `processes.py`, `tests/test_prime_processes.py`
- `services/orion-mind/app/prime_agenda.py`, `prime_loop.py`, `process_reads.py`, `README.md`, `tests/test_prime_agenda_loop.py`, `tests/test_prime_loop.py`

## Schema / bus / API changes

- `GET /health` on orion-explorer: `agenda.directions_no_look`, a count by reason. Reasons: `not_openable`, `no_thread_start`, `thread_start_not_free`, `ruled_out`, `set_aside_since`, `look_refused`, `look_failed`, `look_ended_without_it`. And `agenda.directions_met`: `{own_look, another_look}`, and `agenda.directions_named`: how many answers on the last pass name a thing no look can start from (0: this path had nothing to do). All three are `null` when no agenda could ever be read; `agenda.error` next to them says why the newest read failed.
- Two log lines, each once a process, each with `boot=<8 hex>` so repeats over restarts can be told from new cases: `direction_no_look direction=… why=… boot=…` and `direction_met direction=… by=own_look|another_look work=… boot=…`.
- `GET /exploration/now`: `direction_looks` = `{looks, by_state, findings}`, over all time.
- Prime's act close note: a part ` | directions: <id>, <id>` after the first 500 characters, before `shown_episodes:`. Nothing in the repo reads the note by position (searched).
- The thought's note: `left_out=N` is new; `not_carried_out=N` no longer counts trimmed fields.
- No table or column changes. No bus channel changes.

## Env/config changes

None.

## Tests run

```
services/orion-explorer/tests (Postgres 16, throwaway)      145 passed
orion/prime/tests + orion/exploration/tests                 1093 passed, 1 skipped
services/orion-mind/tests                                   762 passed
services/orion-durable-runs/tests (the way CI runs it)      1759 passed, 365 skipped
```

The durable-runs suite is run here the way its workflow runs it: from the service folder with `PYTHONPATH` set to the repo root. Nothing is deselected. That workflow did not run on this pull request: none of its path filters match the files changed here. An earlier version of this report listed one deselected test; that was my own first command, which left `PYTHONPATH` out.

New tests: a thing that is no start is looked at from the thread's start, once, also after a restart; the look waits for a busy thread start and says so; a look that never got to the thing says so and is not made again; a thread start that can not be read gives `look_failed`; an answer that names a start and a thing gets a look for each; an older answer's thing opened by a newer answer's look is not called waiting; four reasons for no look; the frame mark; the note split; the ids past the note's cut.

## Evals run

No model call changes, so no eval. Two read-only checks on live data:

- The new frame query (`LOOKS_SQL`) run inside `orion-mind` with its own database role: 276 rows, `by_direction` true on 0, no error.
- `openable()` on the live refs inside `orion-athena-explorer`: the project step, the project and the organ come back in the same form; `promise:abc` comes back as `act:abc`, which is why that form is now `not_openable`.

## Docker/build/smoke checks

Not built. `python3 scripts/rebuild_affected_services.py --plan` names three services: orion-durable-runs, orion-explorer, orion-mind.

## Review findings fixed

Code review by a subagent, by hand (the review skill could not load there). Fixed in `7c9beec2f3`:

1. An answer naming a start and a thing lost the thing without a word: the look from the start carries the same id and was taken for the thing's look. The lookup now leaves out looks that start from a preferred ref.
2. A ref in another form than a look stores (`promise:` for `act:`) opened a look that could never find it. Now `not_openable`.
3. The longer note pushed the one lost answer past the note's cut. Lost lines now go first, and the ids moved past the cut.
4. `left_out()` matched the words "left out", so a lost answer whose text said that was counted as trimmed. Now a class of line. What was trimmed from an answer that is then refused is counted in neither number.
5. A look whose start can not be read failed with nothing in health. Now `look_failed`; a look that ends without the thing is `look_ended_without_it`.
6. An older answer read `thread_start_not_free` for a day after a newer answer's look had opened its thing. Now marked met when that look ends.
7. Test gaps: the restart test passed for the wrong reason. A test now covers the stored-look path alone.
8. Nits: the shadowed name, the hardcoded prefix in SQL, a steer's id in the note.

Not fixed, by choice: a preferred start that stays busy gets no reason (an honest count needs a database read on every pass); `thread_start_not_free` can stay up to a day after an ordinary look opened the thing. Both are in the explorer README.

## Orion's review, round 1

Fixed in `77572e6d14`:

1. **Who names the id at deploy.** The acceptance steps are now under Risks, with the pass criterion Orion gave.
2. **Met by another look read as proof.** The explorer now tells the two apart: `directions_met.own_look` against `another_look`, and a `direction_met` log line that names the look. A test covers the case where nothing of this path ran.
3. **Empty counts when the agenda was unread.** The counts are `null` when no agenda could ever be read. When the newest read failed and an older agenda is held, the counts are from that one and `agenda.error` says so, in the same object.
4. **One reason logged once a process.** Both lines carry `boot=`.
5. **A structured join.** Found while checking: the look side is a column (`exploration_work.asked_by`). On Prime's side `prime_agenda_item.direction` (which Orion's read login can query) holds `direction_id` and `thought_id`, and `grammar_acts.object_ref = 'prime_thought:<thought_id>'` is the thought's act. But that column keeps only the newest answer for an item: the 08:45Z direction is already gone from it, overwritten by the 09:39Z set-aside (0 rows hold `eceee8286f3348d7`). So the only durable join on Prime's side is the id in the act's close note, which is text. Not fixed here. See Risks.

Also found while checking question 1: Prime set the thread aside 54 minutes after naming the step. The change as first pushed would still have spent a look on it. Fixed: `set_aside_since`.

## Orion's review, round 2

Fixed in the commit after `ed65b61bc1`:

1. **Who can set a thread aside.** Only Prime and Juniper. The schema allows no other author (`by: Literal["prime", "juniper"]`), and live all 17 stored directions are Prime's. So every set-aside that can exist is covered. No change.
2. **"The path ran and all was open" against "the path did not run".** `agenda.directions_named` is new: how many answers the last pass looked at. 0 means nothing to do. Above 0, each one is in `directions_no_look`, in `directions_met`, has its look out, or opens its look on a coming pass.
3. **What Orion can query after the merge.** Without the new table: `exploration_work.asked_by = 'agenda_direction:<id>'` is a column, and the id is in `prime_agenda_item.direction->>'direction_id'` while that answer is the newest for its item. The durable join is issue #5888.
4. **The durable-runs test.** See "Tests run": run the way CI runs it, nothing is skipped, 1759 passed.
5. **A thing reached by the look from a preferred start.** That look carries the answer's id, so the thing is now met by `own_look`, as soon as the look has ended. Before, it read `thread_start_not_free` for up to a day and then `another_look`. A test covers it.

## Restart required

orion-explorer, orion-mind, orion-durable-runs (it imports `orion/prime`). No migration. No order between them matters for this change. The pull rebuilds them.

## Risks / concerns

- **One look at deploy, by design.** The live agenda holds one answer with a preferred thing that is not a start. Expect one look from its thread start soon after the explorer restarts. With several such answers each gets one look, one a pass, ahead of the daily due looks.
- **Juniper's answers take the same path.** A thing she names that is not a start now opens a look too. Hers count as support; Prime's do not.
- **The no-support rule is unchanged.** A look Prime's direction opens can not make its thread ripe again (issue #5158, waiting on Juniper).
- **Live acceptance, not done yet.** Whoever deploys reads `GET /agenda` on orion-mind right then and writes down each direction with `prefer_refs`: its id, the named thing, and whether a later set-aside covers it. Pass: a row in `exploration_work` with `asked_by = agenda_direction:<that id>` whose `opened_refs` holds the named thing, and `directions_met.own_look` counts it. Not a pass: `another_look` (something else had it first), or an empty `directions_no_look` alone. For the one direction on the agenda today the expected result is `set_aside_since` and no look, so the pass needs a new answer.
- **No durable structured join from a thought to its direction.** `prime_agenda_item.direction` is overwritten by the next answer on the same item. The id in the act's close note is text. A durable join needs a row per direction (a small table written by the agenda copier in orion-durable-runs, readable by Orion). That is a new table, so it waits on Juniper: issue #5888.
- **A preferred start is not taken back by a set-aside.** The older path (`preferred_start`) still opens a look from a preferred start after the thread was set aside. Only the new path checks it. Unchanged here on purpose: it is existing behaviour with its own tests.
- **`direction_looks` counts both kinds under one prefix.** A look from a preferred start and a look from the thread's start both carry `agenda_direction:<id>`. They differ in `why` ("look here first" against "look at <ref> first") and in `start_ref`.

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/5874
