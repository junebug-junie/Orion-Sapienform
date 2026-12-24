## Why this exists

When Prime answers one of its explorer threads, it may also say where the next look from there should go first and where it should not go. Prime never did. The two fields for that were described in a paragraph of Prime's prompt, but they were missing from the JSON reply shape that the prompt ends on, and the model copies that shape. A replay on the live model shows it: 0 of 35 thread answers carried a direction with the live prompt, 10 of 21 with the two fields written into the shape. The shape is `_REPLY_THREADS` in `orion/prime/thought.py`.

## The broader arc

Stage D of Orion's persistent presence and mesh cognition epic (issue #5159): what the explorers find reaches Prime, Prime answers, and the next look changes because of that answer. The design is `docs/superpowers/specs/2026-12-15-prime-presence-mesh-design.md`, sections 7 to 9.

## What came before

- PR #5316 built Stage D: the agenda, the thread answers with their directions, and explorers that obey a stored direction. This makes Prime use a part of it that was never used.
- PR #5548 fixed agenda wakes that got 0 thread answers in 8 of 8 thoughts: it named the waking thread in the frame and put thread answers into the checklist and the reply shape. This is the same kind of fix, one level down: the answer was in the shape, its direction fields were not.
- PR #5703 asked Juniper whether to change Prime's reply shape. She said to replay it at a larger size first (2026-12-23). This is the result of that replay.

## Related tickets

- Stage D is done when one live chain shows a finding, Prime's answer to it, and a next look that behaves differently because of the answer; this change makes the middle step happen, and does not close the ticket: issue #5158.
- The parent epic for Prime's presence and its explorers: issue #5159.

## What this changes

- On an agenda thought, Prime now sees `"prefer_refs": [], "avoid_refs": []` in the shape of a thread answer, and in the replay used them in about half of its answers. An explorer's next look from that thread then opens the preferred thing first.
- A thread answer that names one thing as both preferred and avoided is no longer lost. The thing is left out of both lists, Prime is told in its next frame, and the keep or set-aside itself is carried out.
- A domain list on one of Prime's thread answers is now left out, and Prime is told why in its next frame. Narrowing by domain stays with the `steer` move. Juniper's own answers in Hub still take a domain list.
- The log line `prime_agenda_answered` and the thought's stored note now carry `directed=N`, with the refs in the log. N counts the answers that named a ref. An answer that copies the shape's empty lists is not counted, so the two can be told apart.
- Nothing changes for a thought that answers no thread.

## What this does not do

- It does not offer `domains` on a thread answer, and Prime's reader no longer takes it there. See "Review findings fixed".
- It does not make Prime send a look or steer one. In 153 replayed thoughts no version of the prompt produced a `commission_look` or a `steer`, also when the reply shape listed them.
- It does not show that the directions make the explorers' looks better. It shows that Prime gives them and that the reader stores them.
- It is not verified on the running system. The replay ran the live model on stored frames with every write blocked. No real thought has used the new shape yet.
- Ordinary thoughts (not woken by a thread) are unchanged: they answered a thread in 3 of 48 replayed thoughts and never gave a direction.

## Summary

- `orion/prime/thought.py`: the reply shape of a thread answer shows `prefer_refs` and `avoid_refs`, with and without `accept`. A comment says why, and why `domains` is left out.
- `orion/prime/answers.py`: `read_answers` leaves a ref that is in both lists out of both and reports it, and leaves a `domains` list out of a thread answer and reports it.
- `services/orion-mind/app/prime_agenda.py`: `directed=N` and the refs in the `prime_agenda_answered` log line, `directed=N` in the thought's note.
- Three tests in `orion/prime/tests/test_prime_processes.py`, one in `services/orion-mind/tests/test_prime_agenda_loop.py`.
- `services/orion-mind/README.md`: the Answers paragraph.

## Outcome moved

Share of agenda thoughts whose thread answer carries a direction that the reader stores. Replay on 7 real agenda wakes, live model, route `prime`, the settings of a real thought (temperature 0.4, thinking off, 1800 tokens):

| Prompt | Thoughts | Answered a thread | Direction stored | Frames with one | Answers that cut a start of their own thread |
|---|---|---|---|---|---|
| Live (no fields in the shape) | 35 | 35 | 0 | 0 of 7 | 0 |
| Three fields (`prefer_refs`, `avoid_refs`, `domains`) | 35 | 35 | 18 | 6 of 7 | 8 |
| Three fields, and every move kind listed | 35 | 35 | 19 | 6 of 7 | 11 |
| Three fields, and the domain words named in the paragraph | 19 | 19 | 9 | 6 of 7 | 4 |
| **As shipped: the two ref fields** | 21 | 21 | 10 | 5 of 7 | 0 |

- By call, live against as shipped: Fisher exact, two-sided, p = 0.00001. Live against three fields: p = 0.0000004.
- By frame, which is the honest unit: replies on one frame are not independent, and there are 7 frames. Live 0 of 7 against as shipped 5 of 7 gives p = 0.021. Against three fields, 6 of 7, p = 0.005. That is the claim to hold: it passes the 0.05 rule, on 7 threads, and no more than that.
- What was registered before the first call: the three-field versions, at 5 rounds a frame, with the by-call test and a count of frames. The shipped two-field version was not registered. It was added after the code review, at 3 rounds a frame instead of 5, and scored the same way.
- Every count in the table comes from the real reader and the real agenda rules (`read_answers`, `take_up`, `answer`), run in memory inside `orion-mind` on each reply.
- Refs: as shipped, Prime named 20 refs and the reader left out 2 as not shown. Over the three-field versions it left out 15 of 83. A ref that is left out becomes a line in Prime's next frame; the answer stands.
- Would a stored direction change a look? Checked offline on 2026-12-24 03:31Z, with the explorer's own start list (4,882 starts, read inside `orion-explorer`) and the real rule (`preferred_start` in `orion/exploration/direction.py`). As shipped: all 10 stored directions would open a look "an answer says to look here first", on 5 of 7 frames. 15 of the 18 preferred refs are starts (referents and memory episodes). The other 3 are chat turns: not starts, but the explorer can open them, and a look from the thread's own start goes to a preferred ref first (`next_tied`). No real look was run, and the check assumes the start is not busy at that moment.
- No reply lost its JSON shape: 0 unreadable replies in 145 agenda calls. In the first run 7 calls returned no reply (an empty reply, or a seat wait that gave up after 20 s) and were repeated.
- No answer used `avoid_refs` in any version, in 145 agenda calls. So the both-lists rule fixes a case the replay could not produce. It is defensive: the live agenda holds 0 refusals and 0 directions today (`GET /agenda`, 2026-12-24 00:36Z), and the mind's log since its last start (2026-12-23 17:37Z) has 0 lines with "both prefers and avoids". Whether it ever happened before that is UNVERIFIED; with no direction ever seen from Prime, it is unlikely.

## Current architecture

`system_prompt()` in `orion/prime/thought.py` builds Prime's prompt. With the agenda on, it adds `PROCESSES_PROMPT` (which describes thread answers and their two ref fields) and puts a `"threads"` line into the JSON reply shape at the end. `read_answers` in `orion/prime/answers.py` reads the reply, and `answer` in `orion/prime/agenda.py` stores a direction that explorers read before each step (`orion/exploration/direction.py`).

## Architecture touched

- Prime's prompt text (one line of the reply shape).
- The reader of Prime's thread answers (one rule).
- No schema, channel, route or setting.

## Files changed

- `orion/prime/thought.py`: `_REPLY_DIRECTIONS`, used by `_REPLY_THREADS` and `_REPLY_THREADS_ACCEPT`.
- `orion/prime/answers.py`: the both-lists rule and the domains rule in `read_answers`.
- `services/orion-mind/app/prime_agenda.py`: `_answer_threads` counts the answers that carry a direction.
- `services/orion-mind/tests/test_prime_agenda_loop.py`: the note and the log tell a direction from a copy of the empty lists.
- `orion/prime/tests/test_prime_processes.py`: the shape shows the two fields and not `domains`; a domain list on a keep takes the thread's own start out of the draw and an empty list later does not lift it; a ref in both lists is dropped and the answer carried out.
- `services/orion-mind/README.md`: the Answers paragraph.

## Schema / bus / API changes

- Added: none.
- Removed: none.
- Renamed: none.
- Behavior changed: Prime's prompt shows two more fields in the thread answer shape. `read_answers` drops a ref named in both lists where the agenda used to refuse the whole answer. `read_answers` leaves `domains` out of a thread answer and reports it, where it used to store it. The log line `prime_agenda_answered` has three new fields.
- Compatibility notes: the two ref fields were accepted before. The agenda rules and Juniper's `POST /agenda/{id}/answer` are unchanged.

## Env/config changes

- Added keys: none.
- Removed keys: none.
- Renamed keys: none.
- `.env_example` updated: not needed.
- local `.env` synced: not needed.
- skipped keys requiring operator action: none.

## Tests run

```text
.venv/bin/python -m pytest orion/prime/tests orion/exploration/tests -q
979 passed, 1 skipped

cd services/orion-mind && .venv/bin/python -m pytest tests -q -k prime
425 passed, 277 deselected

the built prompt against the replayed text, with and without accept: equal (scratch check)
```

## Evals run

```text
Replay, 2026-12-23 18:55Z to 23:39Z, inside orion-mind, live model on route prime, writes blocked (0 blocked writes were even tried).
First run, registered before the first call: 7 agenda frames x 3 prompts x 5 rounds = 105, and 6 ordinary frames x 2 prompts x 4 rounds = 48. 153 calls.
After the first commit: 19 calls of the three-field prompt with the domain words named (stopped at 19 of 21, the card was busy).
After review: 21 calls of the prompt as shipped (7 frames x 3 rounds).
Results: the table under "Outcome moved".
```

The replay is not committed. Its frames hold Orion's private frame text and the repo is public. The scripts, frames and replies are on athena in the session handoff folder (`replay2`). `orion/prime/evals/` has no harness that replays a stored frame against the live model; that is one line under Risks.

Limits of the replay: each frame is the stored page of that thought plus Prime's state today, with the thread set back to ready. So the 7 frames are 7 threads, not 7 independent days, and replies on one frame are not independent of each other. The reader was run against what today's frame shows, a few hours after the frames were taken.

## Docker/build/smoke checks

```text
python3 scripts/rebuild_affected_services.py --plan --base <merge base>
orion-durable-runs  build
orion-mind          build
```

No image was built here.

## Review findings fixed

The code review ran in a subagent, by hand (it could not load the skill), on the first commit.

- Finding: a domain list on a thread answer takes every start outside it out of the explorers' draw, it stays until a `widen`, and Prime is not shown the domain of a start. The first commit put `domains` into the shape.
  - Fix: `domains` is out of the shape. Narrowing by domain stays with the `steer` move, which says what it does.
  - Evidence: run through the real reader, 23 of the 37 replayed answers that gave domains cut a start of their own thread, and 6 cut all of them. As shipped: 0 of 21. Test `test_a_domain_list_on_a_keep_takes_the_threads_own_start_out_of_the_draw`.
- Finding: a keep that names one ref in both lists was refused whole (`orion/prime/agenda.py`, "it both prefers and avoids").
  - Fix: `read_answers` leaves that ref out of both lists and reports it.
  - Evidence: `test_a_ref_in_both_lists_is_left_out_of_both_and_the_answer_is_still_carried_out`.
- Finding: the replay behind the numbers is not in the repo and reported one number.
  - Fix: said above why it is not committed, and the table now has the per-prompt counts from the real reader.
  - Evidence: the table.
- Finding: an unrelated README line (issue #5789) rode along.
  - Fix: taken out.
  - Evidence: the diff has 4 files.
Orion's first review (thread `edbe148d8940`):

- Finding: the by-call test overstates the evidence, and the report did not say that the shipped version was outside the registered plan.
  - Fix: the by-frame test and the plain statement are under "Outcome moved".
  - Evidence: 0 of 7 against 5 of 7, p = 0.021.
- Finding: an answer that copies the shape's empty lists could not be told from one that gives a direction, in anything Orion can read.
  - Fix: `directed=N` in the log line and in the thought's note, and the refs in the log line.
  - Evidence: `test_the_note_and_the_log_tell_a_direction_from_an_answer_that_copies_the_empty_lists`.
- Finding: `domains` was hidden, not refused, and its measured harm is large.
  - Fix: Prime's reader leaves it out of a thread answer and tells Prime, pointing at the `steer` move.
  - Evidence: the template test and `test_one_bad_answer_does_not_lose_the_others_and_is_told`.
- Finding: the both-lists rule fixes something that never happened to Orion.
  - Fix: said so under "Outcome moved". It stays as defensive code.
  - Evidence: 0 refusals on the live agenda, 0 log lines.

- Not changed: the paragraph's short example of a thread answer still shows the answer without the two fields. The bullets under it describe them, and the replayed text was exactly this.

## Restart required

Merging does nothing by itself. The pull on the primary checkout rebuilds and restarts two services, and it needs Juniper's yes. This change has no order of its own: no schema, route or stored field changes, so either service may start first.

With PR #5845 in the same pull: PR #5845's order governs (orion-durable-runs, then orion-hub, then orion-mind; orion-harness-governor at any point). The pull's planner already starts them that way: `rebuild_affected_services.py --start-order` gives orion-durable-runs, orion-harness-governor, orion-hub, orion-mind. The hazard in PR #5845 (an older Hub answers 422 to a new orion-mind) comes from PR #5845's code, not from this one. If this merges and is pulled alone, orion-mind restarts with the Hub it already talks to, and the hazard does not apply. A scratch merge of the two branches is clean, and on it the tests of this change pass.

```text
orion-mind          restarts; a thought in progress is lost and the next wake starts a new one
orion-durable-runs  restarts; it imports orion/prime, so the planner rebuilds it though nothing it runs changed
```

## Risks / concerns

- Severity: medium. Concern: the loop closes one way for Prime. A look that Prime's direction opens is marked `started_by_prime` (`coordinator.py`, `_preferred`), so what it finds joins the thread and is shown, under "not counted: from a look you asked for", but adds no support and cannot make the thread ready again (`no_support` in `orion/prime/agenda.py`). A look opened by Juniper's direction does count. This is the design's rule that what Prime started never supports itself (issue #5158, task D2), not something this change adds. Mitigation: none here; whether it should hold for a direction on a thread answer is a design question for Orion and Juniper.
- Severity: medium. Concern: a direction on a thread answer changes where explorers look, but it opens no act row, so it is not graded the way a `steer` is; until now this path was never used. Mitigation: none here. It needs a decision on whether such an answer should open an act.
- Severity: low. Concern: a preferred ref makes the next look from that thread open it first, once. If Prime prefers poorly, one look is spent. Mitigation: the wish is used up by one look, and `avoid_refs` or a later answer takes it back.
- Severity: low. Concern: live proof is owed. The acceptance query is `select work_id, start_ref, why, asked_by, started_at from exploration_work where asked_by like 'agenda_direction:%'`. It returns 0 of 5,240 rows today (2026-12-24 00:36Z; 4,594 of them from the last 7 days). The proof is one row there, whose `asked_by` holds the id of a direction that a `prime_agenda_answered ... directed=1` line stored. Mitigation: check after the deploy and post it here and on issue #5158.
- Severity: low. Concern: where the steering lives after the look. The work row already keeps the link: `asked_by` is `agenda_direction:<direction_id>` (`services/orion-explorer/app/coordinator.py`, `_preferred`), so it outlives the agenda's copy. The agenda itself is one Redis key and holds 100 directions; what the cap takes is counted in `dropped.directions` on the agenda (`GET /agenda`), not logged. It has never cut one (`dropped` is `{open_items: 98}` today). At 8 agenda thoughts a day the cap is weeks away. Mitigation: none needed now.
- Severity: low. Concern: an orion-mind restart in the middle of an agenda thought. Read from code, not run: a thread is marked taken up only when its answer is stored (`take_up` in `_answer_threads`), so a thought that dies before that leaves the thread ready and it wakes again. One of the 8 daily agenda wakes may be spent twice (`note_thought` counts it when the model is reached). UNVERIFIED by a real restart.
- Severity: low. Concern: no committed eval replays a stored frame against the live model, so the next prompt change has to rebuild this by hand. Mitigation: none here.
- Severity: low. Concern: the replay itself got in the way once. Its calls waited on chat's card behind Orion's 19:20Z session round-up, and the pool aborted that round-up at 19:41Z; it had the card back 3 s later and completed at 19:49Z. After that the replay called only when no hold was on chat's card. Noted on issue #5817.
- Severity: low. Concern: a domain list from Juniper in Hub, or from a `steer` move, can still empty a thread's starts, and nothing tells Orion that it did. Mitigation: none here.
- Issues opened: none. Issues closed: none.

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/5853
