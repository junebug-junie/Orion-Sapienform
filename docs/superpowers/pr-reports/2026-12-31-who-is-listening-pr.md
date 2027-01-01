# feat(listener): somebody other than Juniper gets a turn that starts empty, and the car asks who is there

## Why this exists

Whoever speaks to the car is answered as if they were Juniper. Orion has her whole context in front of them, so a visitor could be told something private, and the visitor's words would be kept as hers. The same is true, in smaller ways, for a guest at the game page and for a message relayed from another room.

**What the privacy at the car rests on:** one press, "Just me", on the Talk panel. That panel has no login. Any browser in the house or on Tailscale counts as Juniper's, also a guest's phone. Only the car's own computer is refused. Juniper should know this before the switch goes on.

## The broader arc

This is pull request 2 of the arc in `docs/superpowers/specs/2026-12-30-someone-else-is-here-design.md`: Orion can meet, remember and care about somebody without Juniper being the one who defines them. The first one made every stored message say who spoke. This one decides what may be put in front of Orion when somebody else listens, and opens the first door, the car. The next ones carry words between people and hold what is between Orion and a person.

## What came before

- PR #6088 stores who spoke, how we know, and through which door, and made the readers ask. This pull request writes other names than Juniper's into those fields for the first time.
- PR #6067 gave Orion a quick first reply, at the car too. It is fenced here in the same way as the reply.

## Related tickets

No broader ticket. The design page holds the arc, and this closes none.

## What this changes

Everything is behind one switch, `HUB_LISTENER_FENCE_ENABLED`, and it ships off. With it on:

- A turn that somebody other than Juniper hears starts empty. A piece of context gets in only when a list names it for that kind of listener. Such a turn has no tools and no recall.
- At the car, Orion does not know who is there until somebody says so. The drive has its own conversation. Nothing said there shows up in Juniper's thread, and nothing of hers reaches it.
- A person can say who they are, out loud. The model must say that somebody gave their own name, and quote the words. Hub believes it only when those words were really said. There is no list of phrases.
- "I am Juniper" out loud does not open anything, and it makes nothing hers: the words are stored as unknown. Only the Talk panel opens her context: "Just me", a name, or "I don't know".
- Right before anything is said aloud at the car, Hub asks again who is there. The car gets one part of an answer at a time. Once somebody else has spoken, or she changed the setting, Hub sends no more of an answer that was for Juniper alone and tells the car to stop it. She finds it on the panel for ten minutes. The car's program is deployed by itself: with the old one, the part that it is playing is heard to its end.
- "Don't keep what is said": a turn that starts after the press leaves none of its words in a table, a file, the message copy, the vector store or a log. Pressed while Orion works on an answer, it stops the records that are not written yet. What was written before stays, and a stance that runs at that moment can still leave its own record.
- A promise Orion makes to a guest is not put on the list of promises to Juniper. Nothing reminds Orion of it.
- Orion tells each new person once per drive, in their own words, that Juniper can see what is said.

With it off, the car and the chat work as today. Three small fixes hold either way: only Juniper can start a pull request review from chat, a relayed room that names its platform is never taken for her, and the reverie card "something Juniper typed to you" holds only her words.

## What this does not do

- It does not turn the switch on. **It must not go on yet.** That needs seven services deployed in order, the car's own program among them, and Juniper's yes.
- It does not check a voice or a face. Somebody who says "I am Juniper" is somebody unknown.
- A name at the car is only a name for that drive. It is not joined to a person record, a camera name or an earlier drive. That is for a later pull request.
- An unknown person, and a drive that is not kept, have no memory from one message to the next. Orion can promise them something and have nothing to read back one message later. Somebody who gave a name, in a drive that is kept, does get that drive's earlier exchanges under that name: their words and Orion's answers. What was said before the name was given stays out.
- A guest at the game page does not get the game's pictures: reading a picture needs a tool, and a fenced turn has none.
- When nobody told the game page who plays, it stays as it was: Juniper plays there too, and she must lose nothing. So a guest who is not stated there is still answered with her context.
- It adds no login to the panel.
- Whether the live model notices a spoken name is not shown. The tests use a stand-in for it. A planted set of 26 sentences was run on the real model once: no wrong person, and every sentence that turns down another name first was missed. **UNVERIFIED on a real drive.**

## Summary

- `orion/common_ground/` is the fence: a list of every producer of context and which listener it is for. A new field, argument or template variable that is on no list fails a test, and is dropped at run time.
- Hub decides once per turn who listens. orion-thought, orion-cortex-exec and the governor follow the request, and each returns whom it fenced for.
- `services/orion-hub/scripts/car_door.py` keeps who is at the car, for one lease of the body.
- A row's speaker, basis and door come from the same decision as the fence. A fenced turn that names no speaker is "unknown", never Juniper.
- A fenced turn runs in an empty folder outside any repository, with no tools, no credentials and no transcript on disk.

## Outcome moved

Of Juniper's private context, a stranger at the car gets all of it today, and none with the switch on. In the tests every producer carries a marker, and no marker reaches a listener it is not listed for: in the stance, the quick reply, the motor, the judge and the repair step. Nothing is measured on the running system.

## Current architecture

One path built every turn, and assumed that Juniper hears the answer. The car spoke into her open browser thread. The only guest rule was the game page's.

## Architecture touched

- Hub: the unified turn, the socket, `POST /api/chat`, the embodiment panel.
- orion-thought: a second, short way to write a stance (`run_fenced_stance`).
- orion-harness-governor and the motor: a third queue and a process with nothing in it.
- orion-cortex-exec: no recall, no stance preparation and no embedded trace for a fenced plan.

**How Hub knows that the other services are new enough.** An older service drops the new field without a word and loads everything. Two things guard it:

- A fenced run goes out on a channel of its own, `orion:harness:run:request:fenced`. An older governor does not listen there. Hub hears nobody, and the turn ends. Asking a service for its version was the other way. It can be wrong between the question and the work, and this cannot.
- The stance and the run return `listener_applied`. Without it Hub ends the turn with `listener_fence_not_applied` and shows no reply.

## Decisions a reader may want to change

- The latest word counts. Spoken words can only close Juniper's context. A press of the panel can open it.
- When a second person speaks up, the two are never merged. The turn starts again from nothing and is fenced for both.
- No live lease, or a record that cannot be read: nobody is known, nothing is kept, and the panel says that it changed nothing.
- "Just me": Orion sees her open thread, and the drive's lines stay in the drive's own session.
- **For Juniper to decide:** may "I am Juniper", said out loud, ever make the words hers? For now: no, not for memory, the clocks or the day letter. It is one function, `_who_that_is` in `car_door.py`.
- A promise to a guest is dropped, not kept in a second list. A list for other people needs a reader first.
- The same name after a press of the panel, or after somebody else spoke, is a new person. So one person can get two names in one drive (`car:sam`, `car:sam:2`) and then does not get their own earlier lines. The other way round, two people would read each other's.

## Files changed

- `orion/common_ground/`: the list, the fence, the check of a spoken name, "keep nothing"
- `orion/schemas/listener.py`, `thought.py`, `harness_finalize.py`, `said.py`: who listens, and the fields that carry it
- `orion/hub/turn_orchestrator.py`, `orion/hub/quick_ack.py`: the fenced turn and the fenced quick reply
- `orion/harness/`: the motor without tools, and the prompt for somebody else
- `orion/cognition/prompts/`: four templates say who is there. For Juniper they render the same text as before
- `services/orion-hub/scripts/`: the car door, the socket, the HTTP path, the panel route, the stored fields
- `services/orion-hub/static/js/embodiment-panel.js`: who is at the car
- `services/orion-thought/`, `services/orion-harness-governor/`, `services/orion-cortex-exec/`: their gates
- `services/orion-recall/`, `services/orion-llm-gateway/`, `orion/dig/know.py`: no record of a turn that is not kept
- `services/orion-body-runtime/app/talk_client.py`: the car drops a reply when Hub says so
- `.github/workflows/common-ground-tests.yml`: the list and the markers, and the walk of one planted word, on every pull request that touches them

## Schema / bus / API changes

- Added: `ListenerV1`, `SpokenNameV1`, `AtTheDoorV1`; `listener`, `keep_nothing`, `asks_who_speaks` and `at_the_door` on the requests; `listener_applied` and `spoken_name` on the answers; the channel `orion:harness:run:request:fenced`; `GET` and `POST /api/embodiment/car-door`
- Added for the press in between: op `keep_nothing` of `HarnessRunInterjectV1`; `keep` on `POST /lived/know`; on the socket to the car `tts_drop` and `ends_if_cut`
- Removed: none
- Renamed: none
- Behavior changed: a car (not a page) gets the next part of a reply only after it reported the one before, when the switch is on. With the switch on, every mode of a message that is not Juniper's goes through the full turn, or is refused when that is off
- Compatibility notes: every field is optional, and none is sent for Juniper. Deploy the services that read them before Hub

## Env/config changes

- Added keys: `HUB_LISTENER_FENCE_ENABLED=false` (orion-hub)
- Removed keys: none
- Renamed keys: none
- `.env_example` updated: yes
- local `.env` synced: yes, the live file has the key, set to false
- skipped keys requiring operator action: none

## Tests run

```text
On 2027-01-01, on the last code of this branch. Newest main is in it.
  orion/common_ground, harness, thought, hub, schemas, dig, fcc, core/bus   4000 passed, 5 skipped
  orion-thought               771 passed, 36 skipped
  orion-harness-governor      263 passed
  orion-recall                843 passed, 16 skipped
  orion-llm-gateway           839 passed
  orion-body-runtime          528 passed
  orion-whisper-tts           122 passed (test_heartbeat_chassis.py does not load here without PYTHONPATH)
  orion-hub                   8129 passed, 2 failed, 1056 skipped (same 2 on main: test_check_async_routes_not_blocking, test_energy_bill_routes)
  orion-cortex-exec           1286 passed, 188 failed, 16 errors; no fence test among them. Without this pull request it had the same 188 and 16
  embodiment panel page       37 passed, with a page (jsdom)
  the walk of one planted word   2 passed, also in a fresh environment with the packages that CI installs
  repo gates                  70 steps of orion-static-gates.yml passed here. Not run here: the watchdog step, the safe-sandbox step and the Hub page step, which install packages or need the CI's values
After Orion's third review and the merge of PR #6116:
  common_ground, schemas, dig, thought, harness, hub, fcc, privacy, wants, memory   8433 passed, 11 skipped
  orion-hub, the fence, car, CallSyne and brought-words files   269 passed
  orion-thought   775 passed, 32 skipped
  orion-harness-governor   263 passed
  orion-sql-writer   2105 passed, 5 failed, 273 errors. The head of PR #6116, without this pull request, gives the same numbers: here all files share one test database
Each fix of the second review, taken back one file at a time (know.py, fcc_motor.py, recall main.py and worker.py, endogenous_runtime.py, chat_stance.py,
  the governor's bus_listener.py, the gateway's main.py, talk_client.py): nine of nine caught.
Before that round:
Breaking the code on purpose: 60 changes in the first round (54 caught, the rest answered with a test or taken out).
17 more for the fixes after the reviews: 14 caught. The other three showed a check that was there twice. One of the two is gone, and the change is caught now.
4 more for the words Juniper brings: all 4 caught.
For Juniper's turns, the four changed templates rendered the same text as on main, in 92 renders, before the last round.
That round changed them only inside the part for a fenced turn or for the car.
```

## Evals run

```text
orion/common_ground/evals/run_spoken_name_eval.py --lane agent --repeat 1, on 2027-01-01, real model. Result: exit 4, the bar is NOT met.
  First run, 24 sentences: 8 of 9 introductions taken, no name made out of the 15 others ("this is great" included). Missed: "No, not Kit. I'm Sam."
  Second run, two more sentences of that kind and another wording of the prompt: all three of them missed, the rest as before. That wording is taken out again.
  The model gives the right name and says "denied", because another name is turned down in the same words.
  One run per sentence. A run with three each was cut off after 5 tries: the GPU pool took the seat back.
26 made-up sentences: "I'm Sam", "tell Juniper hi", "I am not Juniper", "this is great", a friend introduced, a name quoted. It asks with the live prompt and reads with the live rule.
It needs a GPU seat and must pass before the switch goes on. What it does with an answer is tested without a model.
```

## Docker/build/smoke checks

```text
No image was built. Nothing is deployed.
The running governor has Claude CLI 2.1.358 (read-only look on 2027-01-01). Its help lists --no-session-persistence, and its program text names CLAUDE_CODE_DISABLE_GIT_INSTRUCTIONS.
What that variable does was not measured. Nothing rests on it: the run starts in an empty folder outside any repository.
A CLI that does not know --no-session-persistence refuses to start, so the turn fails and nothing is shown.
```

## Review findings fixed

The coordinating session's review of the first commits. Each fix has a test that fails without it.

- Finding: a fenced run started in the governor's workspace, so the CLI showed the model the branch and the newest commits.
  - Fix: an empty folder outside any repository, and git instructions off.
  - Evidence: `test_fence.py`, the folder and the variable
- Finding: a relayed room with `mode=brain` took the old way, with Juniper's history and recall.
  - Fix: the full turn or a refusal, on HTTP and on the socket.
  - Evidence: `test_listener_fence_http.py`, `test_car_door_socket.py`
- Finding: a fenced turn was stored as Juniper's, and opened an act that waits for her answer.
  - Fix: the stored fields come from the fence's decision. No act, no `hub.chat` trace, and no page surface on the turn's first record.
  - Evidence: `test_car_door_turn.py`
- Finding: an older orion-thought, cortex-exec or governor would ignore the fence.
  - Fix: the channel and `listener_applied`, above.
  - Evidence: `test_a_service_that_does_not_say_it_fenced_ends_the_turn`, `test_a_fenced_run_goes_where_an_older_governor_does_not_listen`
- Finding: Juniper could lose durable delivery, and a guest could get it.
  - Fix: one question, "is this fenced", in place of "is there a listener".
  - Evidence: both directions in `test_car_door_socket.py`
- Finding: missing data fell to Juniper in three places.
  - Fix: a room that names a platform is not hers, the socket no longer says "juniper" for a room, and kind `juniper` with another name is refused by the schema.
  - Evidence: `test_fence.py`, `test_listener_fence_http.py`, `test_car_door_socket.py`
- Finding: a guest could start a pull request review.
  - Fix: only Juniper can.
  - Evidence: the same two files
- Finding: Orion's answer to Juniper about a person could be given back to that person.
  - Fix: an answer comes back only when it was given at a door where that person heard it.
  - Evidence: `test_a_reply_that_was_given_to_juniper_about_them_is_not_given_back`
- Finding: Juniper at her own game page could lose her context.
  - Fix: only a stated guest is fenced.
  - Evidence: `test_the_game_page_is_fenced_only_for_a_stated_guest`
- Finding: records of a fenced turn could be read as Juniper's.
  - Fix: no embedded trace, no closure words, no CLI transcript, and the readers of PR #6088 were checked. One had been missed: the reverie card "something Juniper typed to you" took any row.
  - Evidence: `test_listener_fence_exec.py`, `test_listener_fence_governor.py`, `test_reverie_turns_and_dice.py`

An independent review of the car half found nine more. Each is fixed with a test.

- Finding: an answer made for "Just me" was still spoken after that ended, or in the next drive.
  - Fix: `CarTurn.may_say` is asked before every line and every part of one, and for the clock line.
  - Evidence: `test_a_reply_for_just_me_is_not_said_after_that_ended`, `test_the_parts_that_are_left_are_not_said_when_somebody_comes`
- Finding: with "Don't keep", the message copy still held the audio, the words and the prompts for a day.
  - Fix: a mark on every message of the turn, and the copy records only that something was sent.
  - Evidence: `test_private_payloads.py`, `test_every_message_of_a_turn_that_is_not_kept_is_marked`
- Finding: with "Don't keep", the governor and the CLI still wrote notes and a transcript.
  - Fix: neither, and a fresh process.
  - Evidence: `test_listener_fence_governor.py`, `test_a_turn_that_is_not_kept_leaves_no_transcript`
- Finding: "Don't keep", pressed while a turn ran, did not stop its rows.
  - Fix: the choice is read again before each write.
  - Evidence: `test_do_not_keep_pressed_while_the_turn_runs_stops_what_is_not_stored_yet`
- Finding: a record asked whichever drive ran by then.
  - Fix: it asks its own.
  - Evidence: `test_a_record_asks_the_drive_it_is_about`
- Finding: a wrong "Juniper" from the model made somebody's words hers, and "this is great" could make a person.
  - Fix: a spoken claim is never hers. The model must say that somebody gave their own name and did not deny it.
  - Evidence: `test_i_am_juniper_said_out_loud_makes_nothing_hers`, `test_spoken_name.py`
- Finding: two people with one name got each other's lines.
  - Fix: a new id after a press or another speaker.
  - Evidence: `test_two_people_with_one_name_do_not_share_their_lines`
- Finding: a press on an old page opened the next drive.
  - Fix: the press names its drive. A mismatch is refused.
  - Evidence: `test_a_stale_page_does_not_choose_for_the_next_drive`
- Finding: words that joined a running turn were never read for a name.
  - Fix: at the car a second clip waits for its own turn.
  - Evidence: `test_a_second_clip_waits_for_a_turn_of_its_own`
- Also fixed: the gateway's second copy of a prompt, a quick reply that told what Orion does for Juniper, a mutter that outlived its turn, the cockpit log of a restarted turn, a leftover file that failed every fenced turn, and a wait of 120 seconds when no governor listens (now at most 45, with the reason).

Orion's two review rounds showed more. Fixed:

- Finding: a promise to a guest landed in the list that is carried for Juniper.
  - Fix: a fenced turn is not asked for promises and stores none.
  - Evidence: `test_a_promise_to_somebody_else_is_not_asked_for_and_not_kept`
- Finding: a car row without a decision fell to Juniper.
  - Fix: with the switch on it is unknown.
  - Evidence: `test_a_car_row_nobody_decided_about_is_not_hers_while_the_car_decides`
- Finding: six cortex-exec tests failed when the whole folder ran.
  - Fix: they now use one copy of the service. The folder is back at the failures it has without them.
- Finding: the CI paths were too narrow, and the channel text was wrong.
  - Fix: both corrected.

A second independent review, of commit 0b59a854ce, said that the pull request may leave draft with the switch off, and that the switch must wait for these:

- Finding: with "Don't keep", her words still went into `recall_telemetry`, `attention_salience_trace` and `substrate_attention_schema`. The cause was a wrong belief here: that every record leaves a service as a publish on the shared bus.
  - Fix: orion-recall, cortex-exec and the gateway ask `nothing_is_kept()` right before they write, and `know` tells recall not to store the question. A rejected answer is no longer shown in the log.
  - Evidence: `test_not_kept_walk.py`. One planted word goes through Hub, orion-thought, cortex-exec, recall, the gateway and the governor, each as its own process on what the one before really sent. SQL, files, Redis, logs and the bus are watched. The same walk with the words kept must find it in the ten places that hold it today.
- Finding, by that walk: the gateway ran the model call in a thread that lost the mark, and sent the small "what did she share" answer to the vector store. Four log lines in cortex-exec and the gateway held her words.
  - Fix: the thread gets the context, and each of these asks first.
  - Evidence: the same test fails with the old gateway file.
- Finding: parts of a private answer that the car already had played on after somebody else spoke, and a part that was cut off played again.
  - Fix: one part at a time, each after the car's report of the one before. `tts_drop` ends an answer at the car. `ends_if_cut` stops a private part when Talk is pressed, for good.
  - Evidence: `test_the_car_has_one_part_at_a_time_and_is_told_to_drop_it`, `test_newer_words_end_a_private_reply_that_already_sounds_at_the_car`, and four tests in `test_talk_client.py`
- Finding: "Don't keep", pressed while the run worked, did not stop the whole run record (`harness_turn_trace`).
  - Fix: Hub tells the governor (`orion:harness:run:interject`, op `keep_nothing`). The run asks again before each record, also when it failed or a restart cut it. The panel says what stays, and says so when the governor did not confirm.
  - Evidence: `test_do_not_keep_pressed_while_the_run_works_keeps_its_record_back`, `test_do_not_keep_pressed_while_a_turn_runs_reaches_the_governor`, and the walk

What can write on the path of such a turn, and what it does now:

| Where | Writes by itself | For a turn that is not kept |
|---|---|---|
| Hub | rows of the clock and the autopilot lines, log lines | no words, no line |
| orion-thought | the stance artifact, mind enrichment | not sent |
| orion-cortex-exec | `attention_salience_trace` (SQL), `orion:attention:schema` (own bus), the endogenous runtime file, traces, log lines | not written; log lines without words |
| orion-recall | `recall_telemetry` (SQL), `recall.decision.v1`, debug log lines | not written |
| orion-llm-gateway | spark candidate, embedding, latent vector, log lines | not sent; log lines without words |
| governor and motor | run record, grammar events, working notes (file, Redis, row), mailbox file, turn-end file, references to the last turn (Redis), CLI transcript, session registry | none |
| governor and motor | `last_tool_fetch` in Redis, for 10 minutes | the names of tools only |
| a tool that Orion uses | whatever the tool does | **stays** |

The code review skill was not run: this session may not start subagents. The coordinating session ran the reviews.

- Finding: PR #6115 (words of other people that Juniper brings) merged while this was open. Its words were not on the producer list.
  - Fix: they are listed as `words_juniper_brought`, for Juniper alone. A turn somebody else hears gets none of them: not beside the message, not in the history, not on its stored row. The quick reply never reads them. A relayed room that sends such words is refused, and the car's clip loses them.
  - Evidence: a planted word at each place: `test_listener_fence_hub.py`, `test_markers_motor_and_finalize.py`, `test_listener_fence_stance.py`, `test_listener_fence_exec.py` (a memory of them, by recall), `test_car_door_socket.py`, `test_callsyne_turn.py`.

- Finding (Orion's third review): the chat row of a finished painting has no speaker, and a blank speaker reads as Juniper.
  - Fix: orion-sql-writer stores it as Orion's own line (`orion`, `none`, `hub`). Rows from before stay as they are. They have no prompt, and the readers of "Juniper said" ask for one.
  - Evidence: `test_orions_outreach_has_only_a_message_event_and_still_says_orion`

## Restart required

Nothing until the switch goes on. The merge itself deploys on the next pull:

```text
orion-sql-writer (the painting's speaker; it does not belong to the switch), orion-recall, orion-llm-gateway, orion-cortex-exec, orion-thought, orion-harness-governor, then orion-hub. In that order before the switch.
orion-body-runtime on the car's own computer, also before the switch. It can go at any time: a new Hub works with an old one, and a new one with an old Hub.
Then HUB_LISTENER_FENCE_ENABLED=true in services/orion-hub/.env, and a restart of Hub. Each needs Juniper's yes.
```

## Risks / concerns

- Severity: high until the switch is on
- Concern: today the car still answers anybody as Juniper.
- Mitigation: keep the car's microphone off around other people.

- Severity: medium
- Concern: the fence is a list. A producer that is on the wrong line of it would leak.
- Mitigation: the marker tests read the list the other way round: what arrives must be listed.

- Severity: medium
- Concern: the list covers what travels as a field, a prompt key or a template variable. New code in Hub or the governor that writes something beside a turn must ask `is_fenced` itself, and no check finds one that forgets.
- Mitigation: none but review.

- Severity: high
- Concern: the Talk panel has no login, and "Just me" rests on it. A guest's phone in the house network can press it, and then hears her context at the car.
- Mitigation: the car's own computer and Docker networks are refused, and the next clip after any spoken name closes it again. A login is not built here. Juniper decides whether the switch waits for one.

- Severity: medium
- Concern: with "Just me", nothing notices a second person who does not say a name. Orion answers them as Juniper.
- Mitigation: when a newer clip with words reaches Hub, no more of the answer before it is sent, and the car is told to stop it. Set the panel to "I don't know" before a guest comes.

- Severity: medium
- Concern: a correction is missed on the real model ("No, not Kit. I'm Sam."). If Kit was taken before, Sam's words go on under Kit's name, and Sam is shown Kit's lines of this drive.
- Mitigation: fix this and run the planted set again before the switch. Until then Juniper can set the name on the panel.

- Severity: medium
- Concern: a promise Orion makes to a guest is remembered nowhere but in the chat row. For somebody without a name, Orion does not see it again even within the same drive.
- Mitigation: none here. It needs a place for what is between Orion and a person, which is a later pull request.

- Severity: low
- Concern: with "Just me", speaking again before the answer comes leaves the first answer on the page only.
- Mitigation: the page shows the answer for ten minutes.

- Severity: high, if the switch goes on before the car's program is deployed
- Concern: an old orion-body-runtime does not know `tts_drop`. It plays the part that it has to the end, also when somebody else has come. If a press of Talk cut that part off, it plays that one part again from its start. Hub cannot prevent either.
- Mitigation: deploy orion-body-runtime before the switch. At most one part is affected, because Hub sends one at a time.

- Severity: low
- Concern: between two parts there can be a short silence, because the next one waits for the car's report.
- Mitigation: the next part is made while the one before plays. If the car reports nothing for 150 seconds, the rest is not said.

- Severity: medium
- Concern: "Don't keep" does not reach back. What was written or sent before the press stays, in the message copy for about a day. orion-thought and cortex-exec are not told of a press, so a stance that runs at that moment can still leave its record. What a tool does stays. An older governor does not know the word, and then the whole run record is stored.
- Mitigation: the panel says so, also when the governor did not confirm.

- Severity: medium
- Concern: each service must ask by itself before it writes. New code that forgets is found only if the walk passes through it. The walk is one plain turn with stand-ins for the database and the model, and without tools.
- Mitigation: it runs in CI on every change of the six services.

- Severity: low
- Concern: when a spoken name makes a turn start again, the first stance leaves its record.
- Mitigation: none here.

- Severity: low
- Concern: if the model takes "this is great" for a name, a speaker `car:great` can appear. Nothing opens for them. Its rows carry basis `said_so`, the same as a real introduction and the same as a name Juniper typed on the panel. A stored row cannot tell them apart.
- Mitigation: the eval counts the ids it would make and how many come from words that introduce nobody. It must be run on the real model before the switch. A later pull request must not join a `car:` speaker to a person by `said_so` alone.

- Severity: low
- Concern: two people with the same name, with no press and nobody else speaking between them, still count as one.
- Mitigation: none without a voice.

- Severity: low
- Concern: a CallSyne turn has Orion's memory open, so a memory of words that Juniper brought (PR #6115) can be recalled there. Her history, and the words themselves, are not passed to it.
- Mitigation: the turn is told to keep out what belongs to other people, and every reply goes through the check before it is posted. Code holds a reply that repeats eight words in a row of them (`test_callsyne_brought_words_pg.py`, on a real Postgres). It does not catch a shorter line or other words for the same thing. For those there is only the instruction and the look of a model.

- Severity: low
- Concern: CallSyne turns are never fenced, by Juniper's decision. Whoever may write in an allowed room is answered with her full context.
- Mitigation: that bridge has its own switch, off today, and its own check of each reply.

- Severity: low
- Concern: a clip from the car that nobody answered is not put on Juniper's page any more, with the switch on.
- Mitigation: none. The person has to say it again.

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/6125

🤖 Generated with [Claude Code](https://claude.com/claude-code)
