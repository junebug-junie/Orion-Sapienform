# feat(listener): somebody other than Juniper gets a turn that starts empty, and the car asks who is there

## Why this exists

Whoever speaks to the car is answered as if they were Juniper. Orion has her whole context in front of them, so a visitor could be told something private, and the visitor's words would be kept as hers. The same is true, in smaller ways, for a guest at the game page and for a message relayed from another room.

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
- A person can say who they are, out loud. Orion hears it, there is no list of phrases, and Hub believes it only when the words are really in what was said.
- "I am Juniper" out loud does not open anything. Only the Talk panel does: "Just me", a name, or "I don't know". "Don't keep what is said" stores nothing for that drive.
- Orion tells each new person once per drive, in their own words, that Juniper can see what is said.

With it off, the car and the chat work as today. Three small fixes hold either way: only Juniper can start a pull request review from chat, a relayed room that names its platform is never taken for her, and the reverie card "something Juniper typed to you" holds only her words.

## What this does not do

- It does not turn the switch on. That needs four services deployed in order, and Juniper's yes.
- It does not check a voice or a face. Somebody who says "I am Juniper" is stored as saying so, and stays fenced.
- A name at the car is only a name for that drive. It is not joined to a person record, a camera name or an earlier drive. That is for a later pull request.
- An unknown person, and a drive that is not kept, have no memory from one message to the next.
- A guest at the game page does not get the game's pictures: reading a picture needs a tool, and a fenced turn has none.
- When nobody told the game page who plays, it stays as it was: Juniper plays there too, and she must lose nothing. So a guest who is not stated there is still answered with her context.
- Whether the live model notices a spoken name is not shown. The tests use a stand-in for it. **UNVERIFIED on the real model and on a real drive.**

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
- "I am Juniper" out loud is one line to change: `CarTurn.heard` in `car_door.py`.
- Such a row reads as juniper / said_so / car, the same as after "Just me". So the clocks count it as Juniper, and memory may keep the words as hers, by the rule of PR #6088. **Somebody who lies about being Juniper can put words in her name there.** It opens nothing of hers to them. A stricter basis for the spoken claim would close it, and is Juniper's call.

## Files changed

- `orion/common_ground/`: the list, the fence, the check of a spoken name, "keep nothing"
- `orion/schemas/listener.py`, `thought.py`, `harness_finalize.py`, `said.py`: who listens, and the fields that carry it
- `orion/hub/turn_orchestrator.py`, `orion/hub/quick_ack.py`: the fenced turn and the fenced quick reply
- `orion/harness/`: the motor without tools, and the prompt for somebody else
- `orion/cognition/prompts/`: four templates say who is there. For Juniper they render the same text as before
- `services/orion-hub/scripts/`: the car door, the socket, the HTTP path, the panel route, the stored fields
- `services/orion-hub/static/js/embodiment-panel.js`: who is at the car
- `services/orion-thought/`, `services/orion-harness-governor/`, `services/orion-cortex-exec/`: their gates
- `.github/workflows/common-ground-tests.yml`: the list and the markers, on every pull request that touches them

## Schema / bus / API changes

- Added: `ListenerV1`, `SpokenNameV1`, `AtTheDoorV1`; `listener`, `keep_nothing`, `asks_who_speaks` and `at_the_door` on the requests; `listener_applied` and `spoken_name` on the answers; the channel `orion:harness:run:request:fenced`; `GET` and `POST /api/embodiment/car-door`
- Removed: none
- Renamed: none
- Behavior changed: with the switch on, every mode of a message that is not Juniper's goes through the full turn, or is refused when that is off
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
After merging main at dd170c1fc3. "Same on main" was checked by running it there.
  orion/common_ground, harness, thought, hub, schemas, regulation, cognition   1988 passed
  orion-thought               802 passed, 1 failed (test_reverie_question_cite_replay; same on main)
  orion-harness-governor      251 passed
  orion-hub                   7905 passed, 2 failed, 1048 skipped (same 2 on main: test_check_async_routes_not_blocking, test_energy_bill_routes)
  orion-cortex-exec           the fence file 11 passed, alone, as CI runs it. The whole folder can not be judged on this host, on main either:
                              188 failed and 16 errors before, 194 failed, 1273 passed, 16 errors in 21.39s. The new failures are 6 tests of the fence file,
                              which other files disturb when they run first
  embodiment panel page       36 passed, with a page (jsdom)
  repo gates                  every step of orion-static-gates.yml was run here. All pass (three after a fix) but two:
                              "No personal terms" fails on main too, over a design page that is not touched here;
                              the Hub page tests could not install their packages on this host
Breaking the code on purpose: 60 changes, one at a time. The tests caught 54 at first.
Four of the other six showed a missing test, which is there now. One line was not needed and is gone. One change had broken nothing, and was redone.
For Juniper's turns, the four changed templates render the same text as on main, in 92 renders with values present and missing.
```

## Evals run

```text
None. The one new model judgment is the stance noticing that a person said who they are. It needs an eval on the live stance model before the switch goes on. The code that checks its answer is tested.
```

## Docker/build/smoke checks

```text
No image was built. Nothing is deployed. Not checked: the version of the Claude CLI in the governor's image, which must know --no-session-persistence and CLAUDE_CODE_DISABLE_GIT_INSTRUCTIONS.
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

The code review skill was not run: this session may not start subagents. The coordinating session has to.

## Restart required

Nothing until the switch goes on. The merge itself deploys on the next pull:

```text
orion-cortex-exec, orion-thought, orion-harness-governor, then orion-hub. In that order before the switch.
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
- Concern: a reply that already runs for Juniper alone is still spoken when somebody walks up in the middle of it, and words that join a running "Just me" turn are not checked for a name.
- Mitigation: the next message is fenced. The panel can be set before a guest comes.

- Severity: low
- Concern: a clip from the car that nobody answered is not put on Juniper's page any more, with the switch on.
- Mitigation: none. The person has to say it again.

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/6125

🤖 Generated with [Claude Code](https://claude.com/claude-code)
