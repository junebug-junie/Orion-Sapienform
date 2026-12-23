## Why this exists

When Juniper sends Orion a long question, her next message waits until that answer is finished, even when it would run on a different GPU. Hub read one message, ran the whole turn, and only then read the next. The harness governor behind it could already run several turns at once.

## The broader arc

No broader arc found for turns side by side. I searched the design specs and five phrases in the issue list. The nearest design is durable chat turns, `docs/superpowers/specs/2026-11-25-durable-chat-turns-design.md`, which is about a reply surviving a restart. This does not do that work. Juniper approved this design in chat on 2026-12-22.

## What came before

- PR #2055 gave the page one turn timer. This gives each running message its own.
- PR #2132 opened the Cockpit while a turn runs. This opens the one that belongs to each message.
- PR #5088 let a laptop turn read the phone chat. This keeps that shared history and makes room for more of it.
- PR #5657 built durable chat turns, not yet switched on for chat. This does not depend on it.

## Related tickets

- When two replies land close together, a "yes" from Juniper to an offer in the older one is not recorded as a promise. Opened from this review and not fixed here: issue #5712.
- Prove a chat turn and a deep turn side by side on the live system, after the deploy: issue #5723.

## What this changes

For Juniper:

- A chat turn and a deep turn can run at the same time from one page. So can an agent turn. Two messages for the same model still run in order, so daily chat works as before.
- Each running message shows its own clock, Stop and Cockpit. Stop ends only that message.
- One click switches between Orion with Chat and Agent with Deep.
- Two spoken replies never mix. One plays to its end, then the other.

For Orion:

- All turns share one history, in time order. Juniper's messages carry no thread tag, by her choice.
- A message that another turn is still answering says so, so Orion does not answer it twice. A reply that landed late says which message it answers.
- Orion sees the last 12 messages instead of 8.

Not verified on the running system. Nothing here is deployed.

## What this does not do

- It does not make a reply survive a Hub or governor restart.
- It does not run two turns for the same model at once.
- Compute `agent-deep` has no lane of its own, so it still queues with chat. "Deep" here means `deep.thinker.v1`.
- A Quick or Story turn cannot be stopped once it runs. The page says so.
- Deep needs hecate to be on. This does not turn it on.

## Summary

- Hub has one reader per page and one worker per compute lane (`turn_lanes.py`).
- Stop names a turn. With no name it stops every turn on that page, including messages still waiting.
- The page tracks every unfinished message (`turn-tracker.js`) instead of one "in flight" flag.
- When the page leaves, running turns finish and save their reply. Messages still waiting are dropped.
- The recent-message limit goes from 8 to 12, with two new optional marks on each message.
- One switch, `HUB_PARALLEL_LANE_TURNS_ENABLED`, on by default.

## Outcome moved

Workflow step: a chat message no longer waits for a deep or agent turn. Shown by tests through the real socket code, not on the live system. For scale: of 121 chat turns in the 14 days to 2026-12-22 22:38Z, 8 began 0.03 to 0.09 seconds after the one before ended, which is what a waiting message looks like. All 8 were answered; they waited, they were not lost. Start and end are the first and last `cockpit_turn_sighting` row of each turn.

Only 1 of those 8 would have run on another lane: a deep turn that waited behind a chat turn on 2026-12-16. The other 7 were chat behind chat, and still wait in order. In the same 14 days Juniper sent 7 agent turns and 125 chat turns. So this removes a wait that is rare today; it matters if deep and agent turns are used more once they no longer block chat.

## Current architecture

`websocket_handler.py` awaited each turn inside its read loop. One `active_turn` per connection held what Stop could reach, and one `idle` frame ended everything on the page. The governor already ran chat and agent on separate loops, with a separate lock for deep.

## Architecture touched

- orion-hub: socket loop, stop route, history, outreach "busy" count, car clock gate, chat page.
- orion-harness-governor: the shared schema and the prompt text it builds from recent messages.

## Files changed

45 files and this report. That is past the usual 20. Splitting it (governor side first, then Hub) was offered to Juniper and had no answer, so it is one draft, as she first approved. It can still be split.

- `services/orion-hub/scripts/turn_lanes.py`: new. Order, count, stop, and what happens when the page leaves.
- `services/orion-hub/scripts/websocket_handler.py`: the reader hands messages to lanes; the turn code runs per lane. Much of its diff is moved lines.
- `services/orion-hub/scripts/api_routes.py`, `turn_cancel.py`: stop one turn; the unused disconnect-cancel helper is gone.
- `services/orion-hub/scripts/chat_history_rehydrate.py`, `cortex_request_builder.py`, `explore_talk.py`: the marks on history lines, and the car's quiet clock.
- `services/orion-hub/static/js/turn-tracker.js`, `app.js`, `static/css/style.css`, `templates/index.html`: the page.
- `services/orion-hub/app/settings.py`, `.env_example`: the switch.
- `orion/schemas/harness_finalize.py`, `pre_turn_appraisal.py`, `orion/substrate/appraisal/turn_window.py`, `orion/harness/prefix.py`: the 12 messages and the two marks.
- `orion/hub/turn_orchestrator.py`: one comment line.
- `services/orion-harness-governor/README.md`, `app/main.py`: the new limit, also shown on `GET /health` as `recent_turns_max`.
- `scripts/service_rebuild_paths.yaml`: the governor deploys before Hub, and a failed governor holds Hub back.
- `scripts/rebuild_services_from_git_diff.sh`, `scripts/rebuild_affected_services.py`: a block passes on only through a service that this run deploys.
- `services/orion-hub/evals/turn_lanes_browser.py`: new browser check.
- Tests: new `test_turn_lanes.py`, `test_turn_tracker_js.py`, `turn-tracker.test.js`; the rest are updates to existing tests.

## Schema / bus / API changes

- Added: `TurnWindowMessageV1.still_answering` and `.answers`, both optional. A `turn_closed` socket frame, one per message, and `turn_closed_frames: true` on the `connection_ready` frame so the page knows Hub sends it. `client_turn_id` on messages from the page. `correlation_id` and `client_turn_id`, both optional, on `POST /api/chat/turn/cancel`, and `stopped` (a count) in its answer.
- Removed: none on the bus.
- Renamed: none.
- Behavior changed: `HARNESS_RECENT_TURNS_MAX` is 12, was 8. The pre-turn appraisal's own window stays at 8.
- Compatibility notes: an old governor refuses a list longer than 8, and refuses the two new marks. So the governor deploys before Hub. The marks are left off the wire when unset. Old pages, the car and the game page send no `client_turn_id` and still work.

## Env/config changes

- Added keys: `HUB_PARALLEL_LANE_TURNS_ENABLED=true` (orion-hub).
- Removed keys: none.
- Renamed keys: none.
- `.env_example` updated: yes.
- local `.env` synced with `python3 scripts/sync_local_env_from_example.py --all-keys orion-hub`, and `--check` exits 0: yes. Hub reads it at its next restart.
- skipped keys requiring operator action: none.

## Tests run

```text
orion-hub, full suite, from the service folder: 6510 passed, 325 skipped, 2 failed
  1. test_check_async_routes_not_blocking::test_the_real_repo_is_clean
     fails only when pytest starts in the service folder; passes from the repo root
  2. test_orion_unified_turn_tts::test_orion_tts_trigger_sits_between_the_affect_post_leg_and_continue
     allowed 950 characters before the branch ends; now it checks the order itself.
     That file and test_turn_lanes.py after the change: 43 passed. It fails when the branch end is removed.
     The full suite was not run again after this test-only edit.
orion/harness, orion/schemas, orion/substrate/appraisal and the async-route test, from the repo root: 1409 passed
Hub page unit tests (node): 549 passed, 84 skipped (they need jsdom, which CI installs)
21 of the static gate scripts, and 127 gate tests: passed. The rest of that workflow is left to CI.
```

## Evals run

```text
services/orion-hub/evals/turn_lanes_browser.py (the real page in Chromium): 43 passed, 0 failed
  (the last one added covers the line shown when a voice message is dropped)
No model or judge eval was run. The prompt gains two short marks and up to four more messages;
tests check the text Orion reads, not how Orion answers it.
```

## Docker/build/smoke checks

```text
Not run. No image was built and nothing was deployed.
```

## Review findings fixed

Two subagent reviews, one of the server half and one of the page half. No blocker. Each server fix has a test that fails with the fix removed.

- Finding: two open turns were both saved as Juniper's answer to one unprompted message from Orion.
  - Fix: only the first one is (`ConnectionLanes.first_to_answer`).
  - Evidence: `test_turn_lanes.py`.
- Finding: a Quick, Story or voice reply was lost when the page left.
  - Fix: every send in a turn goes through `TurnSocket`, which drops frames once the page is gone and lets the turn finish.
  - Evidence: `test_turn_lanes.py`.
- Finding: Stop on "review PR #N" said stopped while the review claim still ran.
  - Fix: Stop reports only what it stopped.
  - Evidence: `test_turn_lanes.py`.
- Finding: a Stop that came too late was labelled "stopped" beside the full reply.
  - Fix: a turn with a full reply is not called stopped. My first version of this moved the code four speech tests look at; the last full run caught it, and the check now runs after speech.
  - Evidence: `test_turn_lanes.py`, `test_orion_unified_turn_tts.py`.
- Finding: the car's quiet clock could restart during her turn.
  - Fix: it waits until no message is unfinished.
  - Evidence: `test_turn_lanes.py`.
- Finding: on the page, the status stuck on "Speaking...", a failed message looked answered, a missing deep route still changed Mode, and a dropped voice message said nothing.
  - Fix: all four, in `app.js`.
  - Evidence: the browser check. The voice message line got its check after Orion's third review.

Not fixed: issue #5712, above. "Only the newest reply can be accepted" is a chosen rule, and promises are still in shadow.

Orion's first review (seven questions) led to these changes. No subagent reviewed them.

- Finding: nothing held Hub back if the governor's deploy failed. The order was only alphabetical.
  - Fix: the deploy order map now names it, and `GET /health` on the governor shows `recent_turns_max`.
  - Evidence: `test_mapping_starts_the_governor_before_hub_and_a_failed_governor_holds_hub`, `test_health_recent_turns.py`.
- Finding: a double quote in her message broke the "answering" mark.
  - Fix: it becomes a single quote. Evidence: `test_harness_prefix.py`.
- Finding: a message dropped when the page left was logged only as a count.
  - Fix: one warning per message, `hub_lane_message_dropped`, with its first 120 characters. Evidence: `test_turn_lanes.py`.
- Tests after these: orion-hub 6511 passed, 325 skipped, 1 failed (the service-folder one above); harness-governor 164 passed, 1 failed (`test_start_passes_settings_into_pool_config`, which fails the same way on main here); deploy planner and prompt tests 229 passed. One line of the new log changed after that; `test_turn_lanes.py` was run again, 19 passed.

A third subagent review read the two commits above (49aaaa6ee5 and 1305fd529a). No blocker, five findings. Four are fixed. Each new test fails with its fix removed.

- Finding: a governor that failed in the last run was retried after Hub, not before it. Retried services were added to the end of the plan.
  - Fix: the plan is put in deploy order again after they are added. If that step fails, nothing is rebuilt. PR #5689 merged the same fix first, so this branch now uses main's version and its own copy is gone.
  - Evidence: `test_a_retried_predecessor_still_starts_first_and_still_holds_its_dependent` (from PR #5689), `test_start_order_puts_a_retried_governor_before_hub`.
- Finding: the page is served from the checkout, so after a pull it is newer than the running Hub until Hub is rebuilt. The new page ended a turn only on `turn_closed`, which an old Hub never sends. Every message would have kept its running clock and its Stop.
  - Fix: Hub says on `connection_ready` that it sends `turn_closed`. Without that, the page ends the turn on the idle frame, as before.
  - Evidence: the browser check, part 9; `test_hub_tells_the_page_that_it_sends_closing_frames`; `test_an_older_hub_still_ends_a_turn_on_its_idle_frame`.
- Finding: the new governor-before-Hub link made a failed docker-door hold Hub even in a run that did not deploy the governor.
  - Fix: a block passes on only through a service that the run deploys.
  - Evidence: `test_a_failed_door_does_not_hold_hub_when_the_governor_is_not_deployed`, `test_a_block_passes_on_only_through_a_service_this_run_deploys`.
- Finding: when Hub shuts down, messages still waiting were dropped with no log line.
  - Fix: the shutdown path writes the same line, once.
  - Evidence: `test_a_reader_cut_off_without_a_close_still_logs_what_it_dropped`.
- Not fixed: if speech dispatch raises after a late Stop, the turn is reported as stopped although its reply is on the page. The reviewer rated it low and asked for no fix. It is in the risks below.
- Tests after these, run locally: the three deploy script test files 211 passed; six Hub test files around lanes, Stop and the page 105 passed. The full Hub folder was not run again locally; CI runs it.

Main was merged in after that (ad6f247ae), with conflicts only in the deploy scripts and one of their test files. Run on the merged code: deploy script tests 212 passed; the full Hub folder 6534 passed, 343 skipped, 1 failed (the service-folder one above; it passes from the repo root); the other changed test files 43 passed; the browser check 0 failed.

Orion's second review (five questions) led to two tickets and no code change.

- Finding: a message still waiting when the page leaves is never answered, and Orion cannot see that it was sent. Not fixed here: saving it changes what Orion remembers, so it is Juniper's call. Issue #5729.
- Finding: the governor sends no reply when it cannot read a request that holds a GPU lease. Live chat holds none. Not fixed here: issue #5730.

Orion's third review (seven questions, in two comments) led to two fixes, one new check and one ticket. No subagent reviewed these.

- Finding: when two turns run side by side and the one saved as Juniper's answer to an unprompted message from Orion is stopped or fails, the other turn's reply is saved with nothing saying the message was answered. One turn at a time, her next message would have been marked. So this PR made it worse.
  - Fix: the mark moves to the turn that is still running (`ConnectionLanes._hand_over_stamp`). Left over: if the other turn has already finished when the first one fails, the mark is still lost.
  - Evidence: `test_a_turn_that_ends_without_a_reply_hands_its_stamp_to_the_one_still_running`; it fails with the fix removed.
- Finding: when the connection drops before a voice message is written out, the page said only that Orion may still answer it. If it was still waiting, that is false.
  - Fix: the line now says both cases, and to send it again if it was waiting. Evidence: the browser check, part 7.
- Finding: after a refresh during a turn, the new page and Orion's next turn cannot see that turn. Not new in this PR, not fixed here: issue #5749.
- Tests after these: the full Hub folder 6536 passed, 343 skipped, 1 failed (the service-folder one above).

## Restart required

Two services, governor first, after the merge and only with Juniper's yes. Restarting either one cuts off any turn in progress.

```bash
ORION_DEPLOY_ASK="<services, what stops, how long>" scripts/safe_docker_build.sh orion-harness-governor up -d --build
ORION_DEPLOY_ASK="<services, what stops, how long>" scripts/safe_docker_build.sh orion-hub up -d --build
```

A `git pull` on the primary checkout rebuilds both by itself, governor first. If the governor fails to deploy, the Hub process is not restarted, also on the next pull that retries the governor. The chat page itself is new from the moment of the pull, because Hub serves it from the checkout; it works with the old Hub. Commands typed by hand, as above, have no such guard.

## Risks / concerns

- Severity: medium. Concern: if Hub runs before the new governor, a turn is refused when it carries 9 or more recent messages or either of the two new marks. The page shows the error at once; the governor logs `harness run error corr=...`. Mitigation: deploy order above.
- Severity: medium. Concern: chat and deep turns really side by side are UNVERIFIED. Mitigation: after the deploy, with hecate on, send one of each and look at both turns' GPU grants.
- Severity: low. Concern: the switch turns off only the side-by-side part. The 12 messages, `turn_closed` frames, the new Stop, and what happens when a page leaves all stay. Mitigation: undoing those needs a revert, Hub first and then the governor.
- Severity: low. Concern: two spoken turns that overlap can lose one of the camera readings taken around a turn, because there is one camera slot, held for about 28 seconds and up to about 195. Mitigation: none here; dropping and logging is that module's written rule. Found by reading, not run. Issue #5723 counts it.
- Severity: low. Concern: while one turn answers an unprompted message from Orion, a second turn still gets the block that says where that message came from. It is background in case Juniper asks, not a request to answer. Her own message that the first turn is answering is marked. Found by reading, not run.
- Severity: low. Concern: the marks live on one page's connection. After a refresh they are gone. Issue #5749.
- Severity: low. Concern: PR #5691, PR #5692 and PR #5693 touch the same files and have merged since. Mitigation: they are merged into this branch, and the tests above ran on the result.
- Severity: low. Concern: if speech dispatch raises after a late Stop, the closing frame says "stopped" beside a full reply. Mitigation: none; not seen, found by reading.
- Issues opened: issue #5712, issue #5723, issue #5729, issue #5730, issue #5749. Issues closed: none.

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/5715
