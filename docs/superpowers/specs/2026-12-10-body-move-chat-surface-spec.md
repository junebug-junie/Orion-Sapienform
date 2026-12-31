# Body move from a chat turn: `dig body move` (issue #4932)

Date: 2026-12-10. Juniper said yes to building this surface on 2026-12-10 about 04:52Z.
Parent spec: `docs/superpowers/specs/2026-12-09-body-car-phase6-command-mode-spec.md` (sections 6.1 to 6.3,
acceptance check 10).

## What it changes

Orion can choose ONE small move of the car body while talking with Juniper. Before this, no chat lane could
pass the move's four words to the verb `skills.body.traverse.v1` (issue #4932). This is a new way for Orion to act.

## How it works, in order

1. In a chat turn, Orion runs `python -P -m orion.dig body move forward low 400 --why "to see the doorway"`.
2. The command reads the turn's id from `ORION_TURN_CORRELATION_ID` (the harness sets it for the turn's Bash).
   No id: refused, nothing sent. It checks the four words and posts them with the id to Hub
   `POST /api/body/move`.
3. The Hub looks the id up in its own list of running turns (`orion/hub/live_turns.py`). Only
   `execute_unified_turn` writes that list: an entry exists while the turn runs and goes when it ends. At the
   start the Hub records one fact: did Juniper type this turn in a Hub browser? That needs all three:
   `utterance_origin == "juniper"`, the browser's `surface_context` (`is_browser_surface_turn`, the
   promise ledger's rule), and a caller outside Docker networks at the turn's ingress (the websocket or
   `/api/chat`, checked with `scripts/docker_caller_guard.py`). The client writes `surface_context` itself,
   so without the address check Orion's sandbox (on a Docker network) could post `/api/chat` with one and
   start a turn that counts as hers. Live 2026-12-10: browser connections reach the Hub from 127.0.0.1;
   the governor reaches it from 172.18.0.7.
4. Refused `origin_not_allowed` when the id is not a running turn, or the turn is not hers (a curiosity,
   dream, daily or outreach turn, a `/api/chat` post with no browser surface, an operator smoke, or a turn
   from the retro game panel: a game sitting is not a chat about the car). The route itself answers only
   callers on a Docker network, where the governor is. Every refusal logs `body_move_refused` with the
   turn's origin, so asks from turns nobody asked to move the car can be counted.

   Name check: the flag is called `browser_turn_outside_docker` because that is all it proves. A process
   on the host (loopback) can post `/api/chat` with a `surface_context` it wrote. Clients that send the
   field today: `app.js` (typed and spoken, surface `hub_desktop`, also on a phone browser),
   `thought-process.js`, `retro-panel.js` (surface `retro`, excluded). A client that sends none fails
   closed with `origin_not_allowed`.
5. One move at a time per turn. At most 3 moves SENT per turn (refusals before sending do not count).
6. The Hub sends a `CortexChatRequest` for the verb with `metadata.skill_args` = the four words (where the
   adapter reads them) and `metadata.utterance_origin = "juniper"`. That mark is the verb's chat gate
   (only a chat with Juniper may ask). It is not a claim that she chose the motion. No dispatch flag. This is the same path the container
   bring-up route uses to send a skill with arguments.
7. The verb runs its own checks unchanged: origin gate, the four words, an armed session from the Hub's body
   state, effort. Then the Pi's lease and admission (RC activity in the last 600 s, rate) decide.
8. The command prints the verb's answer: status, reason, a wait time, the action id. The Hub reads that answer from the verb's step, the highest order that carries it. It does not read the top-level metadata. That place never has the answer, and a completed move read from there comes back as unknown (PR #4964).
9. Before the Hub call, and again when the answer (or the loss of it) is known, the command appends one
   line to `$ORION_DIG_HOME/body/moves.jsonl`. The line says `chooser` orion. It does not carry why
   (issue #4948). It carries the Hub's refusal code `why_code` (caller, not_live, stopped, not_her_chat,
   one_move_at_a_time, move_limit, bus_unavailable) and `witness` null: the line is a receipt, not a verdict, until the camera
   witness is calibrated (issue #4945). A gate refusal whose JSON has no `why_code` key and no `move_corr`
   is stored as `absent` (the running Hub, until it is rebuilt). A verb refusal also has no `why_code` —
   the verb does not set one — but the route adds `move_corr`, so that line keeps `why_code` null and
   `body moves` prints the verb's reason (`no_session`, and the others). A completed answer omits the key
   on purpose, and that line stays null. The outcome line copies `motion_observed` (true, false, or null)
   and a code-shaped `witness_reason`. `witness` stays null. Copied `reason` is the verb's reason, cut at 160 characters. It is
   not a code. The Pi stores why on the outcome row as its own field. This file copies `reason`, never why.
   An `action_id` that does not start with the verb's `ACTION_ID_PREFIX` is dropped. A non-refusal with no
   such id is stored as `outcome_unknown`, and the line sets `action_id_dropped` when an id was present and
   dropped or a finished status had none. `dig body moves [<n>]`
   reads the file: one entry per ask (its asked line plus its outcome line, joined on turn id and
   asked_at), so a finished ask counts once and an ask with no outcome line reads "no outcome line". A lost connection still leaves the first line. The dig result file is not written
   on that path.

## Who chose the move

`utterance_origin = "juniper"` is the verb's chat gate. The Pi does not store it. It is not a claim
that Juniper chose the motion.

The Pi stamps `source='orion'` and `who='orion'` on every request this verb admits
(`admit_orion` in `services/orion-body-runtime/app/runtime.py`). That names the channel: Orion's
move, not an RC drive and not an attended nudge. `body car`'s "who sent it" for `source='orion'`
names that channel, not a separate decider. The temporal-self line is first person ("I asked to
move ...") because the source is `orion`. The traverse act's actor is `orion-body-runtime`, and
the act opens only when the outcome row lands. A refusal before that opens no act.

No act and no temporal event is opened at ask time to say "I chose these words." That act belongs
with issue #4956.

What does record that this command asked:

- The turn's tool call, in `dig turn-steps`, when that record is kept.
- The dig result file `$ORION_DIG_HOME/dig/<date>/body-move-N.json`, when the command returns.
  A Hub refusal is HTTP 200, so it gets a file. Live default home is `/mnt/orion-fcc`. These day
  folders are not pruned by this command.
- `$ORION_DIG_HOME/body/moves.jsonl`, one line before the Hub call and one line with the outcome.
  `chooser` is orion. No why. The first line is still there when the result file is not written
  (lost connection, Hub 5xx).

The Cortex request carries no chooser field: a `move_chooser` field was removed because nothing read it
(Orion's review of PR #4967, question 4). The second copy of "Orion chose" is the Pi's own row,
`embodied_action.source='orion'`, which joins to the ask file on `action_id`. Juniper's
`attended_session.sh --label` attaches only to the next RC drive or nudge (spec 6.4), never to a
`source='orion'` move, so no label joins to Orion's moves today (issue #4970).

## Stop does not recall a move

A stop click, or a dropped websocket, calls `cancel_in_flight_turn`. That marks the live turn
stopped, then tells the governor to kill the Bash. Whether that kill lands during the command's
40 s wait is not verified on the running system. A move posted after the mark is refused
with `why_code` stopped ("this turn was stopped; a move already sent is not recalled"). The Hub
remembers that stop after the turn entry is dropped, for the same 30 minutes an entry may live,
so a late ask is not told the turn was never there. A turn the Hub never had, or one that ended
without a stop, is `not_live`. A stop click that finds no entry writes nothing: the turn already ended,
so a late ask stays `not_live`. Remembered stops older than 30 minutes are dropped whenever the list
is touched, including stops nobody asks about again. A new turn with the same id clears the remembered stop.

Stop does not recall a move that already passed the live-turn check. The Hub does not send a
cancel to the Pi. The car may still move. The entry object stays until `execute_unified_turn`
returns, so the in-flight ask can finish its count. `lookup` hides it.

The Hub page's normal chat is the websocket. `fetch('/api/chat')` is the fallback when that
socket is down. The stop button only knows a websocket connection. `POST /api/chat` does not
call `cancel_in_flight_turn`. On that path the entry stays listed
for the whole turn, including the command's 40 s wait, and a stop click does not stop the move.
The Pi's armed session and the RC proof are the barrier. Stop still does not recall a move
already sent.

## Data touched and privacy

- Orion's why goes to Cortex and on to the Pi's stored record, as in Phase 6. No new log line carries it.
  Issue #4948 (rule for the why) still applies.
- New log lines in the Hub: `body_move_ask` and `body_move_done` with the turn id, the move's own id
  (`move_corr`), the words except why, and the verb's status. `body_move_ask` is written after the
  live-turn check and before the Cortex call, on every path that can end unknown. A refusal before
  that (not live, not her chat, one at a time, the cap, no Cortex client) does not write it, because
  nothing was sent toward Cortex.
- Orion's own ask file: `$ORION_DIG_HOME/body/moves.jsonl`. One line before the Hub call
  (`outcome` asked), one line with the outcome. No why.
- No new table, channel or schema. The list of running turns is in memory only.

## What proves it worked (trace)

Acceptance check 10 of the parent spec: in a session Juniper armed, Orion runs the command in a chat turn
with her. Then an `embodied_action` row with `source='orion'` exists, and the Hub log line `body_move_ask
turn=<turn id> move_corr=<id>` joins the row's correlation id (the `move_corr`) to the turn.
The same command from a background turn answers `origin_not_allowed` and nothing reaches
`orion:physical_body:action_request`.

The row's `correlation_id` is the move's own id, not the turn's id. Reusing the turn's id for the Cortex
call could cross replies with other calls the turn makes under that id, so the log line joins them instead.

## What each outcome leaves

- Refused by the Hub before Cortex (not live, not her chat, the cap, the caller): `body_move_refused` in the Hub log, and both lines in `body/moves.jsonl` when the command ran. No `body_move_ask`. No Pi row. The dig result file is written, because the Hub answers HTTP 200.
- Refused by the verb before it publishes (no session, bad words, effort): the verb's answer in the dig result file and in `body/moves.jsonl`. No Pi row. Issue #4956 does not cover this.
- Answered by the Pi: an `embodied_action` row, `body_move_ask` then `body_move_done`, the verb's `body_traverse_ask`, the dig result file, and `body/moves.jsonl`.
- Hub said unknown while the Pi completed the move: live on 2026-12-10 at 09:08:55Z, `embodied_action` `orion-7908a6329de143c98399557a81b41f4f`, `source=orion`, `status=completed`, reason `applied_output_ttl_elapsed (no encoders: wheel motion not observed)`, `motion_observed` null, `witness_reason` uncalibrated, correlation id `941eabc1-18a7-425d-b602-525173b1f735`. The Hub read only top-level metadata and told Orion `no_skill_result` (PR #4964). The ask file did not exist yet, so that ask is not in it. Nothing in this change backfills it. Acceptance check 10 of the parent spec is not met: it wants one chat-turn move, wheels down, one correlation id Orion can read. Issue #4932 stays open until Juniper is at the car.
- Unknown (lost connection, Hub 5xx, Cortex timeout): `body_move_ask` was logged before the Cortex call when the request reached the Hub. `body/moves.jsonl` has the line written before the post. The dig result file is not written. No Pi row when the Pi never answered (issue #4956). Hub and cortex-exec log lines last as long as those container logs are kept. The ask file lasts with the other files under `$ORION_DIG_HOME`.

The dig result file is `$ORION_DIG_HOME/dig/<date>/body-move-N.json` (live default home `/mnt/orion-fcc`). This command does not prune those day folders.

Orion's turn imports dig from `/mnt/orion-fcc/repo` (`PYTHONPATH` lists that checkout before `/app`). Pulling that checkout reaches `body move` and `body moves`. Do not rebuild the governor image to ship this command: an image copy would shadow the checkout. With `ORION_DIG_HOME` unset, the ask file is `/mnt/orion-fcc/body/moves.jsonl`. The Hub route is a different deploy: rebuild `orion-hub` from the main checkout. Until that rebuild, a refusal JSON with no `why_code` key is stored as `absent`. The check that the rebuild landed: a post for a turn that is not live returns `"why_code": "not_live"`. Before the rebuild that key is missing.

The ask file and the dig day folders are the only durable copy of a Hub refusal (no Postgres row, issue #4956; container logs are bounded). They sit on `/mnt/orion-fcc`, which is the same mount as issue #4475. Nothing in the turn container copies them off the cabinet.

## Dangerous failure modes

This gate is a guard against moves nobody asked for, not a security boundary. Orion's turns all run as root
in one container (the harness governor), so one turn can read another's environment; turn ids appear in the
Hub's logs; and issue #4359 (any turn can publish on any bus channel, including
`orion:physical_body:action_request`) is open. The barrier that does not depend on any of this is on the
Pi: a session Juniper armed at the car and RC activity in the last 600 s.


- A turn id is not a secret. A process that learns the id of her running turn could ask during that turn
  (for example a concurrent background turn, if some Hub read API shows running turn ids). A per-turn token
  given only to that turn's Bash would close this; it needs a harness change: issue #4959. It still needs the session Juniper armed at the car and RC activity in the last 600 s. Those
  guards are on the Pi and do not depend on the Hub.
- A loop inside one turn: stopped at 3 moves sent.
- A lost connection after the request left: the command prints "unknown", never "refused". `body car`
  lists only moves the Pi answered (issue #4956), so the printout tells Orion to ask Juniper what the car did.
  The ask file still has the line. Issue #4956 is the Postgres row for an ask the Pi never answers.
  It does not cover a refusal before anything is published (Hub gate, or the verb's own no-session
  refusal). Those have no `embodied_action` row. The ask file is the record of them.
- "completed" means the Uno ran the motor command. The camera witness is uncalibrated, so no move has a
  wheel verdict; Juniper's own label (`attended_session.sh --label moved|not_moved`) is the only check that
  the wheels turned until calibration (issue #4945). `medium` effort stays refused until then.

## Non-goals

- No agent-pack or planner lane for the verb. The verb's description says `dig body move` is the only lane
  that passes the words.
- No Postgres row at ask time (issue #4956 stays open). The ask file is Orion's notebook, not that row.
- No change to the verb, the Pi, the lease, or admission.

## Disable or roll back

- Fastest: Juniper does not arm a session. With no session every ask is refused `no_session`.
- Remove the route from `services/orion-hub/scripts/main.py` and redeploy the Hub. The dig command then gets
  HTTP 404 and prints that the Hub refused.

## Acceptance checks

1. Unit: unknown, finished, or non-Juniper turn ids are refused and nothing is sent
   (`services/orion-hub/tests/test_body_move_routes.py`).
2. Unit: a live Juniper turn sends the verb with the words in `skill_args`, and the origin cortex-exec builds
   from it passes `body_traverse.origin_refusal`.
3. Unit: `execute_unified_turn` lists a turn while it runs and removes it after, also on a raise
   (`services/orion-hub/tests/test_live_turns.py`).
4. Unit: the dig command refuses outside a turn and prints unknown on a lost connection
   (`orion/dig/tests/test_body_move_cmd.py`).
5. Pin: `tests/test_body_move_verb_has_one_caller.py` names every file that names the verb.
6. Live (UNVERIFIED until done): acceptance check 10 of the parent spec, in a session Juniper armed.
7. Unit: a move posted after `stop` is refused `not_live`, and a move already claimed still finishes
   (`test_a_move_posted_after_stop_is_refused_not_live`,
   `test_stop_hides_the_turn_and_does_not_clear_a_move_already_claimed`).
8. Unit: a lost Hub call appends `body/moves.jsonl` with `chooser` orion and no why, and writes no
   result file (`test_an_unknown_outcome_is_in_the_trace_and_the_why_is_not`,
   `test_cli_unknown_writes_the_trace_and_no_result_file`).
