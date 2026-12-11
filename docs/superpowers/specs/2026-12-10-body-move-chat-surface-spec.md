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
   adapter reads them) and `metadata.utterance_origin = "juniper"`. No dispatch flag. This is the same path
   the container bring-up route uses to send a skill with arguments.
7. The verb runs its own checks unchanged: origin gate, the four words, an armed session from the Hub's body
   state, effort. Then the Pi's lease and admission (RC activity in the last 300 s, rate) decide.
8. The command prints the verb's answer: status, reason, a wait time, the action id.

## Data touched and privacy

- Orion's why goes to Cortex and on to the Pi's stored record, as in Phase 6. No new log line carries it.
  Issue #4948 (rule for the why) still applies.
- New log lines in the Hub: `body_move_ask` and `body_move_done` with the turn id, the move's own id
  (`move_corr`), the words except why, and the verb's status.
- No new table, channel or schema. The list of running turns is in memory only.

## What proves it worked (trace)

Acceptance check 10 of the parent spec: in a session Juniper armed, Orion runs the command in a chat turn
with her. Then an `embodied_action` row with `source='orion'` exists, and the Hub log line `body_move_ask
turn=<turn id> move_corr=<id>` joins the row's correlation id (the `move_corr`) to the turn.
The same command from a background turn answers `origin_not_allowed` and nothing reaches
`orion:physical_body:action_request`.

The row's `correlation_id` is the move's own id, not the turn's id. Reusing the turn's id for the Cortex
call could cross replies with other calls the turn makes under that id, so the log line joins them instead.

## Who decided, stop, and what each outcome leaves

- Who decided: no stored record says Orion chose the move. The route marks the request `utterance_origin="juniper"` only because the verb's gate accepts nothing else. `embodied_action.source='orion'` names the channel, not the decider. The evidence that Orion chose it is the chat turn's own tool-call record (`dig turn-steps`) and the dig result file. An act opened at ask time with Orion as actor belongs with issue #4956.
- Stop: the stop button cancels only websocket turns. A cancelled turn leaves the live-turn list when `execute_unified_turn` unwinds, so a later ask is refused `not_live`. A turn on the HTTP `/api/chat` fallback cannot be stopped. Stop never recalls a move already sent.
- Outcome evidence: refused or answered -> dig result file `/mnt/orion-fcc/dig/<date>/body-move-N.json` plus Hub log lines. Unknown (lost connection, Hub 5xx) -> only the Hub's `body_move_ask` and cortex-exec's `body_traverse_ask` log lines, kept as long as Docker keeps the logs.

## Dangerous failure modes

This gate is a guard against moves nobody asked for, not a security boundary. Orion's turns all run as root
in one container (the harness governor), so one turn can read another's environment; turn ids appear in the
Hub's logs; and issue #4359 (any turn can publish on any bus channel, including
`orion:physical_body:action_request`) is open. The barrier that does not depend on any of this is on the
Pi: a session Juniper armed at the car and RC activity in the last 300 s.


- A turn id is not a secret. A process that learns the id of her running turn could ask during that turn
  (for example a concurrent background turn, if some Hub read API shows running turn ids). A per-turn token
  given only to that turn's Bash would close this; it needs a harness change: issue #4959. It still needs the session Juniper armed at the car and RC activity in the last 300 s. Those
  guards are on the Pi and do not depend on the Hub.
- A loop inside one turn: stopped at 3 moves sent.
- A lost connection after the request left: the command prints "unknown", never "refused". `body car`
  lists only moves the Pi answered (issue #4956), so the printout tells Orion to ask Juniper what the car did.
- "completed" means the Uno ran the motor command. The camera witness is uncalibrated, so no move has a
  wheel verdict; Juniper's own label (`attended_session.sh --label moved|not_moved`) is the only check that
  the wheels turned until calibration (issue #4945). `medium` effort stays refused until then.

## Non-goals

- No agent-pack or planner lane for the verb. The verb's description says `dig body move` is the only lane
  that passes the words.
- No stored record at ask time (issue #4956 stays open).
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
