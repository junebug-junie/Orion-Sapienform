# Retro browser play

Hub `/retro` provides keyboard/gamepad play without an additional access code. The native
core remains in the isolated Retro container. No ROM or core runs in the browser.
No images, audio or inputs enter memory, chat or cognition. No save/load API exists.

## Scripted baseline

After starting the game and connecting a controller, open More and choose
**Run scripted baseline · 60s**. It transfers only your current port to the
visibly labeled `scripted-right-jump-v1` baseline. It repeats right/jump;
it does not perceive, learn, or demonstrate Orion's game competence.
**Take this controller** interrupts it with the existing neutral-frame handoff.
Pause, leaving/closing the sponsoring browser, a missed policy deadline, or the
60-second budget stops it. Resume returns human control, never restarts the script.
Status lists active scripted ports; the evidence journal attributes applied
actions by policy ID and epoch. No cognition or memory writes occur.

The owner-scoped service API also accepts a 5–1800 second budget. Start requires
the live input connection, generation, port, and `expected_epoch` of the human
lease being transferred. Stop names the current script epoch. Neither operation
implicitly starts or resumes a game. There is no arbitrary-code upload.
See [remaining original-spec gates](../superpowers/specs/2026-10-20-retro-continuation-status.md).

## Setup

For a new installation, from clean primary main after merge, sync templates and
prepare private credentials. **Do not rerun `install_catalog.py` on an existing
custom catalog:** it reconstructs the kit catalog and can remove imported entries.
An existing installation should preserve its catalog and credentials.

```sh
python3 scripts/sync_local_env_from_example.py
python3 services/orion-retro/evals/install_catalog.py --env services/orion-retro/.env
python3 services/orion-retro/evals/configure_hub.py --env services/orion-hub/.env --origin https://YOUR-EXACT-HUB-ORIGIN
scripts/safe_docker_build.sh orion-retro up -d --build
scripts/safe_docker_build.sh orion-hub up -d --build
```

Use the exact scheme, hostname and port from the browser. No wildcard, automatic
Host trust or forwarded-header trust. HTTPS is recommended. HTTP supports keyboard
play, but does not encrypt game traffic; gamepads require a secure
browser context (HTTPS or localhost). Do not expose this scoped operator interface
on an untrusted HTTP network. Existing Hub routes do not gain authentication.

Retro uses Hub's network access boundary: anyone who can reach Hub can control
Retro. POST requests and WebSockets still require the configured exact Origin.
There is no Retro login, cookie, access code or lock button. The installer creates
only the distinct backend `hub.token` in `~/.local/share/orion/retro/service/hub-auth/`.
It remains private (0600); neither it nor the CLI credential is sent to the browser.
Old `browser.code` files are unused and may be deleted.

Hub mounts only the dedicated Unix socket directory and Hub credential directory.
The emulator gets only `hub.token`, never browser-provided credentials. Its network remains `none`.
CLI and Hub credentials cannot access each other's session or evidence. One game
session still exists at a time. An active CLI session must be stopped by its owner
before a browser can start a game. No browser-supplied principal is trusted.

## Use

Open the Retro tab from Hub's section launcher (`/#retro`). Leaving the tab
unloads its game frame and releases control. The standalone `/retro` page also works. Choose a game, and start a
new game. NES and SNES share this list; SNES titles end in `(SNES)`.
Click the screen. Arrow keys move; Z is A; X is B; Enter is Start;
Shift is Select. The Start button also sends Start. Sound begins after a click.
SNES adds keyboard A → Y, S → X, Q → L, W → R. These extra keys are ignored
by NES sessions. The running game's system controls the mapping; merely browsing
another title in the dropdown does not change a running game's controls.

A second window can connect to the current game using Player 2. Both windows share the Hub operator. Select the player before connecting. Standard gamepad
buttons map to the same controls, by position in the Nintendo layout: right face button A, bottom
face button B, D-pad or left stick to move, Start and Select in the middle. An 8BitDo Pro 2
works in X-input mode (mode switch on the back set to X); the page names the controller it
found, or says to switch modes when a controller is not in the browser's standard mapping.
Over Bluetooth some Linux browsers still report X mode as non-standard: use a USB cable then.
For SNES, top face button is X, left face button is Y, and L1/R1 are L/R.
L2/R2 keep their save/load chords below. This is a Hub mapping change; it does not
flash the controller or modify a stored hardware profile. Firmware updates are a
separate device operation and physical controller input must be checked on Carbon.
Two pads on one machine: Player 1 takes the first standard pad, Player 2 the second.
Let Orion play (next to New game): Orion plays in 30-minute turns (Retro's limit), renewed by
the page when one ends, until you click the game, press a game key or any controller button, or
use Take this controller. A hidden or closed tab ends it (nobody is watching). Only a turn that ran
out its time is renewed: if someone else takes the controller (another window), Orion stops and the
page says so. A lost connection also ends it. No heat or strain gate applies to these turns (the
planner is interactive priority); solo play keeps its own gates. Try Orion goals stays the 60-second
experiment.
Pad save and load: hold Select and press L2 to save (like F7), or R2 to load the newest save
(like F10). On N64 (which has no Select button; on a Tribute64 this is the left grey button above
Start), tapping Select alone saves on release, while Select + R2 still loads without saving. On
NES and SNES, the pad's Select is held back until it is released, so a chord never pauses Zelda;
Select pressed and released alone reaches the game as a 150 ms tap. The chords work only while
the game is connected and has focus, is fullscreen, or has the chat panel open; one chord per
Select hold.
Press any controller button once after connecting it: browsers only list a pad after input.
Fullscreen play takes pad input without clicking the game first. A competing controller is refused until explicit
Take this controller; the previous lease then becomes invalid. Focus loss, hidden
tab, gamepad removal and disconnect release control. The last controller leaving
pauses the game. Connect / resume reacquires a new lease. Restart never resumes play.

## Transport contract and limits

This first browser implementation uses same-origin WebSockets rather than the
proposed WebRTC/UDP transport. Measured browser play works through the existing
Hub HTTP path, preserving the emulator's complete network isolation. It avoids
new ICE/UDP exposure and native codec dependencies. It is a LAN prototype, not a
claim of equivalent WAN latency or congestion handling to WebRTC.

The native child copies video before the callback expires, strips row padding,
and copies stereo s16le PCM. Media is transient. Every two emulated frames it
tries a fixed-size single-packet shared slot; a busy/full slot drops packets without blocking
the controller loop. A separate API task compresses packets off the event loop.
Slot locks are acquired without waiting. If a worker dies mid-copy, the API
discards the abandoned slot with that session rather than blocking on a partial pipe packet.
Only the latest compressed packet is retained. At most two viewers exist; sends
have a 250 ms deadline. Paused disconnects release viewer slots.

Wire v1 is zlib of: four-byte big-endian JSON length, UTF-8 JSON, packed video,
stereo s16le audio. Header: version, native frame, width, height, libretro format
(0=1555, 1=XRGB8888, 2=565), video_bytes, sample_rate, cumulative sample_end,
audio_frames. Maximum geometry 512×512; maximum PCM chunk 65536 bytes. Current NES
core yields 256×240, ~60.10 emulated FPS, ~30.05 delivered frames/s. Browser keeps
one decode in flight plus one latest packet. Audio gaps discard queued sources.
Video is drawn immediately after decode; returning presentation credit never
waits for the audio clock or a browser timer. PCM starts at least 25 ms ahead of
the audio clock; a queued start more than 50 ms ahead resets audio to the current
packet. This bounds scheduled start delay, not sound heard at speakers. Bursty
delivery can discard audio; actual A/V drift still needs an output-device check.

The separate input socket preserves one upstream connection per browser. Each
valid input is acknowledged after its native frame. Hub never multiplexes owners.
No changes to global schemas, bus channels, model metrics or autonomy loops.

## Evidence and acceptance

```sh
python -m pytest tests/retro services/orion-retro/tests -q
python -m pytest services/orion-hub/tests/retro -q
PYTHONPATH=. python services/orion-hub/evals/retro_browser.py --output /tmp/retro-browser-check
```

Install Hub npm dependencies first; the eval uses Puppeteer. Use a venv with Retro
requirements and Hub's aiohttp. The eval builds no image: run the safe Retro build
first. It starts its own isolated native container plus the actual Hub router,
rendered template and static file in a local test server, then removes its container.
CI uses only the original authored Pad Lab ROM. An explicit `--catalog` and
`--game spacegulls` exercise the operator-owned game; no ROM is uploaded to CI.
Reports contain rendered pixel diversity, nonzero PCM scheduled through Web Audio,
applied keyboard and synthetic standard-gamepad actions, blur pause, reconnect,
and cancellation of a delayed resume after blur. A screenshot is retained.

Local Spacegulls check passed beyond 1,850 native frames with visible gameplay and
nonzero scheduled audio. The real-container fault eval still exercises worker
crash, quota, TTL, takeover ordering, and egress denial. **UNVERIFIED:** physical
controller, actual speaker output, user-device input-to-photon p95 <=100 ms and
30-minute actual-client A/V drift <=80 ms. Automated PCM scheduling is not proof
of sound heard at speakers. These acceptance gaps remain explicit before claiming
full P2 performance qualification.

Disable: set `HUB_RETRO_ENABLED=false` and recreate Hub through the wrapper. This
closes browser sockets; lease expiry pauses play. Preserve catalog and evidence.
Do not remove operator artifacts or downgrade to a save-capable core implicitly.

### Input latency and reconnect regression

Inputs are sent every 50 ms independently of acknowledgment arrival. A browser
allows at most 24 outstanding inputs, 4 KiB of WebSocket send buffering, and one
second without acknowledgment of its oldest input; crossing a bound releases
control. The server's lease expiry is 2 s (see Lease expiry below). Negative replies for
validated input include port/epoch/sequence so old replies cannot clear a newer
lease. Repeated Connect / resume reuses an open input connection. An expired,
unleased connection closing does not cancel another connection's resume grace.

The browser eval's `--ack-delay-ms 350` variant reproduces the original stall with
the old client. The corrected client continues applying input; deliberately
suppressing every acknowledgment still stops play within the bounded window.
This checks delayed replies, not arbitrary network loss or user-device latency.

The Retro input socket reads continuously; each input waits for its native frame
in its own task. Before 2026-10-20 the socket read the next input only after the
previous acknowledgment. One slow acknowledgment (measured up to 217 ms live)
then held newer input past the 250 ms lease, and the game paused mid-play
(`no_controller` in evidence). An older input that a newer one replaces before its
frame is answered `superseded`; the browser counts that as resolved, not as lost
control. Regression: `test_slow_ack_does_not_gate_reading_the_next_input`.
Trade-offs: during a stall, a press and release that both arrive before one
frame collapse to the release. Input from both browsers shares the API's 24-command
cap, so a stall longer than about 0.5 s can return `unavailable_or_busy` (shown as
Control interrupted). Timeout cleanup is shielded from socket cancellation
(`test_cancelled_input_cannot_abandon_timeout_cleanup`).

### Grant grace

A fresh lease waits 1 s for its first input; after that, each input still expires
after 250 ms. Before 2026-10-20 the 250 ms clock started at the grant, before the
grant reply had crossed Hub and Tailscale to the browser. Every Connect / resume
from a remote laptop then lost control with zero applied inputs. A granted lease
holds the neutral mask, so the longer first window cannot hold a button down.
Regression: `test_fresh_lease_waits_for_first_input_across_the_grant_round_trip`.

### One-button play

The page shows the game picker, New game and Mute. Player choice, Connect /
resume, Pause, Stop, Start and Take this controller are under More. After New
game (or a click on the game), lost control heals itself: up to three reconnects
in 10 s, then the page asks for New game. Leaving the window still releases
control and cancels pending reconnects; returning focus or clicking the game
reacquires it. Pause and Stop turn self-healing off until the next click on the
game. The browser eval's delayed-ack variant now asserts that play resumes after
acknowledgments return, with no Connect click.

### Lease expiry

A lease now expires after 2 s without input (`LEASE_TTL`), at grant and after
each input. Live 2026-10-20, after #2772: on each grant the first input arrived
about 500 ms later, and the second never arrived within 250 ms. The browser ran the
Retro page's 50 ms timer at about 1 Hz, as browsers do for pages they treat as
background. Key presses and releases are still sent at once. Socket close,
blur and hidden tabs still release control immediately. The cost: a browser
that freezes without closing its socket can hold its last buttons for up to 2 s.
Regression: `test_lease_survives_throttled_browser_heartbeat`.

## Dedicated relay (hub-retro-gateway)

Game traffic (`/api/retro/*`) runs in its own small process, `hub-retro-gateway`
(`services/orion-hub/scripts/retro_gateway.py`, loopback port
`HUB_RETRO_GATEWAY_PORT`, default 8092). It uses the same router, origin check and
credentials as Hub, and it starts in under a second. Hub keeps its own copy of the
routes, so play still works through Hub until the route below exists.

Why: Hub's single event loop also serves every open Hub page. A/B with
`retro_play.mjs` on 2026-10-20, with a Hub page open in another tab:
- Through Hub: 55 inputs reached the server, acknowledgments took 720 ms p50, and
  play dropped 4 times.
- Through the relay: 944 inputs, 17 ms p50, no drops.

One-time route (operator, on athena; tailscale serve strips the mount path):

```sh
sudo tailscale serve --bg --set-path /api/retro http://127.0.0.1:8092/api/retro
```

Check: `tailscale serve status` lists `/api/retro`, and
`curl -s http://127.0.0.1:8092/api/retro-gateway/health` returns `{"status":"ok"}`.
Undo: `sudo tailscale serve --bg --set-path /api/retro off`.

The Retro tab also unloads Hub's other embedded pages (e.g. the `/spark/ui` WebGL
visualizer) while it is open. That visualizer used ~22% of the shared browser
thread. Leaving Retro reloads those pages, so their in-page state (scroll,
filters, a loaded Gephi graph) starts fresh. New game ends the existing game
instead of failing with `session_active`. Every Hub window shares one Hub
credential, so New game in one window also ends a game started in another; saves
are off. The relay has its own 8-socket cap, separate from Hub's; Retro itself
still allows 2 input sockets.
A paused game's inputs now answer `session_paused:<why>`, so the page reconnects
after a lapsed lease, a dropped controller or an overload pause (at most 3 times in
10 s). It honors an explicit Pause, including one pressed on an already auto-paused game.

## Transport recovery and rollout (2026-11-11)

The relay (`scripts/retro_transport.py`, shared by Hub and the dedicated gateway)
retains one latest **complete** media packet, including its PCM. Sends have a
750 ms deadline. A timed-out send closes that socket; it never retries a partially
sent WebSocket message. Input acknowledgments remain ordered and are never dropped.
The private native input write keeps its existing 250 ms deadline. HTTP deadlines,
origin checks, ingress/message/socket caps, and native lease expiry are unchanged.

The page reconnects only media for a media disconnect (300 ms retry, three retries
per ten seconds). Missing/stale pictures send neutral human input after at most
one second; a missing picture for three seconds closes the input controller or
co-play sponsor. Co-play is not automatically reacquired: sponsor loss still ends
the grant, and existing session export follows it. Dropped PCM causes the existing
sample-discontinuity audio flush. Hidden tabs, page close, Pause and Stop release
control; Pause/Stop do so before awaiting HTTP. Old session/intent/socket callbacks
cannot restore a lease or picture. Another human's `port_owned` remains a conflict.

Automatic Resume is permitted only with `capabilities.conditional_resume=true`
from native `/health/ready`. The request echoes the automatic pause reason; the
worker checks it atomically against its current reason. A newer explicit Pause
wins. Against an older native service the page can reconnect media, but an
auto-paused controller may need an explicit click to resume. The capability is
cached for the page lifetime: **refresh/roll back the page before downgrading a
native service** that advertised the capability.

After merge, deployment from clean synchronized primary main on Athena:

```sh
scripts/safe_docker_build.sh orion-retro up -d --build retro
scripts/safe_docker_build.sh orion-hub up -d --build hub-retro-gateway hub-app
```

Recreating Retro ends the current session; save first and reload afterward. Hub's
static directory is bind-mounted and the asset version is bumped, so a pull can
expose the new page before image rebuilds; capability negotiation keeps that
mixed-version interval conservative. The Hub command restarts chat as well as the
gateway because both import the shared router. No deploy was performed for this
patch. Runtime acceptance on Athena remains UNVERIFIED until deployment and play.

Inspect `docker logs orion-athena-hub-retro-gateway` for
`retro_relay_closed sid=... channel=input|media reason=...`. Reasons include
`browser_disconnected`, `upstream_closed`, `send_timeout`, `transport_error`, and
`invalid_browser_message`; `retro_relay_connect_failed` records handshake failures.
No token or raw input/media payload is logged. These are diagnostic logs, not
cognition signals.

Regression gates and isolated browser eval (never targets a production game):

```sh
python3 -m pytest services/orion-hub/tests/retro -q
python3 -m pytest services/orion-retro/tests tests/retro -q
PYTHONPATH=. python3 services/orion-hub/evals/retro_play_panel.py --output /tmp/retro-panel-recovery
PYTHONPATH=. python3 services/orion-retro/evals/container_smoke.py --output /tmp/retro-native-recovery
```

The browser eval injects a dropped media socket and a silent stream, then checks
co-play handoff/renewal/take-back. The native smoke rejects a delayed conditional
resume after an explicit Pause. Unit tests cover slow/stuck writes, bounded media,
cleanup, origin isolation, unrelated HTTP routes, stale session callbacks, another
owner, old native capability, and hung Pause/Stop requests.

### Post-deploy lag regression: acquisition and socket buffers

The original recovery patch could discard a slow successful controller grant when
another canvas click or focus recovery started a new connect before its response.
The server then held a lease that the page never used. A pending acquisition now
blocks those redundant reconnects, times out/aborts after five seconds, and cannot
overwrite a newer takeover. Pause/Stop can still interrupt it immediately. The
native browser eval delays a control HTTP response by 650 ms and clicks repeatedly;
this is a separate fault from delaying input acknowledgments.

One latest application packet was also insufficient to prevent video lag: a send
can return after copying frames into TCP/proxy buffers, before the browser renders
them. The negotiated media path now bounds those accepted-but-unpresented frames:

- Proxied `GET /api/retro/health/ready` adds `capabilities.retro_media_ack_v1=true`.
- The page opts in with `/api/retro/sessions/{id}/media?flow=ack-v1` only when that
  capability is advertised. Native Retro's media protocol does not change.
- The gateway sends at most three frames ahead. Browser media messages `{ "ack": N }`
  cumulatively acknowledge the Nth message on that connection **after presentation**.
  If the browser skips pending frames, its later cumulative ack releases their
  credits too. The gateway validates increasing integer acknowledgments up to its
  actual sent count; these messages never reach the native controller.
- While credits are exhausted, the reader keeps only the latest native packet.
  On recovery, old pictures are skipped rather than drained into play. Existing
  PCM discontinuity handling remains responsible for audio gaps.
- Origin checks, socket/message/rate limits and stalled-picture safety remain.
  Old pages/new gateways and new pages/old gateways keep legacy media. Refresh the
  page before a gateway downgrade because negotiation is cached for that page.

After merging, update clean primary main and rebuild Hub through the wrapper:

```sh
scripts/safe_docker_build.sh orion-hub up -d --build hub-retro-gateway hub-app
```

Then reload `/retro` (asset v15). No native Retro rebuild is required for this
follow-up. This command also restarts Hub chat; the gateway and Hub share router
code. Carbon's Wi-Fi still showed independent 50–200 ms jitter and occasional
loss during diagnosis; actual user-device play remains UNVERIFIED until deployment.

## Play harness (`evals/retro_play.mjs`)

Plays like a person: real Chromium, real Hub tab, scripted Mario input. It records
input cadence, acknowledgment latency, socket closes, status text, main-thread long
tasks and the server journal.

```sh
node services/orion-hub/evals/retro_play.mjs --url https://athena.tail348bbe.ts.net \
  --hub --game super-mario-bros --seconds 30 --cpu 4 \
  --evidence-dir ~/.local/share/orion/retro/service/evidence --out /tmp/retro-play
```

- `--hub` plays inside Hub's tab (iframe); omit it for standalone `/retro`.
- `--cpu N` throttles the renderer.
- `--override /static/js/x.js=local/file.js[,...]` serves working-copy files in
  place of the deployed ones, so client fixes can be tried against live without a
  deploy.

`--url` is required. A run starts a real game on that service and ends any game
already running there, so do not run it while someone is playing.

### Zelda co-play harness (`evals/retro_coplay.mjs`)

Watches Orion play: a real browser loads a Zelda save, clicks the game (as a person
would), hands the controller to Orion (**Try Orion goals**) and hands it back every
time a 60 s grant ends. At the end it reads that session's action bets from
orion-prediction and records every socket close, with the code or stack that closed it.

```sh
RETRO_PUPPETEER_PACKAGE=/mnt/scripts/Orion-Sapienform/services/orion-hub/package.json \
node services/orion-hub/evals/retro_coplay.mjs --url https://athena.tail348bbe.ts.net \
  --game the-legend-of-zelda-prg1 --minutes 5 --out /tmp/coplay [--save <id>] [--no-click]
```

It loads a real game and ends any game already running, like `retro_play.mjs`.
First live run (2026-10-23, 5 min):
- 5 grants and 15 bets, 11 of which worked.
- Orion took the top-ranked option 11 times.
- The atlas went from 2 rooms to 7.
- It also found a planner bug: in a room with 4 enemies Orion answered "fight nearest,
  enemies_cleared, value 1" 13 times, and each answer was refused for the stray number.
  A stray value on a non-room prediction is now dropped instead.

### Quick taps

A newer input that replaces a pending one before the next frame no longer erases
the older one's buttons: they are held for exactly one frame (`latch` in
`app/control.py`). A newer latched direction replaces an older one, and a latched direction yields to
the current opposite one. A `superseded` reply therefore no longer means "never
reached a frame": its buttons are held for that one frame.
Live 2026-10-20: on Crystalis's title screen, 1 of 4 quick Start taps reached the
game; with the latch, 4 of 4 did and the intro started. Regression:
`test_tap_inside_one_frame_still_reaches_the_game`. `retro_play.mjs` now taps
Start 4 times and reports `start_presses_applied` from the server journal.

### Start readiness

A command (such as the browser's resume right after New game) first waits for the
worker to report ready, up to the 10 s start limit. Then its 0.75 s command
timeout starts. Before 2026-10-20 the command clock started while the core was
still loading (~0.48 s measured). Nova then failed at frame 0 with
`worker_unavailable`. With the wait, all 6 catalog games pass `retro_play.mjs`
(4/4 Start taps, no drops). Regression:
`test_command_waits_for_a_starting_worker_instead_of_failing_the_session`.


### Optional goal experiment

`Try Orion goals · 60s` requires default-off `RETRO_COGNITION_ENABLED` (Retro)
and `HUB_RETRO_COGNITION_ENABLED` (Hub/relay). It hands off only the currently
owned port. The UI displays goal/rationale/outcome; `Take this controller`,
Pause, a hidden tab and disconnect retain priority. Blur alone keeps the handoff, so
you can watch from another window (2026-10-23). Five-second motor goals expire to
wait if background planning is unavailable. The gateway uses GPU-pool background
admission; thermal refusal is not an emulator failure and must not be bypassed.

See the [goal-loop implementation record](../superpowers/specs/2026-10-20-retro-goal-loop-implementation.md)
for the fingerprinted Nova observation scope, unknown cases, local evidence,
and the real-planner acceptance gate. No deployment or game restart is implied.

## Zelda play: planner v2, play panel, solo leisure

Spec: [Orion plays The Legend of Zelda](../superpowers/specs/2026-10-22-orion-plays-zelda-design.md)
(Hub half: sections D, E and the Hub view). Needs the Retro-side Zelda reader,
navigator and atlas (Lane A) to be deployed; until then the Hub code is idle.

- **Planner v2** (`scripts/retro_planner.py`, `plan_zelda`). One request per Retro
  decision (room entry, goal finished, death, stuck), at most one in flight per
  process, local GPU route `metacog_background` only. The prompt holds a 22x32
  text map of the room (Link, enemies, drops, caves, learned-blocked tiles; walls
  only when Retro includes the grid in its offer, otherwise the map says so), the
  atlas neighbourhood and the last 5 decisions with their verdicts (the Hub keeps
  them from Retro's `last_finished`), plus a plain line naming the sides Link can
  walk off (Retro's `open_sides`, overworld only, each labelled visited or never
  visited) and "nothing changed" on any goal whose start and end digests match
  (never a `wait` or a `stopped:*` goal). Two answers are refused: an `exit`
  through a side that is not open (`planner_side_closed`), and the previous goal
  again when it changed nothing or was a completed `explore` toward a closed side
  (`planner_repeats_no_effect`). A refused answer gets ONE retry with the reason
  appended, only when the first answer took under 12 s (Retro's offer lives 30 s);
  a second refusal is final (2026-10-23: the old
  prompt asked "explore S" eight times against a solid wall). Replay that moment
  against the real model with `evals/zelda_planner_replay.py`. A parse failure, an unsupported goal or an unknown observation
  produces no goal; Retro's motor holds `wait`. A heat shed returns
  `503 {"detail":"gpu_pool_unavailable","reason":"shed:cabinet_hot","retry_after_sec":N}`
  and the shared `orion/gpu_pool/shed_backoff.py` rule spaces the retries.
- **Play panel** (`/retro`, "Orion's map and goal"). The atlas grid (16x8 rooms;
  bright edge = exit Orion used, `c` = cave, `×` = deaths, outline = current room),
  the current goal with its reason and prediction, and the last 5 verdicts. During
  a shed it reads "Orion is waiting: cabinet hot". A solo session is shown live
  when the page opens, by watching only (media socket); clicking the game or
  `Take this controller` acquires a controller, which preempts Orion.
- **Solo leisure** (`scripts/retro_leisure.py`). Started only by Hub's leisure
  timer (`scripts/retro_leisure_self_start.py`, every 300 s, since 2026-11-05; it calls
  `should_start(config)` and then `run_leisure_session(config, act_id=...)`). Doer gates, checked at start and every
  30 s, each with a named reason in the journal: arousal known and not strained,
  no `cabinet_hot`, no relay socket open and no human Retro action in 10 min, no
  game already running, one start per 3 h, 90 min per rolling 24 h, 30 min per
  session, `RETRO_LEISURE_ENABLED=true` (the rollback lever). Ends after 3
  consecutive sheds, or earlier (`shed_wait_policy_lost`) when Retro drops the
  policy after 60 s with no goal; the paused orphan game is then closed. Loads the newest compatible save or starts fresh, and saves
  at the end. When a human may be in control (they acted, or presence cannot be
  read), it never saves over or stops their game: it only releases its port.
- **Shared state** (`scripts/retro_presence.py`, Redis on `ORION_BUS_URL`):
  `orion:retro:presence:human_at`, `orion:retro:presence:browser:<id>` (15 s TTL),
  `orion:retro:leisure:{status,ledger,journal,lock}`. Read the journal with
  `redis-cli -u $ORION_BUS_URL lrange orion:retro:leisure:journal 0 20`.
- **Browser eval** (fixture Retro, real template/asset/router):
  `python services/orion-hub/evals/retro_play_panel.py --output /tmp/retro-play-panel`
  (set `RETRO_PUPPETEER_PACKAGE` to a `package.json` with puppeteer installed if
  the local `node_modules` is incomplete).
- **Session end** (`scripts/retro_session_end.py`). Leisure returns a `RetroSessionEnded`.
  Co-play sends one to `app.state.retro_session_end_sink` (none registered means nothing is
  written). It carries Retro's atlas record (`rooms_new`, `deaths`, `controller_frames`), and a
  field stays None when Retro did not report it.

## The sitting record (game company design, patch 1)

Design: [Game company](../superpowers/specs/2026-11-16-game-company-watch-and-commentary-design.md), section 1.

A sitting is one stretch of play by a person. Hub records it. No model is called, and no picture or
sound of the game is read: the record comes from the controller's input only.

**What counts as play.** A change of the button mask in a browser input message (a press or a
release), or a stick pushed past its dead zone on N64. The page repeats a held state every 50 ms;
repeats are not counted. A sitting opens on the first change and ends when no change came for
`HUB_RETRO_SITTING_GAP_SEC` (300). Its end time is the last change. Stop ends it at once. When an
input socket closes, its button state is forgotten, so a reconnect cannot count as a press.

**Where it lives.**

- The pure rules: `orion/retro/sitting.py`. The I/O: `services/orion-hub/scripts/retro_sitting.py`,
  in the process that relays the input (hub-retro-gateway).
- Redis `orion:retro:sitting`: the open sitting as JSON, refreshed every 15 s, gone when nobody
  plays (TTL 180 s if the process dies). Hub's chat turn and the office reach-out read it.
- Postgres `retro_sitting`: one row per sitting, written at open, once a minute, and at close.
- Postgres `retro_play_sessions`: a sitting of `HUB_RETRO_SITTING_MIN_SEC` (120) or more adds one
  row of kind `human_play`. Orion's frames are 0. The Temporal Self source `retro_play` turns it
  into a play arc whose label names the person as the player ("Someone played <game> for 47 min").
  The row is written 5 minutes after the last press, so the day record reads this table by write
  time (`created_at`), not by end time.

**After a crash or a database fault.** `recover` runs when the gateway's database pool opens and
each time a sitting opens. It closes a `retro_sitting` row that a dead process left open (at its
last input, `end_reason = 'recovered'`), and writes the play row of any closed sitting of the last
7 days that has none. Both steps are safe to repeat. Log line: `retro_sitting_recovered`.

**Who is playing.** Nothing guesses. The game page asks once per sitting ("Who's playing?"), and
only the page that holds the controller: a second screen that only watches is not asked.
`POST /api/retro/sitting/player {"player": "juniper" | "guest", "sitting_id": "<id>"}` stores the
answer; an answer for a sitting that is no longer open gets 409. "Not now", or no answer, means
"Someone" in every record. `GET /api/retro/sitting` returns the open sitting.

**What Orion gets from it.**

- One line in the chat prompt's Situation block while a sitting is open: "Play: Someone is playing
  <game> on your Retro service, for 47 min so far. ..." (`orion/hub/turn_orchestrator.py`
  `_situation_with_game_sitting`; log line `game_sitting_line`).
- The same sentence in the office camera's reach-out prompt. The camera is not silenced.
- After the sitting: one play arc in Orion's day, and one line in the closed-day block.

**Checks.**

```sh
# the open sitting, as the page sees it
curl -fsS http://127.0.0.1:${HUB_RETRO_GATEWAY_PORT:-8092}/api/retro/sitting
# recent sittings
docker exec orion-athena-sql-db psql -U postgres -d conjourney -Atc \
  "select started_at, game_title, round(extract(epoch from (coalesce(ended_at,last_input_at)-started_at))/60) min, mask_changes, player_stated, end_reason, backfilled from retro_sitting order by started_at desc limit 10"
# no human_play row ever credits Orion
docker exec orion-athena-sql-db psql -U postgres -d conjourney -Atc \
  "select count(*) from retro_play_sessions where kind='human_play' and orion_frames > 0"
```

Gateway log lines: `retro_sitting_opened`, `retro_sitting_closed ... recorded=play_row|too_short|no_pool|duplicate|failed`,
`retro_sitting_recovered`. A fault that repeats is logged once a minute, not once per input message.
`retro_sitting_unavailable` means the record could not be loaded at start; the game page works without it.

**Baseline.** `scripts/backfill_retro_sittings.py` replays the evidence journals through the same
rules and fills `retro_sitting` with `backfilled = true` rows. It writes no play row and no
Temporal Self event. Its default is a dry run; `--apply` is a production write. It stops at the
first sitting the live recorder stored (or 5 minutes before now), so it can run before or after the
deploy without storing a sitting twice.

**Off switch.** `HUB_RETRO_SITTING_ENABLED=false`, then recreate hub and hub-retro-gateway. Nothing
is tracked or written; the page question never shows.

**Needs.** `services/orion-sql-db/manual_migration_retro_watch_v1.sql` (the deploy gate refuses
orion-hub and orion-durable-runs without it) and `RECALL_PG_DSN` in the gateway's environment.

## Orion's look (game company design, patch 2)

Design: [Game company](../superpowers/specs/2026-11-16-game-company-watch-and-commentary-design.md), revision 4,
sections 2, 3, 6 (part 8), 8 and 9.

While a person plays, Orion looks at the game screen, as a camera. A look is perception: it does not speak and
does not judge. Only its words are kept.

**The promise, in one sentence.** Stills only, at most 4 per look, never sound, never a stream, each still gone
within the hour, and only the words are kept. The engine (`services/orion-retro`) still records nothing and calls
no model: perception begins in Hub's gateway.

**The path.**

1. The relay hands each video packet it already sends to the browser to `on_media`
   (`scripts/retro_transport.py`). The gateway keeps one packet every 2 s, compressed, 30 at most
   (`scripts/retro_watch.py`). Packets flow only while a browser has the game open. No second engine viewer.
2. Every 2 s while a sitting is open, the newest packet is decoded to a 32 x 28 brightness grid
   (`orion/retro/frames.py`). Two numbers: the change against the check 30 s earlier (for the game's histogram)
   and the change since the last look (the trigger).
3. Gates, in order (`orion/retro/watch.py`): no floor for this game -> the timer (below); change under the floor ->
   `static_skips` (+ `under_floor_with_input` when a button changed or was held); last press 60 s old or more
   -> `input_stale_skips`; less than `HUB_RETRO_LOOK_SEC` (60) since the last look -> wait; watch mode off ->
   no bid.
4. One bid in family `hub.retro_watch` (tier 1). Only `funded` runs a look. A refused bid opens no act and
   writes no row; the page shows the market's reason.
5. The act opens (actor `hub.retro_watch`, verb `look`, object `retro_sitting:<id>`; act key and correlation
   id = the want id). A GPU pool hold of class `chat` at priority `system`, carrying the want id, waits at most
   `HUB_RETRO_WATCH_SEAT_WAIT_SEC` (30). At 34 C and above the heat reflex refuses it (the page says "too hot").
6. At the grant: up to 4 packets spread over the last 30 s, decoded, enlarged 2x with hard edges, PNG,
   posted to `PERCEPT_STORE_BASE_URL`. One call on route `retro_watch` under the hold, thinking off, <= 160
   tokens. The prompt: the game title, the minutes played, the frames, nothing else. It says to write
   "unclear" when unsure and not to quote status-bar numbers.
7. The note is `stored`, `empty`, `unclear`, `copied` (equal to the previous note) or `failed`. One
   `retro_watch_look` row. The act closes 1 only for `stored`.

**The floor is per game, from live play.** Every check of every game lands in `retro_watch_change_hist`
(counts per bin of its change over the last 30 s, split by "a button changed or was held in those 30 s"). The
30-second window is the look's own window; on the step 0 frames it separated still from play on A Link to the
Past, and the 2-second step did not (`services/orion-hub/evals/retro_look_replay.py`). Once a minute each game's floor
is computed again into `retro_watch_floor`: a game gets one when it has 30 minutes of checks and one value has
at most 10% of the still checks and at least 90% of the played checks at or above it. Nothing is seeded by
hand.

**A game with no floor looks on a timer** (2026-11-25). Any floor status but `set` (`too_little_play`,
`one_sided`, `no_separation`) gives one look every `HUB_RETRO_WATCH_NO_FLOOR_LOOK_SEC` (60) while a button
changed in the last 60 s. The screen change is not read, so a slow screen (SimEarth: 302 checks, 0 looks on
2026-11-25) still gets a look a minute. No press for 60 s: no look (page code `timer_input_stale`). The first
timer look comes one interval after the sitting's first check. Each one bids in the same family, with the same
want and the same GPU seat as a floor look, so chat still wins. Counter: `retro_sitting.timer_looks` (needs
`manual_migration_retro_watch_v3.sql`; post-pull applies it) and `counts.timer_looks` in `orion:retro:watch`.
Page/watch status: `timer` (a stored note under 3 min old), `timer_waiting`, `timer_input_stale`, or
`refused`/`refused_heat`. On a timer look an exact repeat of the previous note is `stored`, not `copied`: the
prompt is stateless, so on a still screen the same words are a true look (its `similar_to_previous` is 1.0, so
a line turn groups it; the line gate's newest-note read skips such a repeat, so a still screen earns no extra line). Its act closes 0, not 1 (2026-11-25): it keeps the note fresh but says nothing new, so it does not raise how good the family looks at looking. `timer_looks` counts timer looks that bid. `input_stale_skips` counts the 2-second checks where a due timer look was held back because no button changed in 60 s (a check count, not a look count: 10 idle minutes add about 300). On the timer path it is not a subset of `checks_over_floor`, as it is on the floor path (`static_skips` never counts on the timer path; the screen change is not read there). A running line also holds looks back (the line lock), and that is not counted. Calibration keeps running, so a floor can still be set; then the floor rules apply.
`HUB_RETRO_WATCH_NO_FLOOR_LOOK_SEC=0` restores the old rule (no floor, no look, "No looks for this game yet").
Check it live: `redis-cli -u "$ORION_BUS_URL" GET orion:retro:watch` while playing a game with no
floor shows `"status":"timer"` and a rising `timer_looks`; the gateway log line `retro_watch_look ... trigger=timer`.

**The switch.** Juniper's switch on the game page (Off / Watch quietly / Watch and talk: `POST /api/retro/sitting/watch
{"mode": "off"|"quiet"|"on"}`, a standing setting for every game; "quiet" means looks and no lines) and Orion's own `dig watch` (`orion/dig/watch.py`:
`watch off --why "..."`, `watch default <game> off --why "..."`, `watch status`). Orion's choice is an act on
its ledger (actor `orion.watch_choice`); the gateway copies it into `retro_watch_preference` before every bid.
The lower of the two is in force. Neither side can turn the other's "off" back on.

**What the page says.** "Orion is watching." only while a stored note is under 3 minutes old. Otherwise why
not: the watch is off (by Orion, with Orion's words, or by the switch), no floor for this game and the timer
off, a timer game with no press for N min, a refused bid
or seat (with the reason), the screen has not changed for N min, or no button press for N min.

**What Orion gets.** The notes reach a line turn's game block (patch 3, below). Only a note a line turn checked
against its frames and found to hold becomes a Temporal Self event (`retro_look`). The sitting's play row and its
label say "Orion watched: N notes".

**Checks.**

```sh
# the watch, as the page sees it
curl -fsS http://127.0.0.1:${HUB_RETRO_GATEWAY_PORT:-8092}/api/retro/sitting | python3 -m json.tool
# the counts of the newest sittings, in report order
docker exec orion-athena-sql-db psql -U postgres -d conjourney -Atc \
  "select started_at, game_id, ring_checks, checks_over_floor, input_stale_skips, under_floor_with_input, static_skips, bids_funded, model_calls, notes_stored, failed_looks from retro_sitting order by started_at desc limit 5"
# every look has a want and a lease with the same id (the hold carries it as turn_correlation_id)
docker exec orion-athena-sql-db psql -U postgres -d conjourney -Atc \
  "select l.look_id, l.outcome, l.lane_wait_ms, l.seconds, exists(select 1 from want_ledger w where w.want_id = l.want_id) has_want from retro_watch_look l order by looked_at desc limit 10"
# the floors and the counts they came from
docker exec orion-athena-sql-db psql -U postgres -d conjourney -Atc \
  "select game_id, floor, status, checks_input, checks_no_input, round(seconds/60) min from retro_watch_floor"
```

Gateway log lines: `retro_watch_look ... outcome=`, `retro_watch_bid_refused ... reason=`, `retro_watch_no_seat`,
`retro_watch_no_bid ... mode=off`, `retro_watch_floor game=... status=`. `retro_watch_unavailable` at start means
the watch could not be loaded; the game page works without it.

**Turn it off.** `HUB_RETRO_WATCH_ENABLED=false` in `services/orion-hub/.env`, then rebuild `hub-retro-gateway`:
no packet is kept, no bid, no call.


## Orion speaks (game company design, patch 3)

Design: [Game company](../superpowers/specs/2026-11-16-game-company-watch-and-commentary-design.md), revision 4,
sections 4, 5, 6 (seams 1-3) and 8. Code: `scripts/retro_commentary.py` (hub-app), rules in
`orion/retro/commentary.py`.

**A line.** Every 15 s while a sitting is open, hub-app checks the gates: the watch mode in force is `on` (watch
and talk), no turn of Juniper's runs, no line runs, no look is in flight, the last line or chat-box exchange ended
`HUB_RETRO_LINE_MIN_GAP_SEC` (120) ago, and a note was stored since then. Then one bid in family
`hub.retro_commentary` (tier 1). Only `funded` runs a line:

1. A `retro_line` row with outcome `running` (no row, no line) and the Redis key `orion:retro:line_turn`, so the
   gateway bids for no look meanwhile.
2. The newest frames: hub-app asks the gateway `GET /api/retro/sitting/frames` (loopback, with the Retro hub
   token). No ring (the browser closed or reconnected): outcome `no_frames`, no turn.
3. Orion's now: `GET /temporal-self/now?organ=play` on durable-runs, up to 3 items in the game block.
4. A GPU pool hold of class `chat` at priority `system` (waits at most `HUB_RETRO_LINE_SEAT_WAIT_SEC`). The turn
   carries the hold (`gpu_lease`): its pre-turn check, stance, motor and finalize all attach to it at the held
   route's priority (`system`). A line never runs at `interactive`.
5. A real unified turn through the outreach door (`EndogenousOutreach.compose`), limit
   `HUB_RETRO_LINE_TIMEOUT_SEC` (240): the Prime block, the game block (game, minutes, who plays as stated -- no
   name and "may be a child" when nobody said --, up to 12 notes with near-copies grouped, earlier lines) and the
   frames, staged from the percept store and introduced as "frames of the game screen".
6. The turn's CHECKS block judges each note whose frame window overlaps the turn's frames (`checked_holds` or
   `contradicted`); every shown note gets `checkable` and `settled_at`. Also when Orion passes.
7. PASS: outcome `passed`, one decision row (`orion_passed`), no act. Otherwise delivery claims the row
   (running -> delivered) and pushes the line to every chat socket (the game page's strip), writes Orion's own
   chat history row (no prompt, `client_meta.source = retro_commentary`) and opens and closes the act
   `hub.retro_commentary say retro_sitting:<id>`. No notification.

**Juniper goes first.** A message from any chat socket while a line runs marks the row `yielded` first, then
cancels the turn (Hub task, motor, hold). Delivery refuses a yielded row, even when its draft finished later. The
stance call (orion-thought) has no cancel listener (#3658): one in-flight stance call can finish on the GPU, and
nothing it returns is said.

**The chat box** (on the game page, inside the fullscreen area; T or the Chat button). It uses Hub's `/ws` with
`disable_tts: true` and `surface_context.surface = "retro"`. hub-app reads who plays from the open sitting at each
message: Juniper stated -> her normal turn in her session; anyone else -> utterance origin none, history source
`retro_guest` (never read as "Juniper spoke"). Both get the game's newest frames. A chat reply within 2 minutes of a
line marks it answered; thumbs (`POST /api/retro/lines/{id}/thumb`) are stored with who gave them (a guest's is a
guest's).

**Checks.**

```sh
# lease priorities of each line turn (FAIL on interactive), outcomes, pass share, error rate, stage seconds
python3 scripts/analysis/check_retro_lines_live.py --hours 24
docker exec orion-athena-sql-db psql -U postgres -d conjourney -Atc \
  "select decided_at, outcome, failure, looks_shown, looks_checkable, looks_contradicted, stance_sec, motor_sec, finalize_sec, thumb, thumb_by, replied_by from retro_line order by decided_at desc limit 10"
```

Hub log lines: `retro_commentary_gate sitting=... gate=`, `retro_commentary_bid_refused`, `retro_commentary_line
line_id=... outcome=`, `retro_commentary_yielded`, `retro_chat_turn player=... frames=`; gateway:
`retro_watch_frames_for_turn`, `retro_watch_no_bid ... reason=line_running`.

**Turn it off.** `HUB_RETRO_COMMENTARY_ENABLED=false` in `services/orion-hub/.env`, then rebuild `hub-app`: no line
and no bid; the chat box still answers. Orion can stop lines itself with `dig watch quiet --why "..."`.

## Prime and attention react to play (game company design, patch 4)

What it does, in plain words: while Orion watches a sitting, the play can win Orion's attention (but never over
Juniper's chat); a sitting wakes Prime twice at most (once when it passes 3 minutes, once when it ends); Prime can
slow or quicken Orion's eyes and voice in the game; a finished sitting can become a Prime concern; and Juniper's
thumbs and replies to lines count toward how much the line family is worth.

- **Attention.** `world:play` in both contests (substrate broadcast, field contest). Eligible only while a sitting is
  open, the watch is not off, and a look note was stored in the last 3 minutes. Check it:
  `docker exec orion-athena-sql-db psql -U postgres -d conjourney -Atc "select generated_at, c->>'eligible', c->>'reason', c->>'value' from substrate_attention_broadcast_log, jsonb_array_elements((projection_json->'frame'->'debug'->'world_first'->'candidates')::jsonb) c where c->>'source_id' = 'world:play' order by generated_at desc limit 10"`.
  Off: `ATTENTION_WORLD_PLAY_ENABLED=false` in orion-substrate-runtime and orion-attention-runtime.
  **Hunger (2026-11-25).** While Orion watches, play does not need to be busy for its own week. Its pull grows with
  the time since attention last went to play in this sitting, `1 - exp(-t / 90 s)`: 0.67 after 100 s, 0.91 after
  one broadcast tick (about 218 s), 0.99 after 7 minutes. A win resets it to 0. So a short sitting gets a turn, and a
  long one shares attention instead of holding it. Juniper's chat still wins. A watched tick reads
  `watching; hunger 0.91 (220s without attention this sitting)`; the candidate's `hunger` and `hunger_unfed_sec`
  are in the same trace. The pull's clock is kept in memory by each contest, so after a restart it counts from
  the sitting's first input. Off (back to the top-tenth rule): `ATTENTION_WORLD_PLAY_HUNGER_ENABLED=false` in both
  services.
- **Line pairing.** A line said while `world:play` holds the workspace carries that loop
  (`grammar_acts.workspace_ref`) and writes a non-final `acted` verdict on it.
- **Prime's wakes.** Thought acts whose close note names `retro_sitting:<id>`: at most 2 per sitting.
  `select act_id, outcome_note from grammar_acts where actor = 'prime' and verb = 'infer' and outcome_note like '%retro_sitting:%' order by opened_at desc limit 10`.
  Off: `PRIME_SITTING_WAKE_ENABLED=false` in orion-mind.
- **Prime's slow / quicken.** `hub.retro_watch` and `hub.retro_commentary` declare `[slow, quicken]`; the market
  records what a signal did to each bid in `orion:prime:regulate:<family>` (fields `w:<want_id>`).
- **The sitting's event want.** Family `hub.retro_sitting` (tier 2, a proposal), event_ref `retro_sitting:<id>`, on
  Prime's EVENTS WORTH EFFORT menu when funded. Off: `HUB_RETRO_SITTING_EVENT_WANT_ENABLED=false`.
- **Engagement.** A line said with "Juniper" stated is a `juniper_replied` act (horizon 300 s); the sql-writer's
  horizon resolver grades it 1 on her thumb up or her reply within 2 minutes, 0 on a thumb down or silence. A guest's
  thumb is stored on `retro_line` and never graded.
- **The replay that chose the rule:** `scripts/analysis/replay_world_play.py` (exports in its docstring).
