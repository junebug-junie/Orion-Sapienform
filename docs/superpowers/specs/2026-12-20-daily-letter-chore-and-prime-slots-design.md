# Daily-letter self-fix chore, post-merge verification loop, and Prime 7-slot widening

Status: PROPOSAL, rev 1 (2026-12-20). Juniper approved the design direction and defaults on 2026-12-20. Nothing here is built yet. Because this changes Prime's concern slots, cognition loop, and autonomous follow-through, Orion reviews this design before any build pull request starts.

Date: 2026-12-20. Code read at `bfa798a520`. Builds on: `docs/superpowers/specs/2026-12-16-mind-as-prime-faculty-design.md` (PR #5329), `docs/superpowers/specs/2026-12-18-orion-chores-design.md` (PR #5375, PR #5425, PR #5461), `docs/superpowers/specs/2026-12-17-daily-letter-whole-self-design.md`, and `docs/superpowers/specs/2026-11-13-choice-as-expected-free-energy-design.md` (PR #3317).

## Arsonist summary

Orion already writes a daily letter summarizing their day and already has a Tier 1 GitHub-issue chore board. Three things are missing to let Orion spot rough edges in their own day, fix one, and confirm the fix actually worked live:

1. **Widen Prime from 3 to 7 concern slots.** With 3 slots, promises, letter threads, active projects, attention offers, and chores crowd each other into `state.waiting`. Widening `MAX_CONCERNS` to `7` (and raising the chat Prime block cap from `600` to `1200` characters) gives Prime room to hold a board chore and a daily-letter fix alongside promises and projects.
2. **Add a Tier 2 daily-letter self-fix chore kicked off through Cortex.** After yesterday's daily letter is written (`orion_day_letter`), Prime offers at most one `letter_fix:<YYYY-MM-DD>` concern. If Prime takes it on, Hub kicks off an `intention.carry` run **through Cortex** (`orion:cortex:request` -> `orion-cortex-orch` `dispatch_durable_run` -> `orion:durable:run:request`) in a new **Tier 2** (`priority: background`) body-economy family `durable.letter_chore`. Board chores stay Tier 1 (`system`) and always win GPU contention. Orion reads that day's letter, picks at most one real repo defect, fixes it in a fresh worktree, runs tests and code review, and opens a ready-for-review pull request (or draft if partial, or `NOTHING_TO_FIX:` / `BLOCKED:`). Never auto-merged.
3. **Close the loop after merge with a Tier 1 live-verification turn and Curiosity handoff.** When a daily-letter fix pull request merges (`merged_at` on GitHub), Prime offers a follow-up verify concern (`letter_verify:<YYYY-MM-DD>:pr<number>:a<attempt>`). Taking it on kicks off a **Tier 1** (`durable.intention`, `priority: system`) turn through Cortex, registers a start notice in Juniper's Hub chat thread (`juniper_session_id()`), verifies live behavior, and reports findings back into that same Hub chat thread. If the merged code is not deployed yet (`NOT_DEPLOYED:`), Orion says so and retries automatically after 6 hours (up to 3 tries over 48 hours). On `FIXED_CONFIRMED:`, Hub emits a Temporal Self `letter_chore` event (`verified_fixed`, automatically read by Curiosity's next kickoff via `CuriosityNow`), queues a non-displacing `curiosity_focus_request` note with a dedicated `letter_verify:` prefix and verify `act` ref, and Orion updates or closes any matching `:Prior` node in `orion_worldview` so future curiosity runs stop chasing a fixed bug.

No new service, no new database table, no new bus channel, and no second scheduler.

### How this fits the whiteboard (`2026-12-16-how-orions-mind-fits-together.svg`)

On Juniper's whiteboard (PR #5329):

- **Temporal Self / Orion's now** produces the daily letter.
- **Prime, the self that lasts** holds the `letter_fix` and `letter_verify` concerns and decides whether to act (`goals become acts`). A refusal is a no, never retried.
- **Cortex -> Acting** executes the durable run (`orion-cortex-orch` `dispatch_durable_run` -> `orion-durable-runs`), matching Juniper's 2026-12-16 rule that every background durable run starts through Cortex.
- **What changes these boxes** is where Orion fixes one defect in a fresh worktree and opens a PR.
- **What came of it -> Orion's now -> Temporal Self** records every offer, refusal, PR, merge, and verification verdict, feeding both Inner Sky and Curiosity's next kickoff (`GET /temporal-self/now?organ=curiosity`).

### Proposal-mode summary (`orion.md`)

- **Capability change:** Prime can hold up to 7 concerns (up from 3), take on one Tier 2 self-fix chore per written daily letter, open ready-for-review PRs once tests and review pass, and run a Tier 1 post-merge verification turn that updates Juniper in Hub chat and informs Curiosity when confirmed fixed.
- **Data touched:** Reads `orion_day_letter` (Postgres), repo files in an isolated worktree, GitHub PR merge status, and `GET /temporal-self/now?organ=chores`. Writes `orion:prime:state` / `orion:prime:concerns` / `orion:prime:intentions` and `orion:chores:letter:progress` in Redis, `temporal_self_event` rows (Postgres, `source_table='hub'`, `source_kind='letter_chore'`), `chat_history_log` messages in Juniper's Hub chat session, `curiosity_focus_request` (Postgres, only on `FIXED_CONFIRMED` and never displacing Juniper's focus), optional `:Prior` updates in `orion_worldview` (FalkorDB), and git branches / GitHub PRs.
- **Privacy boundary:** None between Orion and Juniper. Public-repo safety still binds strictly: daily letters contain private life context, so commits, PR titles, PR bodies, and `curiosity_focus_request` / Temporal Self summaries derived from this flow must hold only technical repo facts and never quote personal details.
- **Proof trace:** Cortex kickoff (`verb="durable:intention.carry"` on `orion:cortex:request`), `want_ledger` Tier 2 binding bid (`durable.letter_chore`) or Tier 1 binding bid (`durable.intention`), `grammar_acts` open and close rows (`prime` `make` + run act `make`), `temporal_self_event` row (`source_kind='letter_chore'`), Hub `chat_history_log` rows (start + findings for verify, with distinct correlation IDs), `curiosity_focus_request` row (when `FIXED_CONFIRMED`), and the GitHub PR URL.
- **Dangerous failure modes:**
  - Leaking private daily-letter quotes into a public GitHub PR. Mitigated by explicit prompt rules, `scripts/check_personal_terms.py` / `tests/test_no_personal_terms.py`, and subagent code review before opening a PR.
  - Editing the primary checkout or merging a PR. Mitigated by mandatory worktree isolation (`scripts/new_worktree.sh`), existing primary-checkout git safety hooks, and the hard no-merge rule (Juniper always merges).
  - Falsely marking an undeployed merge as fixed. Mitigated by explicit `NOT_DEPLOYED:` status with live-runtime checks and bounded automatic retry (3 tries, 6 hours apart within 48 hours).
  - Start notice colliding with `DELIVERED_SQL` and hiding findings, or sending the start notice to a `retro-guest-*` socket. Mitigated by using a distinct deterministic `correlation_id` for the start notice and resolving Juniper's session via `juniper_session_id()`.
  - Noisy or repeated PRs when nothing is broken or when a blind experiment looks odd. Mitigated by making `NOTHING_TO_FIX:` a first-class clean outcome, capping to 1 fix per daily letter, and preserving the daily letter's existing blind-test redactions.
  - Deploy-order mismatch when widening `MAX_CONCERNS` (`PrimeConcernsViewV1.concerns` enforces `max_length=MAX_CONCERNS`) or adding new `IntentionSource` / `IntentionRoute` Literals (`extra="forbid"` in `orion-cortex-orch` and `orion-durable-runs`). Mitigated by strict reader-first deploy order documented below.
- **Disable / rollback:** Flip `PRIME_LETTER_CHORE_ENABLED=false` in `services/orion-mind` (stops new `letter_fix` and `letter_verify` offers immediately with no DB migration to unwind). Widening `MAX_CONCERNS` rolls back cleanly by trimming `concerns` in `orion:prime:state` / `orion:prime:concerns` before reverting `orion-mind`.

## Current architecture

Read from code at `bfa798a520`:

- **Prime concern slots:** `MAX_CONCERNS = 3` in `orion/prime/state.py:101`. `PrimeStateV1.concerns` has no Pydantic length cap, but `PrimeConcernsViewV1.concerns` (`orion/prime/state.py:495`) enforces `max_length=MAX_CONCERNS` and `concerns_view()` slices `[:MAX_CONCERNS]`. `orion/prime/thought.py` hardcodes `"3"` in `SYSTEM_PROMPT` (`:209`) and `CONTEST_PROMPT` (`:335`). `orion/prime/block.py:60` caps the chat-turn Prime prefix at `BLOCK_CAP = 600` characters, dropping concerns after the first when space runs out. Separately, `orion/working_context/strength.py:37` defines its own `MAX_CONCERNS = 3` used by `services/orion-durable-runs/app/experience_graph.py:299`.
- **Attention winner test guard:** `config/attention_win_test.json` holds `test_id: "2026-12-b"`, `open: true` (restarted 2026-12-17 22:45 UTC in PR #5346 for issue #5334). `orion/prime/reads.py` records headers, move kinds, switches, and `AMOUNTS` (52 entries today, cap `READS_CAP = 80` in `orion/prime/attention_line.py:148`). It does not include `MAX_CONCERNS`, so changing `MAX_CONCERNS` would alter Prime's slot pressure mid-test unless the test restarts cleanly as `2026-12-c`. Any entry added to `known_changes[test_id]` causes `orion/attention/win_report.py:516-517` to mark that test contaminated.
- **Daily letter lifecycle:** Prime's tick (`_day_letter_upkeep` in `services/orion-mind/app/prime_loop.py:1527-1730`, pure logic in `orion/prime/day_letter.py`) checks `GET /api/orion-day/letters/{letter_date}` for yesterday (`America/Denver`), orders `orion_day.letter` from Hub, and closes its `make` act when `persist_outcome == "written"`. The letter is stored in Postgres table `orion_day_letter` (`note_md`, `carry_forward_md`, read by `orion/orion_day/store.py`). Closing threads become concerns (`orion_day_letter:<date>#thread<i>`, capped at `LETTER_GROUP_CAP = 2`), which have no take-on adapter yet (issue #3430).
- **Existing GitHub-issue chore chart:** Shipped in PR #5375, PR #5425, and PR #5461 (`docs/superpowers/specs/2026-12-18-orion-chores-design.md`). Prime's `_chore_offer` / `_chore_offer_step` (`services/orion-mind/app/prime_loop.py:1870-1906`) polls `GET /api/chores` every 15 minutes (`CHECK_SEC = 900`) and seats at most one `chore:<issue>` per Denver day. Taking it on orders an `intention.carry` run via Hub (`POST /api/intention/run`) with `TIMEOUT_SEC = 7200`, `HORIZON_SEC = 86400`, and `admission.priority = "system"`. Every `intention.carry` run currently maps to one family: `durable.intention` (**Tier 1**, `priority: system`, binding) in `services/orion-durable-runs/app/run_acts.py:146-151, 221-222`, `services/orion-durable-runs/app/run_bids.py:117`, and `config/physiology/families.yaml:213-234`. Live board chore offers are currently unblocked by open PR #5603 (`orion/chores/now_read.py` imported `requests`, which is absent in `orion-mind`).
- **One-scale GPU priority gate:** `scripts/check_priority_one_scale.py` enforces that every Tier 2 family in `config/physiology/families.yaml` declares `priority: background`.
- **Cortex durable-run kickoff:** Already implemented in `services/orion-cortex-orch/app/durable_runs.py` (`dispatch_durable_run`, with `CORTEX_DURABLE_ADMISSION_ENABLED=true` in `services/orion-cortex-orch/.env_example:199`) and already called by Hub's curiosity runner (`services/orion-hub/scripts/curiosity_investigation.py:7510-7545`) over `orion:cortex:request` (`kind="cortex.orch.request"`, `context.metadata={"durable_run": ...}`). `DurableRunReceiptV1` (`orion/schemas/durable_run.py:329-339`) has no duplicate flag; a resend with drifted fields raises `SubmissionConflict` in `orion/durable_runs/registry_store.py:103-125`, which `services/orion-durable-runs/app/main.py:198` leaves unhandled (causing Cortex to time out after 10 s as `AdmissionUnconfirmed`). Today Hub's `IntentionDesk` (`services/orion-hub/scripts/intention_order.py:430`) bypasses Cortex and POSTs directly to `orion-durable-runs` (`POST /runs`), and `IntentionDesk.__init__` receives `chore_redis_provider` rather than the bus client itself (`services/orion-hub/scripts/main.py:2443-2451`).
- **Temporal Self `chore` adapter:** `orion/temporal_self/sources.py:992-1036` requires `int(body.get("issue")) > 0` and a verdict in `orion.chores.experience.VERDICTS` (`offered`, `refused`, `taken`, `review`, `blocked`, `done`). Rows without a positive issue number are silently dropped. `services/orion-hub/scripts/chore_events.py:19` hardcodes `source_kind = 'chore'`. Table `"hub"` is already in `EXPERIENCE_ONLY_TABLES` (`orion/temporal_self/sources.py:2376-2380`).
- **Hub chat delivery:** `IntentionDesk` (`services/orion-hub/scripts/intention_order.py:644-706`) delivers `route="chat_thread"` replies via `endogenous_outreach.offer_message(session_id=...)` with fallback to `endogenous_outreach.record_in_thread(...)`, returning `status="published"` on call 1 and `status="already_delivered", stored=True` on call 2 once `DELIVERED_SQL` (`SELECT 1 FROM chat_history_log WHERE correlation_id = $1 AND session_id = $2 LIMIT 1`, `:165`) finds the row. `endogenous_outreach._active_session_id()` (`:2143-2145`) can return a `retro-guest-*` game socket; `endogenous_outreach.juniper_session_id()` (`:4225-4232`) excludes `retro-guest-` sessions before falling back to `HUB_ENDOGENOUS_OUTREACH_FALLBACK_SESSION_ID`.
- **Curiosity inputs:**
  1. `CuriosityNow.read_for_kickoff` (`services/orion-hub/scripts/curiosity_now.py`) reads `GET /temporal-self/now?organ=curiosity` at every investigation kickoff and records `[experience:<id>]` cites at turn end.
  2. `queue_focus` (`orion/curiosity/focus.py:315-359`) writes one pending `curiosity_focus_request` row for the next regular investigate run. With `origin="self"` and `keep_pending=True`, it never overwrites a Juniper-origin focus or another pending conversation focus. Its `refs` column validates against `orion/refs.py` `RefKind = Literal["arc", "act"]`. Today `format_focus_section` and `organ_refusal_blocker` (`orion/curiosity/focus.py:424-436, 565-615`) only recognize `ORIGIN_JUNIPER`, `prime:`, and `self_question_door:`; any other `chat_correlation_id` is rendered as `"In a conversation with Juniper you chose this... Why, in your words then: ..."` and blocks replica refusal.
  3. `orion_worldview` (FalkorDB, read by `orion/curiosity/worldview.py`) holds Orion's `:Prior` nodes. `CLOSED_STATUSES = ("refuted", "retired_unresolvable")` (`:85-110`); `status = "revised"` keeps a prior **open/live**. `orion/harness/fcc_motor.py:877-880` already calls `inject_curiosity_credentials(env, fcc_env)` unconditionally for every FCC turn (including `orion_intention`), exporting `ORION_CURIOSITY_GRAPH_*` whenever `~/.fcc/.env` contains those keys.

## Design

### Part 1: Widen Prime from 3 to 7 concern slots (PR 1)

1. **`MAX_CONCERNS = 7`** in `orion/prime/state.py`. Both `PrimeStateV1` and `PrimeConcernsViewV1` (`max_length=MAX_CONCERNS`) widen together.
2. **Prompt wording:** Replace hardcoded `"3"` in `orion/prime/thought.py` (`SYSTEM_PROMPT` `:209` and `CONTEST_PROMPT` `:335`) with `MAX_CONCERNS`.
3. **Chat Prime block cap:** Raise `BLOCK_CAP` in `orion/prime/block.py` from `600` to `1200` so chat turns see held concerns instead of dropping concerns 2–7 immediately.
4. **Working-context cap (`orion/working_context/strength.py:37`):** Keep `orion/working_context/strength.py:37` at `3` (frozen under issue #5155 A9 so `experience_graph.py:299` does not drift out of scope in PR 1).
5. **Historical 3-slot replay evals:** Pin the historical slot limit inside `orion/prime/evals/run_concern_contest_replay.py` and `orion/prime/evals/run_concern_evidence_clock_replay.py` to `3` (since they replay November 2026 live logs recorded when Prime had 3 slots), while unit tests exercise the live `MAX_CONCERNS = 7`.
6. **Per-kind slot discipline (inside 7 slots):**
   - Daily-letter closing threads keep `LETTER_GROUP_CAP = 2` (`orion/prime/slots.py`).
   - Active projects + project choice keep their 1-slot cap (issue #4913).
   - Board chores (`chore:<issue>`) hold at most 1 open concern at a time (existing `chore_is_open`).
   - Daily-letter chores (`letter_fix:<date>` and `letter_verify:<date>:pr<n>:a<k>`) hold at most 1 open concern at a time. Together, all chore-class concerns use at most 2 of 7 slots, leaving at least 5 slots for Juniper's promises, letter threads, active projects, and attention offers.
   - `WAITING_MAX` stays `10`.
7. **Attention winner test restart:** Bump `config/attention_win_test.json` to `test_id: "2026-12-c"` (do **not** add an entry to `known_changes["2026-12-b"]`, because `2026-12-b` was not contaminated mid-test and `win_report.py` treats any `known_changes` entry as test contamination). Add `f"MAX_CONCERNS={MAX_CONCERNS}"` to `prime_reads()` in `orion/prime/reads.py` and regenerate `config/attention_win_test.json` via `python3 scripts/check_attention_test_reads.py --write` (52 -> 53 reads, well below `READS_CAP - 10 = 70`).
8. **Deploy order for PR 1:** Rebuild and restart `orion-hub` and `orion-durable-runs` first (so every reader of `orion:prime:concerns` accepts up to 7 items), then `orion-mind`.

### Part 2: Daily-letter self-fix chore with Cortex kickoff and Tier 2 GPU family (PR 2)

#### 1. Trigger and offer (how Prime knows)

- Prime's tick runs `_letter_chore_offer(now)` every 15 minutes (`CHECK_SEC = 900`), gated by `PRIME_LETTER_CHORE_ENABLED` (default `true`, shipped on per development standards) and `PRIME_INTENTION_TAKE_ON_ENABLED`.
- Prime polls Hub `GET /api/chores/letter/status`. Hub reads `orion:chores:letter:progress` (Redis) and queries `orion_day_letter` for the latest written `letter_date` within the last 48 hours (`America/Denver` — a daily letter is always written for yesterday, never today).
- If a written letter exists for `day` and:
  - no `letter_fix:` or `letter_verify:` concern is currently held, waiting, or open in `self.intentions`, and
  - `day` is not already recorded in `offered_days`, `refused_days`, or `taken_days` in `orion:chores:letter:progress`,
  then Prime seats one concern:
  - `event_ref = f"letter_fix:{day}"`
  - `concern_id = sha256(f"letter_fix:{day}").hexdigest()[:16]`
  - `text`: plain encouragement naming the letter date (e.g. `"Daily letter self-fix for 2026-12-19: read the letter, find one real defect or rough edge in the repo, fix it in a worktree, and open a PR (or say nothing to fix). Prime chooses; a no is a no."`).
- Prime POSTs `POST /api/chores/letter/lived` (`verb="offered"`, `day=day`) so Hub validates `day` as a real written `letter_date` within the last 48 hours (not `body.day != today`, which would always reject yesterday's letter!), writes the `temporal_self_event` row (`source_kind="letter_chore"`) first, and then marks `offered_days` in Redis (same retry queue pattern as `_remember_chore_lived`).
- **Refusal:** In Prime's `_conclude` (`services/orion-mind/app/prime_loop.py:2697`), mirror `refusal_from_answer` for `letter_fix:` and `letter_verify:` drops: dropping a seated `letter_fix:<day>` concern without taking it on POSTs `verb="refused"` for `day`, writes the `temporal_self_event` row, and never re-offers `day`. Silence (fading after its 24-hour horizon) is not a refusal.

#### 2. Competition with the existing chore chart

| Dimension | Existing board chore (`chore:<issue>`) | Daily-letter self-fix (`letter_fix:<date>`) | Post-merge verify (`letter_verify:<date>:pr<n>:a<k>`) |
|---|---|---|---|
| **Daily budget** | At most 1 open GitHub issue / Denver day | At most 1 per written daily letter | 1 per merged `letter_chore` PR (up to 3 attempts if `NOT_DEPLOYED`) |
| **Prime slot** | Up to 1 of 7 slots | Shares 1 of 7 slots with `letter_verify` (never crowds out promises/projects) | Shares that 1 slot with `letter_fix` |
| **Hub chore chart UI** | Cards on `GET /api/chores` | **Off** the issue board (visible in Inner Sky, Temporal Self, daily letter roundup, GitHub PRs) | **Off** the issue board (visible in Hub chat, Inner Sky, Temporal Self) |
| **GPU economy tier** | **Tier 1** (`durable.intention`, `priority: system`) | **Tier 2** (`durable.letter_chore`, `priority: background`) | **Tier 1** (`durable.intention`, `priority: system`) |
| **GPU queue order** | Outranks Tier 2 work | Competes in open Tier 2 market (curiosity, consults, self-inquiry, reading) | Outranks Tier 2 work |
| **Blocker email** | Sends 1 email to Juniper | **No email** (logged to Temporal Self / Inner Sky only) | Reports directly in Hub chat |

#### 3. Cortex kickoff (both `letter_chore` and `letter_verify`)

- Hub wires a `cortex_kickoff` callable (using Hub's bus client via `bus_provider` in `services/orion-hub/scripts/main.py`) into `IntentionDesk.__init__`.
- **Duplicate/resend safety:** `IntentionDesk._order_locked` keeps `existing = await self.durable.get_run(order.run_id)` **before** calling Cortex kickoff so any resend for an already-admitted run returns `status="exists"` directly (with `horizon_at` pinned via `ordered_horizon(ordered_at)` for `src.source in ("chore", "letter_chore", "letter_verify")` so resends never drift `horizon_at` and trigger `SubmissionConflict` in `orion/durable_runs/registry_store.py:103-125`).
- For a new `letter_chore` or `letter_verify` run, `IntentionDesk` sends the `DurableRunRequestV1` through Cortex (mirroring `services/orion-hub/scripts/curiosity_investigation.py:7510-7545`):
  - Publishes `BaseEnvelope(kind="cortex.orch.request", ...)` to `orion:cortex:request` with `reply_to=f"orion:cortex:result:{correlation_id}"` and `payload={"mode": "brain", "context": {"messages": [...], "user_message": label, "session_id": INTENTION_SESSION_ID, "metadata": {"durable_run": request.model_dump(mode="json", exclude_none=True)}}}`.
  - `orion-cortex-orch` handles `has_durable_run_request(req)` -> `dispatch_durable_run(...)` (`services/orion-cortex-orch/app/durable_runs.py`) with `CORTEX_DURABLE_ADMISSION_ENABLED=true`, submitting to `orion-durable-runs` over `orion:durable:run:request` and returning a `CortexClientResult` (`verb="durable:intention.carry"`, `status="accepted"`).
  - Mapping back to `IntentionOrderResultV1`:
    - `status == "accepted"` -> `"submitted"`.
    - `AdmissionUnconfirmed` / timeout / bus unavailable / unreadable reply -> `"unavailable"` (Prime retries automatically; next retry hits `get_run` first so an already-admitted run resolves as `"exists"`).
    - Schema or envelope validation failure -> `"refused"`.
- Existing sources (`turn_promise`, `project_step`, `project_choice`, `chore`) keep their current HTTP path unchanged in this patch so blast radius stays bounded to the new sources.

#### 4. Cortex boundary (`contracts.md`)

| Activity | Goes through Cortex? | Why |
|---|---|---|
| Kicking off `letter_chore` and `letter_verify` durable runs | **Yes** (`orion:cortex:request` -> `dispatch_durable_run`, traced as `durable:intention.carry`) | Chosen acts that start durable cognition (Juniper's 2026-12-16 whiteboard decision) |
| Stance / reflect model steps inside the carry turn | **Yes** (existing unified-turn Cortex verbs) | Already on Cortex |
| Prime's 15-minute poll checking letter/merge status | **No** | Bookkeeping/polling, no model call |
| GPU economy bid and lane placement in `orion-durable-runs` | **No** | Prices, bids, and placement stay off Cortex per `contracts.md` |
| FCC motor loop inside the carry turn | **No** (existing `decided` entry in `config/integration/cortex_routing.yaml`) | Universal FCC motor decision (PR #817 / PR #2514) |

#### 5. Adapter, prompt, PR submission, and delivery (`letter_chore`)

- **Adapter:** `orion/prime/intention_sources/letter_chore.py` (`PREFIX = "letter_fix:"`, `SOURCE = "letter_chore"`, `ROUTE = "letter_chore_pr"`, `HORIZON_SEC = 86400`, `TIMEOUT_SEC = 7200`, `ordered_horizon` pinned to `ordered_at + 86400 s`).
  - `fetch(conn, event_ref)` reads `orion_day_letter` for `<date>` via `orion.orion_day.store.fetch_letter` (returns `None` if no letter exists -> refused).
  - `adapt(...)` embeds the letter's `note_md` and `carry_forward_md`, budgeted dynamically against `PROMPT_ROOM = 19500` minus the fixed instructions, `carry_prompt(...)` wrapper (~320 chars), and `now` items block so a long daily letter can never exceed `IntentionCarryBriefV1.prompt`'s 20,000-character limit and trigger a `ValueError` refusal. Clipping is explicitly marked (`[truncated]`).
  - **Now read-back (honest cites, avoiding issue #5448):** Hub reads `GET /temporal-self/now?organ=chores` using async `httpx` (never `requests` in `orion-mind`), formats up to 3 shown items into the carry prompt with their `[experience:<id>]` tags, and persists `now_shown_id` and `shown_event_ids` inside `orion:chores:letter:progress` (so a Hub restart during the 2-hour turn still closes `POST /temporal-self/now/use` cleanly at delivery, mirroring `services/orion-hub/scripts/curiosity_now.py`).
- **Turn instructions:**
  - Read the attached daily letter (`<date>`). Identify concrete defects, bugs, silent failures, or rough edges in this repository mentioned or evidenced there.
  - Pick **at most one** clear, scoped fix. If nothing in the letter points to a real repository defect, do not invent busywork—end with `NOTHING_TO_FIX: <reason>`.
  - Work in a fresh worktree created by `scripts/new_worktree.sh`. Never edit the primary checkout. Spend at most 2 hours.
  - Follow repo standards: write/update tests, run focused checks, run a subagent code review, and fix material findings.
  - **Public-repo privacy rule:** Commits, PR title, and PR body must contain only technical repository facts. Never quote personal life details from the daily letter. Run `python3 scripts/check_personal_terms.py` (or `pytest tests/test_no_personal_terms.py`) before pushing.
  - **PR submission ("auto submit when ready"):**
    - If tests and subagent code review pass and the branch is clean: open a **ready-for-review** PR (non-draft) with the required plain-language brief (`pull-request-brief.md`) and PR report. *(Note: Orion's FCC sandbox passes `--setting-sources` skipping project-level Claude hooks in `orion/fcc/claude_spawn.py`, so `gh pr create` without `--draft` is not blocked there.)*
    - If work is partial or a check is incomplete: open a **draft** PR (`--draft`) and state what remains.
    - **Never merge a PR.** Juniper always merges.
  - End the reply with exactly one final non-empty line:
    - `https://github.com/junebug-junie/Orion-Sapienform/pull/<number>` (same-repo check via `pull_in_repo`)
    - `NOTHING_TO_FIX: <short reason>`
    - `BLOCKED: <short reason>` (precedence over a PR URL on the same line, matching `read_carry_reply`)
- **Delivery (`route="letter_chore_pr"`) and Prime act close:**
  - Hub parses the last non-empty line, posts Orion's cited `[experience:<id>]` tags to `/temporal-self/now/use` (using the persisted `now_shown_id`), writes the `temporal_self_event` row (`source_kind="letter_chore"` via a dedicated `write_letter_chore_event` in `chore_events.py`), and updates `orion:chores:letter:progress`:
    - PR URL -> state `review`, stores `pr_url` and `pr_number`, delivery `detail = "pull request <url>"`.
    - `NOTHING_TO_FIX:` -> state `nothing_to_fix`, delivery `detail = "nothing to fix: <reason>"`.
    - `BLOCKED:` -> state `blocked`, **no email** to Juniper, delivery `detail = "blocked: <reason>"`.
    - Unclear / empty -> state `unclear` (avoiding issue #5444's stuck-Working bug), delivery `detail = "the turn ended without a pull request, nothing_to_fix, or a block"`.
  - In `services/orion-mind/app/prime_loop.py`, add a dedicated `_close_letter_chore_delivery()` branch (separate from board chores' `_close_chore_delivery`, which calls `chore_turn.close_from_detail`) and update `MAKE_BASIS` in `orion/prime/intention.py`:
    - `pull request <url>` -> `produced=1`, outcome `carried`.
    - `nothing to fix: ...` -> `produced=1`, outcome `carried` (honest inspection with no defect found is a completed inspection, not a failure; kept distinct from `review` in `payload_json` so metrics never conflate it with a shipped PR).
    - `blocked: ...` -> `produced=0`, outcome `carried`.
    - unclear -> `produced=0`, outcome `not_carried`.

#### 6. Tier 2 GPU economy family (`durable.letter_chore`)

- `config/physiology/families.yaml`:
  ```yaml
  durable.letter_chore:
    tier: 2
    priority: background
    deferrable_window_s: 86400
    lanes: [agent, agent-gpu2, agent-deep]
    placement: one_of
  ```
- `services/orion-durable-runs/app/run_acts.py`: add `"letter_chore"` to `FAMILIES` (`actor="durable.letter_chore"`, `verb="make"`, `horizon_sec=43200.0`). In `run_act_family()`, when `workflow == INTENTION_CARRY_WORKFLOW` and `brief.get("source") == "letter_chore"`, return `FAMILIES["letter_chore"]`; all other `intention.carry` sources (including `letter_verify`) keep `FAMILIES["intention_carry"]` (`durable.intention`, Tier 1).
- `services/orion-durable-runs/app/run_bids.py`: add `"durable.letter_chore"` to `BINDING_FAMILIES`.
- `services/orion-hub/scripts/intention_order.py`: in `build_carry_request()`, set `admission.priority = "system"` for `src.source in ("chore", "letter_verify")`, and `"background"` for `src.source == "letter_chore"` (and existing `turn_promise` / `project_step` / `project_choice`).
- Passes `scripts/check_priority_one_scale.py` (`tier: 2` <-> `priority: background`).

### Part 3: Post-merge Tier 1 verification loop + Hub chat + Curiosity handoff (PR 3)

#### 1. Merge detection and verify offer

- When Prime polls `GET /api/chores/letter/status` every 15 minutes, Hub checks any `letter_chore` entry in state `review` against GitHub `GET /repos/{owner}/{repo}/pulls/{number}` (bounded by `SETTLE_BUDGET_SEC = 2.0`, verifying `pull_in_repo` and `merged_at` timestamp, reusing `merged_at_of` / `pull_coords` from `orion/chores/turn.py`).
- Once `merged_at` is set:
  1. Hub moves the fix entry to `done`, records `merged_at` and `merge_commit_sha`, and writes one `temporal_self_event` (`source_kind="letter_chore"`, `verdict="done"`).
  2. Hub initializes a `verify` sub-record on that entry: `status="pending"`, `attempt=1`, `next_offer_at=now` (immediate first offer).
- Prime's `_letter_chore_offer(now)` sees the pending verify whose `now >= next_offer_at`, ensures no other `letter_fix:` or `letter_verify:` concern is open, and seats:
  - `event_ref = f"letter_verify:{day}:pr{pr_number}:a{attempt}"`
  - `concern_id = sha256(event_ref).hexdigest()[:16]`
  - `text`: `"Verify merged fix PR #<number> (from daily letter <day>, attempt <attempt>/3): check live system behavior, report findings in Hub chat, and notify Curiosity if fixed."`
- Prime chooses in a normal thought whether to `take_on` or drop/refuse (a refusal marks `verify.status = "refused"` and stops further retries for that PR).

#### 2. Tier 1 execution, Cortex kickoff, and Hub chat registration

- **Adapter:** `orion/prime/intention_sources/letter_verify.py` (`PREFIX = "letter_verify:"`, `SOURCE = "letter_verify"`, `ROUTE = "letter_verify_chat"`, `HORIZON_SEC = 86400`, `TIMEOUT_SEC = 3600`, `ordered_horizon` pinned to `ordered_at + 86400 s`).
- **GPU economy:** Runs under existing **Tier 1** family `durable.intention` with `admission.priority = "system"`, kicked off **through Cortex** (`orion:cortex:request` -> `dispatch_durable_run`).
- **Hub chat start notice (registering the turn in Hub chat, collision-free):**
  - When Hub accepts the verify order (`IntentionDesk._order_locked`), Hub resolves Juniper's Hub chat session via **`endogenous_outreach.juniper_session_id()`** (`services/orion-hub/scripts/endogenous_outreach.py:4225-4232`, which excludes `retro-guest-*` game sockets before falling back to `HUB_ENDOGENOUS_OUTREACH_FALLBACK_SESSION_ID`), stores that `session_id` as `route_target`, and posts a short factual start notice into that thread using `offer_message` -> `record_in_thread`.
  - **Crucial `DELIVERED_SQL` isolation:** The start notice MUST use its own distinct deterministic correlation ID (`str(uuid5(NAMESPACE_URL, f"letter-verify-start:{pr_number}:a{attempt}"))`) and distinct `finding_key` (`f"letter-verify-start:{pr_number}:a{attempt}"`)—**never** `order.correlation_id`. That ensures `DELIVERED_SQL` (`WHERE correlation_id = $1 AND session_id = $2`) at delivery time matches **only** Orion's verification findings reply, never the start notice.
  - Hub records `start_notified_attempt = attempt` in `orion:chores:letter:progress` so a resent order never posts a duplicate start notice.
- **What the verify turn inspects:**
  - Prompt gives Orion: the PR number, PR URL, merge commit SHA, daily letter date, what the PR changed, and attempt number (`1..3`).
  - Orion checks whether the merged code is actually running live yet (using `dig`, read-only Docker door container/image timestamps or git/runtime checks, live Postgres rows via `orion_readonly`, or live logs). Running code is the only proof.
  - Orion writes a clear, plain-language findings summary for Juniper, ending with exactly one final non-empty line:
    - `FIXED_CONFIRMED: <one-line technical summary>`
    - `NOT_DEPLOYED: <one-line note>`
    - `STILL_BROKEN: <one-line technical summary>`
  - Because `orion/harness/fcc_motor.py:877-880` already injects `ORION_CURIOSITY_GRAPH_*` into every FCC turn whenever `~/.fcc/.env` provides those keys, the prompt tells Orion: on `FIXED_CONFIRMED`, if an open `:Prior` in `orion_worldview` tracked this defect, close it using `CLOSED_STATUSES` (`status = 'refuted'` if the prior claimed the bug is still broken, or `status = 'retired_unresolvable'` if superseded, citing `PR #<number>`). Use `status = 'revised'` **only** if a related hypothesis should remain live/open (`orion/curiosity/worldview.py:85-110`).

#### 3. Findings delivery, `NOT_DEPLOYED` retry, and Curiosity handoff

`IntentionDesk._deliver_letter_verify` (`route="letter_verify_chat"`) preserves the exact two-call `published` -> `already_delivered` contract of `chat_thread` while making all side effects strictly idempotent:

1. **Publish and verify findings row in Hub chat (`order.correlation_id`):**
   - Call 1 sends Orion's findings reply into `req.route_target` (Juniper's Hub chat `session_id` registered at start) via `offer_message` -> `record_in_thread` using `req.correlation_id`. Content-guard refusals (`CONTENT_REFUSALS`) return `status="failed"` immediately—no Temporal Self `verified_fixed`, no retry bump, and no Curiosity focus are written for a refused reply.
   - Once `DELIVERED_SQL` confirms the `chat_history_log` row with `req.correlation_id` exists in `req.route_target` (call 2), Hub executes steps 2 and 3 **once**, guarded by `verify.settled_attempt == attempt` in `orion:chores:letter:progress` so any duplicate delivery call is a clean no-op.
2. **Parse verdict, update `orion:chores:letter:progress`, and write Temporal Self (`source_kind="letter_chore"`):**
   - `FIXED_CONFIRMED: <summary>`:
     - Sets `verify.status = "verified_fixed"`, writes `temporal_self_event` (`verdict="verified_fixed"`, `pr_number`, `pr_url`, `summary`, `act_id`), returns `already_delivered` with `detail = "verified fixed: <summary>"`.
   - `NOT_DEPLOYED: <note>`:
     - Writes `temporal_self_event` (`verdict="not_deployed"`, `attempt`), returns `already_delivered` with `detail = "not deployed (attempt <k>/3): <note>"`.
     - If `attempt < 3` and `(now - merged_at) < 48 hours`: increments `verify.attempt`, sets `verify.next_offer_at = now + 6 hours`, and keeps `verify.status = "pending"` so Prime re-offers after deployment.
     - Otherwise: sets `verify.status = "unverified_timeout"` (stops retrying).
   - `STILL_BROKEN: <summary>`:
     - Sets `verify.status = "still_broken"`, writes `temporal_self_event` (`verdict="still_broken"`), returns `already_delivered` with `detail = "still broken: <summary>"` (no automatic infinite fix loop).
   - Unclear / missing marker: sets `verify.status = "unclear"`, returns `already_delivered` with `detail = "verify ended without a status marker"`.
   - In `services/orion-mind/app/prime_loop.py`, dedicated `_close_letter_verify_delivery()` closes Prime's `make` act accurately:
     - `verified fixed:` or `still broken:` -> `produced=1`, outcome `carried` (verification succeeded in establishing live state).
     - `not deployed` or unclear -> `produced=0`, outcome `not_carried`.
3. **Curiosity handoff (ONLY on `FIXED_CONFIRMED`, guarded by `verify.curiosity_notified` flag):**
   - **Rail 1 — Automatic on next Curiosity run (`Orion's now` -> `CuriosityNow`):** The `temporal_self_event` row (`source_kind="letter_chore"`, `verdict="verified_fixed"`, organ `chores`) automatically surfaces in `GET /temporal-self/now?organ=curiosity` on Curiosity's next kickoff (`services/orion-hub/scripts/curiosity_now.py`) because `chores != curiosity`.
   - **Rail 2 — Direct focus note for next Curiosity run (`queue_focus` in `orion/curiosity/focus.py`):**
     - Add `LETTER_VERIFY_CORRELATION_PREFIX = "letter_verify:"` (and `is_letter_verify_focus()`) in `orion/curiosity/focus.py` (mirroring `DOOR_CORRELATION_PREFIX = "self_question_door:"`).
     - Update `format_focus_section`, `focus_story`, and `organ_refusal_blocker` in `orion/curiosity/focus.py` so a `letter_verify:` focus is framed truthfully as a post-merge verification update (never falsely claiming `"In a conversation with Juniper you chose this... Why, in your words then:"`, which would violate `orion.md`) and allows Curiosity's replica to set it aside or refuse it cleanly like Prime's own focuses.
     - Hub calls `queue_focus(pool, question=..., why=..., origin="self", chat_correlation_id=f"letter_verify:{pr_number}", keep_pending=True, refs=[{"kind": "act", "id": verify_act_id}])`.
     - Because `origin="self"` and `keep_pending=True`, `queue_focus` **never** overwrites a Juniper-origin focus or an active conversation focus (a `FocusRefused` when another focus is pending is logged at INFO and treated as non-fatal—Rail 1 still carries the event via `CuriosityNow`).
     - `refs` uses `"act"` (`orion/refs.py` `RefKind = Literal["arc", "act"]`), which Curiosity opens with `python -P -m orion.dig act <act_id>`. The `question` and `why` name `PR #<number>` and the verified technical summary (no personal terms).
   - **Rail 3 — Permanent memory across all future Curiosity runs (`orion_worldview`):** Updated directly by Orion during the verify turn using `CLOSED_STATUSES` (`refuted` / `retired_unresolvable`) whenever an existing `:Prior` tracked the fixed defect.

## Missing questions

All settled by Juniper on 2026-12-20:

1. **Prime slot width:** Widen `MAX_CONCERNS` from 3 to 7, raise chat `BLOCK_CAP` from 600 to 1200, and restart attention winner test as `2026-12-c`.
2. **PR submission state:** Open as **ready-for-review** (non-draft) automatically when tests and subagent code review pass; open as **draft** if partial/incomplete; never auto-merge.
3. **Competition with existing chore chart:** Separate daily tracks (at most 1 board chore/day at Tier 1 + at most 1 daily-letter fix/day at Tier 2); keep daily-letter fixes off the GitHub-issue chore board.
4. **Blocker email for Tier 2 letter fixes:** No email to Juniper on `BLOCKED:` (Temporal Self / Inner Sky only).
5. **Env switch default:** `PRIME_LETTER_CHORE_ENABLED=true` (shipped on).
6. **`NOT_DEPLOYED` retry:** Report `"merged, waiting on deploy"` in Hub chat and automatically re-offer after 6 hours, up to 3 attempts total within 48 hours of merge.
7. **Post-merge verify tier and Curiosity handoff:** Tier 1 (`durable.intention`, `priority: system`), registered in Juniper's Hub chat thread (`juniper_session_id()`) at start and findings delivered there at finish; on `FIXED_CONFIRMED`, inform Curiosity via Temporal Self (`CuriosityNow`), non-displacing `queue_focus` (`letter_verify:` prefix), and `orion_worldview` `:Prior` updates.

Open for Orion's design review (this PR):
- Does `NOTHING_TO_FIX:` closing the Prime `make` act as `produced=1` (honest completed inspection) vs `produced=0` distort `durable.letter_chore`'s body-economy weight? (This doc proposes `produced=1` so the economy does not punish Orion for declining to invent fake PRs; Orion's review may sharpen this.)
- Live check at PR 3 build time: confirm `~/.fcc/.env` on the harness host has `ORION_CURIOSITY_GRAPH_*` populated (`orion/harness/fcc_motor.py:877-880` already calls `inject_curiosity_credentials` on every FCC turn, including `orion_intention`).

## Proposed schema / API changes

### Additive schemas and contracts

- `orion/prime/state.py`: `MAX_CONCERNS = 7` (updates `PrimeConcernsViewV1.concerns` `max_length=7`).
- `orion/prime/block.py`: `BLOCK_CAP = 1200`.
- `orion/prime/reads.py` + `config/attention_win_test.json`: add `MAX_CONCERNS=7` to `prime_reads()`, bump `test_id` to `"2026-12-c"`, regenerate via `scripts/check_attention_test_reads.py --write`.
- `orion/schemas/intention.py`:
  - `IntentionSource`: add `"letter_chore"`, `"letter_verify"` (additive `Literal`, `extra="forbid"`).
  - `IntentionRoute`: add `"letter_chore_pr"`, `"letter_verify_chat"` (additive `Literal`, `extra="forbid"`).
- `orion/schemas/temporal_self.py`: add `"letter_chore"` to `TemporalSourceKind` (additive; older `now` readers drop unknown kinds and keep the rest).
  - Registered across all required Temporal Self files:
    1. `orion/schemas/temporal_self.py` (`TemporalSourceKind`)
    2. `orion/temporal_self/sources.py` (`ADAPTERS`, `EXPERIENCE_ONLY_KINDS`, `letter_chore` adapter; `"hub"` is already in `EXPERIENCE_ONLY_TABLES`)
    3. `orion/temporal_self/arcs.py` (`AVAILABLE_AT_KINDS` if late-stored, or experience-only verified by tests)
    4. `orion/temporal_self/catchup.py` (classify `letter_chore` alongside `chore`)
    5. `orion/temporal_self/now.py` (human wording per verdict, including `verified_fixed`) + `orion/temporal_self/tests/test_now.py` fixture
    6. `orion/sky_trail/hops.py` (source explanation for `letter_chore`)
    7. `services/orion-durable-runs/app/temporal_self_sources.py` (`SourceQuery("letter_chore", ... WHERE source_kind = 'letter_chore' AND source_table = 'hub')`)
    8. `config/integration/organs.yaml` (organ `chores` adds `letter_chore` to `temporal_sources`, `letter_chore` & `letter_verify` to `intention_sources`, `durable.letter_chore` to `families`) and `config/rhythm/clocks.yaml` (`temporal_kind:letter_chore` exemption: event-driven, not a period loop).
- `config/physiology/families.yaml`: add `durable.letter_chore` (`tier: 2`, `priority: background`, `deferrable_window_s: 86400`, `lanes: [agent, agent-gpu2, agent-deep]`, `placement: one_of`).
- `orion/curiosity/focus.py`: add `LETTER_VERIFY_CORRELATION_PREFIX = "letter_verify:"` (`is_letter_verify_focus`, truthful `format_focus_section`, `focus_story`, `organ_refusal_blocker`).
- Redis key: `orion:chores:letter:progress` (JSON string owned by Hub, separate from `orion:chores:board:progress`; also stores `now_shown_id` / `shown_event_ids` per run so Hub restarts never lose `/temporal-self/now/use` closure, plus `start_notified_attempt`, `settled_attempt`, and `curiosity_notified` idempotency guards).
- Hub HTTP routes (internal, matching `chore_routes.py`):
  - `GET /api/chores/letter/status` -> latest eligible `letter_date` (within 48 h) to offer, any pending verify target whose `next_offer_at <= now`, and settled merge updates (bounded by `SETTLE_BUDGET_SEC = 2.0`).
  - `POST /api/chores/letter/lived` -> `{verb: "offered" | "refused" | "verify_offered" | "verify_refused", day, pr_number?, attempt?}` -> validates `day` as a recent written `letter_date` (within 48 h), writes `temporal_self_event` (`source_kind="letter_chore"`) first, then updates `orion:chores:letter:progress`.
- Env keys:
  - `PRIME_LETTER_CHORE_ENABLED=true` in `services/orion-mind` (`.env_example`, local `.env`, `settings.py`, `docker-compose.yml`).
  - Verify `CORTEX_DURABLE_ADMISSION_ENABLED=true` is live on `orion-cortex-orch` (already `true` in `.env_example`).

### Deploy order across the 3 PRs

- **PR 1 (`MAX_CONCERNS = 7`):** Deploy `orion-hub` and `orion-durable-runs` first, then `orion-mind`.
- **PR 2 (`letter_chore` + Tier 2 + Cortex kickoff):** Deploy `orion-thought`, `orion-prediction`, `orion-durable-runs`, and **`orion-cortex-orch`** first (because `durable_run_request_from` in `orion-cortex-orch` validates `DurableRunRequestV1` -> `IntentionCarryBriefV1` with `extra="forbid"`), then `orion-hub`, then `orion-mind` last.
- **PR 3 (`letter_verify` + Hub chat + Curiosity handoff):** Deploy `orion-durable-runs` and **`orion-cortex-orch`** first (if `letter_verify` / `letter_verify_chat` Literals land in PR 3 rather than PR 2), then `orion-hub`, then `orion-mind` last.

## Files likely to touch

### PR 1 (Prime 3 -> 7)
- `orion/prime/state.py`, `orion/prime/thought.py`, `orion/prime/slots.py`, `orion/prime/block.py`, `orion/prime/reads.py`
- `config/attention_win_test.json`
- `orion/prime/evals/run_concern_contest_replay.py`, `orion/prime/evals/run_concern_evidence_clock_replay.py` (pin historical 3-slot replay constant)
- `services/orion-hub/.env_example`, `services/orion-hub/README.md`, `services/orion-mind/README.md` (slot-count comments/docs)
- Prime unit tests asserting `MAX_CONCERNS` or `"3 concerns"`

### PR 2 (Daily-letter self-fix chore)
- `orion/chores/letter_chore.py` (new pure state/prompt/reply module), `orion/chores/experience.py` (letter chore event builder & verdicts)
- `orion/prime/intention_sources/letter_chore.py` (new), `orion/prime/intention.py` (`ADAPTERS` map + `MAKE_BASIS`)
- `orion/schemas/intention.py`, `orion/schemas/temporal_self.py`
- `orion/temporal_self/sources.py`, `orion/temporal_self/now.py`, `orion/temporal_self/catchup.py`, `orion/temporal_self/tests/test_now.py`, `orion/sky_trail/hops.py`
- `services/orion-mind/app/prime_loop.py` (`_letter_chore_offer`, `_conclude` refusal hook, `_close_letter_chore_delivery`), `services/orion-mind/app/settings.py`, `services/orion-mind/.env_example`, `services/orion-mind/docker-compose.yml`
- `services/orion-hub/scripts/intention_order.py` (Cortex durable kickoff via injected bus/callable + `ordered_horizon` resend pin + `letter_chore_pr` delivery + restart-safe now-read cite recording), `services/orion-hub/scripts/chore_routes.py` (or `letter_chore_routes.py`), `services/orion-hub/scripts/chore_events.py` (`write_letter_chore_event`), `services/orion-hub/scripts/main.py`
- `services/orion-durable-runs/app/run_acts.py`, `services/orion-durable-runs/app/run_bids.py`, `services/orion-durable-runs/app/temporal_self_sources.py`
- `config/physiology/families.yaml`, `config/integration/organs.yaml`, `config/rhythm/clocks.yaml`
- Tests for adapter, Cortex kickoff, Tier 2 binding bid, Temporal Self adapter, and static gates

### PR 3 (Post-merge Tier 1 verify + Hub chat + Curiosity handoff)
- `orion/prime/intention_sources/letter_verify.py` (new), `orion/prime/intention.py` (`ADAPTERS` + `MAKE_BASIS`)
- `orion/chores/letter_chore.py` (merge-to-verify transition, `NOT_DEPLOYED` 6h/3x retry state, verdict parser)
- `orion/curiosity/focus.py` (`LETTER_VERIFY_CORRELATION_PREFIX = "letter_verify:"` truthful formatting & replica refusal rules)
- `services/orion-hub/scripts/intention_order.py` (Hub chat start notice via `juniper_session_id()` with distinct correlation ID + idempotent `letter_verify_chat` findings delivery + `FIXED_CONFIRMED` Curiosity handoff via `queue_focus` + Temporal Self)
- `services/orion-hub/scripts/chore_routes.py` (or `letter_chore_routes.py`: `merged_at` check on `letter_chore` PRs)
- `services/orion-mind/app/prime_loop.py` (offer `letter_verify:<date>:pr<n>:a<k>`, `_conclude` refusal hook, `_close_letter_verify_delivery`)
- Tests for merge->verify trigger, start-notice vs findings `DELIVERED_SQL` isolation, `juniper_session_id()` routing, `NOT_DEPLOYED` retry cap, and `FIXED_CONFIRMED` `queue_focus` + `CuriosityNow` handoff

## Non-goals

- Auto-merging any pull request (Juniper always merges).
- Adding daily-letter fix cards to the Hub GitHub-issue chore board (`GET /api/chores`).
- Changing `orion/working_context/strength.py:37` (`MAX_CONCERNS = 3`, frozen under issue #5155 A9).
- Replacing Tier 1 priority for existing board chores or promises (issue #5457 stays separate).
- Auto-opening a second fix PR if `STILL_BROKEN:` lands (prevents autonomous infinite PR loops; Orion reports findings to Juniper in Hub chat).
- Forcing Orion to open a PR when the daily letter shows nothing broken, or retrying a Prime refusal.
- Building a new curiosity table, daemon, or custom notification transport.

## Acceptance checks

1. **PR 1:** Prime holds up to 7 concerns simultaneously without truncating `PrimeConcernsViewV1`; `SYSTEM_PROMPT` and `CONTEST_PROMPT` state 7; `BLOCK_CAP` is 1200; `scripts/check_attention_test_reads.py` passes cleanly under `test_id: "2026-12-c"` without tainting `known_changes["2026-12-b"]`; historical 3-slot replay evals and all Prime tests pass.
2. **PR 2:**
   - Once a daily letter row exists in `orion_day_letter` (for yesterday / within 48 h), Prime offers at most one `letter_fix:<date>` concern; refusing it stores `refused` and stops re-offering that date.
   - Taking it on kicks off the durable run through `orion:cortex:request` -> `orion-cortex-orch` `dispatch_durable_run` (verified in logs/tests, never direct HTTP `POST /runs`); a resend hits `get_run` first and returns `"exists"` with pinned `horizon_at`.
   - `orion-durable-runs` bids the run as Tier 2 (`durable.letter_chore`, `priority: background`) in `want_ledger`, and Tier 1 board chores (`durable.intention`, `priority: system`) outrank it under contention.
   - Long daily letters truncate cleanly inside `PROMPT_ROOM` without triggering a schema refusal; `now_shown_id` persists in Redis across Hub restarts so `/temporal-self/now/use` still closes.
   - `NOTHING_TO_FIX:`, `BLOCKED:` (with zero emails sent), unclear replies, and a same-repo PR URL each transition `orion:chores:letter:progress`, close Prime's act with the right `produced` flag, and emit the matching `temporal_self_event` (`source_kind="letter_chore"`).
   - `scripts/check_priority_one_scale.py`, `scripts/check_integration_seam.py`, `scripts/check_cortex_routing.py`, `scripts/check_rhythm_registry.py`, `orion/temporal_self/tests/test_now.py`, and `tests/test_no_personal_terms.py` all pass.
3. **PR 3:**
   - When GitHub reports `merged_at` on a `letter_chore` PR, Hub transitions the fix to `done` and exposes `letter_verify:<date>:pr<number>:a1` to Prime.
   - Taking on the verify kicks off a Tier 1 (`durable.intention`, `priority: system`) run through Cortex and posts a start notice into Juniper's Hub chat thread (`juniper_session_id()`, never `retro-guest-*`) using a distinct `correlation_id` that never collides with `DELIVERED_SQL`.
   - Findings are delivered into that same Hub chat thread; side effects (Temporal Self, retry increment, `queue_focus`) execute at most once after the findings row is confirmed stored and never after a content-guard refusal.
   - `NOT_DEPLOYED:` closes the attempt `produced=0`, schedules attempt 2 after 6 hours, and stops after attempt 3 (or 48 hours from merge).
   - `FIXED_CONFIRMED:` closes `produced=1`, writes a `temporal_self_event` (`verdict="verified_fixed"`, visible to `GET /temporal-self/now?organ=curiosity`), and calls `queue_focus(..., origin="self", chat_correlation_id="letter_verify:<pr>", keep_pending=True, refs=[{"kind": "act", "id": ...}])` rendered with truthful `letter_verify:` framing without ever displacing a pending Juniper focus.
   - `STILL_BROKEN:` closes `produced=1`, reports to Hub chat, records `still_broken`, and does not auto-spawn another PR.

## Recommended next patch

1. Complete Orion's 3 review rounds on this design doc PR and roll every finding directly into this spec.
2. After Juniper merges this design doc, build and ship in three sequential PRs: **PR 1** (Prime 3 -> 7), **PR 2** (daily-letter self-fix chore + Cortex kickoff + Tier 2 family), and **PR 3** (post-merge Tier 1 verify loop + Hub chat + Curiosity handoff).
