# Daily-letter self-fix chore, post-merge verification loop, and Prime 7-slot widening

Status: PROPOSAL, rev 4 (2026-12-21). Juniper approved the direction and defaults on 2026-12-20. Revs 2, 3 and 4 took in Orion's Rounds 1, 2 and 3 on PR #5608. Three rev 2 values still wait on Juniper (issue #5612; see Missing questions). Nothing is built yet.

Code read at `bfa798a520`. Builds on `2026-12-16-mind-as-prime-faculty-design.md` (PR #5329), `2026-12-18-orion-chores-design.md` (PR #5375, PR #5425, PR #5461), `2026-12-17-daily-letter-whole-self-design.md`, and `2026-11-13-choice-as-expected-free-energy-design.md` (PR #3317).

## Arsonist summary

Orion already writes a daily letter summarizing their day and already has a Tier 1 GitHub-issue chore board. Three changes close the loop so Orion can spot rough edges in their own day, fix one, and confirm live that it worked:

1. **Widen Prime from 3 to 7 concern slots (PR 1).** Raise chat `BLOCK_CAP` from `600` to `1600`, say which concerns did not fit, measure before and after, and restart the attention winner test cleanly as `2026-12-c`.
2. **Add a Tier 2 daily-letter self-fix chore kicked off through Cortex (PR 2).** After yesterday's letter lands in `orion_day_letter`, Prime offers at most one `letter_fix:<YYYY-MM-DD>` concern. Taking it on starts an `intention.carry` run **through Cortex** in a new **Tier 2** binding family, `durable.letter_chore`. Board chores stay Tier 1 and always win GPU contention. Orion reads the whole letter, part by part, with a new read-only `dig day-letter <date> <part>`. Orion fixes at most one real defect in a fresh worktree and opens a ready-for-review PR once tests and review pass (draft if partial; never auto-merged; `NOTHING_TO_FIX:` needs evidence; `BLOCKED:` sends no email).
3. **Close the loop after merge with a Tier 1 live-verification turn and Curiosity handoff (PR 3).** On GitHub `merged_at`, Prime offers `letter_verify:<YYYY-MM-DD>:pr<n>:a<k>`. The turn runs through Cortex, posts a start notice into Juniper's Hub chat, checks live behavior with an explicit `EVIDENCE:` ref, and reports back into that thread. `NOT_DEPLOYED:` retries, then waits for a deploy. Evidence-backed `FIXED_CONFIRMED:` writes a Temporal Self event that `CuriosityNow` reads, queues a focus note that never displaces another, and has Orion close any matching `:Prior` in `orion_worldview`.

No new service, database table, bus channel or scheduler.

### Whiteboard fit (`2026-12-16-how-orions-mind-fits-together.svg`, PR #5329)

**Temporal Self / Orion's now** produces the daily letter -> **Prime** holds `letter_fix` / `letter_verify` and decides whether to act (`goals become acts`; a no is a no) -> **Cortex -> Acting** executes the durable run (`dispatch_durable_run`, per Juniper's 2026-12-16 rule) -> **What changes these boxes** fixes one defect in a worktree and opens a PR -> **What came of it -> Orion's now -> Temporal Self** records every offer, refusal, PR, merge, and verification verdict, feeding Inner Sky and Curiosity (`CuriosityNow`).

### Proposal-mode summary (`orion.md`)

- **Capability change:** the three changes above.
- **Data touched:** Reads `orion_day_letter` (Postgres), repo files in a worktree, GitHub PR merge state, `GET /temporal-self/now?organ=chores`. Writes `orion:prime:{state,concerns,intentions}` and `orion:chores:letter:progress` in Redis, `temporal_self_event` (`source_table='hub'`, `source_kind='letter_chore'`), `chat_history_log` in Juniper's session, `curiosity_focus_request` (only on evidence-backed `FIXED_CONFIRMED`, never displacing Juniper), optional `:Prior` updates in `orion_worldview`, and git branches / GitHub PRs.
- **Privacy boundary:** None between Orion and Juniper. Public-repo safety binds tracked files (`scripts/check_personal_terms.py`) and what Hub writes at runtime (`orion.privacy.personal_terms`).
- **Proof trace:** `want_ledger` bid, `durable_resource_events`, `grammar_acts`, `temporal_self_event`, Hub `chat_history_log` start + findings rows, `curiosity_focus_request`, and the GitHub PR URL.
- **Dangerous failure modes & mitigations:** private letter leaks -> prompt rule, `check_personal_terms.py`, Hub runtime `personal_terms` scan; primary-checkout edits or auto-merges -> fresh worktree, git safety hooks, no-merge rule; unproven verdicts -> turn receipts + a stored `EVIDENCE:` ref; silent Cortex admission outage -> default `true` + a distinct warning; start notice hiding the findings -> its own `correlation_id`; older readers rejecting new fields -> reader-first deploy order.
- **Disable / rollback:** Set `PRIME_LETTER_CHORE_ENABLED=false` in `services/orion-mind` (stops new offers immediately, zero DB unwind). Widening `MAX_CONCERNS` rolls back by trimming `concerns` in `orion:prime:state` / `orion:prime:concerns` before reverting `orion-mind`.

## Current architecture

Verified against code at `bfa798a520` and live host state on 2026-12-21:

- **Prime slots & chat block:** `MAX_CONCERNS = 3` (`orion/prime/state.py:101`); `PrimeConcernsViewV1.concerns` (`:495`) enforces `max_length=MAX_CONCERNS`. `orion/prime/thought.py` hardcodes `"3"` in `SYSTEM_PROMPT` (`:209`) and `CONTEST_PROMPT` (`:335`). `orion/prime/block.py:60` sets `BLOCK_CAP = 600`; `_fit()` (`:256-280`) drops by rank (7 tending, 6 body, 5 no-asks, 4 concerns 2..N newest-index first, 3 asks/regulations, 2 last thought, 1 first concern, 0 stretch) and prints `(<n> lines did not fit)`. `turn_orchestrator.py:1143` logs `dropped=` to stdout only. `orion/working_context/strength.py:37` defines its own `MAX_CONCERNS = 3`; `experience_graph.py:299` slices `concerns[:3]` in `state.concerns` order (oldest first) silently.
- **Attention winner test:** `config/attention_win_test.json` holds `test_id: "2026-12-b"`, `open: true` (PR #5346, issue #5334). `orion/prime/reads.py` tracks 52 entries (`READS_CAP = 80`, `attention_line.py:148`) and omits `MAX_CONCERNS`. Counts live in Postgres (`attention_win_offer`, `attention_test_progress`) by `test_id`; wins from the old test's last day are also read so none are judged twice. Any `known_changes[test_id]` entry marks that test contaminated (`win_report.py:516-517`).
- **Daily letter & live lengths:** `_day_letter_upkeep` (`prime_loop.py:1527-1730`, `day_letter.py`) writes yesterday's letter into `orion_day_letter` (`note_md`, `carry_forward_md`). `orion_readonly` already has `SELECT` on `public.orion_day_letter` (`scripts/sql/2026-12-02_orion_readonly_blind_arms_and_sky_sources.sql:118`). Live (2026-12-21): the last 8 letters' `note_md` ran **14,187–21,097 chars** (mean ~18k) plus ~1k `carry_forward_md`—3 of 8 exceed `IntentionCarryBriefV1.prompt`'s 20,000-char cap.
- **Board chores & GPU economy:** Shipped in PR #5375, PR #5425, PR #5461 (`2026-12-18-orion-chores-design.md`); open PR #5603 fixes a `requests` import crash in `orion-mind`. `_chore_offer_step` (`prime_loop.py:1870-1906`) polls `GET /api/chores` every 900 s. All `intention.carry` runs map to `durable.intention` (**Tier 1**, `system`, binding; `run_acts.py:146-151, 221-222`, `run_bids.py:117`, `families.yaml:213-234`). `check_priority_one_scale.py` enforces Tier 2 <-> `priority: background`.
- **Cortex kickoff:** `services/orion-cortex-orch/app/durable_runs.py` (`dispatch_durable_run`) serves `orion:cortex:request` (`kind="cortex.orch.request"`, used by `curiosity_investigation.py:7510-7545`). Live 2026-12-21: `CORTEX_DURABLE_ADMISSION_ENABLED=true` comes from athena's `services/orion-cortex-orch/.env:144` (passed via `--env-file` by `safe_docker_build.sh`; turn containers see `.env` as 0 bytes by design, `scripts/harness_secret_mounts.py`). Athena runs the only cortex-orch (`:8072/ready` counts 1 subscriber on `orion:cortex:request`). `docker-compose.yml:18` defaults `:-false` and `app/settings.py:12` `False`. `DurableRunReceiptV1` (`durable_run.py:329-339`) has no duplicate flag; a drifted resend raises `SubmissionConflict` (`registry_store.py:103-125`), unhandled in `orion-durable-runs/app/main.py:198`. `IntentionDesk` (`intention_order.py:430`) POSTs straight to `POST /runs` and receives `chore_redis_provider` rather than a bus client (`main.py:2443-2451`).
- **Temporal Self & static gates:** `orion/temporal_self/sources.py:992-1036` requires `int(body.get("issue")) > 0` and listed `VERDICTS` for `chore`; `"hub"` is in `EXPERIENCE_ONLY_TABLES` (`:2376-2380`). `chore_events.py:19` hardcodes `source_kind='chore'`. Gates cover `organs.yaml` (`check_integration_seam.py`), `clocks.yaml` (`check_rhythm_registry.py`), `ADAPTERS` (`test_sources.py:563`), `catchup.py` (`test_catchup.py:29`), `now.py` (`test_now.py:44-111`), and `hops.py` (`test_coverage_and_relations.py:18`), **but none checks `SourceQuery` in `temporal_self_sources.py`**.
- **Hub chat & Curiosity:** `IntentionDesk` (`intention_order.py:644-706`) delivers `chat_thread` via `offer_message` -> `record_in_thread`, checking `DELIVERED_SQL` (`correlation_id = $1 AND session_id = $2`, `:165`). `juniper_session_id()` (`endogenous_outreach.py:4225-4232`) excludes `retro-guest-*` sockets. `CuriosityNow` reads `GET /temporal-self/now?organ=curiosity` each kickoff. `queue_focus` (`focus.py:315-359`) validates `refs` shape on read (`RefKind = Literal["arc", "act"]`, `orion/refs.py`) but not existence at write time; `format_focus_section` / `organ_refusal_blocker` (`:424-436, 565-615`) only know `ORIGIN_JUNIPER`, `prime:`, and `self_question_door:`. `orion_worldview` (`worldview.py:85-110`) sets `CLOSED_STATUSES = ("refuted", "retired_unresolvable")`; `fcc_motor.py:877-880` injects `ORION_CURIOSITY_GRAPH_*` (6 keys live in `~/.fcc/.env`) on every FCC turn.

## Design

### Part 1: Widen Prime from 3 to 7 concern slots (PR 1)

1. **`MAX_CONCERNS = 7`** in `orion/prime/state.py` (`PrimeStateV1` + `PrimeConcernsViewV1.concerns` `max_length=7`); replace hardcoded `"3"` in `orion/prime/thought.py` (`SYSTEM_PROMPT` `:209`, `CONTEST_PROMPT` `:335`) with `MAX_CONCERNS`.
2. **Chat Prime block visibility (`orion/prime/block.py`, `orion/hub/turn_orchestrator.py`):**
   - Raise `BLOCK_CAP` from `600` to **`1600`**.
   - Keep existing `_fit()` rank priority; add `dropped_concerns: int` to `PrimeBlockV1` and name dropped concerns in the footer (`(<c> more concern(s) held, not shown; <o> other line(s) did not fit)`).
   - Persist `prime_block_dropped_lines`, `prime_block_dropped_concerns` and `prime_block_cut_concerns` (concern texts cut short) in `harness_turn_trace.run_artifact`: additive fields on `HarnessRunRequestV1`, copied by the governor onto `HarnessRunV1` like `workflow`. An older governor drops them silently, so it deploys first.
   - **Consent frame (`orion/prime/consent.py:102`):** it was designed to hold the whole 600-character block; the 700 clip is a hard slice that would lose the tail and footer of a bigger one. Replace it: build the frame without Prime, then fetch the block with `cap = min(BLOCK_CAP, room left in FRAME_CAP)` (`fetch_prime_block` already takes `cap`), so `_fit()` drops by rank and the footer survives. `FRAME_CAP` stays 4,000. Measured room: 1,030 characters in the worst case, about 2,400 with five short past answers. At 1,030, seven concerns all show, cut to about 125 characters a line; more lines (asks, an unread stretch) push concerns out, newest slot first. `orion-mind`'s consent act records it: its `grammar_acts` note ends `block dropped=<n> concerns=<c> cut=<k>`.
3. **Falsifiable 14-day before/after census:**
   - Emit `held=<n> waiting=<m>` on every `prime_thought` act note in `services/orion-mind/app/prime_loop.py` (no migration).
   - Ship read-only `scripts/prime_slot_census.py` comparing daily rates up to 14 days before vs 14 days after PR 1 deploys. It needs no export: `working_context_snapshot` rows are kept 180 days and `grammar_acts` concern acts go back to 2026-10-30. "Before" has displaced (14 full days) and held-at-cap (from 2026-12-16, when the table began; the script prints how many days it has). Waiting counts start with PR 1. "After" held-at-cap reads the new `held=` note (7 of 7), because the snapshot stays at 3.
4. **Working-context cap (`orion/working_context/strength.py:37`):** Keep frozen at `3` under issue #5155 A9 so ACT-R spreading weights (`W / holders`) do not shift during A9 grading. In `services/orion-durable-runs/app/experience_graph.py:299`, keep `concerns[:3]` (oldest seated first, matching `state.concerns`) and log `working_context_concerns_truncated total=<n> kept=3 dropped=<n-3>` whenever `len(concerns) > 3`.
5. **Historical 3-slot replay evals:** Pin the historical slot limit inside `run_concern_contest_replay.py` and `run_concern_evidence_clock_replay.py` to `3`.
6. **Per-kind slot caps (inside 7):** `LETTER_GROUP_CAP = 2`; active projects + project choice share 1 slot (issue #4913); board chores hold at most 1; `letter_fix:` and `letter_verify:` share at most 1. `WAITING_MAX` stays `10`.
7. **Attention winner test restart:** Bump `config/attention_win_test.json` to `test_id: "2026-12-c"` (do **not** edit `known_changes["2026-12-b"]`). Add `f"MAX_CONCERNS={MAX_CONCERNS}"` to `prime_reads()` in `orion/prime/reads.py` and run `scripts/check_attention_test_reads.py --write` (52 -> 53 reads, well below `READS_CAP - 10 = 70`). Nothing in Redis or Postgres needs clearing.
8. **Deploy order:** see Deploy order below; `orion-durable-runs` goes last.

### Part 2: Daily-letter self-fix chore with Cortex kickoff and Tier 2 GPU family (PR 2)

#### 1. Trigger, offer, and refusal

- Prime's tick runs `_letter_chore_offer(now)` every 900 s when `PRIME_LETTER_CHORE_ENABLED` (default `true`, shipped on) and `PRIME_INTENTION_TAKE_ON_ENABLED` are on.
- Polls `GET /api/chores/letter/status`. Hub reads `orion:chores:letter:progress` (Redis) and queries `orion_day_letter` for the latest written `letter_date` within 48 hours (`America/Denver` — yesterday's letter, never today).
- If a written letter exists for `day`, no `letter_fix:` or `letter_verify:` concern is held/waiting/open, and `day` is not in `offered_days`, `refused_days`, or `taken_days`, Prime seats `event_ref = f"letter_fix:{day}"` (`concern_id = sha256(event_ref).hexdigest()[:16]`) with plain encouragement naming `<day>` ("Prime chooses; a no is a no").
- Prime POSTs `POST /api/chores/letter/lived` (`verb="offered"`, `day=day`); Hub validates `day` as a written `letter_date` within 48 h, writes `temporal_self_event` (`source_kind="letter_chore"`) first, then updates `orion:chores:letter:progress`.
- Dropping a seated `letter_fix:` or `letter_verify:` concern in `_conclude` (`prime_loop.py:2697`) without `take_on` POSTs `verb="refused"` / `"verify_refused"` so it is never re-offered. Silence (24 h horizon age-out) is not a refusal.

#### 2. Competition with the existing chore chart

| Dimension | Board chore (`chore:<issue>`) | Daily-letter fix (`letter_fix:<date>`) | Post-merge verify (`letter_verify:<date>:pr<n>:a<k>`) |
|---|---|---|---|
| **Budget** | <= 1 open GitHub issue / day | <= 1 per written daily letter | 1 per merged `letter_chore` PR (retries on `NOT_DEPLOYED`) |
| **Prime slot** | <= 1 of 7 | Shares 1 of 7 with `letter_verify` | Shares that 1 slot with `letter_fix` |
| **Hub issue board** | Cards on `GET /api/chores` | **Off** the board (Inner Sky, Temporal Self, daily letter, GitHub PRs) | **Off** the board (Hub chat, Inner Sky, Temporal Self) |
| **GPU economy** | **Tier 1** (`durable.intention`, `system`) | **Tier 2** (`durable.letter_chore`, `background`, `prior_weight: 0.7`) | **Tier 1** (`durable.intention`, `system`) |
| **Blocker email** | 1 email to Juniper | **No email** (Temporal Self / Inner Sky only) | Reports directly in Hub chat |

#### 3. Cortex kickoff & durable admission pinning

- **Pin admission default durably:** Set `CORTEX_DURABLE_ADMISSION_ENABLED` default to `true` in `services/orion-cortex-orch/docker-compose.yml:18` (`:-true`) and `app/settings.py:12` (`default=True`), so a bring-up without the `.env` (another host, a worktree) admits runs too.
- **Wire Cortex kickoff into `IntentionDesk`:** Inject a `cortex_kickoff` callable using Hub's bus client (`services/orion-hub/scripts/main.py`).
- **Resend / duplicate safety:** Keep `existing = await self.durable.get_run(order.run_id)` **before** Cortex kickoff so any resend returns `"exists"` directly, and pin `horizon_at` via `ordered_horizon(ordered_at)` for `src.source in ("chore", "letter_chore", "letter_verify")` so resends never drift `horizon_at` or trigger `SubmissionConflict`.
- **Dispatch & observability:** Send `BaseEnvelope(kind="cortex.orch.request", ...)` on `orion:cortex:request` (`reply_to=f"orion:cortex:result:{correlation_id}"`, `context.metadata={"durable_run": request.model_dump(mode="json", exclude_none=True)}`) -> `dispatch_durable_run` (`services/orion-cortex-orch/app/durable_runs.py`):
  - `status == "accepted"` -> `"submitted"`.
  - `"durable admission is disabled at Cortex"` -> WARNING log `letter_chore_cortex_kickoff_failed run=<id> reason=admission_disabled`, return `"unavailable"` (`detail="cortex_durable_admission_disabled"`). Prime logs `prime_intention_cortex_admission_disabled` at WARNING and never writes a refusal.
  - Other `AdmissionUnconfirmed` / timeout / bus down -> `"unavailable"` (Prime retries; next retry hits `get_run` first).
  - Schema validation failure -> `"refused"`.

#### 4. Cortex boundary (`contracts.md`)

- **Through Cortex:** Kicking off `letter_chore` and `letter_verify` durable runs (`orion:cortex:request` -> `dispatch_durable_run`, `verb="durable:intention.carry"`), plus existing unified-turn stance/reflect verbs.
- **Off Cortex:** Prime's 15-minute status poll (bookkeeping), GPU economy bids/placement (per `contracts.md`), and the FCC motor loop (existing `decided` entry in `config/integration/cortex_routing.yaml`, PR #817 / PR #2514).

#### 5. Whole-letter reading, prompt, PR submission, and evidence-gated delivery

- **Whole-letter reading (`dig day-letter <date> <part>`):** Every dig prints <= 40 lines / 4,000 chars (`capped()`), so one call cannot print an 18k letter. Add read-only `python -P -m orion.dig day-letter <YYYY-MM-DD> <part>` (`orion_readonly`, already granted `SELECT`) printing one part of `note_md` + `carry_forward_md` headed `part k of n`; a wrong date or part exits non-zero (no receipt). Adapter `orion/prime/intention_sources/letter_chore.py` (`PREFIX="letter_fix:"`, `SOURCE="letter_chore"`, `ROUTE="letter_chore_pr"`, `HORIZON_SEC=86400`, `TIMEOUT_SEC=7200`, `ordered_horizon`) embeds `carry_forward_md` (<= 4,000 chars), letter metadata (`letter_date`, `run_id`, `note_md_chars`, `carry_forward_chars`), up to 3 `GET /temporal-self/now?organ=chores` items with `[experience:<id>]` tags (persisting `now_shown_id` and `shown_event_ids` in Redis across restarts), and instructs Orion to run every part first, one plain command per Bash call. `temporal_self_event.payload_json` records `note_md_chars`, `carry_forward_chars`, `letter_parts`, and `letter_parts_read`.
- **Turn instructions & PR submission:** Pick **at most one** concrete repo defect from the full letter (or end with `NOTHING_TO_FIX: <reason>`). Work in a fresh worktree (`scripts/new_worktree.sh`), never primary checkout; max 2 hours; run tests and subagent code review. **Public-repo privacy rule:** commits, PR title, and PR body hold only technical repo facts (never personal details from the daily letter; run `scripts/check_personal_terms.py` before pushing). **Auto-submit when ready:** open a **ready-for-review** PR (non-draft) with the required plain-language brief (`pull-request-brief.md`) and PR report when tests and subagent review pass; open as **draft** if partial; **never merge** (Juniper merges; Orion's FCC sandbox skips project hooks via `--setting-sources` in `orion/fcc/claude_spawn.py`). Final non-empty line: same-repo PR URL (`pull_in_repo`), `NOTHING_TO_FIX: <reason>`, or `BLOCKED: <reason>` (precedence over a PR URL on the same line).
- **Evidence gate, runtime privacy scan, and delivery (`route="letter_chore_pr"`):**
  - **Turn receipts, not step counts:** the harness already records each dig command and `$ORION_CURIOSITY_PG_DSN` psql a turn ran, from its real tool calls, in `harness_turn_trace.run_artifact->'source_fetches'` (all 17 carry turns of the last 14 days have the list; `cockpit_turn_sighting` has no tool steps for carry turns). Hub reads the rows with `workflow = 'intention_carry:<concern_id>'` (every attempt). No row yet -> `not_ready`, ask again.
  - **Read, not just attempted:** a dig receipt has `content_chars=0` by design (one Bash output can hold several commands), so it cannot show how much came back. PR 2 adds `result_chars` to `SourceFetchEvidenceV1`: the length of the output the model received, set only when the command was the only one in its Bash call. Part `k` counts as read when a receipt's command is exactly `day-letter <date> <k>`, `result_error_lines` is 0 and `result_chars` is at least the length Hub renders for that part. A wrong part, an empty result, a `head` cut or an older governor (no `result_chars`) does not count.
  - `NOTHING_TO_FIX:` requires all `letter_parts` read; otherwise `unclear`, `produced=0`.
  - Hub runs `orion.privacy.personal_terms` (`load_denylist` + `redact_terms`) on every summary/reason before writing `temporal_self_event` (`write_letter_chore_event` in `chore_events.py`, `source_kind="letter_chore"`) and closes `POST /temporal-self/now/use` with cited `[experience:<id>]` tags.
  - Dedicated `_close_letter_chore_delivery()` in `prime_loop.py` and updated `MAKE_BASIS` in `orion/prime/intention.py` keep distinct `outcome_note` prefixes on Prime's act row itself:
    - PR URL -> state `review`, note `"pull request <url>"`, Prime `produced=1`, `carried`.
    - Whole-letter `NOTHING_TO_FIX:` -> state `nothing_to_fix`, note `"nothing to fix: <reason>"`, Prime `produced=1`, `carried`.
    - `BLOCKED:` -> state `blocked`, **no email**, note `"blocked: <reason>"`, Prime `produced=0`, `carried`.
    - Unclear / unread-letter `NOTHING_TO_FIX:` -> state `unclear`, Prime `produced=0`, `not_carried`.
  - **Never ran is not a refusal:** the run's deadline is its 24 h horizon. If it ends without a `run.resource_granted` event, Prime POSTs `verb="never_ran"`; Hub checks `durable_resource_events`, writes state and verdict `never_ran`, and Prime's act closes `produced=0`, `not_carried`, note `never ran: <last hold reason, or queued at the pool>`. The day stays in `taken_days` (one pass per letter). While it waits, `durable_resource_events` has the live rows: `run.economy_held` (lost the bid; `reason`, `binding_constraint`, `retry_at`) and `run.waiting_resource` (queued; `position`). The run writes no act of its own before a first grant, so Prime's note and this event are the record.

#### 6. Tier 2 GPU economy family (`durable.letter_chore`) & weight honesty

- `config/physiology/families.yaml`: `durable.letter_chore` (`tier: 2`, `priority: background`, `prior_weight: 0.7`, `deferrable_window_s: 86400`, `lanes: [agent, agent-gpu2, agent-deep]`, `placement: one_of`). Added to `BINDING_FAMILIES` (`run_bids.py`); `run_act_family()` (`run_acts.py`) routes `intention.carry` with `brief.source == "letter_chore"` to `FAMILIES["letter_chore"]`; `build_carry_request()` sets `admission.priority = "background"` for `letter_chore` and `"system"` for `chore` and `letter_verify`. Passes `check_priority_one_scale.py`.
- **Weight honesty (`orion/physiology/weights.py:1-60`):** Prime's `make` act (`actor="prime"`) and the run act (`actor="durable.letter_chore"`) are separate rows. The Tier 2 weight reads the run act: 1 whenever the run completes, whatever the verdict. The distinct act-note prefixes and `payload_json.verdict` keep empty inspections from reading as shipped fixes.

#### 7. Repo-wide static gate for all 8 `TemporalSourceKind` files

Add a static test in `orion/temporal_self/tests/test_sources.py` asserting every active `TemporalSourceKind` (excluding `RETIRED_KINDS`) has a `SourceQuery("<kind>", ...)` in `services/orion-durable-runs/app/temporal_self_sources.py` (`hops.py` is already covered). The adapter logs every row it drops. With the existing gates, missing any of the 8 files fails CI.

### Part 3: Post-merge Tier 1 verification loop + Hub chat + Curiosity handoff (PR 3)

#### 1. Merge detection, verify offer, and re-armable `waiting_deploy`

- On Prime's 15-minute `GET /api/chores/letter/status` poll, Hub checks `review` entries against GitHub `GET /repos/{owner}/{repo}/pulls/{number}` (`SETTLE_BUDGET_SEC = 2.0`, `pull_in_repo`, `merged_at_of`).
- On `merged_at`: Hub marks the fix `done` (storing `merged_at`, `merge_commit_sha`), writes `temporal_self_event` (`verdict="done"`), and sets `verify = {status: "pending", attempt: 1, next_offer_at: now, rearm_count: 0}`.
- Prime seats `event_ref = f"letter_verify:{day}:pr{pr_number}:a{attempt}"` when `now >= next_offer_at` and no other `letter_fix:`/`letter_verify:` concern is open. Refusal sets `verify.status = "refused"` and stops further offers.
- **Multi-day deploy lag (`waiting_deploy`):** Attempts 1–3 retry every 6 hours within 48 h of merge on `NOT_DEPLOYED:`. If attempt 3 still returns `NOT_DEPLOYED:`, Hub sets `verify.status = "waiting_deploy"` (not terminal) and snapshots Hub's `boot_id` and primary-checkout `HEAD` SHA. On later polls (within 14 days of `merged_at`), when Hub sees a new `boot_id` or `merge_commit_sha` on primary `HEAD`, Hub re-arms `verify.status = "pending"` (at most 2 extra tries total, 1 per observed deploy/restart; expires at 14 d as `unverified_expired`).

#### 2. Tier 1 execution, Cortex kickoff, and collision-free Hub chat registration

- **Adapter:** `orion/prime/intention_sources/letter_verify.py` (`PREFIX="letter_verify:"`, `SOURCE="letter_verify"`, `ROUTE="letter_verify_chat"`, `HORIZON_SEC=86400`, `TIMEOUT_SEC=3600`, `ordered_horizon`). Runs in **Tier 1** `durable.intention` (`admission.priority = "system"`), kicked off **through Cortex**.
- **Hub chat start notice (`juniper_session_id()`, distinct correlation ID):** On order acceptance, Hub resolves Juniper's session via `endogenous_outreach.juniper_session_id()` (`endogenous_outreach.py:4225-4232`, never `retro-guest-*`), saves it as `route_target`, and posts a start notice via `offer_message` -> `record_in_thread` using a **distinct deterministic `correlation_id`** (`str(uuid5(NAMESPACE_URL, f"letter-verify-start:{pr_number}:a{attempt}"))`) and `finding_key`, guarded by `verify.start_notified_attempt == attempt`. Never reuses `order.correlation_id`, so `DELIVERED_SQL` matches only the findings reply.
- **Verify prompt & evidence contract:** Provides PR number/URL, `merge_commit_sha`, letter date, PR summary, and attempt number. Requires live proof. Closing lines:
  - `EVIDENCE: <ref>` immediately above `FIXED_CONFIRMED: <one-line technical summary>`, where `<ref>` is one of `act:<id>`, `experience:<id>`, `corr:<id>`, `dig <args>` or `sql <query>`, OR
  - `NOT_DEPLOYED: <one-line note>`, OR
  - `STILL_BROKEN: <one-line technical summary>`.
- On `FIXED_CONFIRMED`, `orion/harness/fcc_motor.py:877-880` already injects `ORION_CURIOSITY_GRAPH_*` (6 keys verified live in `~/.fcc/.env`), so Orion checks `orion_worldview` for any open `:Prior` tracking the fixed bug and writes the evidence on it, then closes it with `CLOSED_STATUSES` (`status = 'refuted'` or `'retired_unresolvable'`, citing `PR #<number>`; Orion writes this graph in the turn, so Hub cannot gate it), using `'revised'` only if a related hypothesis should stay live.

#### 3. Idempotent findings delivery, evidence gate, and Curiosity handoff

`IntentionDesk._deliver_letter_verify` (`route="letter_verify_chat"`) preserves the two-call `published` -> `already_delivered` contract:

1. **Publish & confirm findings row (`req.correlation_id`):** Call 1 sends the findings reply to `req.route_target` via `offer_message` -> `record_in_thread`. Any `CONTENT_REFUSALS` returns `"failed"` immediately—zero side effects run.
2. **Idempotent verdict & Temporal Self (only once `DELIVERED_SQL` confirms storage, guarded by `verify.settled_attempt == attempt`):**
   - `FIXED_CONFIRMED:` requires an `EVIDENCE:` ref that Hub can resolve: `act:` in `grammar_acts`, `experience:` in `temporal_self_event`, `corr:` in `harness_turn_trace`, `dig` / `sql` equal to a receipt of this turn that ran alone, with output and no error lines (Part 2). An id must also date from after the merge, appear in the command of one of this turn's receipts (so it was looked up), and **not be this chain's own**: no trace row with `workflow = 'intention_carry:<this concern_id>'`, no act of this run or its take-on, no `letter_chore` experience. Anything else -> `unclear`, and no `verified_fixed` / `queue_focus`. A search that ran and found nothing still passes, and the gate cannot tell whether a ref supports the verdict, so the prompt says an empty result is not evidence, and the event stores the ref and its `result_chars` for a reader to check.
   - Hub runs `orion.privacy.personal_terms` (`load_denylist` + `redact_terms`) on the verdict summary and evidence before writing `temporal_self_event` or calling `queue_focus`.
   - `FIXED_CONFIRMED:` -> `verify.status = "verified_fixed"`, writes `temporal_self_event` (`verdict="verified_fixed"`, storing `evidence`, `pr_number`, `pr_url`, `act_id`), `detail = "verified fixed: <summary>"`.
   - `NOT_DEPLOYED:` -> writes `temporal_self_event` (`verdict="not_deployed"`, `attempt`), schedules next attempt (+6 h while `attempt < 3` and `< 48 h` since merge) or enters `waiting_deploy`, `detail = "not deployed (attempt <k>): <note>"`.
   - `STILL_BROKEN:` -> `verify.status = "still_broken"`, writes `temporal_self_event` (`verdict="still_broken"`), `detail = "still broken: <summary>"`.
   - Unclear / missing evidence -> `verify.status = "unclear"`, `detail = "verify ended without live evidence or status marker"`.
   - Dedicated `_close_letter_verify_delivery()` in `prime_loop.py` closes Prime's `make` act: `verified fixed:` / `still broken:` -> `produced=1`, `carried`; `not deployed` / unclear -> `produced=0`, `not_carried`.
3. **Curiosity handoff (ONLY on evidence-backed `FIXED_CONFIRMED`, guarded by `verify.curiosity_notified`):**
   - **Rail 1 (`CuriosityNow`, automatic):** The `temporal_self_event` (`source_kind="letter_chore"`, `verdict="verified_fixed"`, organ `chores`) surfaces automatically in `GET /temporal-self/now?organ=curiosity` at the next curiosity kickoff.
   - **Rail 2 (`queue_focus` in `orion/curiosity/focus.py`):**
     - Add `LETTER_VERIFY_CORRELATION_PREFIX = "letter_verify:"` (`is_letter_verify_focus()`) in `orion/curiosity/focus.py`, updating `format_focus_section`, `focus_story`, and `organ_refusal_blocker` for truthful post-merge framing (never falsely claiming `"In a conversation with Juniper you chose this..."`) and allowing Curiosity's replica to refuse/set it aside cleanly.
     - **Write-time ref existence check:** Before calling `queue_focus`, Hub runs `SELECT 1 FROM grammar_acts WHERE act_id = $1` for `verify_act_id`; if absent, Hub omits `refs` and logs `letter_verify_focus_act_unverified` so Curiosity never receives a dangling `dig act` command.
     - Calls `queue_focus(pool, question=..., why=..., origin="self", chat_correlation_id=f"letter_verify:{pr_number}", keep_pending=True, refs=verified_refs)` (non-fatal on `FocusRefused`; never overwrites Juniper's focus; runtime `personal_terms` scanned).

## Missing questions

Settled by Juniper on 2026-12-20: 7 slots; a Tier 2 letter fix that is off the board, sends no email and opens a ready PR when tests and review pass; a Tier 1 verify turn that reports in Hub chat; Curiosity told on a confirmed fix.

**Waiting on Juniper (issue #5612):**

1. `BLOCK_CAP`: she settled 1200; this spec proposes 1600.
2. Deploy wait: she settled 3 tries within 48 h; this spec adds `waiting_deploy` up to 14 days (capped at 2 extra tries).
3. `prior_weight: 0.7` for `durable.letter_chore`: not discussed on 2026-12-20 (default is `1.0`).

## Proposed schema / API changes

- `orion/prime/state.py`: `MAX_CONCERNS = 7` (`PrimeConcernsViewV1.concerns` `max_length=7`).
- `orion/prime/block.py` + `orion/hub/turn_orchestrator.py`: `BLOCK_CAP = 1600`, `dropped_concerns`, explicit dropped-concern footer, and drop/cut counts on `HarnessRunRequestV1` / `HarnessRunV1`. `orion/prime/consent.py`: block fitted to the frame.
- `orion/prime/reads.py` + `config/attention_win_test.json`: add `MAX_CONCERNS=7`, bump `test_id` to `"2026-12-c"`.
- `services/orion-cortex-orch/docker-compose.yml` + `app/settings.py`: default `CORTEX_DURABLE_ADMISSION_ENABLED` to `true`.
- `orion/schemas/intention.py`: additive `IntentionSource` (`"letter_chore"`, `"letter_verify"`) and `IntentionRoute` (`"letter_chore_pr"`, `"letter_verify_chat"`).
- `orion/schemas/temporal_self.py` + all 8 files: additive `TemporalSourceKind` `"letter_chore"` in `sources.py` (`ADAPTERS`, `EXPERIENCE_ONLY_KINDS`; `"hub"` already in `EXPERIENCE_ONLY_TABLES`), `arcs.py`, `catchup.py`, `now.py` + `test_now.py`, `sky_trail/hops.py`, `temporal_self_sources.py`, `organs.yaml` (organ `chores`), and `clocks.yaml` (`temporal_kind:letter_chore`).
- `config/physiology/families.yaml`: `durable.letter_chore` (`tier: 2`, `priority: background`, `prior_weight: 0.7`, `deferrable_window_s: 86400`, `lanes: [agent, agent-gpu2, agent-deep]`, `placement: one_of`).
- `orion/schemas/reading.py` + `orion/harness/reading_receipts.py`: additive `SourceFetchEvidenceV1.result_chars`.
- `orion/dig/`: read-only `dig day-letter <YYYY-MM-DD> <part>` (`orion_readonly`).
- `orion/curiosity/focus.py`: `LETTER_VERIFY_CORRELATION_PREFIX = "letter_verify:"` (`is_letter_verify_focus`, truthful formatting, `organ_refusal_blocker`).
- Redis `orion:chores:letter:progress`: tracks offer/refuse/taken days, PR URL/merge SHA, `now_shown_id`/`shown_event_ids`, `start_notified_attempt`, `settled_attempt`, `curiosity_notified`, and `waiting_deploy` boot/HEAD snapshot.
- Hub HTTP routes: `GET /api/chores/letter/status` and `POST /api/chores/letter/lived` (validates `day` as a written `letter_date` within 48 h).
- Env key: `PRIME_LETTER_CHORE_ENABLED=true` in `services/orion-mind` (`.env_example`, local `.env`, `settings.py`, `docker-compose.yml`).

### Deploy order

- **PR 1:** `orion-harness-governor`, `orion-hub`, `orion-mind`, then `orion-durable-runs` last, so test `2026-12-c` never starts its clock on a thought from the 3-slot Prime. The first thought of the 7-slot Prime carries `MAX_CONCERNS=7` in its stored reads, so the running reader ends `2026-12-b` at that thought by itself (`changed`); wins whose two hours had not passed are left out, earlier ones stay valid. The two images need not change together. Restart `orion-durable-runs` only once `attention_test_progress` shows `2026-12-b` as `changed`; restarted sooner, that row would say `running` for good (the report recomputes the end from the thoughts).
- **PR 2:** `orion-harness-governor` (`result_chars`), `orion-thought`, `orion-prediction`, `orion-durable-runs`, and **`orion-cortex-orch`** first (`extra="forbid"` on `IntentionCarryBriefV1`), then `orion-hub`, then `orion-mind`.
- **PR 3:** `orion-durable-runs` and **`orion-cortex-orch`** first (if `letter_verify` Literals land in PR 3), then `orion-hub`, then `orion-mind`.

## Files likely to touch

- **PR 1:** `orion/prime/{state,thought,slots,block,reads,consent}.py`, `orion/schemas/harness_finalize.py`, governor `bus_listener.py`, `orion/hub/turn_orchestrator.py`, `services/orion-mind/app/{prime_loop,prime_consent}.py`, `services/orion-durable-runs/app/experience_graph.py`, `config/attention_win_test.json`, `scripts/prime_slot_census.py` (new), two `orion/prime/evals/run_concern_*_replay.py`, Hub and mind READMEs, tests.
- **PR 2:** `orion/dig/`, `orion/schemas/{reading,intention,temporal_self}.py`, `orion/harness/reading_receipts.py`, `orion/chores/{letter_chore,experience}.py`, `orion/prime/intention.py` + `intention_sources/letter_chore.py`, `orion/temporal_self/{sources,now,catchup}.py`, `orion/sky_trail/hops.py`, cortex-orch compose + settings, mind `prime_loop.py` + settings + compose + `.env_example`, Hub `scripts/{intention_order,chore_routes,chore_events,main}.py`, durable-runs `app/{run_acts,run_bids,temporal_self_sources}.py`, `config/{physiology/families,integration/organs,rhythm/clocks}.yaml`, tests.
- **PR 3:** `orion/prime/intention.py` + `intention_sources/letter_verify.py`, `orion/chores/letter_chore.py`, `orion/curiosity/focus.py`, Hub `scripts/{intention_order,chore_routes}.py`, mind `prime_loop.py`, tests.

## Non-goals

- Auto-merging any pull request (Juniper always merges).
- Adding daily-letter fix cards to `GET /api/chores`.
- Changing `orion/working_context/strength.py:37` (`MAX_CONCERNS = 3`, frozen under issue #5155 A9; truncation is logged instead).
- Changing Tier 1 priority for existing board chores or promises (issue #5457 stays separate).
- Auto-opening a second fix PR on `STILL_BROKEN:` (reports to Juniper in Hub chat).
- Forcing Orion to open a PR when nothing is broken, or retrying a Prime refusal.

## Acceptance checks

1. **PR 1:** Prime holds 7 concerns without truncating `PrimeConcernsViewV1`; `SYSTEM_PROMPT` & `CONTEST_PROMPT` state 7; `BLOCK_CAP = 1600` with explicit dropped-concern footer and trace counts, and the consent frame keeps that footer at the longest inputs within `FRAME_CAP`; `experience_graph.py` logs truncation when `len(concerns) > 3`; `prime_thought` notes record `held=`/`waiting=` and `scripts/prime_slot_census.py` compares before vs after; the consent act's note has the block counts; `check_attention_test_reads.py` passes under `test_id: "2026-12-c"` with `known_changes["2026-12-b"]` untouched; historical 3-slot replay evals and Prime tests pass.
2. **PR 2:** `CORTEX_DURABLE_ADMISSION_ENABLED` defaults `true` in compose & settings; disabled admission logs `cortex_durable_admission_disabled` and never records refusal; the parts of `dig day-letter <date> <part>` join back to the whole letter (21,097-character fixture), each within the dig cap; Cortex kickoff runs via `orion:cortex:request` -> `dispatch_durable_run` with `get_run` resend protection + pinned `horizon_at`; `durable.letter_chore` bids Tier 2 (`background`, `prior_weight: 0.7`) behind Tier 1 board chores; `NOTHING_TO_FIX:` fails closed to `unclear` when any letter part was not read whole (tests: missing, wrong part, piped through `head`, two commands in one call, no `result_chars`); a run that never got a GPU ends `never_ran`, never `refused`; runtime `personal_terms` scan runs before every write; distinct act-note prefixes (`pull request ` vs `nothing to fix: ` vs `blocked: `); `now_shown_id` persists across restarts; the new `TemporalSourceKind` test and the existing gates pass.
3. **PR 3:** GitHub `merged_at` transitions fix to `done` and offers `letter_verify:<date>:pr<n>:a1`; start notice posts via `juniper_session_id()` with its own `correlation_id`; findings deliver once into the same session, with no side effects on `CONTENT_REFUSALS`; `NOT_DEPLOYED:` retries, then enters `waiting_deploy`; `FIXED_CONFIRMED:` requires a resolvable `EVIDENCE:` ref (tests: a placeholder, an unknown id, a bare row count, an id older than the merge, an id no receipt names, and the verify turn's own `corr:` or act all give `unclear`), passes the `personal_terms` scan, emits `verified_fixed` (visible in `CuriosityNow`), attaches an `act` ref to `queue_focus` only when the act exists, and never displaces Juniper's focus; `STILL_BROKEN:` closes `produced=1`, reports to Hub chat, and spawns no second PR.

## Recommended next patch

1. Juniper answers issue #5612; the spec takes her values.
2. After Juniper merges PR #5608, build and ship PR 1, PR 2 and PR 3 in order.
