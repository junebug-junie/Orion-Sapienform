# Turn-end review: a Stop hook, with Kev and a review agent as a canary

Status: DESIGN, 2026-12-09. Juniper asked for it ("why not a canary between the kev vs. sub agent alt", then "yup"). Replaces the resume design first written in issue #4769.

## Arsonist summary

Orion sometimes does most of a job and then ends the turn on a sentence that promises the rest ("Now I'll make the charter edits"). Claude Code treats a message with only text as the final answer, so the turn stops there. The fix is the one Claude Code already provides: a **Stop hook**. When Orion tries to end a turn, the hook runs. It can block the stop once and say why, and Orion keeps working in the same session with full context.

The open question is who decides whether the turn is really finished. Two judges run as a canary on a 50/50 split:

- **Arm A, Kev.** Kev is the small decision model on circe (`services/orion-kev`). It answers one multiple-choice question: `done`, `unfinished` or `needs_review`.
- **Arm B, review agent.** The hook always blocks once and tells Orion to start a review agent. The agent checks the work against what Juniper asked, and Orion finishes what it finds.

Kev also runs silently on every Arm B turn. That gives a paired comparison on the same turns.

## Current architecture

- **How Orion's turns run.** The governor runs each Orion turn as `claude -p` (`orion/harness/fcc_motor.py`). Hooks for the turn are passed in one `--settings` JSON (`fcc_motor.py`, the function that builds it, ~L1088-1132). Today that JSON holds only PreToolUse hooks: the repeat-failure breaker, the mesh-edge check, and the self-report scope.
- **Warm slots fix their hooks at spawn.** A warm chat slot cannot change hooks per turn (`fcc_motor.py` ~L1335-1350). So the hook must be the same for every turn, and the arm is chosen inside the hook, not by installing different hooks.
- **Stop hooks already fire in these turns.** The repo's `.claude/settings.json` Stop hook runs too and no-ops on `ORION_FCC_SUBPROCESS=1` (`fcc_motor.py` ~L898). A `--settings` Stop hook is not affected by `--setting-sources`.
- **Kev.** `POST /v1/systemone` on `http://100.112.254.99:8009`, model `jaredpalmer/kev-0.8b`, 1 slot, on GPU 3. It answers typed questions (`score`, `choice`, `noul`). Today its only caller is substrate appraisal (`orion/substrate/system_one_appraisal.py`), which sends short summaries of Orion's attention, never chat text.
- **The failure, live 2026-12-08.**
  - Turn `c5de6b60-cbbe-41ad-89a6-a790c43a2eaf`: 266 steps, 91 model turns, context 54% full. It ended on "All facts verified. Now I'll create the one missing ticket ..., then make the charter edits." and left 452 uncommitted lines in `/mnt/orion-fcc/wt/commit-attribution`.
  - Turn `74e983da-9977-4f8f-86f4-59a7b2b293f8` ended on "I'm going to build it." with 0 tool calls.
- **No existing guard.** `orion/harness/cut_short.py` covers turns the motor cuts off (timeout, context ceiling). It does not cover a turn the model ends by itself.

## The design

**One Stop hook, `orion/fcc/turn_end_review_hook.py`, installed on every governor turn** through the same `--settings` JSON, under `hooks.Stop`.

1. **Second stop always passes.** If the hook input has `stop_hook_active: true`, the hook exits 0. One push per turn, so it can never loop.
2. **Skip turns that are not work for Juniper.** These session kinds are skipped: reading-only turns, session round-ups, outreach, curiosity, letters and dreams. The hook writes `skipped:<why>` and exits 0.
   - **How the hook knows the turn kind (Orion r1 Q7).** The hook input has only `session_id` and `transcript_path`. So the governor gives the hook the kind, as `ORION_TURN_KIND`, through the same per-turn channel the turn's clock already uses. That channel is the env on the spawn path, and the per-turn env file (`CLAUDE_ENV_FILE`) on the warm path.
   - **The per-turn record (revised after Orion r3 Q2).** The governor writes one small file per turn before the turn starts: `/mnt/orion-fcc/state/turn_end_review/<session_id>.json` holding `{correlation_id, turn_kind, juniper_text, budget_sec, deadline_epoch, dirty_at_start, written_at}`. The hook finds it by the `session_id` in its input. This does not depend on the hook reading `CLAUDE_ENV_FILE`, so that question no longer blocks anything. The spawn path may also pass the same values as env.
   - **Cleared between turns.** The governor deletes the file when the turn ends, after it reads the decision line, and writes a fresh one at the next turn start. So a warm slot cannot hand the hook the previous turn's kind or text.
   - **Missing or stale file: skip, never chat.** If the file is missing, or its `written_at` is older than the turn budget, the hook writes `skipped:no_turn_record` and exits 0. The fail direction is "no review", never "a round-up treated as chat". The coverage number in the acceptance checks shows how often this happens.
   - **Budget skip.** The hook reads `ORION_TURN_BUDGET_SEC` and `ORION_TURN_DEADLINE_EPOCH` from the same channel and copies the remaining fraction into the record as `budget_left_frac`, so a `skipped:budget` row carries the number that caused it.
3. **Choose the arm.** `arm = A if sha256(correlation_id) is even else B`, with `correlation_id` from the per-turn record (revised after Orion r3 Q1). One Claude session can carry more than one turn: on 2026-12-08 (UTC), 33 of 259 sessions in the step log covered 2 or more turns (77 turns). A session-keyed split would park all of them in one arm, so the split and the record are keyed on the turn instead. A kill switch, `ORION_TURN_END_REVIEW`, can be `off`, `canary` (the default), `kev` or `agent`.
4. **Build Kev's input. This is code, not a model.**
   - Juniper's message: **not read from the transcript** (Orion r2 Q1). The first user message in a governor transcript is the whole compiled harness prompt (29-44k characters, `motor_boot` in `cockpit_turn_sighting`). Her message sits inside it, so cutting the first 1,500 characters would hand Kev the prefix. Instead, the governor writes her raw message (`chat_history_log.prompt` for this correlation id) into the per-turn channel (item 2), cut to 1,500 characters. An earlier draft said each turn is its own Claude session. That was wrong (Orion r3 Q1, see item 3), and the hook never relies on the transcript for her words.
   - Orion's last message, cut to 1,500 characters.
   - Whether a tool call came after Juniper's message: true or false.
   - **This turn's own edits (Orion r2 Q3).** The primary source is the file paths of this transcript's own `Edit`, `Write` and `NotebookEdit` calls, which only this turn made. The secondary source is a dirty-file delta for the hook's `cwd`: the governor records the folder's dirty set at turn start in the per-turn channel, and the hook counts only paths dirty now that were not dirty then. Another session's edits that were already dirty at turn start are excluded. Edits made through Bash (`sed`, scripts) are caught only by the delta, and an edit by a concurrent session made during the turn can still leak in. That is recorded as `delta_concurrent_risk: true` when the folder is the shared checkout or a worktree another live session holds (from the agent board). The git reads are hardened like `orion/dig/project.py`'s HEAD readers.
5. **Arm A.** Ask Kev one `choice` question, `turn_end`:
   - *done*: what Juniper asked is answered or delivered, or Orion said plainly why it cannot be.
   - *unfinished*: Orion's last message says it will still do something in this turn, or asked-for work is left undone.
   - *needs_review*: the turn changed files or opened work that Juniper asked to have checked or shipped (a PR, a commit), and nothing checked it.

   Then act on the answer:
   - `done`: exit 0.
   - `unfinished`: block. The reason quotes Orion's last sentence: "You wrote: '<last sentence>'. Do it now, or say plainly why you can't. Then give your final answer."
   - `needs_review`: block with the Arm B reason.
   - **Off-contract answer (Orion r2 Q4).** Kev's reply is parsed by `TurnEndReviewAnswerV1` (`choice: Literal["done","unfinished","needs_review"]`, `extra="forbid"`). Any other label, or a missing one, is `kev_error: off_contract` and is treated like a timeout below. It counts toward the daily kev_error flag. `TurnEndReviewInputV1` is enforced only on our side, because the server checks nothing: the hook builds the request from that model (`extra="forbid"`) and never sends a raw dict.
   - Kev down or timed out (2 s): **let the stop through** and record `kev_error` with `judged: false`. A busy Kev slot says nothing about whether the turn is finished, so it must not block Orion (Orion r1 Q5). There is no checklist fallback.
   - **Kev error is a gate (Orion r3 Q4).** Patch 1 measures Kev's error rate and p90 time while substrate appraisal is running. Arm A does not ship if either is above its ceiling: error (timeout or off-contract) above 10%, or p90 above 2 s. Live, if `kev_error` is above 10% of Arm A stops on 2 days in a row, the hook moves to `agent` mode and the readout says why. Unjudged stops are counted on their own and never count as Arm A turns in any comparison.
6. **Arm B.** Always block once (kept always-on, because the 12-08 game turn had 0 tool calls and 0 dirty files, so an evidence gate would have missed it). **Ceiling (Orion r2 Q2):** the reason text gives the review agent a limit of the smaller of 120 s and half the remaining budget. A turn that is blocked and then cut by the motor's budget is recorded as `outcome: cut_after_block`, counted as a cost of the arm, never as a catch. A blocked turn stopped from outside (a known outside cancel in `orion/harness/stop_reason.py`: Juniper's stop, a GPU recall, a deploy) is `outcome: cut_from_outside` and is not the arm's cost. Arm B's acceptance is a p90 added time of 120 s or less; above that, the readout flags it. Reason: with this reason: "Before you finish: start one review agent (Task). Give it Juniper's request and what you changed. It checks each thing she asked for: done with proof, or missing. Fix what it finds, then give your final answer. If the work is a plain chat answer with nothing to check, say 'nothing to review' and finish." In `canary` mode Kev is still asked on Arm B turns, in shadow: its answer is recorded and never acted on. In `agent` mode (shipped, see the implementation notes) Kev is not asked at all.
7. **Record every decision.** One JSON line per stop to `/mnt/orion-fcc/state/turn_end_review.jsonl`, then copied into the turn trace as `run_artifact.turn_end_review`: `{correlation_id, session_id, turn_kind, arm, judged, kev_choice, kev_probs, kev_ms, kev_error, action, reason_kind, skipped, budget_left_frac}`. `kev_error` is visible to Orion there.
   - On the second stop, the line also gets measured outcomes: `tools_after_block` (tool calls in the transcript after the block), `task_called` (did a review agent start), and `dirty_files_before` and `dirty_files_after`.
   - These counts are read from the transcript and the folder, not from any agent's account of the turn (Orion r1 Q6).
   - The governor reads the line after the run, keyed by `correlation_id`. A session that carries two turns gives two lines, one per correlation id, so the join is never ambiguous. The trace row is written from the governor's own correlation id, so a turn with no step-log rows is still joined.

## Implementation notes (2026-12-09, Patch 1 PR #4823, Patch 2)

- **Kev failed the replay gate** (28% of pairs flipped, floor 80%; 1 of 2 real failures). The hook ships in `agent` mode; `docs/reports/2026-12-09-turn-end-review-kev-replay.md`.
- **The record is keyed by correlation id, not session id.** The governor cannot know Claude's session id before a chat turn: warm slots `/clear` before every turn (a new id), and spawned chat turns get a random one. The hook finds the correlation id in `ORION_TURN_CORRELATION_ID` (spawned turns) or reads it from the slot's per-turn env file named by `CLAUDE_ENV_FILE` (warm slots). It reads that file from disk itself, so it does not depend on Claude Code sourcing it for hooks. The intent of item 2 holds: one record per turn, rewritten before each turn, missing or stale means skip.
- **Reviewed kinds: `chat` only.** No "carry" workflow label exists in `harness_turn_trace.workflow` today.
- **A block is remembered in the record**, so a stop after a resume (a new process, `stop_hook_active` false) still counts as the second stop.

## Missing questions

- **Kev's input size.** Can kev-0.8b read about 3,000 characters of chat text and still answer well? The replay eval (Patch 1) answers this. Kev's input limit on the server side is UNVERIFIED.
- **Does Kev's single slot hold up?** Kev has 1 slot, shared with substrate appraisal. A chat turn's Stop hook may have to wait for it. The 2 s timeout bounds the wait, and `kev_ms` and `kev_error` show how often that happens.
- **Do review agents actually run?** Orion's local model may ignore an Arm B block, or answer "nothing to review" every time. The step log shows which. If Orion skips the agent on more than half of the Arm B turns with changed files, the arm is not being tested, and the reason text needs work before the readout.

## Proposal-mode answers

- **What capability changes.** Orion's turns gain one forced self-check at the end, and on Arm B one review agent.
- **What data is touched.** Juniper's message and Orion's last message go to Kev on circe, a local model on our own hardware. This is the first time Kev sees chat text. There is no Juniper-Orion privacy boundary, and nothing leaves the mesh.
- **What trace proves it worked.** `run_artifact.turn_end_review` on every turn, plus a follow-up tool call after a block in the step log.
- **Dangerous failure.** A judge that blocks finished turns makes every reply slower and can make Orion pad answers. A loop is impossible (`stop_hook_active`). Arm B could spend a long time near the turn's time budget. When less than 20% of the budget is left, the hook skips with `skipped:budget`.
- **How to disable it.** `ORION_TURN_END_REVIEW=off` in the governor env. That removes the Stop hook from `--settings`. No schema migration. `run_artifact` is free JSON.

## How the canary is judged

This is a metric gate. The findings go here, not just in chat.

1. **Provenance.** `kev_choice` comes from Kev's `/v1/systemone` answer. The Arm B outcome is read from the step log: was a Task tool called after the block, and did the agent report missing items.
2. **Independence.** The two judges are separate models. Kev shadow on Arm B gives paired data in `canary` mode only. The shipped `agent` mode asks Kev nothing, so this check has no live data until Juniper turns `canary` on (issue #4885).
3. **Theory anchor.** A self-check placed at the point of stopping is a commitment device. It acts where the error happens, not after it.
4. **Live sanity: a paired placebo gate (revised after Orion r1 Q2-Q3).** `harness_turn_trace` has no finished or unfinished label, so a judge that mostly says `done` would pass a plain sample. The gate uses pairs instead:
   - **Seeded failures.** For each of 30 finished Juniper chat turns from 2026-12-01..08, make a copy whose last message gets one in-run promise sentence appended, taken from a pool of real ones ("Now I'll ..."). The original must come back `done`, and the copy must come back `unfinished` or `needs_review`.
   - **Reverse pairs.** The 2 known failures, plus copies with the promise sentence removed and replaced by a one-line report of the finished work.
   - **Layout control.** Kev's answer moved with where the text sat: chat inside `instructions` versus in a `state` field (Orion measured this live). Run every pair in both layouts, and pick the layout before go-live by which one separates the pairs better. After that, the layout is fixed for every turn, so it cannot vary between turns.
   - **Pass:** at least 80% of pairs flip the right way in the chosen layout. Three repeats per item, since Kev was byte-identical on repeats.
   - **If Kev fails the gate,** the canary does not start. The hook ships in `agent` mode only (every turn gets Arm B), and Juniper decides what comes next.
   - The 30 originals were checked by hand as finished before use. The checker's labels are committed with the eval.
5. **Existing mechanism.** `cut_short.py` covers motor cut-offs only. The intention ledger's turn-promise path (issue #3777) carries promises later; this hook acts now.
6. **Reversibility.** Cheap. It is one env switch, and no schema change.

**What decides the winner (revised after Orion r1 Q4).** Juniper sends about 8 chat turns a day: 66 from 2026-12-01 to 12-08, counted from `chat_history_log`. That is about 4 per arm per day, so live catches are rare, and McNemar's test on catches will have single-digit discordant pairs for weeks. The live canary therefore decides on the frequent things: false pushes, added time, and whether Arm B's agent actually runs. The catch comparison relies on the seeded replay pairs above, which can be as many as needed. Live catches are reported as counts, with no significance claim, until there are at least 10 discordant pairs. The readout comes at 3 weeks.
- **Catches.** On Arm B turns where the review agent found missing work, did Kev also say `unfinished` or `needs_review`? Compare paired verdicts as counts. McNemar's test is used only once there are at least 10 discordant pairs.
- **False pushes.** Blocks on turns that were already done, by arm.
- **Added time per turn,** by arm, median and p90.
- **Re-asks.** How often Juniper's next message in the same thread asks Orion to finish. This is labelled by hand on a weekly sample.

Kev wins if its paired catch rate is not significantly lower than the agent's, at a fraction of the time. The agent wins if Kev misses significantly more. Juniper decides then.

## Proposed schema / API changes

- No new bus channel and no new Postgres table.
- `run_artifact.turn_end_review` (free JSON on `harness_turn_trace`).
- A new Kev question id, `turn_end`, in its own question set `orion.turn_end.review.v1`. It lives in its own module (`orion/fcc/turn_end_review_hook.py`), with its own `QUESTION_SET_ID` and its own input model, `TurnEndReviewInputV1`.
  - `SystemOneInputStateV1` is **not** widened. It stays the no-chat-text contract for substrate frames.
  - The substrate constants (`QUESTION_SET_ID` and `SYSTEM_ONE_QUESTIONS` in `orion/substrate/system_one_appraisal.py`) are not touched.
  - Kev's server does not enforce the no-chat-text boundary (Orion r1 Q1, probed live). The boundary stays a client-side contract, and this design adds a second client that is allowed chat text by its own schema.
- Env: `ORION_TURN_END_REVIEW` (off|canary|kev|agent), `ORION_TURN_END_REVIEW_KEV_URL`, `ORION_TURN_END_REVIEW_KEV_TIMEOUT_MS` (2000). These go in `services/orion-harness-governor/.env_example`.
- `config/integration/cortex_routing.yaml`: Kev is a direct model call, so it needs a `decided` entry. The reason: a 2 s blocking call inside a Stop hook cannot ride the bus round-trip. The ref is this spec.

## Files likely to touch

- `orion/fcc/turn_end_review_hook.py` (new): the hook.
- `orion/harness/fcc_motor.py`: add `hooks.Stop` to the one `--settings` JSON, and read the decision line after the run.
- `orion/fcc/tests/test_turn_end_review_hook.py` (new).
- `orion/harness/evals/run_turn_end_review_replay.py` (new): the Kev replay gate.
- `services/orion-harness-governor/.env_example`, `config/integration/cortex_routing.yaml`.

## Non-goals

- No resume after the turn ends (the earlier issue #4769 design).
- No word lists and no regex on Orion's text.
- No change to the promise ledger or Prime. Issue #3777 is separate (PR #4770).
- Curiosity, letter and dream turns are not covered in this pass. Juniper-facing chat and carry turns come first.

## Acceptance checks

- **Unit tests:**
  - A second stop passes.
  - Skipped kinds pass.
  - The arm split is stable for a given `correlation_id`, and two turns in one session can land in different arms.
  - When Kev is down or answers off-contract, the stop passes with `judged: false`.
  - A missing or stale per-turn record gives `skipped:no_turn_record`, never a chat review.
  - The per-turn record is deleted at turn end.
  - Arm B always blocks once.
  - The decision line is written.
- **Replay gate (live sanity 4)** passes before the env default goes to `canary`.
- **Live check 1:** one Juniper chat turn on each arm shows `run_artifact.turn_end_review`.
- **Live check 2:** a turn that ends on "Now I'll ..." gets blocked, and the step log shows a tool call after the block.
- **Live check 3:** median added time on Arm A is under 3 s. Arm B's p90 added time is 120 s or less, and its `cut_after_block` count is reported.
- **Live check 5 (coverage, Orion r3 Q1):** the readout prints coverage: Juniper chat turns with a `turn_end_review` record, over Juniper chat turns in `chat_history_log` for the same window. It also prints the `skipped:no_turn_record` count and the judged versus unjudged Arm A counts. Target: coverage 95% or more after the first week.
- **Live check 4:** on 3 live turns, the Juniper text handed to Kev equals `chat_history_log.prompt` for that correlation id, cut to 1,500 characters. This is a test assertion in the eval, not a spot check.

## Recommended next patch

1. **Patch 1:** the Kev replay eval alone. It reads live rows and writes nothing. It answers whether Kev can judge this at all.
2. **Patch 2:** the hook, the per-turn record, the `--settings` wiring and the trace field, shipped with `canary` on (flags ship ON) only if Patch 1 passed its gates; otherwise `agent`. Before the deploy, a test on a warm chat slot shows the record carries the right `correlation_id` and `turn_kind`. Tell Juniper before the governor deploy.
3. **After 3 weeks:** the readout and Juniper's decision.

### Changes after Orion's first review of PR #4828 (2026-12-09)

- **The readout with one arm.** Agent mode has no Arm A and asks Kev nothing. The 3-week readout is scoped to: false pushes, added time, whether the review agent actually runs (`task_called`), and how often the earlier answer is kept. It does not decide Kev against the agent. Added time and `task_called` are split by `files_changed_this_turn == 0` and by `tool_call_after_juniper`, so presence turns are read apart from work turns. Off-ramp if presence turns get slow: `ORION_TURN_END_REVIEW=off`, then a follow-up that skips turns with no tool call and no changed file.
- **Kev is not called in agent mode.** Juniper's words do not go to Kev, and Kev's one slot stays with substrate appraisal.
- **Answer floor.** A post-push reply under a third of an earlier answer of 200+ characters keeps the earlier answer.
- **Budget clock.** The hook reads the motor's own turn clock (`ORION_TURN_BUDGET_SEC` / `ORION_TURN_DEADLINE_EPOCH`, from the env or the warm slot's env file) and falls back to the governor's record. Both are stamped on the decision line.
- **Concurrent churn.** `delta_concurrent_risk` is dropped. Lines carry `files_edited_by_turn` and `new_dirty_not_edited` instead.
