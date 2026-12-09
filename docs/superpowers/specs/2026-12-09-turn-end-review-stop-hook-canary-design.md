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
2. **Skip turns that are not work for Juniper.** These session kinds are skipped: reading-only turns, session round-ups, and outreach. The hook writes `skipped:<why>` and exits 0.
3. **Choose the arm.** `arm = A if sha256(session_id) is even else B`. `session_id` is in the hook input, and the step log already joins it to the turn's correlation id. A kill switch, `ORION_TURN_END_REVIEW`, can be `off`, `canary` (the default), `kev` or `agent`.
4. **Build Kev's input. This is code, not a model.**
   - Juniper's message: the first user message in `transcript_path`, cut to 1,500 characters.
   - Orion's last message, cut to 1,500 characters.
   - Whether a tool call came after Juniper's message: true or false.
   - `git status --porcelain` of the turn's working folder, counted, not listed. The read is hardened like `orion/dig/project.py`'s HEAD readers.
5. **Arm A.** Ask Kev one `choice` question, `turn_end`:
   - *done*: what Juniper asked is answered or delivered, or Orion said plainly why it cannot be.
   - *unfinished*: Orion's last message says it will still do something in this turn, or asked-for work is left undone.
   - *needs_review*: the turn changed files or opened work that Juniper asked to have checked or shipped (a PR, a commit), and nothing checked it.

   Then act on the answer:
   - `done`: exit 0.
   - `unfinished`: block. The reason quotes Orion's last sentence: "You wrote: '<last sentence>'. Do it now, or say plainly why you can't. Then give your final answer."
   - `needs_review`: block with the Arm B reason.
   - Kev down or timed out (2 s): block with the plain checklist. Fail-open would be today's bug.
6. **Arm B.** Always block once, with this reason: "Before you finish: start one review agent (Task). Give it Juniper's request and what you changed. It checks each thing she asked for: done with proof, or missing. Fix what it finds, then give your final answer. If the work is a plain chat answer with nothing to check, say 'nothing to review' and finish." Kev is still asked, in shadow. Its answer is recorded and never acted on.
7. **Record every decision.** One JSON line per stop to `/mnt/orion-fcc/state/turn_end_review.jsonl`, then copied into the turn trace as `run_artifact.turn_end_review`: `{arm, kev_choice, kev_ms, kev_error, action, reason_kind, skipped}`. The governor reads the line after the run, keyed by `session_id`.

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
2. **Independence.** The two judges are separate models. Kev shadow on Arm B gives paired data.
3. **Theory anchor.** A self-check placed at the point of stopping is a commitment device. It acts where the error happens, not after it.
4. **Live sanity.** Run Kev on a replay set before go-live. The set has the 2 known failures plus 40 finished turns from 2026-12-01..08 (sampled by `harness_turn_trace`, chat workflow). Kev must say `unfinished` or `needs_review` on both failures and `done` on at least 80% of the finished turns. If Kev cannot clear this, Arm A runs the plain checklist without Kev until a better judge exists, and the canary still runs.
5. **Existing mechanism.** `cut_short.py` covers motor cut-offs only. The intention ledger's turn-promise path (issue #3777) carries promises later; this hook acts now.
6. **Reversibility.** Cheap. It is one env switch, and no schema change.

**What decides the winner, after 2 weeks or 200 judged turns, whichever is later:**
- **Catches.** On Arm B turns where the review agent found missing work, did Kev also say `unfinished` or `needs_review`? Compare paired verdicts with McNemar's test.
- **False pushes.** Blocks on turns that were already done, by arm.
- **Added time per turn,** by arm, median and p90.
- **Re-asks.** How often Juniper's next message in the same thread asks Orion to finish. This is labelled by hand on a weekly sample.

Kev wins if its paired catch rate is not significantly lower than the agent's, at a fraction of the time. The agent wins if Kev misses significantly more. Juniper decides then.

## Proposed schema / API changes

- No new bus channel and no new Postgres table.
- `run_artifact.turn_end_review` (free JSON on `harness_turn_trace`).
- A new Kev question id, `turn_end`, in its own question set `orion.turn_end.review.v1`. It is not added to the substrate set.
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
  - The arm split is stable for a given `session_id`.
  - When Kev is down, the hook blocks with the checklist.
  - Arm B always blocks once.
  - The decision line is written.
- **Replay gate (live sanity 4)** passes before the env default goes to `canary`.
- **Live check 1:** one Juniper chat turn on each arm shows `run_artifact.turn_end_review`.
- **Live check 2:** a turn that ends on "Now I'll ..." gets blocked, and the step log shows a tool call after the block.
- **Live check 3:** median added time on Arm A is under 3 s.

## Recommended next patch

1. **Patch 1:** the Kev replay eval alone. It reads live rows and writes nothing. It answers whether Kev can judge this at all.
2. **Patch 2:** the hook, the `--settings` wiring and the trace field, shipped with `canary` on (flags ship ON). Tell Juniper before the governor deploy.
3. **After 2 weeks:** the readout and Juniper's decision.
