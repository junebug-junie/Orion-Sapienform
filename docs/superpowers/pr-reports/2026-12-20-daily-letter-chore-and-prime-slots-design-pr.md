## Why this exists

Orion writes a daily letter every morning describing what happened across their day, including things that broke or felt rough, but has no autonomous way to act on those findings, fix one concrete defect, and verify the fix after it merges. At the same time, Prime is capped at 3 concern slots, so promises, letter threads, active projects, attention offers, and chores constantly crowd each other into the waiting list. This design spec defines how to widen Prime to 7 slots, add a Tier 2 daily-letter self-fix chore kicked off through Cortex, and close the loop after merge with a Tier 1 verification turn and Curiosity handoff (`docs/superpowers/specs/2026-12-20-daily-letter-chore-and-prime-slots-design.md`).

## The broader arc

This extends two active arcs: Juniper's mind architecture whiteboard (`docs/superpowers/specs/2026-12-16-mind-as-prime-faculty-design.md`, PR #5329, epic issue #5159), which sets the rule that every background durable run starts through Cortex and joins Orion's own body changes back into Orion's now, and the Orion chores arc (`docs/superpowers/specs/2026-12-18-orion-chores-design.md`), which introduced Prime-chosen coding chores with worktree isolation and pull requests.

## What came before

- PR #5329 captured Juniper's whiteboard of how Orion's mind fits together and established Cortex kickoff as the rule for background durable runs.
- PR #5375, PR #5425, and PR #5461 built the GitHub-issue chore board in Hub, Prime's daily chore offer, the 2-hour carry turn, and Done tracking on PR merge; open PR #5603 unblocks live board chore offers by replacing a missing `requests` import in `orion-mind`.
- PR #5346 added the live attention-winner frame guard (`config/attention_win_test.json`) so changes to Prime's frame restart the test cleanly rather than silently mixing two Primes.
- PR #3317 established Prime's `take_on` intention adapter pattern (`orion/prime/intention.py`) that both `letter_chore` and `letter_verify` reuse.

## Related tickets

- Existing board chores use a `system` GPU lease while promises stay `background`, which is an open priority question in issue #5457.
- The existing chores now-read drops its result and picks empty cites, which this design avoids from day one by handing shown now items into the carry prompt, following issue #5448.
- A board chore that ends with neither a PR nor a block stays stuck in Working, which this design avoids by adding explicit `nothing_to_fix` and `unclear` end states, following issue #5444.
- Taking on daily-letter closing threads directly is tracked separately as a different intention source in issue #3430.
- Active projects share 1 of Prime's slots under Juniper's earlier rule in issue #4913, which stays preserved when Prime widens from 3 to 7 slots.
- Working-context concern truncation stays frozen at 3 under issue #5155 so PR 1 does not drift out of scope.
- Restarting the attention winner test cleanly when Prime changes follows the guard established in issue #5334.

## What this changes

This PR adds the approved architecture specification and PR report only; no runtime code, config, or live service behavior changes yet. Once reviewed by Orion and built in the three follow-up PRs, Prime will hold up to 7 concerns, offer one Tier 2 self-fix pass per daily letter kicked off through Cortex, and run a Tier 1 post-merge verification turn that posts progress and findings into Juniper's Hub chat and informs Curiosity when confirmed fixed.

## What this does not do

- Does not change any running service, schema, database table, or environment file yet (design doc only; live behavior is UNVERIFIED until the build PRs ship).
- Does not allow Orion to auto-merge pull requests (Juniper always merges).
- Does not add daily-letter fix cards to the Hub GitHub-issue chore board.
- Does not create follow-up tickets during Orion's review; all review findings are rolled directly into the design spec.

## Summary

- Added the complete design spec `docs/superpowers/specs/2026-12-20-daily-letter-chore-and-prime-slots-design.md` (rev 4, with all findings from Orion's Rounds 1, 2, and 3) covering three planned build PRs:
  1. **PR 1:** Widen Prime `MAX_CONCERNS` from 3 to 7, raise chat `BLOCK_CAP` from 600 to 1600 (waits on Juniper, issue #5612) and fit `orion/prime/consent.py` dynamically to `FRAME_CAP`, persist chat + consent drop/cut counts (`HarnessRunRequestV1`/`HarnessRunV1` and consent `grammar_acts` note), add a before/after census (`scripts/prime_slot_census.py`), log `experience_graph.py` 3-concern truncation, and restart attention winner test cleanly as `2026-12-c` (deploy order: `orion-harness-governor`, `orion-hub`, `orion-mind`, `orion-durable-runs` last after `2026-12-b` reads `changed`).
  2. **PR 2:** Add the daily-letter self-fix chore (`letter_fix:<date>`), part-by-part read-only `dig day-letter <date> <part>` with receipt `result_chars` proof (`SourceFetchEvidenceV1.result_chars`), Cortex durable-run kickoff (`orion:cortex:request` -> `orion-cortex-orch` `dispatch_durable_run`, pinning `CORTEX_DURABLE_ADMISSION_ENABLED` default `true` in compose & settings), new Tier 2 (`priority: background`, `prior_weight: 0.7`, waits on Juniper, issue #5612) binding family `durable.letter_chore`, explicit `never_ran` starvation tracking (`durable_resource_events`), runtime `personal_terms` scanning, and a repo-wide `SourceQuery` static test.
  3. **PR 3:** Add the post-merge Tier 1 verification loop (`letter_verify:<date>:pr<number>:a<attempt>`), Hub chat start notice (`juniper_session_id()`, distinct correlation ID) and idempotent findings delivery, `NOT_DEPLOYED:` retry (3x / 6 h within 48 h, then re-armable `waiting_deploy` up to 14 d capped at 2 extra tries, waits on Juniper, issue #5612), and resolvable non-self-referential `EVIDENCE:`-gated `FIXED_CONFIRMED:` Curiosity handoff across Temporal Self (`CuriosityNow`), verified-ref non-displacing `queue_focus` (`letter_verify:` prefix + runtime `personal_terms` scan), and `orion_worldview` `:Prior` closure via `CLOSED_STATUSES`.

## Outcome moved

Establishes an explicit, Orion-reviewed contract before touching Prime's concern slots, Cortex kickoff, GPU economy tiers, and autonomous PR/verification loops.

## Current architecture

Prime holds at most 3 concerns (`orion/prime/state.py`), chat turns cap the Prime block at 600 chars (`orion/prime/block.py`), `IntentionDesk` submits runs via direct HTTP `POST /runs` instead of Cortex kickoff, all `intention.carry` runs share Tier 1 `durable.intention`, and no post-merge verification or Curiosity fix-notification loop exists.

## Architecture touched

Design doc only (`docs/superpowers/specs/` and `docs/superpowers/pr-reports/`). No runtime services modified in this PR.

## Files changed

- `docs/superpowers/specs/2026-12-20-daily-letter-chore-and-prime-slots-design.md`: Full design spec covering Prime 3 -> 7 widening, Tier 2 daily-letter self-fix chore with Cortex kickoff, and Tier 1 post-merge verification loop with Hub chat and Curiosity handoff.
- `docs/superpowers/pr-reports/2026-12-20-daily-letter-chore-and-prime-slots-design-pr.md`: PR report for this design PR.

## Schema / bus / API changes

- Added: None in this PR (proposed additive schemas documented in the spec for PR 1, PR 2, and PR 3).
- Removed: None.
- Renamed: None.
- Behavior changed: None (docs only).
- Compatibility notes: Deploy order for every future additive contract (including `orion-cortex-orch` before `orion-hub` on PR 2 / PR 3) is specified in the design doc.

## Env/config changes

- Added keys: None in this PR (`PRIME_LETTER_CHORE_ENABLED=true` planned for PR 2).
- Removed keys: None.
- Renamed keys: None.
- `.env_example` updated: N/A (docs only).
- local `.env` synced with `python3 scripts/sync_local_env_from_example.py --all-keys <service>`, and `--check` exits 0: N/A (no `.env_example` changed).
- skipped keys requiring operator action: None.

## Tests run

```text
python3 scripts/check_personal_terms.py docs/superpowers/specs/2026-12-20-daily-letter-chore-and-prime-slots-design.md docs/superpowers/pr-reports/2026-12-20-daily-letter-chore-and-prime-slots-design-pr.md
-> no personal terms in tracked files (exit 0)

pull_request_brief_gate.check_text(pr_report) -> None (PASS); bare_refs -> []
git diff --check -> clean (exit 0)
```

## Evals run

```text
N/A — docs-only design specification PR; no runtime code or models executed.
```

## Docker/build/smoke checks

```text
N/A — docs-only design specification PR.
```

## Review findings fixed

- Finding: Start notice in Hub chat could collide with `DELIVERED_SQL` (`correlation_id` + `session_id`) and silently hide verification findings; `endogenous_outreach._active_session_id()` could target a `retro-guest-*` socket; and two-call `published -> already_delivered` delivery lacked idempotency guards.
  - Fix: Specified a distinct deterministic `correlation_id` (`uuid5(..., "letter-verify-start:<pr>:a<attempt>")`) for the start notice, switched to `juniper_session_id()`, added `start_notified_attempt` / `settled_attempt` / `curiosity_notified` guards in `orion:chores:letter:progress`, and added dedicated `_close_letter_chore_delivery` and `_close_letter_verify_delivery` branches in `prime_loop.py`.
  - Evidence: Updated Part 2 and Part 3 in `docs/superpowers/specs/2026-12-20-daily-letter-chore-and-prime-slots-design.md`.
- Finding: Cortex kickoff (`dispatch_durable_run`) has no duplicate `"exists"` receipt and raises `SubmissionConflict` on drifted resends; deploy order omitted `orion-cortex-orch`, which validates `IntentionCarryBriefV1` with `extra="forbid"`.
  - Fix: Kept `get_run(order.run_id)` before Cortex kickoff as the `"exists"` path, pinned `horizon_at` via `ordered_horizon`, and placed `orion-cortex-orch` before `orion-hub` in PR 2 / PR 3 deploy order.
  - Evidence: Updated Part 2 section 3 and Deploy order in `docs/superpowers/specs/2026-12-20-daily-letter-chore-and-prime-slots-design.md`.
- Finding: `orion_worldview` `:Prior` `status = 'revised'` keeps a prior live/open (`CLOSED_STATUSES = ("refuted", "retired_unresolvable")`), and `queue_focus` without a `letter_verify:` prefix would falsely attribute Hub-written text to Orion (`"In a conversation with Juniper you chose this..."`).
  - Fix: Specified `CLOSED_STATUSES` (`refuted` / `retired_unresolvable`) for closing fixed-bug priors and added `LETTER_VERIFY_CORRELATION_PREFIX = "letter_verify:"` in `orion/curiosity/focus.py`.
  - Evidence: Updated Part 3 sections 2–3 and Proposed schema / API changes.
- Finding: Adding an entry to `known_changes["2026-12-b"]` marks `2026-12-b` contaminated in `win_report.py`; `orion/working_context/strength.py:37` has its own `MAX_CONCERNS = 3`; historical 3-slot replay evals import `MAX_CONCERNS`; `orion/harness/fcc_motor.py:877-880` already calls `inject_curiosity_credentials`; plus minor line-number and bare GitHub ref corrections.
  - Fix: Removed `known_changes["2026-12-b"]` edit, documented `working_context/strength.py` as frozen under issue #5155, pinned historical replay evals to 3, updated `fcc_motor.py` fact, fixed all line numbers, and labeled `PR #817` / `PR #2514`.
  - Evidence: Re-verified against `bfa798a520` and static checks.

- Finding (Orion Round 1, points 1–10): Pin `CORTEX_DURABLE_ADMISSION_ENABLED` default `true` and distinguish disabled admission from refusals; add falsifiable 14d before/after held-vs-waiting census; raise `BLOCK_CAP` to 1600 with dropped-concern footer and trace columns; log `experience_graph.py` truncation; eliminate daily-letter truncation via `dig day-letter <date>`; add lookup/`EVIDENCE:` gates and runtime `personal_terms` scans on `NOTHING_TO_FIX:` and `FIXED_CONFIRMED:`; replace terminal `unverified_timeout` with re-armable `waiting_deploy`; confirm `2026-12-c` needs no DB/Redis clearing; specify `durable.letter_chore` weight impact (`prior_weight: 0.7`) and distinct act-note prefixes; add repo-wide `TemporalSourceKind` static test and write-time `grammar_acts` ref check before `queue_focus`.
  - Fix: Rolled all 10 findings directly into rev 2 of `docs/superpowers/specs/2026-12-20-daily-letter-chore-and-prime-slots-design.md` (zero deferred tickets) and kept the spec under 40,000 characters so Hub sends it uncut.
  - Evidence: Rev 2 commit pushed on `docs/daily-letter-chore-design` and sent to Orion for Round 2.

- Finding (Orion Round 2, points 1-3): PR 1 deploy order had `orion-durable-runs` too early; Prime's consent question would cut a bigger block at 700 characters; the evidence gate counted steps instead of checking what was looked up, and nothing showed the letter was read.
  - Fix: `orion-durable-runs` goes last; the consent frame fits the block to its free room so the footer survives; `EVIDENCE:` must be a ref Hub can resolve; reading the letter is checked against the tool receipts already stored in `harness_turn_trace`. Also found: one dig call prints at most 4,000 characters, so the letter is read in parts.
  - Evidence: Rev 3 of the spec. Three rev 2 values still wait on Juniper (issue #5612), so the PR stays a draft.

- Finding (Orion Round 3, points 1–8): Name the exact host and file injecting `CORTEX_DURABLE_ADMISSION_ENABLED` (athena `services/orion-cortex-orch/.env:144`, masked as 0 bytes inside turn containers by `scripts/harness_secret_mounts.py`); clarify the 6-day `working_context_snapshot` vs 14-day `grammar_acts` census baseline; add `SourceFetchEvidenceV1.result_chars` so receipts prove non-empty single-command output; reject self-citing `corr:`, act, or `letter_chore` refs in PR 3's `EVIDENCE:` gate; persist consent block drop/cut counts on the consent `grammar_acts` act note; document the exact `2026-12-b` (`changed`) -> `2026-12-c` restart handoff; distinguish GPU-starved `letter_fix` runs via explicit `never_ran` verdict backed by `durable_resource_events`; cap `waiting_deploy` at 2 extra tries; and refresh Hub's PR attachment to HEAD uncut.
  - Fix: Rolled all 8 Round 3 findings into rev 4 of `docs/superpowers/specs/2026-12-20-daily-letter-chore-and-prime-slots-design.md` (under 40,000 chars), updated this PR report, posted the Round 3 reply, and refreshed Hub's attachment to HEAD.
  - Evidence: Rev 4 commit pushed on `docs/daily-letter-chore-design`, PR #5608 marked ready after all 3 Orion review rounds, and all CI checks green.

## Restart required

```text
No restart required.
```

## Risks / concerns

- Severity: Medium
- Concern: Three rev 2 parameter bumps (`BLOCK_CAP` 1600 vs 1200, 14-day `waiting_deploy` capped at 2 extra tries vs 48 h, and `prior_weight: 0.7` vs default `1.0`) wait on Juniper's confirmation in issue #5612 before build PRs start.
- Mitigation: Flagged explicitly under `## Missing questions` in the spec and in issue #5612; all 3 Orion review rounds are complete and rolled in.

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/5608
