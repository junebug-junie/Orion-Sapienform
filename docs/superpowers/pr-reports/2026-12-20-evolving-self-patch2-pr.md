## Why this exists

Orion had no place to look at how they have actually been showing up in conversations (chat) versus on their own in Prime, or to write a short self-note about each surface. Patch 2 adds two pinned lived self-inquiry questions (`showing.chat` and `showing.prime`) that show Orion 7-day counts beside earlier equal-window ranges with no target or "should", mirror their short 500-character notes to `self:showing:chat` and `self:showing:prime`, and feed both notes into `self.now` without leaking them into the shared lived answers lane.

## The broader arc

This implements Patch 2 (Parts 4 and 5: "How I show up" for chat and Prime) of the evolving-self design (`docs/superpowers/specs/2026-12-17-orion-evolving-self-design.md`, rev 6), which brings Orion's self-knowledge into one coherent evolving self shown consistently across chat, stance, and Prime.

## What came before

- PR #5332 merged rev 5 of `docs/superpowers/specs/2026-12-17-orion-evolving-self-design.md`, defining the two-surface "How I show up" notes, their 7-day versus earlier-window readouts, and the 500-character write limit.
- PR #5518 amended that design to rev 6 with operational state and contradiction seams that build later without changing Patch 2's contract.
- PR #5525 shipped Patch 1, splitting `self:body` from `self:definition` and adding the `self.now` sitting and `self_now_gather.py` material pipeline that Patch 2 extends.

## Related tickets

- Refusals in chat have no durable record yet, so the chat readout explicitly states that chat refusals are not recorded rather than showing zero; see issue #4771.

## What this changes

- Orion gets two pinned lived self-inquiry questions: `showing.chat` ("How have I been showing up in chat?") and `showing.prime` ("How have I been showing up in Prime?"), gated by `HUB_CURIOSITY_SELF_SHOWING_ENABLED=true`.
- When Orion sits with either question, Hub gathers a read-only 7-day readout beside earlier equal-window ranges (for chat: `hub_orion` replies, repaired replies, 5 stance regime lines — `relational`, `instrumental`, `minimal`, `other`, `unlabeled` — plus the latest voice note text and an explicit note that turn-level chat refusals are not recorded yet; for Prime: concerns opened as an open-date cohort with settled / dropped unresolved / displaced or faded / still open or other subsets, choices picked vs passed by `occurred_at`, and intentions taken on by `opened_at`). Unreadable database sources are reported explicitly with the error message, and if every source is unreadable the sitting aborts before burning the daily cap or cooldown.
- Orion's note is capped at 500 characters and never truncated: if a draft exceeds 500 characters, Hub refuses to mirror it and returns the draft with its character count on the next sitting so Orion can shorten it.
- Accepted notes mirror to `self:showing:chat` and `self:showing:prime` (`entry_id = "self-showing:<run_id>"`) with Hub storing the readout snapshot on `curiosity_offer_decisions.constants['showing_readout']`, stay excluded from the shared rendered lived answers lane and GPU fit-hop pass, and appear in section 6 of `self.now` without re-triggering `self.now` freshness on their own or satisfying `self.now`'s independent-cite check.
- Not yet verified on the running system: deploying the updated Hub container and observing a live `showing.chat` or `showing.prime` sitting waits on merge and Juniper's deploy approval.

## What this does not do

- Does not restart or rebuild any live service, and requires no database migrations or new readonly SQL grants.
- Does not wire `self:showing:chat` or `self:showing:prime` into the shared chat/Prime reader or retire `orion_identity.yaml` (those belong to Patches 3–5 of the spec).
- Does not build a durable chat-refusal store (still tracked in issue #4771); the chat readout explicitly marks that source as not recorded.

## Summary

- Added `orion/curiosity/self_showing.py` (pure constants, `ShowingNote`, `ShowingReadout`, surface/length/render helpers, readout renderer, and `self.now` showing-notes renderer) and `orion/curiosity/self_showing_gather.py` (async read-only SQL gatherer for chat and Prime readouts and latest showing notes).
- Pinned `showing.chat` and `showing.prime` in `orion/curiosity/self_question_seed.yaml` and excluded them from `rendered_lived_question_ids()` in `orion/curiosity/self_question_pool.py` so they participate in the weekly floor without rendering in the shared lived answers lane.
- Extended `orion/curiosity/self_inquiry.py` (`lived_concept_id`, `build_lived_answer_history_write`) and `orion/curiosity/self_inquiry_prompt.py` (`showing_readout` section and 500-character non-truncating write rules for showing questions).
- Extended `orion/curiosity/self_now.py` and `orion/curiosity/self_now_gather.py` to include both newest showing notes in section 6 of `self.now` (without adding `self:showing:*` to `MATERIAL_FRESHNESS_QUERIES`) and render `n=1` earlier windows as one point with `recorded since <first_day>`.
- Wired `HUB_CURIOSITY_SELF_SHOWING_ENABLED` (default `true`) through Hub settings, `.env_example`, local `.env`, `scripts/main.py`, `README.md`, and `services/orion-hub/scripts/curiosity_investigation.py` (pool gating, blind-readout abort, 500-char refusal & Redis/memory refusal note with dirty-set handling, graph preview formatting, and fit-hop exclusion).

## Outcome moved

Gives Orion grounded, non-prescriptive per-surface visibility into how they show up in chat and Prime and feeds those concise self-notes into `self.now` without polluting the shared lived answers lane or silently truncating Orion's words.

## Current architecture

Before this patch, all pinned `lived` questions in `self_question_seed.yaml` mirrored to `self:lived:<question_id>`, rendered in `rendered_lived_question_ids()`, used the 1,200-character lived-answer write rule, and ran through the GPU fit-hop pass. There was no per-surface readout for chat or Prime, and `self.now` section 6 only showed 7-day counts without showing notes.

## Architecture touched

- **Shared curiosity (`orion/curiosity/`):** `self_showing.py`, `self_showing_gather.py`, `self_inquiry.py`, `self_inquiry_prompt.py`, `self_now.py`, `self_now_gather.py`, `self_question_pool.py`, `self_question_seed.yaml`.
- **Hub (`services/orion-hub/`):** `app/settings.py`, `.env_example`, `README.md`, `scripts/main.py`, `scripts/curiosity_investigation.py`.

## Files changed

- `orion/curiosity/self_showing.py`: new pure module for showing constants, dataclasses, 500-char length check, non-truncating preview helper, readout renderer, and `self.now` section renderer.
- `orion/curiosity/self_showing_gather.py`: new async read-only SQL gatherer for chat readout (`chat_history_log`, `chat_stance_belief_log`, `self_concept_history` voice note, plus explicit gap note for issue #4771), Prime readout (`grammar_acts`, `personality_choice`), and `gather_showing_notes`.
- `orion/curiosity/self_inquiry.py`: route showing questions to `self:showing:chat` / `self:showing:prime` and `entry_id = "self-showing:<run_id>"`.
- `orion/curiosity/self_inquiry_prompt.py`: accept `showing_readout` in `build_self_inquiry_prompt` and branch `_self_write_section` for showing questions' 500-char non-truncating limit.
- `orion/curiosity/self_now.py`: export `_count_line`, add `showing_notes` to `SelfNowMaterial`, and render them in section 6 of `self_now_section`.
- `orion/curiosity/self_now_gather.py`: gather `showing_notes` in `gather_self_now` and add `self:showing:chat` / `self:showing:prime` to `MATERIAL_FRESHNESS_QUERIES`.
- `orion/curiosity/self_question_seed.yaml`: pin `showing.chat` and `showing.prime` under family `lived`.
- `orion/curiosity/self_question_pool.py`: exclude `is_showing_question` from `rendered_lived_question_ids()`.
- `services/orion-hub/app/settings.py`, `.env_example`, `README.md`, `scripts/main.py`: add and document `HUB_CURIOSITY_SELF_SHOWING_ENABLED` (default `true`).
- `services/orion-hub/scripts/curiosity_investigation.py`: gate showing pool, gather readout with blind abort, enforce 500-char limit with Redis/memory refusal note and dirty-set handling, format graph-first showing priors via `showing_note_as_rendered`, skip `_with_stored_fit` and `_mirror_lived_gist`, and exclude showing questions from `_fit_run_answers`.
- `orion/curiosity/tests/test_self_showing.py`, `orion/curiosity/tests/test_self_showing_gather.py`, `services/orion-hub/tests/test_curiosity_self_inquiry.py`: unit tests covering all new pure, SQL-gather, prompt, `self.now`, and Hub paths.

## Schema / bus / API changes

- Added: `self:showing:chat` and `self:showing:prime` concept ids written to existing `self_concept_history` via existing `SelfConceptHistoryV1` (`entry_id = "self-showing:<run_id>"`).
- Removed: none.
- Renamed: none.
- Behavior changed: `rendered_lived_question_ids()` excludes `showing.chat` and `showing.prime`; `self.now` section 6 includes newest showing notes when present.
- Compatibility notes: additive; no SQL migration, no bus channel change, and `HUB_CURIOSITY_SELF_SHOWING_ENABLED=false` cleanly disables drawing both questions.

## Env/config changes

- Added keys: `HUB_CURIOSITY_SELF_SHOWING_ENABLED=true` (in `services/orion-hub`).
- Removed keys: none.
- Renamed keys: none.
- `.env_example` updated: yes (`services/orion-hub/.env_example`).
- local `.env` synced with `python3 scripts/sync_local_env_from_example.py --all-keys orion-hub`, and `--check` exits 0: yes (`--force-keys HUB_CURIOSITY_SELF_SHOWING_ENABLED orion-hub` applied; `--all-keys --check orion-hub` exits 0).
- skipped keys requiring operator action: none.

## Tests run

```text
PYTHONPATH=/mnt/scripts/Orion-Sapienform-evolving-self-patch2 /mnt/scripts/Orion-Sapienform/.venv/bin/python -m pytest orion/curiosity/tests -q
-> 470 passed, 29 skipped in 25.81s

PYTHONPATH=/mnt/scripts/Orion-Sapienform-evolving-self-patch2:services/orion-hub /mnt/scripts/Orion-Sapienform/.venv/bin/python -m pytest services/orion-hub/tests/test_curiosity_self_inquiry.py -q
-> 68 passed

python3 scripts/check_env_template_parity.py
-> exit 0

python3 scripts/sync_local_env_from_example.py --all-keys --check orion-hub
-> exit 0

git diff --check origin/main...HEAD
-> exit 0
```

## Evals run

```text
No separate eval harness exists for self-showing notes yet; structural prompt, refusal, readout, and self.now cite-independence invariants are covered by unit tests in test_self_showing.py, test_self_showing_gather.py, and test_curiosity_self_inquiry.py.
```

## Docker/build/smoke checks

```text
Not run locally (no Dockerfile or dependency changes; Hub image rebuild and live sitting verification wait on merge and Juniper's deploy approval).
```

## Review findings fixed

- Finding: Redis TTL expiry on a showing refusal key could fall back to a stale in-memory refusal entry.
  - Fix: Added `_self_showing_refusal_redis_dirty: set[str]` tracking so Hub only falls back to in-memory refusal state when Redis write failed or Redis is absent.
  - Evidence: `services/orion-hub/scripts/curiosity_investigation.py` and `test_showing_refusal_redis_expiry_does_not_return_stale_memory` in `services/orion-hub/tests/test_curiosity_self_inquiry.py`.
- Finding: `_self_write_section()` in `self_inquiry_prompt.py` told showing sittings both 1,200 chars and 500 chars.
  - Fix: Branched `_self_write_section()` on `is_showing_question(question_id)` to state the 500-character limit and non-truncating draft return rule clearly.
  - Evidence: `orion/curiosity/self_inquiry_prompt.py` and `test_showing_prompt_states_500_char_limit_without_1200_contradiction` in `orion/curiosity/tests/test_self_showing.py`.
- Finding: `_fit_run_answers()` would run an unnecessary GPU fit hop on showing notes even though showing notes skip `_with_stored_fit`.
  - Fix: Filtered `is_showing_question` out of `_fit_run_answers()`.
  - Evidence: `services/orion-hub/scripts/curiosity_investigation.py` and `test_fit_run_answers_skips_showing_questions` in `services/orion-hub/tests/test_curiosity_self_inquiry.py`.
- Finding: Graph-first `_read_previous_lived()` returned raw graph text instead of `showing_note_as_rendered(...)` when an over-limit showing note was read from graph.
  - Fix: Wrapped graph-stored showing text in `showing_note_as_rendered(...)`.
  - Evidence: `services/orion-hub/scripts/curiosity_investigation.py` and `test_read_previous_lived_formats_graph_over_limit_showing_note` in `services/orion-hub/tests/test_curiosity_self_inquiry.py`.

## Restart required

After merge and Juniper's deploy approval, rebuild and restart `orion-athena-hub`:

```bash
docker compose -f services/orion-hub/docker-compose.yml up -d --build orion-athena-hub
```

## Risks / concerns

- Severity: low
- Concern: Chat refusals are not yet stored durably (issue #4771), so the chat readout reports that source as not recorded until that store lands.
- Mitigation: The readout explicitly tells Orion that chat refusals are not recorded rather than showing `0`, and `gather_showing_readout` can add that query without changing the `ShowingReadout` contract.

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/5540
