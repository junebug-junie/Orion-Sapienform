# docs(spec): lived answers reach the chat prompt as Orion's gists, plus one full answer by relevance

## Summary

- Design spec only, no code: `docs/superpowers/specs/2026-12-02-lived-answers-gist-and-relevance-design.md`.
- Orion writes a 1-2 sentence gist (about 110 characters) for each pinned lived answer, in one extra short hop after the answer, reusing the fit hop machinery. All 7 gists go in every chat prompt. Code never cuts a gist; a bad one is refused and shown as missing.
- Each turn, the one answer whose question + gist is closest in meaning to the user message goes in full, if the centered similarity is at least 0.30. Otherwise none. The pick, its score, and the reason are logged and stored on the `motor_boot` cockpit hop.
- Lived lines leave `orion_identity_summary` for their own capsule fields. That removes the 800-character cap, the alphabetical order, the `[:4]` crowding at chat_stance.py:3134, and the #4138 carry-over.
- Resolves #4136 (the build PR for the consumer patch says `Fixes #4136`). Compatible with #4096: `lived.voice` gets no gist and no full pick.

## Outcome moved

Design for: from about 1 trimmed lived answer per prompt to all 7 of Orion's own short versions on every turn, plus one full answer on the 3-5 percent of turns that touch one.

## Current architecture

See the spec's "Current architecture". Key facts: 7 pinned answers of 1,144-1,198 characters; `_lived_answer_lines` sorts by id and stops at 800 characters; #4138 restores the lines the stance projection strips.

## Architecture touched

None in this PR. The design touches Hub's curiosity line (producer), the felt-state reader, `GroundingCapsuleV1` (two additive fields), cortex-exec stance and grounding, the harness prefix, and the Hub cockpit `motor_boot` hop.

## Files changed

- `docs/superpowers/specs/2026-12-02-lived-answers-gist-and-relevance-design.md`: the design.
- `docs/superpowers/pr-reports/2026-12-02-lived-answers-gist-and-relevance-design-pr.md`: this report.

## Schema / bus / API changes

- Added: none in this PR. Designed: `LivedGistV1`, `LivedFullAnswerV1`, `GroundingCapsuleV1.lived_gists` and `.lived_full` (additive, no `extra="forbid"`); gist rows as `self_concept_history` `self:lived_gist:<qid>` (no schema or DDL change).
- Removed: none.
- Renamed: none.
- Behavior changed: none.
- Compatibility notes: old readers ignore gist rows (they match `self:lived:` with a colon).

## Env/config changes

- Added keys: none in this PR. Designed: `HUB_CURIOSITY_SELF_GIST_ENABLED` (Hub), `LIVED_RELEVANCE_ENABLED`, `LIVED_RELEVANCE_EMBED_URL` (cortex-exec).
- Removed keys: none
- Renamed keys: none
- `.env_example` updated: no
- local `.env` synced with `python scripts/sync_local_env_from_example.py`: not needed
- skipped keys requiring operator action: none

## Tests run

```text
None. Docs-only PR.
```

## Evals run

```text
Read-only live probe (session scratchpad, nothing written, no message text printed):
7 current pinned answers + 600 Hub user messages, embedded by vector-host (bge-large).
Raw cosine top-1: p10 0.583, p50 0.659, p90 0.734 -> no calm state, rejected.
Centered cosine top-1 (300 held-out messages): p50 0.090, p90 0.225, p95 0.267.
21 test messages: question-text match 19/21 top-1, related p10 0.418;
answer-text match 13/21. Embed latency 0.18-0.29 s.
The designed eval is services/orion-cortex-exec/evals/run_lived_relevance_eval.py (build patch 3).
```

## Docker/build/smoke checks

```text
Not applicable. Docs only.
```

## Review findings fixed

- Finding (self-review): the spec said the gist hop sends `enable_thinking=False`, but the fit hop's `_generate` call has no such parameter.
  - Fix: the spec now says the hop reuses the fit hop's `_generate` call, the acceptance check refuses empty or reasoning-shaped replies, and the build PR confirms one live hop.
  - Evidence: no `enable_thinking` in `services/orion-hub/scripts/curiosity_investigation.py`.
- Finding (self-review): gist hops could have been capped by `SELF_FIT_MAX_PER_RUN = 3`.
  - Fix: the spec states gist hops run after the fit and do not count against that cap.
  - Evidence: curiosity_investigation.py:403.
- Orion's first review (6 questions): answered in spec rev 2 ("Changes in rev 2"). Baseline corrected to #4138 (5,600 chars, fair share); full answer gated to Juniper's turns via `human_chat_turn_reason`; budget redone on 30 days per served model (rev 1's 32,768-token lane was stale, `lane_budget` skip dropped); Orion's check hop and retire action added for dropped negations; backfill specified and made the default; center uses the probe's 600-message window with a fail-closed 1-15% band check; replay eval added to measure whether the block changes replies.

## Restart required

```text
No restart required.
```

## Risks / concerns

- Severity: medium. Concern: the probe's related test messages share words with the question text, so 19/21 is optimistic. Mitigation: the eval adds 14 related messages that avoid the question's content words, and the threshold is re-fit on question + gist before patch 3 merges.
- Severity: medium. Concern: Orion's check hop is the same model checking itself and may miss what it dropped. Mitigation: its hit rate is measured on fixed pairs (check 13); if weak, the PR says so and does not call it a guard. Orion can also retire a gist.
- Severity: low. Concern: for about a week after the consumer patch, answers without a gist show no gist line. Mitigation: deploy the consumer patch only once 5 of 7 gists exist.
- Issues opened: #4210 (motor_boot hop records no model or window), #4300 (schedule the two lived evals), #4301 (needs-juniper: the 4 open questions, answer off rev 4). Issues closed: none (#4136 closes with the consumer build PR).

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/4184

🤖 Generated with [Claude Code](https://claude.com/claude-code)
