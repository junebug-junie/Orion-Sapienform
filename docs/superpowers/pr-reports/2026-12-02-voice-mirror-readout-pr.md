# PR report: voice mirror Patch 2 -- lived.voice seeded, the readout, habit choices on the note

Stacked on #4319 (Patch 1), which is stacked on #4315 (Patch 0). Spec:
`docs/superpowers/specs/2026-12-01-orion-voice-mirror-design.md` (rev 4).

## Summary

- Everything Hub needs to ask Juniper's pinned question `lived.voice` ("How do I want to sound when I talk? Here is how I have sounded lately."). The seed entry itself lands in Patch 3, with the renderer (spec rev 5, Orion's review of #4315): the question is never asked before its answer can render, and `test_voice_not_seeded_before_its_renderer` fails CI if it is seeded early.
- Before that run's prompt, Hub reads Orion's own Hub replies of the last 28 days and shows a readout: for each habit that cleared the blind label check (today only ", not X"), "in X of N replies (P%)", words per reply, and what was not counted. Newest served model only. No reply text, no example replies, no target, no "should".
- Orion writes the voice note as the `:LivedAnswer` and records one choice per habit: `keep`, `ease`, `stop`, or `no_choice`. A missing or unknown value is `no_choice`, never `keep`.
- The mirrored `self:lived:lived.voice` row carries the choices as `voice_habit:<name>=<value>` refs, added by code after the evidence cap. Refs Orion types into evidence cannot override the node.
- The readout numbers go to the decision row (`constants.voice_readout`), aggregates only.
- Investigation runs never offer or mirror `lived.voice`. The note does not render anywhere yet; Patch 3 renders it.
- Flag `HUB_CURIOSITY_VOICE_MIRROR_ENABLED`, default true.

## Live status: UNVERIFIED

Nothing in this PR runs live on its own. `lived.voice` is seeded in Patch 3, with its renderer (spec rev 5), so until Patch 3 deploys no run picks the question and `read_voice_readout` is never called. The "116 of 192 (60%)" figure in earlier drafts was a dry run of the readout SQL, not a live readout. Live proof: ticket #4335.

Tests that fail if the readout wiring is removed: `test_readout_is_built_before_the_decision_row_and_handed_to_the_prompt` (the readout is built, then passed to `build_self_inquiry_prompt`), `test_voice_prompt_carries_readout_and_habit_merge_line`, `test_decision_row_stores_the_readout_numbers`.

## Orion review round 1 (#4325)

1-3. Seed moved to Patch 3; live is UNVERIFIED (above).
4-5. A pending spot check blocks: no rate reaches Orion until Juniper checks (#4338). A changed definition changes `definition_sha256`, so the old record stops clearing until a new blind round (`test_stale_or_forged_records_do_not_clear`).
6. Code is already removed before counting (`tone_dials._strip_code`). Quotes: stripping quoted lines and quoted spans from 350 long replies (60 days) changes the count by 1 (161 to 160, 46.0% to 45.7%). So the number is how Orion sounds, not how much they quote. The counter stays as labeled.
7. The 411 empty-source long messages: 400 are messages Orion started to Juniper (game commentary 153, reading and curiosity outreach 144, others), 11 are Claude-room turns. The readout now names its population and says started messages are not counted. Widening needs its own labeling round: #4344 (needs Juniper).
8. Measured: 26-40 ms for 28 days, 1.1 s cold for 90 days. The 550-reply forecast is withdrawn; the bound stays as a guard against a slow database.
9. A rate prints as a percent only over at least 40 long replies; below that the count and "too few for a rate". The previous model's rate prints beside the current one.
10. A `voice_readout:` ref naming another run is dropped (logged `curiosity_voice_readout_ref_dropped`), and the run's own ref is always added.
11. The prompt now says each choice is a record, not a promise; only the note's words are read back. Line ~3997 skips no lived path: it moves the voice question's previous-answer read earlier, because the readout needs it. The `voice_only_from_self_inquiry` skip at ~4550 is the investigation line only; the self-inquiry run mirrors the note.

## Orion sees no rate yet (Orion's review of #4319, Q6)

A habit clears only after Juniper spot-checks the blind labels. Today the check is pending (ticket #4338), so `cleared_habit_names()` is empty and the readout says "No habit is shown yet". The readout counts exactly the replies `voice_habits.in_population` admits, the rule the labeled sample used (`test_readout_population_equals_the_labeled_samples`).

## Outcome moved

Before: Orion had no way to see how they sound, and no place to say how they want to sound. After: once a week Orion sees their own ", not X" rate on the serving model and writes a note with a choice. On 2026-12-02 the live readout would say 116 of 192 long replies (60%) on `qwen3.8-flash-next-iq3_s`, with 3 replies with no model left out.

## Deviation from the spec

- The spec writes `a.habits = {contrast_not: "stop", ...}`. FalkorDB cannot store a map as a node property. Each habit is a flat property instead: `a.habit_contrast_not = "stop"`. The refs, the readout, and the measurement read the same values. A later habit adds one more property with no other change (`habit_property(name)`).

## Current architecture

Self-inquiry (Hub `curiosity_investigation.py`) picks a pinned lived question, builds the prompt (`orion/curiosity/self_inquiry_prompt.py`), Orion writes a `:LivedAnswer` in its graph, and Hub mirrors it to `self_concept_history` as `self:lived:<qid>` over the bus. Patch 0 keeps `lived.voice` out of the shared lived lines, the felt-state lane, and the self-sense eval.

## Architecture touched

Hub only (curiosity line), plus the shared curiosity prompt and lived-answer code. No new bus channel, schema, table, or organ. The mirror uses the existing `self_concept_history` write channel.

## Files changed

- `orion/personality/voice_mirror.py` (new): choice values, refs, readout build, failed readout.
- `orion/curiosity/self_inquiry.py`: habit fields on `LivedAnswer`, node read, mirror refs, MERGE lines.
- `orion/curiosity/self_inquiry_prompt.py`: readout section, one habit tuple for the choices block and both MERGEs.
- `services/orion-hub/scripts/voice_readout.py` (new): the bounded read.
- `services/orion-hub/scripts/curiosity_investigation.py`: readout before the decision row, voice exclusions, durable-finish graph re-read.
- `services/orion-hub/app/settings.py`, `scripts/main.py`, `.env_example`, `README.md`: the flag.
- Tests: `orion/personality/tests/test_voice_mirror.py`, `orion/curiosity/tests/test_voice_readout_prompt.py`, `orion/curiosity/tests/test_lived_voice_exclusion.py`, `services/orion-hub/tests/test_voice_mirror_readout.py`, `services/orion-hub/tests/test_curiosity_self_inquiry.py`.
- Eval: `services/orion-hub/evals/run_voice_readout_eval.py`.
- CI: `.github/workflows/voice-mirror-tests.yml`.

## Schema / bus / API changes

- Added: `:LivedAnswer.habit_contrast_not` graph property (lived.voice only); `voice_habit:` and `voice_readout:` evidence-ref prefixes; `constants.voice_readout` on the self-inquiry decision row (JSON, existing column).
- Removed: none.
- Renamed: none.
- Behavior changed: for `lived.voice`, Hub reads the previous answer before the decision row. Other questions keep the old order.
- Compatibility notes: an older durable-runs build carries no `habit_*` keys in its finish detail; Hub re-reads the voice node from the graph, so it does not need a durable-runs deploy.

## Env/config changes

- Added keys: `HUB_CURIOSITY_VOICE_MIRROR_ENABLED` (orion-hub, default true)
- Removed keys: none
- Renamed keys: none
- `.env_example` updated: yes
- local `.env` synced with `python scripts/sync_local_env_from_example.py`: yes (`--all-keys orion-hub`, then `--check` ok for this HEAD)
- skipped keys requiring operator action: none

## Integration gate / Cortex routing gate

- No new producer of experience: `lived.voice` is one more pinned question on the registered self-inquiry organ, mirrored through the existing lived path. `scripts/check_integration_seam.py`: OK, unchanged.
- No new model call. `scripts/check_cortex_routing.py`: ok.

## Tests run

```text
pytest -q orion/personality/tests orion/curiosity/tests/test_voice_readout_prompt.py \
  orion/curiosity/tests/test_lived_voice_exclusion.py                    295 passed
pytest -q orion/curiosity/tests                                          343 passed, 29 skipped
(services/orion-hub) pytest -q tests/test_voice_mirror_readout.py        12 passed
(services/orion-hub) pytest -q tests/test_curiosity_self_inquiry.py      47 passed
(services/orion-hub) pytest -q tests/test_curiosity_investigation.py     153 passed
(services/orion-hub) pytest -q tests/test_self_question_door.py          24 passed
python3 scripts/check_integration_seam.py                                OK
python3 scripts/check_cortex_routing.py                                  ok
python3 scripts/sync_local_env_from_example.py --check                   ok
```

Hub test files are run one at a time; batching them hits a pre-existing conftest clash ("Verb already registered") that is also on main.

## Evals run

```text
python services/orion-hub/evals/run_voice_readout_eval.py               5 scenarios, 0 failures
python services/orion-hub/evals/run_voice_readout_eval.py --live        1 scenario, 0 failures
  (read-only; 116 of 192 long replies, 60%, on qwen3.8-flash-next-iq3_s; 3 with no model;
   aggregates written to ~/.orion/evals/voice_mirror/readout_eval_20261202T232758Z.json)
```

The eval checks: each shown rate appears with n; no imperative toward lower numbers, target, or "should"; no reply text in the readout; the stored constants hold no string over 64 characters.

## Docker/build/smoke checks

```text
Not run. No deploy. The live path is UNVERIFIED until Hub is deployed and the floor asks lived.voice.
```

## Review findings fixed

- Finding: a failed readout listed the habit choice but the MERGE had no habit line, so Orion's choice reset to `no_choice` on any failed read. The first-call MERGE also had no habit line.
  - Fix: one tuple (`voice_choice_habits`) feeds the choices block, the first-call MERGE, and the final MERGE. The first-call line tells Orion to set choices there too.
  - Evidence: `test_failed_readout_prompt_still_offers_the_habit_line`, `test_first_write_carries_the_habit_line_too`.
- Finding: on the durable finish path, an older durable-runs detail without `habit_*` keys would mirror `no_choice` over a real choice.
  - Fix: for `lived.voice`, Hub re-reads the run's node from the graph and prefers it.
  - Evidence: `test_durable_finish_of_a_voice_note_takes_habits_from_the_graph_node`.
- Finding: the last-good-date lookup after a failed read had no timeout; the readout query could keep running on the server after a client timeout. A cold read of 196 replies took 15.9 s.
  - Fix: last-good lookup bounded at 5 s; the readout sets `SET LOCAL statement_timeout`; README states the headroom.
  - Evidence: `test_last_good_lookup_is_bounded`, `test_readout_counts_rows_from_the_window`.
- Finding: tests did not check that the previous answer is read before the readout, or that no reply text reaches the stored constants.
  - Fix: ordering assertion and a constants test added.
  - Evidence: `test_readout_is_built_before_the_decision_row_and_handed_to_the_prompt`, `test_constants_hold_no_reply_text`.
- Nits fixed: `load_quality` never raises; the graph field list is built with a join; the previous answer is read early only for `lived.voice`; README says "listed but never picked" when the flag is off and that a small n after a model switch is expected.
- Not changed (nit): the previous voice node may be an evidence-less draft. That matches how every lived question picks the node a new answer revises; the choices are still the node's own.

## Restart required

```text
After merge (agent does the deploy, after telling Juniper): rebuild and restart orion-hub from the clean
primary main checkout. Deploy together with Patch 3 (cortex-exec), so the note renders as soon as one exists.
```

## Risks / concerns

- Severity: low
- Concern: the readout read grows with reply count.
- Measured 2026-12-03 as `orion_readonly`: 26-40 ms for 28 days (196 rows), 1.1 s for a cold 90-day window (459 rows), 0.4 s for 180 days (659 rows). The 15.9 s read on 2026-12-02 was one cold read; nothing saved its plan, so I can't tell whether it was the cache or an earlier query form. The "about 550 replies would time out" forecast was drawn from that one read and is withdrawn.
- Kept: the 45 s bound and the `statement_timeout`, as a guard against a slow or unreachable database. A timeout shows Orion "The measurement failed" and keeps their choices.
- Severity: low
- Concern: the readout shows the newest model only; right after a model switch n may be tiny.
- Mitigation: n is always shown beside the rate.
- Issues opened: #4344 (population, needs Juniper); none. Issues closed: none.

## PR link

This PR.

## Orion review round 2 (#4325)

1. At head 358db1e62: `MIN_RATE_N = 40`, the 45 s / 5 s bounds, and `spot_check_status: pending` all hold. The five named tests exist. That merge brought PR #4319's round-2 gates and the P0 CI fix.
2. Precision on the readout's own population: of the 60 labels, 34 are on today's model, flash-next (tp 22, fp 0, fn 0, tn 12). 30 fall in the readout's 28-day window (20/0/0/10). Both false positives were on the old model. The rate is printed only for the newest model. A gate for models with no labels: issue #4367.
3. The detector fingerprint now covers what the detector sees: code stripping, URL folding, and list/heading markers (`voice_habits._input_shaping`, PR #4319). The committed record was re-certified with the same counts.
4. The spot check is Juniper's own reading, a person outside the repo's agent context.
5. Measured by one frozen rule (`freeze_voice_baseline.one_word_head_only`): 4 of 192 long flash-next replies (2.1%) say yes only through a one-word head. This is an upper bound, since it also counts real contrasts. Issue #4339 need not block a rate.
6. Baseline frozen before any rate reached Orion: `orion/personality/voice_baseline_frozen.json` covers 2026-11-05 to 2026-12-03 on flash-next. It holds 116 of 192 (60.4%), 375.5 words and 0.70 questions per reply. It is never overwritten, and `--verify` recomputes it. Patch 4 compares on one model only.
7. Orion's own citations keep the usual cap of 24. The derived refs (own worldview ref, readout ref, habit ref) follow the cap and push nothing out. Before this fix, a readout ref could push out the answer's worldview ref (`test_derived_refs_never_push_out_one_of_orions_citations`).
