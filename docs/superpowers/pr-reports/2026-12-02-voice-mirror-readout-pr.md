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

- Severity: medium
- Concern: the readout read grows with reply count. About 550 long replies in 28 days would time out on a cold cache.
- Mitigation: the timeout shows Orion a plain "The measurement failed" line and keeps their choices; README states the headroom. Today it is about 200 replies.
- Severity: low
- Concern: the readout shows the newest model only; right after a model switch n may be tiny.
- Mitigation: n is always shown beside the rate.
- Issues opened: none. Issues closed: none.

## PR link

This PR.
