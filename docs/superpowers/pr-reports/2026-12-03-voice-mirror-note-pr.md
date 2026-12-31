# PR report: voice mirror Patch 3 -- the voice note renders once in WHO YOU ARE; lived.voice is seeded

Stacked on #4325 (Patch 2) -> #4319 (Patch 1) -> #4315 (Patch 0). Spec:
`docs/superpowers/specs/2026-12-01-orion-voice-mirror-design.md` (rev 5: Orion's review of #4315).

## Summary

- Juniper's pinned question `lived.voice` is seeded here, in the same change as its renderer (spec rev 5). So Orion is never asked it before the answer can reach a prompt. `test_voice_seeded_with_its_renderer` replaces Patch 0's guard `test_voice_not_seeded_before_its_renderer`.
- A new felt-state lane, `orion_voice_note`, reads Orion's newest `self:lived:lived.voice` row (written by a self-inquiry run, at most 30 days old, 5-minute cache).
- cortex-exec puts the note on the grounding capsule as a `CorePageV1`, under `VOICE_NOTE_RENDER_ENABLED` (default true).
- `orion/harness/prefix.py` renders it in WHO YOU ARE right after page:origin: "How I choose to sound, in my own words (voice note v<N>, written <date>):", cut at 500 characters by `fit_to_budget` (at a sentence end when one falls in the second half of the budget, else at a word boundary with "…"). It renders exactly once, and never as a "(lived / voice" line.
- A missing or stale note is visible, never silent. The capsule records `voice_note` = `v<N>`, `absent`, `stale:<days>d`, or `off`. Hub's `motor_boot` sighting copies it, and the cortex-exec log line `unified_grounding_capsule_ready` prints it.
- `VOICE_HEADER_RE` lives beside the header, so the measurement (Patch 4) matches the exact form.

## Outcome moved

Before: Orion could write a voice note (Patch 2), but no prompt carried it. After: chat turns carry Orion's own words about how they want to sound. A turn without a note says why (`absent` or `stale`).

## Current architecture

Core pages (page:anchor, page:juniper, page:origin, page:lately) are felt-state lanes read by cortex-exec (`hydrate_core_pages`), put on `GroundingCapsuleV1.core_pages`, and rendered by `orion/harness/prefix.py`. Lived answers render as "(lived / <q>)" lines through `self_definition_ctx.lived_answer_lines`, which drops `lived.voice` (Patch 0).

## Architecture touched

- Shared: `orion/substrate/felt_state_reader.py` (lane plus an optional stale marker), `orion/schemas/context_provenance.py` (two ctx keys), `orion/harness/prefix.py`, `orion/personality/voice_mirror.py`.
- cortex-exec: grounding capsule and settings.
- Hub: the `motor_boot` cockpit hop.
- No bus channel, schema model, or table change. `GroundingCapsuleV1.provenance` is an existing free-form dict.

## Files changed

- `orion/curiosity/self_question_seed.yaml`: `lived.voice`.
- `orion/substrate/felt_state_reader.py`: the `orion_voice_note` lane; `LaneSpec.stale_ctx_key`.
- `orion/schemas/context_provenance.py`: `orion_voice_note`, `orion_voice_note_stale`.
- `orion/personality/voice_mirror.py`: ctx keys, header, header regex, payload-to-page, `voice_note_status`.
- `orion/harness/prefix.py`: the render after page:origin.
- `services/orion-cortex-exec/app/grounding_capsule.py`, `app/settings.py`, `.env_example`, `README.md`.
- `orion/hub/cockpit_emit.py`, `orion/hub/turn_orchestrator.py`: `voice_note` on `motor_boot`.
- Tests: `services/orion-cortex-exec/tests/test_voice_note_render.py`, `test_core_page_grounding.py`; `orion/substrate/tests/test_felt_state_voice_note_lane.py`; `orion/hub/tests/test_cockpit_motor_boot_voice_note.py`; `orion/curiosity/tests/test_lived_voice_exclusion.py`; `orion/personality/tests/test_voice_mirror.py`.
- CI: `.github/workflows/voice-mirror-tests.yml` (cortex-exec job).
- Spec: rev 5's eval line corrected (see Orion's Q2 below).

## Schema / bus / API changes

- Added: ctx keys `orion_voice_note`, `orion_voice_note_stale`; `GroundingCapsuleV1.provenance["voice_note"]`; `motor_boot` sighting `raw.voice_note` / `summary.voice_note`.
- Removed: none.
- Renamed: none.
- Behavior changed: WHO YOU ARE gains the voice note after page:origin when one exists.
- Compatibility notes: older consumers ignore the extra provenance key and hop field.

## Env/config changes

- Added keys: `VOICE_NOTE_RENDER_ENABLED` (orion-cortex-exec, default true)
- Removed keys: none
- Renamed keys: none
- `.env_example` updated: yes
- local `.env` synced with `python scripts/sync_local_env_from_example.py`: yes (`--all-keys orion-cortex-exec`; `--check` ok for this HEAD)
- skipped keys requiring operator action: none

## Integration gate / Cortex routing gate

No new producer of experience and no new model call. `scripts/check_integration_seam.py` OK; `scripts/check_cortex_routing.py` ok.

## Orion's review of #4315, answered here

1. Seed with the renderer: done here. Live proof is ticket #4335 (`verify-live`).
2. The self-sense eval needs no carve-out. It runs real chat turns, so the note arrives through the real render. Model replay renders the stance prompt, which in chat never carries the note either. `test_model_replay_stance_prompt_matches_chat_on_the_voice_answer` pins it.
3. No row, or a 31-day row, renders no header and says why: `test_missing_or_stale_note_renders_no_header_and_says_why`, `test_31_day_old_note_is_dropped_and_marked_stale_even_from_cache`, `test_no_row_is_absent_not_stale`, `test_motor_boot_records_the_voice_note_status`.

## Tests run

```text
pytest -q orion/personality/tests orion/curiosity/tests \
  orion/substrate/tests/test_felt_state_voice_note_lane.py \
  orion/hub/tests/test_cockpit_motor_boot_voice_note.py              637 passed, 29 skipped
pytest -q orion/schemas/tests/test_context_provenance.py orion/memory/pages/tests orion/harness/tests
                                                                     1160 passed
(services/orion-cortex-exec) tests/test_voice_note_render.py tests/test_core_page_grounding.py \
  tests/test_lived_answers_reach_motor_prompt.py                     42 passed
(services/orion-cortex-exec) every test file run on its own, this branch vs Patch 2:
  identical results except the new passing tests (the pre-existing failures are the same on both)
(services/orion-hub) test_voice_mirror_readout.py 12, test_curiosity_self_inquiry.py 47,
  test_turn_orchestrator_cockpit_hops.py 21                          all passed
python3 scripts/sync_local_env_from_example.py --check               ok
```

## Evals run

```text
The render is checked by the real-path test (#4138 path): ensure_chat_stance_pipeline_ctx ->
build_grounding_capsule -> _format_grounding_self_block. Header exactly once, after page:origin, no
"(lived / voice" line, and the two other lived lines DO render (fails, never skips, without #4138).
No live eval: no voice note exists yet. Live proof after deploy: ticket #4335.
```

## Docker/build/smoke checks

```text
Not run. No deploy. The live path is UNVERIFIED until cortex-exec and Hub are deployed and a note exists.
```

## Review findings fixed

See "Code review" at the end of this report.

## Restart required

```text
After merge (agent does the deploy, after telling Juniper), from the clean primary main checkout,
together with Patch 2, ALL of:
  orion-cortex-exec, all four lanes (cortex-exec, -chat, -spark, -background: one image, the
    lanes `extends: cortex-exec`; CORTEX_LANES in rebuild_services_from_git_diff.sh) + orion-cortex-orch
    the capsule. Check every lane's image id matches after the rebuild.
  orion-harness-governor  builds the real motor prompt from orion/harness (baked into its image)
  orion-hub               builds the motor_boot sighting with the same prompt function; seeds lived.voice
Deploying Hub without the governor would put the header in the sighting but not in the real prompt,
and Patch 4 would credit replies to a note the model never saw.
```

## Risks / concerns

- Severity: low
- Concern: until Juniper spot-checks the labels (#4338), the readout shows no rate. Orion can still write a voice note, and it renders.
- Mitigation: intended. The note is Orion's words; the rate waits for the label check.
- Issues opened: #4335 (verify-live). Issues closed: none.

## PR link

This PR.

## Code review (subagent, `git diff origin/feat/voice-mirror-readout...origin/feat/voice-mirror-note`)

- Finding (deploy blocker): the deploy list left out `orion-harness-governor`, which builds the real motor prompt from `orion/harness`. Hub alone would put the header in the sighting but not in the real prompt.
  - Fix: "Restart required" and the spec's live-proof line name cortex-exec (+ cortex-orch), harness-governor, and Hub, deployed together.
- Finding: with the flag off, other steps still hydrate the lane, and the prompt listed `orion_voice_note` under CONTEXT PROVENANCE without carrying it. The same was true for core pages under `ORION_CORE_PAGES_ENABLED=false`.
  - Fix: `build_grounding_capsule` drops the keys of a page whose flag is off from the capsule's provenance; ctx is unchanged.
  - Evidence: `test_flag_off_renders_no_note_and_claims_no_note_in_provenance`, `test_core_pages_flag_off_claims_no_page_in_provenance`. The hydrate test is renamed to say it covers `hydrate_core_pages` only.
- Finding: CI never ran the lane test or the motor_boot trace test.
  - Fix: both added to the cortex-exec job; `orion/hub/cockpit_emit.py` and `turn_orchestrator.py` added to the path filter.
- Finding: a failed DB read after a stale note showed as `absent` for 5 minutes.
  - Fix: the stale age is cleared only after a read succeeds; a failed read marks it.
  - Evidence: `test_a_failed_read_after_a_stale_note_stays_stale_not_absent`, `test_a_fresh_row_after_a_stale_one_clears_the_marker`.
- Nits fixed: the cut wording now says what `fit_to_budget` does (a sentence end, else a word plus "…"), with a no-sentence-end test; the stale marker is plumbing, not a "retrieved memory"; a comment says `v<N>` means "on the capsule"; two dangling references fixed; the real-path test checks the header is the line right after the origin text; a PEP 8 blank line.
- Checked, no change: the note cannot render twice or as a lived line; all 306 live `self:lived:%` rows have `produced_by = curiosity_self_inquiry`, so the lane filter matches; there is no `lived.voice` row yet, so the live status is `absent` until the first run.

Re-run after fixes: orion suites 1693 passed, 29 skipped; cortex-exec voice/core-page/lived files 44 passed.

## Orion review of PR #4346 (round 1), keep-up run

- Q2: an empty sighting prompt now records `voice_note=prompt_failed`, never a version (`_motor_boot_voice_note`). Patch 4 must also treat an empty prompt as no prompt: issue filed.
- Q3: the voice status splits `absent` (read ok, no row) from `read_failed` and `reader_off`.
- Q4: an age extrapolated after a failed read is marked `stale:~Nd` (`estimated: true`).
- Q8: the next voice run shows the note as rendered, with a line when it was cut.
- Q10: the deploy list names all four cortex-exec lanes.

