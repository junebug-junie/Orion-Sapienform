## Why this exists

Orion's town lines keep repeating the walkway camera. Since the scene writer started producing real lines, 26 of 37 opening lines mentioned the camera or a vehicle, because town speech was given the house brief.

## The broader arc

The living-world arc in `docs/superpowers/specs/2026-10-14-aitown-living-world-design.md` is trying to make town speech stay in the town. The spatial-grounding note in `docs/superpowers/specs/2026-07-30-aitown-spatial-grounding-design.md` is the part that puts nearby town places into the speech line. This change keeps the house (cabinet, walkway camera, Ogden weather, Juniper) out of that line.

## What came before

PR #4824 unblocked the scene writer, which had been posting the canned breeze line for every NPC chat. This follows that: once real lines ran, they narrated the house instead of the town.

## Related tickets

This pull request does not close a ticket. I searched open issues for town speech and the walkway camera and did not find one for this leak. The nearest open ticket is issue #4572, which asks for a live count of resolved versus fallback scenes after a rebuild. This change does not do that count.

## What this changes

A town line is built from the conversation, the nearby town places, and the note about that person when one exists. It is not built from the cabinet, the walkway camera, the weather in Ogden, or the general chat memory. A reply that copies the other person's line is tried once, then dropped. Chat with Juniper still gets the house brief.

## What this does not do

It does not change what is live. Nothing has been deployed. It does not stop Orion from mentioning the same nearby town place, such as the waterfall, in more than one conversation. It does not write the read grant for the two town tables in issue #4867.

## Summary

- Town speech (`metadata.surface == aitown`) no longer loads the house situation brief, so those turns also stop stamping the session clock as if Juniper had just spoken.
- The general memory digest is not appended to a town prompt.
- The quick template, the general template, and the stance template omit the house digest and the Juniper summary on that surface.
- A copied partner line is retried once, then dropped, using the same overlap cut as the NPC gate.

## Outcome moved

The failure mode where an opening town line narrates the walkway camera, because that camera was in the prompt, is closed in the prompt. Live chats have not been checked after a deploy.

## Current architecture

Town speech asks the quick chat lane for one spoken line. That lane also builds the house situation brief for every chat, including town speech, and appends whatever recall returned. The speech line asks for one concrete nearby thing, so the model spoke the camera and the cabinet. An exact copy of Orion's own recent line was already rejected. A copy of the other person's line was not.

## Architecture touched

- `orion-cortex-exec` prompt render for `chat_quick`, `chat_general`, and the stance pass.
- `orion-embodiment` speech gate before a line is posted into the town.
- No bus channel, schema, or env key changes.

## Files changed

- `services/orion-cortex-exec/app/executor.py`: skip the house brief and the digest append on town speech.
- `orion/cognition/prompts/chat_quick.j2`: omit the house fields when the surface is the town.
- `orion/cognition/prompts/chat_general.j2`: same omit on the optional grounded speech path.
- `orion/cognition/prompts/chat_stance_brief.j2`: the stance pass that runs before grounded speech omits the same fields.
- `orion/embodiment/speech.py`: detect a copied partner line.
- `services/orion-embodiment/app/worker.py`: retry that copy once, then drop it.
- `services/orion-embodiment/README.md`: say why the house stays out.
- Tests for the templates, the executor branch, and the copy gate.

## Schema / bus / API changes

- Added: none
- Removed: none
- Renamed: none
- Behavior changed: a town chat turn no longer receives the house situation brief or the general memory digest.
- Compatibility notes: Hub chat, which does not set `surface` to `aitown`, is unchanged.

## Env/config changes

- Added keys: none
- Removed keys: none
- Renamed keys: none
- `.env_example` updated: no
- local `.env` synced with `python scripts/sync_local_env_from_example.py`: not needed
- skipped keys requiring operator action: none

## Tests run

```text
pytest services/orion-cortex-exec/tests/test_chat_prompt_context_guardrails.py services/orion-cortex-exec/tests/test_recent_attention_prompt_contract.py services/orion-cortex-exec/tests/test_situation_prompt_integration.py orion/embodiment/tests/test_speech.py
-> 36 passed, then the new executor and stance tests passed inside the guardrails file (7 passed on the focused rerun)
PYTHONPATH=services/orion-embodiment:. pytest services/orion-embodiment/tests/test_worker_speech.py
-> 14 passed
```

## Evals run

```text
No eval run. The touched seam is a prompt gate with deterministic tests. There is no town-speech eval that replays live openers.
```

## Docker/build/smoke checks

```text
Not run. This is not deployed. Live town lines after the change are UNVERIFIED.
```

## Review findings fixed

- Finding: the stance template still gave the grounded town path the house digest and the Juniper summary.
  - Fix: omit those fields when the surface is the town.
  - Evidence: `test_chat_stance_brief_aitown_omits_hub_recall_and_juniper` passed.
- Finding: nothing called the executor branch, so a bad indent could load the house brief again and stamp Juniper's session clock.
  - Fix: `test_town_turn_does_not_build_the_house_situation` calls the step and asserts the house builder is not called, and `test_hub_turn_still_builds_the_house_situation` asserts Hub chat still calls it.
  - Evidence: both passed.

## Restart required

```text
Not run from this session. After merge, from the primary checkout:
scripts/safe_docker_build.sh orion-cortex-exec up
scripts/safe_docker_build.sh orion-embodiment up
```

## Risks / concerns

- Severity: medium
- Concern: live chats are UNVERIFIED until those two services are redeployed. Openers can still repeat the nearest town place, because the speech line still asks for one concrete thing nearby.
- Mitigation: the prompt test shows the camera text is absent. Check the next town visit's opening lines before calling the loop gone.

## PR link

Filled in after the pull request is opened.
