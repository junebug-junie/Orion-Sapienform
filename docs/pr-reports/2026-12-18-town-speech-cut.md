## Why this exists

Town openers keep naming the same nearby place, and a real denial gets thrown away. The opener told Orion to say one concrete thing nearby. A reply that only inserts "not" still scored as a copy of the other person's line, so it was dropped and that line went unanswered.

## The broader arc

The living-world design in `docs/superpowers/specs/2026-10-14-aitown-living-world-design.md` is trying to make town speech stay in the town and answer the person in front of Orion. The spatial-grounding note in `docs/superpowers/specs/2026-07-30-aitown-spatial-grounding-design.md` is the part that puts nearby places into the speech line. This change leaves that list as a reference and stops requiring it.

## What came before

PR #4824 unblocked the scene writer, which had been posting the same canned line. PR #4979 took the house brief out of town speech, logged a copied partner line separately from a self-repeat, and left these two leftovers open.

## Related tickets

Issue #4990 is closed. After the December 11 restart, 873 town lines had no "walkway camera" and no "office camera." Issue #4991 is the opener leftover: the speech line still asked for one concrete thing nearby, so openers can repeat one place. This changes that ask. The live count of whether openers still cluster is not done yet, so issue #4991 stays open. Issue #5016 is the denial leftover: "the mesh hum is fine orion" against "the mesh hum is not fine orion" scores about 0.86 and was dropped. This posts that denial and still drops an exact copy. Fixes #5016.

## What this changes

An opening line is a short greeting. A nearby place is optional. A reply that only adds or swaps a negation is spoken, and that post logs `embodiment_speech_partner_denial_posted` with the overlap. An exact copy is still dropped. So is a near copy that changes a real word, and so is a reply that only adds a bare "t". A denial that also adds a real word stays on the 0.7 cut.

## What this does not do

It does not prove that live openers have stopped clustering on one place. That count waits until this is deployed. It does not change the 0.7 overlap cut. It does not give Orion a SQL read of town chat. It does not restart anything.

## Summary

- The opener no longer asks for one concrete thing nearby. The `Nearby:` list stays as reference.
- `is_partner_echo` returns false when the only difference is a negation. The logged overlap score stays the raw word overlap.
- An exact copy still returns true. A pronoun swap that stays over 0.7 still returns true.
- The worker injects the denial on the first try and does not log a partner-echo drop.

## Outcome moved

The failure mode where a one-word denial is dropped as a copy is closed in the gate. The failure mode where the opener is required to name a nearby place is closed in the prompt. Live opener clustering is not measured yet.

## Current architecture

Town speech asks the quick chat lane for one spoken line. When nobody has spoken yet, the prompt demanded a greeting plus one concrete nearby thing, and the nearest landmark was the obvious fill. After a partner line, word overlap of 0.7 or more was treated as a copy. Inserting "not" stays above that cut.

## Architecture touched

- `orion-embodiment` speech prompt and the partner-echo gate.
- A comment in `orion-cortex-exec` so it no longer says the current prompt requires a nearby thing.
- No bus channel, schema, or env key changes.

## Files changed

- `orion/embodiment/speech.py`: opener text, and the negation exception on the echo gate.
- `orion/embodiment/tests/test_speech.py`: the opener no longer requires a place. A denial is posted. A copy and a pronoun swap are still dropped.
- `services/orion-embodiment/tests/test_worker_speech.py`: the worker injects the denial once and does not log a drop.
- `services/orion-embodiment/README.md`: say the place is optional and a negation is posted.
- `services/orion-cortex-exec/app/executor.py`: past tense on the old prompt sentence.

## Schema / bus / API changes

- Added: none
- Removed: none
- Renamed: none
- Behavior changed: an opener is not told to name a place. A negation-only reply is not treated as a copy.
- Compatibility notes: Hub chat is unchanged. The overlap number in the drop log is still raw Jaccard.

## Env/config changes

- Added keys: none
- Removed keys: none
- Renamed keys: none
- `.env_example` updated: no
- local `.env` synced with `python3 scripts/sync_local_env_from_example.py --all-keys <service>`, and `--check` exits 0: not needed
- skipped keys requiring operator action: none

## Tests run

```text
/mnt/scripts/Orion-Sapienform/.venv/bin/python -m pytest orion/embodiment/tests/test_speech.py services/orion-embodiment/tests/test_worker_speech.py -q -p no:cacheprovider
37 passed
```

## Evals run

```text
No eval harness covers this speech gate. The regression is the unit tests above.
```

## Docker/build/smoke checks

```text
Not run. The change is prompt text and a pure function. No image was built.
```

## Review findings fixed

- Finding: a denial typed as "isn't" is split into "isn" and "t", and a lone "t" would then be spared even when it is not a denial.
  - Fix: "t" counts only when a contraction stem is in the same difference. A posted denial logs its own line.
  - Evidence: the speech test covers "not", "isn't", a bare "t", and a denial that also adds "checked". The worker test expects `embodiment_speech_partner_denial_posted` and `overlap=0.86`.

## Restart required

```bash
scripts/safe_docker_build.sh orion-embodiment up
```

Run that from the primary checkout after merge. Cortex-exec does not need a restart for this change.

## Risks / concerns

- Severity: low
- Concern: live openers can still name one place out of habit. Issue #4991 stays open until opening lines after the embodiment restart are counted. Close it when there are at least 37 openers and no one place is in more than half of them. The camera failure was 26 of 37. A denial that also adds a real word is still dropped. That is the ticket's cut, not a miss.
- Mitigation: the unit tests pin the denial, the exact copy, and the pronoun swap. The live cluster count stays on issue #4991.

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/5373
