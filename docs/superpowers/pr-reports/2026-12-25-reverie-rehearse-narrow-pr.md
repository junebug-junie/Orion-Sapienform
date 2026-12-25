## Why this exists

In a quiet stretch, a rehearse daydream used to mix two things: Juniper's last chat turn, and the list of promises Orion still owes. Those promises already have their own check-in path, so the same owed item could be asked again from a second direction. Juniper chose to keep the last turn and drop the promise list.

## The broader arc

Reveries that ask: quiet-time daydreams start from real material and leave one question for curiosity (`docs/superpowers/specs/2026-11-18-reverie-questions-design.md`). The spec names the integration epic as issue #3434. Later work on the same questions sits under issue #3291.

## What came before

- PR #3736 wrote the design: a reverie leaves a question, and rehearse is one of the seeds.
- PR #3814 shipped the quiet gate and the first three seeds.
- PR #4558 shipped rehearse as last turn plus open promises, and sent those questions to the focus slot.
- PR #5929 added a 14-day dice canary on the same reverie worker. This change keeps that dice path and only narrows rehearse.

## Related tickets

- Rehearse was mixing Juniper's last turn with open promises, which can re-ask the same owed check-ins. Juniper chose last turn only. This pull request implements that choice: issue #4598.
- Body-change questions stay on the anatomy shelf. That decision is recorded on issue #4588 and is not recoded here.
- Thought still has no git and no sandbox repo mount, so body-change stays off. Those parked tickets are issue #4586 and issue #4589.
- The contradiction seed still has no opposition bar. That quality follow-up stays open as issue #4604.

## What this changes

When a quiet-stretch rehearse runs, Orion is shown Juniper's last turn only. Open promises are no longer loaded for that seed. A last turn still makes a seed. No last turn means no rehearse seed, even if promises are open.

## What this does not do

- It does not turn body-change on, mount git, or deploy.
- It does not invent a new self-question family, and it does not recode body-change.
- It does not add a disagreement detector for contradiction.
- It is not verified on the running thought service. That needs a merge and a deploy Juniper has not been asked for.

## Summary

- `rehearse_seeds` takes Juniper's last turn only. The promises argument is gone.
- `rehearse_reader` loads the last turn and does not call `fetch_promise_view`.
- Tests fail if the old mix returns: leftover promises argument, a promise load, or a promises-only seed.
- Design spec, thought README, `.env_example` comment, and `SEED_WORDS` now say last turn only.

## Outcome moved

Rehearse no longer doubles the owed-intent / open-promises lane. The quiet-stretch seed is Juniper's last turn.

## Current architecture

`rehearse_reader` loaded Juniper's last turn and `fetch_promise_view`. `rehearse_seeds` built one seed from either or both. Motor turns already get an open-promises cue from the same promise view.

## Architecture touched

orion-thought reverie seeds and reader. No bus, schema, or env key change.

## Files changed

- `services/orion-thought/app/reverie_seeds.py`: last-turn-only builder
- `services/orion-thought/app/reverie.py`: reader stops loading promises
- `services/orion-thought/tests/test_reverie_questions.py`: tests for the narrow
- `orion/reverie/questions.py`: seed words for rehearse
- `docs/superpowers/specs/2026-11-18-reverie-questions-design.md`: contract
- `services/orion-thought/README.md`: seed list
- `services/orion-thought/.env_example`: comment only

## Schema / bus / API changes

- Added: none
- Removed: none
- Renamed: none
- Behavior changed: rehearse material is Juniper's last turn; promise refs are no longer attached
- Compatibility notes: spent-ref key `chat_turn:{corr}` is unchanged. Old `promise:{act_id}` rehearse refs will simply not be produced.

## Env/config changes

- Added keys: none
- Removed keys: none
- Renamed keys: none
- `.env_example` updated: comment only, no key change
- local `.env` synced with `python3 scripts/sync_local_env_from_example.py --all-keys <service>`, and `--check` exits 0: `--check` exits 0; no keys added or changed
- skipped keys requiring operator action: none

## Tests run

```text
cd services/orion-thought && PYTHONPATH=<worktree> DATABASE_URL= pytest tests evals -q
777 passed, 36 skipped

Before the code change, the three new tests failed on the old mix:
- leftover promises argument
- fetch_promise_view raised in the reader
- promises alone minted a seed

A temporary restore of the promise load made test_rehearse_reader_does_not_load_open_promises fail again.
```

## Evals run

```text
Included in the thought pytest run above (evals/). No separate live eval.
```

## Docker/build/smoke checks

```text
Not run. No deploy. Live path UNVERIFIED.
```

## Review findings fixed

- Finding: branch sat behind main after PR #5929 merged; thought README conflicted.
  - Fix: rebased onto origin/main and kept both the dice lines and the narrowed rehearse lines.
  - Evidence: rebase succeeded; README seed list has dice, rehearse, body_change, contradiction.
- Finding: SEED_WORDS and the new material lead-in were untested.
  - Fix: tests now assert `SEED_WORDS["rehearse"] == "Juniper's last turn"` and `"Juniper's last turn is below"` in the material.
  - Evidence: `test_reverie_questions.py` 68 passed after the pin.

## Restart required

```text
No restart in this pull request. After merge, thought needs the normal rebuild for the new reader to run. That deploy waits on Juniper's yes.
```

## Risks / concerns

- Severity: low
- Concern: live rehearse still uses the old mix until thought is rebuilt.
- Mitigation: UNVERIFIED until deploy. Flag `ORION_REVERIE_REHEARSE_ENABLED` is unchanged.
- Issues opened: none
- Issues closed: none until merge. This PR body says Fixes #4598.

Fixes #4598

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/5960
