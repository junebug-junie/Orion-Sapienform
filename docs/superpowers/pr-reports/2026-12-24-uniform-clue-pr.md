## Why this exists

Orion keeps asking Juniper things like "Is this the exterminator?" about a neighbor in a T-shirt. She answers no and writes why, for example "this guy is in street clothes and not a uniform". Orion saved those reasons and never used them.

## The broader arc

The design "Your clues as evidence in who-is-this guesses" (`docs/superpowers/specs/2026-11-24-walkway-clue-evidence-design.md`). It wants the reasons Juniper gives to count when Orion guesses who somebody is.

## What came before

- PR #3300 stopped Orion from guessing a child's name for a grown-up. This works the same way and sits beside it.
- PR #3862 did the same for somebody with a stroller or a dog. This follows its rules: it can drop a question and never picks a name.
- PR #3902 tested jackets, hair and shorts and found nothing usable. This tests a clue that one did not, and it works.

## Related tickets

- The request to use Juniper's written reasons when Orion guesses who somebody is (issue #3768, closed). This is its second working clue.
- When a clue drops a question, only a log line says so (issue #3904, closed). That is also true here.

## What this changes

- Orion no longer asks "Is this the exterminator?" about somebody in street clothes, or "Is this a neighbor?" about somebody in a uniform.
- Orion learns who wears a uniform from each person's own album. There is no list to keep.

## What this does not do

- It never names anybody, and it cannot tell one uniform from another. A delivery person can still be taken for the mail carrier.
- It removes about 1 in 12 of the wrong questions. Most wrong questions stay.
- It does nothing on the office camera, or where too few people are known.
- It is not verified on the running system. It needs a deploy.

## Summary

- `orion/vision/uniform_read.py`: a stored body vector read against "work uniform" and "street clothes". Text vectors are committed, no model is loaded.
- `vision_person_model.uniform_against`: compares a group with the album days of other people of the same kind on that camera.
- A question is dropped. A "probably X" becomes a question.
- `VISION_PERSON_UNIFORM_VETO_ENABLED=true`; false is the old behavior.
- A replay with a strict pass mark, and the measured results in the design page.

## Outcome moved

Replay on 404 answered cards (118 yes, 286 no): 23 dropped, all "no", 0 "yes" lost. By luck: 0.0003. The stroller and dog rule drops 0 of the same 404 today.

## Current architecture

`attribute()` in `orion-sql-writer` picks one guess per unnamed camera group. The age rule and the stroller and dog rule can remove it.

## Architecture touched

`orion-sql-writer` person model only. No bus channel, table or schema.

## Files changed

- `orion/vision/uniform_read.py`, `uniform_text_vectors.json`, `scripts/generate_uniform_text_vectors.py`: the read
- `services/orion-sql-writer/app/vision_person_model.py`: the rule and its place in the cycle
- `services/orion-sql-writer/app/settings.py`, `app/vision_individuals_loop.py`, `.env_example`, `README.md`: the switch and docs
- `services/orion-sql-writer/evals/run_uniform_veto_replay_eval.py` and its test: the replay
- `docs/superpowers/specs/2026-11-24-walkway-clue-evidence-design.md`: results
- Tests beside each

## Schema / bus / API changes

- Added: log line `person_uniform_veto`; cycle counts `person_uniform_vetoes`, `person_uniform_veto_dropped`, `person_uniform_veto_error`
- Removed: none
- Renamed: none
- Behavior changed: some unsure guesses are not written, and some accepts become unsure
- Compatibility notes: none

## Env/config changes

- Added keys: `VISION_PERSON_UNIFORM_VETO_ENABLED=true` (orion-sql-writer)
- Removed keys: none
- Renamed keys: none
- `.env_example` updated: yes
- local `.env` synced: yes
- skipped keys requiring operator action: none

## Tests run

```text
tests/test_vision_person_model.py with a throwaway Postgres: 103 passed, 0 skipped
orion/vision/tests/test_uniform_read.py, test_age_band.py, tests/test_no_personal_terms.py: 15 passed
evals/test_uniform_veto_replay_eval.py: 2 passed
Before the review fixes, 7 deliberate breaks of the rule: each turned at least one test red
```

## Evals run

```text
PYTHONPATH=. python services/orion-sql-writer/evals/run_uniform_veto_replay_eval.py   (live database, read-only)  exit 0
Rerun after Juniper's first sitting from feat/recognize-anyone, because her answers there join the albums this rule reads.
```

## Docker/build/smoke checks

```text
Text vectors generated in the orion-vision-host image, without network.
No service image was built. Cost on live data: 0.15 s to read and 0.7 s to decide, in a pass that scores for 13 to 24 s.
```

## Review findings fixed

- Finding: a failed query in the new step could lose the whole cycle.
  - Fix: the query is in a savepoint and only runs when needed.
  - Evidence: the live-cycle test now breaks the SQL and the guesses still land.
- Finding: one uniform wearer sits near the cut-off, and a few odd days would reverse the rule for them.
  - Fix: a gap between the two kinds where nothing is claimed.
  - Evidence: `test_uniform_against_claims_nothing_about_somebody_between_the_two_kinds`
- Finding: an accept that two rules speak against was dropped, not weakened.
  - Fix: decided from the band before either rule. Two people accepted stays a question, so it is dropped, and the README says so.
  - Evidence: `test_uniform_veto_beside_two_accepts_and_beside_the_clue_veto`
- Finding: the replay did not use the live album, and its pass mark was too easy.
  - Fix: it uses `load_album`, and needs 10 drops, at most 2% of yes answers lost, and a result luck does not explain.
  - Evidence: `evals/test_uniform_veto_replay_eval.py`
- Finding: the nightly check does not apply this rule.
  - Not fixed: stated in the README. The rule cannot make a wrong name, so that check's pass mark is not weakened.

## Restart required

```bash
docker compose --env-file .env --env-file services/orion-sql-writer/.env -f services/orion-sql-writer/docker-compose.yml up -d --build
```

## Risks / concerns

- Severity: low
- Concern: the rule was tuned on the same answers it was tested on, and most "no uniform" drops are about one person.
- Mitigation: rerun with `--since 2026-12-25`. The switch turns it off.

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/5906

🤖 Generated with [Claude Code](https://claude.com/claude-code)
