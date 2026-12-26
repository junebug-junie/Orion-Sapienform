# Zelda: fast weights tested (they lost), and the move counts now remember dungeon doors

## Why this exists

When Orion walks through a door in a Zelda dungeon, nothing remembers how that door went. Outside dungeons, each door has its own track record. This started as a different question, whether a network that keeps learning while it plays could beat those track records. It could not, and the test showed that the missing dungeon doors were the cheaper thing to fix.

## The broader arc

Orion learning from its own body: every move is a bet, and the results change the chances Orion sees next time. The design is `docs/superpowers/specs/2026-10-23-embodied-experience-learning-design.md`. This pull request's own spec is `docs/superpowers/specs/2026-12-25-zelda-fast-weights-design.md`.

## What came before

- PR #2939 scored a trained network in the shadow of every Zelda bet. This tests whether letting it keep learning would make it good enough to use.
- PR #2933 built the practice player that made the training data. This extends it to start inside Level 1, in both quests.
- PR #3151 gave the Hub a memory of dungeon rooms for one session. This adds a lasting memory of dungeon doors, in the bets. The session memory is unchanged.

## Related tickets

None. I searched the issue list for "zelda" and found no ticket for this.

## What this changes

- In a dungeon, the chance Orion sees for a door can now come from that exact door's own history.
- Session memory cards can now name a dungeon door, such as "Level 1 room 115's north side has not led anywhere (0 of 3 tries)".
- The failed fast weights test is on record with its code, so nobody has to repeat it.

## What this does not do

- It does not put fast weights anywhere. They lost.
- It does not turn on dungeon maps, change the planner's prompt text, or change the network's inputs.
- It does not name old dungeon bets.
- It is not verified on the running system. How much it will help live is unknown.

## Summary

- Offline test: a network whose last layer keeps learning, against the live counts and four other arms. Pass marks were committed before scoring. Verdict: FAIL.
- Retro reads the dungeon number and quest into a new observation field, `dungeon`. A new probe checked those bytes in the real game.
- The Hub names dungeon doors with it: `zelda:<level>:<room>:<side>`, and `zelda:<level>q2:...` in the second quest.

## Outcome moved

Mean squared error on the first 10 tries in each new room. Lower is better.

| Arm | New overworld rooms (49) | New dungeon rooms (11) |
|---|---|---|
| Counts, as served before this | 0.148 | 0.149 |
| Counts with dungeon doors named (this change) | 0.148 | 0.112 |
| Frozen network | 0.173 | 0.197 |
| Fast weights | 0.177 | 0.195 |

The door names help by 0.037 (95% range 0.012 to 0.067). That comparison was planned but was not a pass mark, and the data is practice play, not Orion's own choices.

## Current architecture

Retro reported every dungeon as `level: 'unknown'`, because nobody had checked the number in a real dungeon. One name would have mixed every dungeon, so the Hub gave dungeon doors no name, and the counts stopped at "this kind of situation".

## Architecture touched

- `orion-retro`: one new observation field.
- `orion-hub`: door names, and the words for them on the memory card.
- `orion-prediction`: no service code change. It already treats the door name as plain text. One new read-only eval.
- Evals and tests in `orion-retro` and `orion-world-model`.

## Files changed

- `services/orion-retro/app/zelda/observe.py`: `dungeon` field.
- `services/orion-hub/scripts/retro_experience.py`: `place_key`.
- `services/orion-hub/scripts/retro_planner.py`: keeps `dungeon` out of the prompt.
- `services/orion-hub/scripts/retro_memory_export.py`: words for second-quest doors.
- `services/orion-retro/evals/zelda_level_probe.py`: the probe.
- `services/orion-retro/evals/zelda_play.py`, `zelda_dojo.py`: second quest and Level 1 practice.
- `services/orion-world-model/evals/fast_weight_replay.py` and its test: the comparison.
- READMEs, both specs, tests, this report.

## Schema / bus / API changes

- Added: `dungeon` in the Zelda observation: `{level, quest}`, `null` outside, `'unknown'` when a byte is out of range.
- Removed / Renamed: none.
- Behavior changed: dungeon move bets carry a place, so the counts gain a door level there.
- Compatibility notes: both deploy orders work. New Hub with old Retro behaves as today. Old Hub with new Retro would show the small new field in the planner prompt, so deploy the Hub first. The deploy script's plan for this change already lists it first.

## Env/config changes

None. No keys added, removed or renamed.

## Tests run

```text
orion-retro tests/test_zelda.py + dojo tests                     64 passed in 1.29s
orion-hub tests/retro                                            279 passed, 2 warnings in 7.29s
orion-prediction test_door_memory_live_eval + test_action_bets    28 passed in 4.91s
orion-world-model tests/test_fast_weight_replay.py                             7 passed
```

## Evals run

```text
zelda_level_probe.py: the number matched the screen in Level 1 (both quests), 15 Level 9 saves, and
  all 9 levels of both quests loaded offline with --load-every-level
run_door_memory_live_eval.py (live bets, read-only, 2026-12-26): overworld "better", error 0.046 with the door's
  history, 0.082 without, 1,668 bets, 38 sessions, p = 0.003. Dungeons: no named bets yet
fast_weight_replay.py: FAIL overworld, FAIL dungeons, FAIL carry-over (numbers above and in the spec)
zelda_dungeon_bounce_replay.py: 4/4
zelda_experience_replay.py: 5/5
```

## Docker/build/smoke checks

The probe ran this branch's reader inside the current `orion-retro-retro` image, with saves mounted read-only. No image was built and nothing was deployed.

## Review findings fixed

A separate reviewer read the door change and found nothing blocking.

- Finding: the wording claimed more than the probe had seen.
  - Fix: the wording was corrected, then the gap was closed (next list).
  - Evidence: `observe.py` `VERDICTS`.
- Finding: the spec did not say why the live gain may be smaller.
  - Fix: added. The figure first used (97.7% of unnamed moves worked) came mostly from one easy week, so the spec now gives both numbers.
  - Evidence: spec, "Recommended next patch".
- Finding: one old test name and one docstring were out of date.
  - Fix: both updated.
  - Evidence: `test_experience.py`, `retro_planner.py`.
- Finding: when Link is hurt, a door that failed once can rank above one never tried.
  - Fix: not changed. The overworld already does this, and changing it would alter both. It is written in the spec.

Orion's first review asked four questions. Those and the second review led to these changes:

- Finding: the dungeon number was checked for Levels 1 and 9 only.
  - Fix: checked all nine in both quests. The byte first used was wrong for six second-quest dungeons, so the reader now uses the byte the game prints "LEVEL-N" from.
  - Evidence: `--load-every-level`; `test_dungeon_is_the_number_on_the_screen_not_the_level_byte`.
- Finding: the third save slot was not checked (second review).
  - Fix: checked. All nine levels matched in both quests.
  - Evidence: `--load-every-level` now covers slot 3.
- Finding: nothing said who runs the live check, or what "pending forever" means (second review).
  - Fix: written in the spec.
  - Evidence: spec, "How we will judge it".
- Finding: a permanent deploy-order rule was added after the first review, for a first-deploy need (third review).
  - Fix: removed. The deploy script already plans the Hub first for these files, and a permanent rule would let a failed Hub build hold Retro back.
  - Evidence: `rebuild_affected_services.py --plan` lists `orion-hub`, then `orion-retro`.
- Finding: no quick check that names get written after the deploy (third review).
  - Fix: written in the spec.
  - Evidence: spec, "First check after the deploy".

An earlier review of the fast weights test found no bug that changes the verdict. Its four fixes are listed in the spec.

## Restart required

Not run. After the merge, with Juniper's yes: the Hub first, then `orion-retro` (rebuild). Restarting Retro ends any game in progress.

## Risks / concerns

- Low: the dungeon check needs 20 sessions and dungeon play is rare, so it may stay "pending". The spec says what happens then.
- Medium: a memory card says a door "has not led anywhere" after 3 failed tries in one session. In dungeon practice 98% of failed tries were hits or deaths, and all 5 overworld doors that got this line worked in another session. The wording is older than this change and now reaches dungeon doors. It is Orion's memory text, so it waits for Juniper, best before the deploy.
- Low: Orion's database login cannot read `prediction_action_bet`, so they cannot check their own bets there.
- Low: old dungeon bets stay unnamed and dominate the "this kind of situation" level. A door's own history still moves its chance quickly.

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/5965
