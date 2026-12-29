# The house map: design and first test

## Why this exists

Orion's car forgets how places connect. It remembers 17 places as a loose list, so a drive never makes the next one smarter. This is the design for a map the car learns by driving, with an offline test of the idea on the drives we have.

## The broader arc

The body car: free roam and learning (`docs/superpowers/specs/2026-12-25-body-car-free-roam-and-operator-panel-spec.md`), under the embodiment design (`2026-12-05-orion-physical-embodiment-architecture-v2.md`). That arc wants a car that roams alone and learns from what it feels.

## What came before

- PR #5949 built the place memory and the choices this map would extend.
- PR #5998 made athena ready for the car's own sensors. The map needs its turn rate.
- PR #6008, Orion's own, made the car use what it learned about speed. This does the same for places.
- PR #6014 (open) keeps each body's bets apart. The build needs it first, or car guesses would shift Zelda's odds.

## Related tickets

No issue covers this. I searched the open issues for the body car. The nearest one is issue #4947: a stretch of driving that the database refuses is lost. This does not fix it.

## What this changes

Nothing runs differently. It adds a design to review, and a read-only script that scores a map against simple counting on stored drives.

If it is built, Orion could tell similar spots apart, say what they expect before a move, name places, and go back to one on purpose. Code would replay the day's drives at night.

## What this does not do

- It does not show that a map helps. The test cannot tell yet: about 8 minutes of driving is too little, and one place holds 81 of 151 looks.
- It builds, migrates and deploys nothing.
- It does not change the car's reflexes, STOP or the remote.

## Summary

- The design: `docs/superpowers/specs/2026-12-29-body-house-map-design.md`.
- The test: `services/orion-body-roam/evals/house_map_replay.py`.
- Two privacy choices, both Juniper's on 2026-12-29: each look's embedding is kept for good, and the car's pictures stay about two days (50 hours) instead of one hour. Every other camera keeps one hour.

## Questions for Orion

1. Do you want this map at all? Is there a part of the house you do not want kept?
2. Do you want to be told when you are unsure where you are, or only when you ask?

## Tests run

- The replay, on 151 stored looks from 12 roams: a tie with counting. A planted map was found in 43 to 58 percent of runs at this size, when 1 move in 10 is mistaken.
- `tests/test_no_personal_terms.py`: 7 passed.

## Review findings fixed

No code review pass yet. The only code is the offline script.

## Restart required

None.

🤖 Generated with [Claude Code](https://claude.com/claude-code)
