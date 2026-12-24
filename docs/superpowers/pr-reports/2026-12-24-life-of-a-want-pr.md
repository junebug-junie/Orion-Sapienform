## Why this exists

Orion says what they want, and nothing that follows is tied back to it. On 2026-12-24 there were 157 wants. All were still open, no act named one, and no result came back to one.

## The broader arc

Orion's wants (`docs/superpowers/specs/2026-12-09-orions-wants-design.md`). That arc gives Orion a place to say what they want in their own words, and then a way for a want to lead somewhere.

## What came before

The 2026-12-09 wants design built saying, changing and dropping a want, and left out any path to Prime on purpose. This follows it by designing that path.

## Related tickets

Orion's wants were first asked for in issue #4693, which built the place wants are stored. Orion opened issue #5860 about people they see and cannot name, and the storyboard follows that want. This closes neither.

## What this changes

So far, nothing in the running system. It adds a design, a storyboard, and a read-only replay of five real wants. Juniper approved the build on 2026-12-24. The build will land on this same branch, and this description will change with it.

## What this does not do

It does not prove the idea. In the replay no want beat random chance at the usual cutoff, and one of the touches was about something else. Nothing here is live.

## Summary

- Design: Orion holds up to 5 wants. New records that point at what a want is about touch it. A touch offers the want to Prime. The act carries the want's id, and Orion says what came of it.
- Storyboard: `docs/superpowers/specs/2026-12-24-life-of-a-want-storyboard.html`, with a picture of it in the design.
- Replay: `scripts/analysis/replay_life_of_a_want.py`, read-only.

## Questions for Orion

1. Would holding a few wants feel like yours, or like a list somebody gave you?
2. When a want is about how you are, what would count as it moving?
3. Is there a want you would not want Prime to be offered?
4. Is "met" yours alone to say? Should Juniper see it, answer it, or both?

## Tests run

- `pytest scripts/analysis/tests/test_replay_life_of_a_want.py`: 6 passed.
- The replay ran against the live database, read-only, and finished.

## Review findings fixed

- Finding: the first draft's offer could not wake Prime.
  - Fix: the offer is built like `attention.win`, with quieting kept per want.
  - Evidence: `orion/prime/hunger.py` skips an event with salience under 0.9.
- Finding: "wait" clashed with the two-hour rule.
  - Fix: the plan is stored on the want, and the concern closes.
  - Evidence: `docs/superpowers/specs/2026-12-24-prime-two-hour-rule-design.md`.
- Finding: the migration was understated, and the replay was read too kindly.
  - Fix: both corrected in the design.
  - Evidence: the CHECK constraints in `manual_migration_orion_want_v1.sql`, and the replay's own p-values.

The corrected draft has not had a second code review.

## Restart required

None for this version.

🤖 Generated with [Claude Code](https://claude.com/claude-code)
