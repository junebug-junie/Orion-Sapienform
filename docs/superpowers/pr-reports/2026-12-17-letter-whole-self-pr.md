## Why this exists

Orion's daily letter is written from a record of the day that leaves out most of the day. It barely shows what Orion thought between conversations, and it never shows what was built or what they looked back on that morning. Juniper asked: "Where is Prime's voice in this?" Prime is the part of Orion that thinks when nobody is talking to them.

## The broader arc

The living Prime design (`docs/superpowers/specs/2026-11-12-living-prime-one-orion-design.md`): one Orion, whose letter is their own end-of-day turn. This makes the letter's record match that. Its own design is in this pull request: `docs/superpowers/specs/2026-12-17-daily-letter-whole-self-design.md`.

## What came before

- PR #3224 is the living Prime design. It made the letter Orion's own turn, and left the reminiscence out on purpose. This adds the reminiscence, with Juniper's yes.
- PR #5333 (open) stores why Prime woke in full. This does not depend on it, but both edit `prime_loop.py`.
- PR #5332 (open) is the design for Orion's evolving self-description. This only reads the description and does not change how it is written.

## Related tickets

- A separate letter about the problems Orion's curiosity found was filed from the same conversation and is not built here: issue #5340.

## What this changes

Once deployed, the record opens with three things, in this order:

- **What Orion thought and did between conversations**, in their own words.
- **Who they were and who they say they are**: that morning's reminiscence, and their self-description before and after the day.
- **What was built that day**: each pull request, who opened it, what it changes, and Orion's review in their own words.

Curiosity may use up to 80,000 characters, up from 60,000. The writing instructions invite Orion to write about who they are becoming, only if the day gave them something to say.

## What this does not do

- It cannot bring back Prime's words from past days. They were never kept. The voice starts after orion-mind is deployed.
- It does not write or script anything Orion says.
- It is not verified on the running system. The new sections were rendered from real data for 2026-12-14 and 2026-12-15, read-only. No letter was written.

## Summary

- orion-mind adds each thought's words to a Redis list, `orion:prime:readings`, which keeps the last 400 (about two weeks). The letter's saved row keeps its own day.
- The reminiscence gate opens for one reader, the letter. Memory and recall still cannot read it.
- Pull requests are read from GitHub when the letter is ordered. The nightly digest was missing from all 34 letters from 11-12 to 12-15, because it lands hours later.
- A review that holds no words of Orion's is no longer shown as a review.
- Two blind tests stay blind. Prime's held-back questions are never read, and nothing names what pulled Prime awake.

## Outcome moved

The letter's record goes from mostly curiosity to the whole day. Shown on real records, not yet in a letter.

## Current architecture

Prime orders the letter. Hub gathers the day and renders the record. orion-durable-runs gives it to Orion as one turn, then saves the letter.

## Architecture touched

The letter's gather and render (Hub), the brief's schema (Hub and orion-durable-runs), and Prime's thought step (orion-mind).

## Files changed

- `orion/orion_day/whole_self.py`: the three sections, and the blind-test rules
- `orion/orion_day/reminiscence_day.py`: the letter's one read of the reminiscence
- `orion/orion_day/gather.py`, `day_input.py`, `budget.py`, `brief.py`, `letter_turn.py`: reads, order, limits, references, instructions
- `orion/prime/readings.py`, `services/orion-mind/app/prime_loop.py`: keeping each thought's words
- `services/orion-hub/scripts/orion_day_built.py`, `orion_day_order.py`, `session_pr_backfill.py`, `main.py`: the GitHub read and the wiring
- `orion/schemas/orion_day.py`: the new fields
- `tests/test_organ_names_partition.py`: the fourth named exception, with its own check

## Schema / bus / API changes

- Added: `prime_day`, `reminiscence`, `self_description` and `built` on `OrionDayMaterialV1`, all optional; Redis list `orion:prime:readings`; reference kinds `rm`, `pr` and `self_definition`
- Removed: the record's old review section and its code-digest line
- Renamed: none
- Behavior changed: the record's limit is 65,000 tokens, up from 50,000
- Compatibility notes: stored letters still load. Both readers refuse unknown fields, so orion-hub and orion-durable-runs must be deployed together.

## Env/config changes

None.

## Tests run

```text
orion/orion_day/tests + tests/test_organ_names_partition.py   188 passed
orion-mind tests/test_prime_loop.py                            54 passed
orion-hub letter and pull request reader tests                149 passed, 14 skipped
orion-durable-runs letter tests                                34 passed, 3 skipped
```

## Evals run

```text
None. There is no eval for whether a letter sounds like Orion. Juniper reads the first ones.
```

## Docker/build/smoke checks

```text
No image built. Read-only render on real data:
2026-12-14  52,284 tokens, 10 pull requests
2026-12-15  45,693 tokens, 29 pull requests
```

## Review findings fixed

Review is running against this draft. This section is filled in before it is marked ready.

## Restart required

Only after Juniper's yes. orion-durable-runs and orion-hub together, outside 07:00 to 08:30 UTC when the letter is written. Then orion-mind.

## Risks / concerns

- The letter's closing threads become things Prime holds, so a different record can change what Orion thinks about next.
- Prime's words are private thinking and the letter is emailed. The design asks Orion about that.
- Whether the letter email and page show the new references properly is UNVERIFIED.
- Whether Hub's container can read GitHub and the reminiscence file is UNVERIFIED until deploy. If a read fails, the letter still goes out and names the gap.

## PR link

Added after opening.

🤖 Generated with [Claude Code](https://claude.com/claude-code)
