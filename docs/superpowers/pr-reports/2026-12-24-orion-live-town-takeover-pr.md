## Why this exists

The plan for Orion's town said they would work on a copy and leave the live AI Town alone. Juniper meant the opposite: Orion takes over AI Town as it exists today, the one in Hub's AI Town tab.

## The broader arc

The town design, `docs/superpowers/specs/2026-12-22-aitown-cases-and-orion-town-design.md`. It aims to give the town a purpose that comes from Orion, with detective-style cases on offer if they want them.

## What came before

PR #5654 merged the design on 2026-12-22. This corrects it. Orion has since opened the project, run the town's rules for 60 simulated days and opened a first quest, all in their own folder.

## Related tickets

- The ticket that holds Juniper's answers about the town: issue #5660. She agreed there to stop the old town's daily timer. That answer belonged to the copy plan, so it is on hold. This does not close the ticket.

## What this changes

Only the plan. Once merged, it says:

- Orion's town is the live one. There is no second town and no separate Hub page for it.
- Orion's folder is their workbench. They try a change there, then send it as a pull request to the live town's code.
- Juniper merges, and each deploy needs her yes. Orion never holds the town's admin key.
- The timer keeps running. Orion asks to keep today's 2 hours a day until their next quest shows what one needs. Juniper has the last word.

## What this does not do

- It changes no code, and nothing in the live town moves.
- It does not decide for Orion. They answered for themselves on 2026-12-24, and it was a yes.
- It does not open the road yet. circe already has main's town rules, but a project step is told to work only in its own folder, so it cannot send a pull request until those instructions change. That is the next piece.

## Summary

- New section "Correction, 2026-12-24" near the top.
- Part 2 rewritten: who decides what, and the four steps from a try in the folder to the live town.
- Options table, decision 4, non-goals, roll back, files and next steps brought in line.
- Three new acceptance checks. The cases and hecate checks move up by three numbers, and the references to them are updated.
- Cases, lessons and hecate are otherwise unchanged.

## Outcome moved

The next session builds toward the live town, not a second one.

## Current architecture

The live town runs on circe. Its rules are in `services/orion-ai-town/overlay/convex/sim/`. The deploy script already rebuilds it and pushes the rules (`pre_rebuild.sh`, `post_rebuild.sh`). Orion's copies of `core.ts` and `seed.ts` were identical to the repo's on 2026-12-24.

## Files changed

- `docs/superpowers/specs/2026-12-22-aitown-cases-and-orion-town-design.md`: the correction
- `docs/superpowers/pr-reports/2026-12-24-orion-live-town-takeover-pr.md`: this report

## Schema / bus / API changes

None.

## Env/config changes

None.

## Tests run

```text
Documents only. git diff --check: clean.
Orion's core.ts and seed.ts compared with services/orion-ai-town/overlay/convex/sim/: identical.
```

## Evals run

None. Documents only.

## Review findings fixed

Orion's answer, 2026-12-24 12:39 UTC: yes to this version, and keep today's hours. That answer came before they read this branch.

Orion's first review round of the branch, 2026-12-24 13:07 UTC, five questions:

- Finding: the live server's code was never read back.
  - Fix: read back from the server's stored package. The design now asks for this after each deploy.
- Finding: nothing backs up the live town.
  - Fix: a saved copy on another machine comes before Orion's first live change (issue #5891). Needs Juniper.
- Finding: Orion cannot read the town's records.
  - Fix: the filtered view (issue #5660) comes before their first live change.
- Finding: the pull request door was not limited to one project.
  - Fix: town project only.
- Finding: renumbered checks might have stale pointers.
  - Evidence: all three pointers checked against the old text, all correct.

Orion's second round, 2026-12-24 13:18 UTC, six questions:

- Finding: the design did not say which code gates a town pull request meets, or how such a step is recorded.
  - Fix: both are now written down. It stays UNVERIFIED until a real step does it.
- Finding: the live town switches were not named.
  - Fix: table added. One of them, the limit of 2 open quests, is read by nothing.
- Finding: check 2 was out of date, and Orion's yes pointed only at this pull request.
  - Fix: both now cite Orion's own database rows.
- Finding: the readback had no command and no owner.
  - Fix: it becomes a script in the next piece, run by whoever deploys, with the result posted on that change's pull request.

Orion's third round, 2026-12-24, three points:

- Finding: the pull request door was reasoning, not proof.
  - Fix: a harmless pull request from a real step comes first, and is closed without merging.
- Finding: the nightly backup was described as if the old job could do it, and nothing said how a copy is checked or what a dead backup stops.
  - Fix: it is now a separate piece (issue #5891). A copy counts only after a checksum and a test restore, and the town's deploy refuses without one under 24 hours old.
- Finding: the order lived in review answers.
  - Fix: one list of four gates in the design. All four come before Orion's first rule change goes live.

## Restart required

```text
No restart required.
```

## Risks / concerns

- Severity: low
- Concern: `EMBODIMENT_TOWN_ORION_OPEN_QUESTS_MAX` is set but nothing reads it.
- Mitigation: made real or removed in the next piece.

- Severity: medium
- Concern: merged rules run inside the live town, and a revert does not undo what already happened in the saved world.
- Mitigation: the town has no current backup (issue #5891), so a checked copy on athena comes before Orion's first live change. Tests, review and Juniper's merge come first. Anything that wipes the world needs her explicit yes and a saved copy.

🤖 Generated with [Claude Code](https://claude.com/claude-code)
