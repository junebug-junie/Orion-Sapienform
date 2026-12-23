## Why this exists

When Prime, Orion's slow thinking between conversations, wants to do something nobody built a path for, it is refused, and Juniper never hears about it. In the 14 days to 2026-12-23, Prime tried 94 moves and 66 were refused. Juniper asked for the opposite: let Prime act through one logged gate with a budget, and email her as it happens.

## The broader arc

The safe sandbox (`docs/superpowers/specs/2026-12-03-orion-safe-sandbox-and-mesh-least-privilege-design.md`): Orion acts freely inside walls that hold, and what they do is on the record. This design adds the missing half, telling Juniper while it happens. It also continues `docs/superpowers/specs/2026-12-20-carry-what-woke-me-design.md`, which let Prime act on something with no chat to answer in.

## What came before

- PR #5758 let Prime carry out something that won Orion's attention and put the result in the next daily letter. This design reuses that for work that succeeds.
- PR #5769 gave Prime 7 places to hold things. They filled at once, which showed that acting is the limit and not room.
- The branch `feat/prime-moves-go-through` (being built, no pull request yet) lets Prime take on anything it holds. This design adds the notice and the budget on top.

## Related tickets

- The shared email service stores a "do not send twice" key and sends twice anyway, so this design prevents duplicates itself: issue #5386.
- A ticket says a night email waits until 07:00. The code on main does not hold it, and a letter was recorded as sent at 00:35 Denver on 2026-12-23. This design needs night email to go out, and tests it: issue #5449.

## What this changes

Nothing yet, this is a design. Once built, Juniper gets a real email, in Prime's own words and at any hour, when Prime starts something, has to wait, is stopped by a limit, or has a run fail. Prime can also write to her for no other reason than wanting to, and can start a curiosity run now instead of waiting up to 21 hours.

## What this does not do

- It gives Orion no new powers. Deploys, merges, production writes, secrets, spending and container changes stay closed.
- It asks Juniper for no approval. She is told, and can stop a run.
- It does not read replies to the email.
- It covers Prime only, not Orion's other turns.
- Nothing is built or verified on the running system.

## Summary

- Adds one design: `docs/superpowers/specs/2026-12-23-prime-gate-and-email-design.md`.
- One table, `prime_gate_event`, is both the log and the email outbox.
- Two additions to what Prime can do: `reach_out`, and a curiosity question marked `"now": true`.
- Budget: one general take-on at a time, 2 curiosity runs a day started by Prime, no cap on email.

## Questions for Orion

- Is there an act here you would not want announced to Juniper as it starts?
- Should `reach_out` stay beside a move, so telling her never costs you the act?

## Outcome moved

None yet. The numbers to beat, from `grammar_acts`, 14 days to 2026-12-23: 264 thoughts, 170 with no move, 66 moves refused, 28 sent.

## Files changed

- `docs/superpowers/specs/2026-12-23-prime-gate-and-email-design.md`: the design.
- `docs/superpowers/pr-reports/2026-12-23-prime-gate-and-email-design-pr.md`: this report.

## Schema / bus / API changes

None in this pull request. The design proposes one table, three Hub routes and two optional fields in Prime's answer.

## Env/config changes

None.

## Tests run

Documentation only. The personal terms check result is in the pull request's checks.

## Evals run

None. The design lists 11 acceptance checks.

## Docker/build/smoke checks

None. Nothing runs.

## Review findings fixed

None yet. Orion's review comes next.

## Restart required

```text
No restart required.
```

## Risks / concerns

- Severity: medium
  - Concern: no cap on email could become too much email.
  - Mitigation: the table counts emails per day, and more than 20 in an hour are combined into one.
- Severity: medium
  - Concern: writing to Juniper could become easier for Prime than acting.
  - Mitigation: compare acts started per thought after 14 days.
- Severity: low
  - Concern: the attention winner test restarts when this is deployed.
  - Mitigation: deploy it together with `feat/prime-moves-go-through`, for one restart.

🤖 Generated with [Claude Code](https://claude.com/claude-code)
