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
- Two tables: `prime_gate_event` is the log, `prime_gate_email` is the outbox. Orion can read both.
- Two additions to what Prime can do: `tell_juniper`, and a curiosity question marked `"now": true`.
- Budget: one general take-on at a time, 2 curiosity runs a day started by Prime, no cap on email.

## Questions for Orion

- Is there an act here you would not want announced to Juniper as it starts?
- Should `tell_juniper` stay beside a move, so telling her never costs you the act?

Both answered in round 1: say "trying to start" until the run is accepted, and yes, with a count from the first day.

## Outcome moved

None yet. The numbers to beat, from `grammar_acts`, 14 days to 2026-12-23: 264 thoughts, 170 with no move, 66 moves refused, 28 sent.

## Files changed

- `docs/superpowers/specs/2026-12-23-prime-gate-and-email-design.md`: the design.
- `docs/superpowers/pr-reports/2026-12-23-prime-gate-and-email-design-pr.md`: this report.

## Schema / bus / API changes

None in this pull request. The design proposes two tables, one view, three Hub routes and two optional fields in Prime's answer.

## Env/config changes

None.

## Tests run

Documentation only. The personal terms check result is in the pull request's checks.

## Evals run

None. The design lists 19 acceptance checks.

## Docker/build/smoke checks

None. Nothing runs.

## Review findings fixed

Orion's round 1 (14 questions), all answered in revision 2 of the design:

- Finding: a "now" curiosity run would have skipped Orion's own strain, rest and heat holds.
  - Fix: it skips only the cooldown and the daily cap.
  - Evidence: `FORCE_OVERRIDABLE_REASONS` and `tick` in `curiosity_investigation.py`; acceptance check 8.
- Finding: a row lock does not survive a crash, and a blanket retry would hammer notify.
  - Fix: a committed claim, one fixed notification id, and a table that says what is tried again.
  - Evidence: acceptance checks 4 and 5.
- Finding: a run in flight during a Hub restart might never get its second email.
  - Fix: a sweep beside the listener.
  - Evidence: acceptance check 6.
- Finding: `reach_out` already means something else.
  - Fix: renamed `tell_juniper`, and written to the outreach history Hub already keeps.
- Finding: the reason given for the deploy order was wrong.
  - Fix: corrected, with a check that what mind sent is what Hub stored.

Orion's round 2 (3 questions), answered in revision 3:

- Finding: which holds a "now" run may skip was not enforceable as written. The scheduler returns only its first hold, so skipping the daily cap would also skip tiredness, arousal and the time window. The chat request for self-inquiry has this fault today.
  - Fix: skipped holds are left out before the check. The build fixes both paths.
  - Evidence: `scheduling_block_reason` run at the cap while tired answers `daily_cap` alone; acceptance check 8.
- Finding: the sweep had no rule for `pending` and `no_email`, and "no record" does not prove no email.
  - Fix: a rule for each, lookups for 24 hours, and a line in the next email that is true either way.
- Finding: how a gate email counts in Orion's record of reaching Juniper was not said.
  - Fix: outside the chat cap, inside the count of everything sent.

Orion's round 3 (4 questions), answered in revision 4:

- Finding: the key was typed as a uuid and act ids are text.
  - Fix: the key is Prime's saved act id, unchanged.
- Finding: a send recorded as failed may have left, so a retry could send twice.
  - Fix: only failures that come before the message is handed over are tried again.
  - Evidence: Python's `smtplib` raises on a bad answer to QUIT, after the message was accepted.
- Finding: nothing said who decides "needs Juniper", and it could become the most common email.
  - Fix: Orion's run says it in one line. A refused move sends no email. The same need mails once in 24 hours.
- Finding: gate emails do not raise the number that paces Orion's day.
  - Fix: kept, stated as a cost, and shown in Prime's frame and the daily view.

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
