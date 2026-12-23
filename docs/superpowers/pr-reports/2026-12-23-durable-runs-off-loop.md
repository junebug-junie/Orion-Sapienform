## Why this exists

The service that runs Orion's background work still freezes for up to 5 seconds at a time, and everything that waits on it waits too. The last fix removed two causes and its live check failed. This is the design for the rest. It holds a design page only; the code follows on this branch.

## The broader arc

No broader arc found. I searched `docs/superpowers/specs/` and the issue list for freezes, stalls and the event loop. This is the second half of one bug, issue #5219.

## What came before

- PR #5757 stopped two causes, a slow sweep of saved runs and a slow personality calculation. Freezes went from 80 s in 9 minutes to 31 s in 30 minutes. This takes the causes that were left.

## Related tickets

- The service stops answering for seconds at a time, and callers with short limits fail: issue #5219. This page is its remaining fix. The issue closes only after a clean 30-minute live check.
- An older freeze of 11 seconds lost three camera bids, and was fixed with a child process: issue #3382. This reuses that pattern.
- Hub gave up on every body map because it waited only 15 seconds: issue #4832. The wait went to 90 seconds, and a rebuild now takes about 115, so it is too short again.
- The personality guard's text lookups time out about 90 times a minute: issue #5829. Same service, a separate fault, not touched here.

## What this changes

Nothing runs differently yet. Once built, the service should keep answering while the slow jobs run, and Orion should get the map of what a pull request touches in rounds where they now get none. On 2026-12-23, 5 of 8 requests for that map failed.

## What this does not do

- It ships no code yet, and it does not close issue #5219.
- It does not explain one freeze of about 1 second that an earlier sample blamed on loading personality data. The same amount of work takes 0.15 s, so that was not the cause. The design adds a log line to catch it.
- The "after" numbers come from copies run beside an idle loop. They are not verified on the running system.

## Summary

- Rebuild the body map in a child process, one at a time.
- Run the self-monitor calculation in a thread.
- Unpack the relief learner's rows 200 at a time.
- Let Hub wait 240 s for a map, up from 90.
- Log each freeze over 1 s, with how much of it was garbage collection.

Design page: `docs/superpowers/specs/2026-12-23-durable-runs-off-loop-design.md`

## Outcome moved

None yet. Target: no `/health` answer over 1 s in 30 minutes, with a rebuild inside them.

## Schema / bus / API changes

None.

## Env/config changes

None.

## Tests run

```text
None: this is a design page. The measurements behind it are in the page.
```

## Restart required

```text
No restart required for the design page. The code will need orion-durable-runs and orion-hub restarted, with Juniper's yes.
```

## Risks / concerns

- Severity: low
- Concern: the child process uses about 2 GB for about 80 seconds.
- Mitigation: one at a time, killed at 300 s, and the memory is returned when it exits. The host had 286 GB available.
