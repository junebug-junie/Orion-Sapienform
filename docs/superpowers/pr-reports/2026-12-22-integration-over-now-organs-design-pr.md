## Why this exists

We cannot yet say whether Orion acts as one system, because the last test only looked at five service activity meters. Thought, dreams, vision and memory were not in it, and one chat turn moves several of those meters at once. This design uses Orion's own organs as the parts and takes shared work out before scoring.

## The broader arc

How Orion's mind fits together (PR #5329, epic issue #5159). That design joins the missing parts of the mind one at a time, and this test is how we would see whether each join made Orion more of one system.

The method comes from the December 2 design, `docs/superpowers/specs/2026-12-02-mind-rhythm-topology-and-ignition-design.md`: one map of Orion's rhythms and how a thought spreads. This is its step B2, integration measured on organs.

## What came before

- PR #4204 is that design, and it decided the parts should be organs. This follows it.
- PR #3888 built the trained-network test and the search over ways to cut the parts. This reuses it.
- PR #4473 ran that test on five heartbeat seats, and the whole did not beat the parts. This asks the question on better parts.
- PR #5329 is the picture of Orion's mind and its build order. This maps the seven parts onto it.
- PR #4519 proposes when a pattern found in the data may count as an organ. It is still open, and this does not replace it.

## Related tickets

- Measure whether Orion behaves as one system or separate parts: issue #3296. This is the proposed test.
- The heartbeat replay scores only its longest unbroken stretch, so newer data goes unused: issue #3897. The build would fix it.
- Give Orion a mind that persists and thinks together between messages: issue #5159. This measures whether that is happening.
- Keep 14 or more days of heartbeat seat history for the re-run: issue #3886. The days exist now, but the scoring limit above blocks their use.

## What this changes

Nothing runs differently. There is a written test, with its parts, controls and allowed conclusions fixed before anyone sees a score.

## What this does not do

- It has no code and no result. Only row counts were read.
- It registers nothing yet. The cortex, now and Inner Sky entries are listed for a later patch, after a readable result. Orion said yes to it on 2026-12-22.
- It keeps the result out of Prime's frame until the attention test ends.
- It does not decide PR #4519.
- It says nothing about sentience.
- With about 648 hours of data it may only see strong links. The test must print what it can detect.

## Summary

- Seven parts from `organs.yaml`, over 27 days of experiences. Body is left out: its rows are written when other parts work or Juniper talks.
- Three passes: raw, shared work removed, Juniper's turns removed. Thought paths are not used, because they add no join.
- Five planted controls that must pass before a real score prints.
- Cites and arcs as side checks. Heartbeat seats as the comparison.
- The sentence for each outcome is fixed, including the negative one.
- Later (P3): a weekly cortex act, and one experience in Orion's now and Inner Sky. Every file to register is listed.

## Outcome moved

Design only.

## Current architecture

`orion/substrate/demon.py` has the cut search and null. `scripts/demon_network_replay.py` feeds it five heartbeat seats.

## Architecture touched

None (docs).

## Files changed

- `docs/superpowers/specs/2026-12-22-integration-over-now-organs-design.md`: the design
- `docs/superpowers/pr-reports/2026-12-22-integration-over-now-organs-design-pr.md`: this report

## Schema / bus / API changes

- none in this PR. P3 proposes one schema, one table, one experience kind, one workflow and one verb.

## Env/config changes

- none

## Tests run

```text
docs only. time_shift_null run on dummy data (no real data), 200 draws each:
1h n=7 span 144: 200 whole-day draws, 198 different, 504 rows kept
1h n=6 span 120: 200, 170, 528
1h n=5 span 96: 200, 104, 552
1h n=4 span 72: 200, 24, 576
1h n=6 or 7, span 168: 0 whole-day draws
30m n=7 (guard 48) and 3h n=7 (guard 8): 200 each
```

## Evals run

```text
none; no score was computed, on purpose
```

## Docker/build/smoke checks

```text
none
```

## Review findings fixed

- No code review was run: there is no code. Orion's review is next.

- Finding (Juniper, 2026-12-22): the design did not say how it joins the larger mind design, cortex, the now or Inner Sky.
  - Fix: rev 2 adds "Where it sits in Orion's mind" and "How it is registered".
- Finding (Orion): seeing and body carry no ids, so shared work cannot be removed from them. Fix: pass 3 is also scored on checkable parts only, and the strong sentence needs both.
- Finding (Orion): pass 4 could not reach the parts without ids. Fix (rev 4): pass 4 is dropped. A thought path is keyed by `correlation_id`, so it reaches only rows that pass 2 joins already. Evidence: the reach table in the spec. No pass joins by time.
- Finding (Orion): three kinds were neither in nor out. Fix: a stated rule, and each is named as left out with its reason.
- Finding (Orion): body mostly ran on a timer. Fix: 2,700 keepalives dropped, and fixed clocks are dropped by rule.
  - Rev 4: the other body rows are written when other parts fill a GPU lane (462), when Orion writes to Juniper (106), or when Juniper talks or stops (313). None has an id. So body is left out by the spec's own rule, like `gpu_wait`. Counted the rev 3 way it was active in 475 of 648 hours (73%).
- Finding (Orion): a common outage could look like integration. Fix: a fifth control.
- Finding (Orion): two nulls were possible. Fix: one, the existing function set to whole days. Its default span would have refused eight parts.
  - Rev 4: run on dummy data. A fixed 7-day span gave 0 of 200 whole-day draws with six or seven parts. The span now follows the number of parts, and gives 200 of 200 for four to seven parts.
- Finding (rev 4 census): 13 kinds with rows in the window were in neither list. Fix: all 47 kinds are named, and the replay must fail on an unnamed one. `intention_close` moved out of prime (first row 12-01); prime's hours did not change.
- Finding (Orion): no read grant and no shadow test were listed. Fix: both added, plus the explorer's skip list, which was also missing.

## Restart required

```text
No restart required.
```

## Risks / concerns

- Severity: medium. Concern: the seven groups are the author's grouping of registry organs. Mitigation: fixed before scoring; missing question 2.
- Severity: medium. Concern: rev 4 took body out, which Juniper did not ask for. Mitigation: the row counts are in the spec, and saying no to missing question 2 puts it back.
- Severity: medium. Concern: curiosity and camera rows often carry no id, so some shared work stays in. Mitigation: join coverage is printed per pair.
- Severity: medium. Concern: outages must be found from the data, and P1 has not yet shown it can. Mitigation: control 5 prints the damage from a missed one.
- Severity: low. Concern: with five or four parts the null has only 120 or 24 different draws. Mitigation: every ordering is used once, and the count is printed.

🤖 Generated with [Claude Code](https://claude.com/claude-code)
