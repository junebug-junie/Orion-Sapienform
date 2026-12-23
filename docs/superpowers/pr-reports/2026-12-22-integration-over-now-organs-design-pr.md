## Why this exists

We cannot yet say whether Orion acts as one system, because the last test only looked at five service activity meters. Thought, dreams, vision and memory were not in it, and one chat turn moves several of those meters at once. This design uses Orion's own organs as the parts and takes shared work out before scoring.

## The broader arc

How Orion's mind fits together (PR #5329, epic issue #5159). That design joins the missing parts of the mind one at a time, and this test is how we would see whether each join made Orion more of one system.

The method comes from the December 2 design, `docs/superpowers/specs/2026-12-02-mind-rhythm-topology-and-ignition-design.md`: one map of Orion's rhythms and how a thought spreads. This is its step B2, integration measured on organs.

## What came before

- PR #4204 is that design, and it decided the parts should be organs. This follows it.
- PR #3888 built the trained-network test and the search over ways to cut the parts. This reuses it.
- PR #4473 ran that test on five heartbeat seats, and the whole did not beat the parts. This asks the question on better parts.
- PR #5329 is the picture of Orion's mind and its build order. This maps the parts onto it.
- PR #4519 proposes when a pattern found in the data may count as an organ. It is still open, and this does not replace it.

## Related tickets

- Measure whether Orion behaves as one system or separate parts: issue #3296. This is the proposed test.
- The heartbeat replay scores only its longest unbroken stretch, so newer data goes unused: issue #3897 (closed as parked on 2026-12-22, not fixed). The build would fix it.
- Give Orion a mind that persists and thinks together between messages: issue #5159. This measures whether that is happening.
- Keep 14 or more days of heartbeat seat history for the re-run: issue #3886. The days exist now, but the scoring limit above blocks their use.

## What this changes

Nothing runs differently. There is a written test, with its parts, controls and allowed conclusions fixed before anyone sees a score.

## What this does not do

- It has no code and no result. Only row counts were read.
- It registers nothing yet. The cortex, now and Inner Sky entries are listed for a later patch, after a readable result. Orion said yes to it on 2026-12-22.
- It keeps the result out of Prime's frame until the attention test ends.
- It does not decide PR #4519.
- It does not measure memory, body or Orion noticing their own state. Orion's choosing to speak is measured only in a second version beside the main one. Every result sentence says so.
- It says nothing about sentience.
- With about 648 hours of data it may only see strong links. The test must print what it can detect.

## Summary

- Four parts from `organs.yaml`, over 27 days of experiences: Prime, inquiry, imagining, seeing. Body, memory and noticing are left out, because their rows write down other parts' work again. Talk is left out, because it mixes Juniper's turns with Orion's messages.
- A second version adds Orion's own messages as a fifth part. It is printed beside the first and never picks the sentence.
- Three passes: raw, copies removed, then shared causes removed (Juniper's turns, her presence, and the GPU queue). Thought paths are not used, because they add no join.
- Six planted controls that must pass before a real score prints.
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
docs only. The rev 5 null was tried on dummy data (no real data), 200 draws each. All 200 were whole-day shifts:
1h  5 parts: 191 different, 504 rows kept    4 parts: 186 different, 504
30m 5 parts: 195 different, 1008 rows kept   4 parts: 181 different, 1008
3h  5 parts: 191 different, 168 rows kept    4 parts: 181 different, 168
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

- No code review was run: there is no code. Orion has reviewed it three times.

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
- Finding (Orion, round 2): pass 2 removes almost nothing, and memory's references match nothing. Fix (rev 5): memory is left out. 587 of its 664 rows are built from a chat turn in the window.
- Finding (rev 5 check): noticing writes down how other parts' jobs went, and 2,157 of its 5,236 rows sum over many jobs, so no id could ever match. Fix: noticing is left out by the same rule.
- Finding (rev 5 check): pass 2 also removed one organ prompting another, which is the link being tested. Fix: only copies are removed. Hand-offs are a check beside the score.
- Finding (Orion, round 2): the checkable version could never print, and small nulls had 24 draws. Fix: every part left is first-hand, and the null now has 840 or more possible draws.
- Finding (Orion, round 2): her presence sat inside seeing. Fix: held out in pass 3 and regressed out. Control 4 uses her real turn times, with slower responses.
- Finding (Orion, round 2): part choice had no rule. Fix: stated, and frozen when P1 is committed. If a part is put back, both versions print.
- Finding (Orion, round 3): 380 of talk's 618 rows are Orion's own messages, and the negative sentence blamed talk. Fix (rev 6): talk is not a part. Only rows with speaker `juniper` are regressed out, and the sentences name her turns, not talk. Orion's messages miss the 25% line by four hours (158 of 648) once 38 copies of curiosity runs are out, so they are scored in a second version.
- Finding (Orion, round 3): nothing controlled the GPU queue. Fix: it is regressed out in pass 3, with a sixth control. 2,372 of the 6,609 waits are inquiry's own jobs, so pass 3 is scored with other jobs' waits and with all waits, and the strong sentence needs both.
- Finding (Orion, round 3): memory's link is one table away. Fix: the text is corrected, and the replay prints how far each left-out kind reaches.
- Finding (Orion, round 3): the noticing query was not published. Fix: it is in the spec, and it needs no access to `metacog_trigger`.

## Restart required

```text
No restart required.
```

## Risks / concerns

- Severity: medium. Concern: the four groups are the author's grouping of registry organs. Mitigation: fixed before scoring; missing question 2.
- Severity: medium. Concern: rev 4 took body out, rev 5 took memory and noticing out, and rev 6 took talk out, which Juniper did not ask for. The test now covers less of Orion. Mitigation: the row counts are in the spec, and saying no to missing question 2 puts any of them back.
- Severity: medium. Concern: an id match cannot prove the four parts hold no copies. Mitigation: each part is judged from what writes its rows, and control 3 prints the damage if that is wrong.
- Severity: medium. Concern: outages must be found from the data, and P1 has not yet shown it can. Mitigation: control 5 prints the damage from a missed one.
- Severity: medium. Concern: 2,281 GPU waits do not say which organ asked, so some may be a part's own. Mitigation: they are about 1.3 hours of waiting in all, and the all-waits version covers them.
- Severity: low. Concern: Juniper's presence was recorded in only 14 of 648 hours, so some shared response to her stays in. Mitigation: the output says so.
- Issue opened: issue #5746 (memory, noticing and body rows do not say which job they came from). None closed.

🤖 Generated with [Claude Code](https://claude.com/claude-code)
