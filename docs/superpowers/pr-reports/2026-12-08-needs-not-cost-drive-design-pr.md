# PR report: needs, not cost (design + seam inventory)

Partner design: PR #4603 (motive from the mesh). Implementation of the partner half: PR #4711. That doc owns WHICH gaps may start a need; this one owns HOW needs compete with cost.

## Summary

- Design only, no code. Two docs: a 12-row inventory of the seams that already exist, and the design built on them.
- Diagnosis: the body-economy market rations GPU time and doesn't want anything. Value is flat because most bets only say "it ran".
- Mechanism: an act's value = the drop in Orion's combined need (homeostatic RL, Keramati & Gutkin 2014) plus the learning progress of its own bets, minus prices and the cost of GPU time (Niv et al. 2007).
- Energy gets charged per act. Watt-hours are measured on ~75% of acts, but `choice.py:146` still marks energy unmeasured.
- Relief bets: an act states its chance of lowering a need, so a miss is an honest surprise. A long gap from an outside-set target may reach Prime, and becomes a question to Juniper when no act can serve it (agreed with PR #4603).
- Six questions for Juniper, with defaults.

## Outcome moved

None yet (design). Target: discretionary work is funded by the needs it relieves, not by queue length; retro leisure's funded share falls; drop in need per GPU-second beats the holdback arm.

## Current architecture

`orion/physiology/choice.py`: net = family weight x value rank - prices. Value rank = clock hunger x outcome. Prime's needs (`orion/prime/hunger.py`) only wake Prime. Energy price is pinned at its ceiling by the always-on body. See the inventory doc.

## Architecture touched

Docs only. The design proposes changes to orion/physiology, orion-durable-runs, the concern contest and the shared bet primitives (see "Files likely to touch").

## Files changed

- `docs/superpowers/specs/2026-12-08-needs-not-cost-seam-inventory.md`: the existing-seam inventory with live counts.
- `docs/superpowers/specs/2026-12-08-needs-not-cost-drive-design.md`: the design (design-mode headings, metric gate, proposal mode).
- `docs/superpowers/pr-reports/2026-12-08-needs-not-cost-drive-design-pr.md`: this report.

## Schema / bus / API changes

- Added: none (proposed only: `PhysiologyStateV1.needs`, `physiology_need_relief` table, `GET /physiology/relief`).
- Removed / Renamed / Behavior changed: none.
- Compatibility notes: n/a.

## Env/config changes

- None. `.env_example` not touched.

## Tests run

```text
git diff --check: clean. Docs only; no test suite applies.
```

## Evals run

```text
None. The design names the evals (need_relief_replay, extended replay_body_economy) for Patches 1-4.
```

## Docker/build/smoke checks

```text
Not applicable (docs only).
```

## Review findings fixed

- Finding (PR #4603 author): M6 claimed Prime would see `unserved_need` through hunger's surprise read; that read only takes outcome surprisals of a stated p.
  - Fix: dropped the new event kind and the percentile. M6 = relief bets with a stated p.
  - Evidence: `orion/prime/hunger.py:263` `is_outcome_surprisal`.
- Finding (PR #4603 author): pricing by bet information.
  - Fix: epistemic term = learning progress of the family's bet series, not entropy (noisy-TV problem).
- Finding (my data check): concern bets cannot carry a chronic need. 47 Prime `predict` rows in 30 d, mean stated p 0.15, 0 of 448 rows at >= ln 10.
  - Fix: Q6, the deficit-vs-preference rule now shared with PR #4603.
- Orion round 1 (8 questions): energy scalar and units, NULL/0 Wh, epistemic term 0 until series exist, multiple-comparison guard (Benjamini-Hochberg), binding read from the producer, live concern origins. Fixed in 86ad9c77cd.
- Orion round 2 (7 questions): binding authority, trace column, prior-only fallback, readonly grant, acceptance on obeyed decisions. Fixed in 1e4dfc9374.
- Orion round 3 (6 questions, keep-up run): energy charged at bid from the family's history and checked per decision; slot-seconds from `grammar_acts.cost_json`, not `gpu_pool_events`; stratified test with minimum n; promise concerns stay never-displaced under M7; guard 1 switches on in Patch 5 and `turn_who` already exists; grant files named (hand-applied).
- No code-review subagent ran: there is no code.

## Restart required

```text
No restart required.
```

## Risks / concerns

- Severity: medium. Concern: a relief estimate learned from a confound funds a family forever. Mitigation: matched controls, shrinkage to 0, 20% holdback, significance test.
- Severity: medium. Concern: guard 1 removes horizon wakes for Orion-authored concerns; horizon wakes Prime most. Mitigation: count held concerns by origin before shipping (UNVERIFIED today).
- UNVERIFIED: which want_ledger decisions bind (every row says shadow=t); how often Prime sends regulate charges.
- Partner swing B (juniper.page_help series) is BLOCKED: no route returns prompt-side logprobs (PR #4711). This design does not depend on it; the epistemic term uses per-family bet series.
- Issues opened: issue #4717 (per-act energy never charged), issue #4718 (want_ledger.shadow always true), issue #4740 (no watt-hours for topic_foundry.run and hub.retro_leisure). Closed: none.

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/4696

🤖 Generated with [Claude Code](https://claude.com/claude-code)
