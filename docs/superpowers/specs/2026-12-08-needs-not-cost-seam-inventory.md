# Needs, not cost: existing seam inventory

Status: inventory only, 2026-12-08. No design yet. Section 1 of the needs-not-cost drive design.
Partner doc: PR #4603 (motive from the mesh) cites this file instead of re-deriving it.
Every number below was read from live Postgres or code on 2026-12-08. Windows say 7 d or 14 d.

## Why this exists

Juniper, 2026-12-08: "the danger here is rebuilding a bunch of these seams that already exist."
Before the design adds any need, want or drive, each proposed piece maps onto a seam in this list.
Only the gap left over gets a new piece.

## The one-line answer

Wants can already be free text. Acts cannot. Several organs make open-ended wants (Prime concerns,
self-origin curiosity questions, reverie questions). Each of them ends in one of a few fixed act kinds.
Nothing measures a want that no act kind can serve. That is the closed menu Orion named on 2026-12-03.
Separately, Prime's needs never reach the market's value. So the market funds by cost alone.

## Inventory

| # | Seam | What it does | Where | Live use | Reaches market value? | Carries wants outside the menu? |
|---|---|---|---|---|---|---|
| 1 | Prime hunger needs | Four needs (horizon, surprise, connection, learning) with a drive 0..1 and a content line. Wake Prime to think. | `orion/prime/hunger.py` | 277 Prime thoughts, 14 d | **No.** Nothing in `orion/physiology` reads them. | No. They only wake Prime. |
| 2 | Learning progress | Forecast skill vs baseline, better/worse/flat. Feeds need 1's `learning`. | `services/orion-prediction/app/learning_progress.py:56` | 2 series only: `athena.cabinet_temp_c`, `office.temp_c` | Via need 1 only (so no). | No. **Today it is a thermostat, not competence.** |
| 3 | Prime concerns + contest | Held free-text concerns (promises, events). New ones displace old ones. | `orion/prime/intention.py`, `orion/attention/concern_contest.py` | 30 d concern bets: 20 displaced (15 "unscored held vs unscored new"), 12 dropped unresolved, 8 settled, 5 faded | No. | **Yes, as text.** But the contest has no score, and a drop records no reason. |
| 4 | Undertaking (take on / let go) | A concern becomes a durable run. | `orion/prime/intention_sources/`, family `durable.intention` (`hunger_from: want_opened`) | 10 intention closes, 14 d; 6 funded wants, 7 d | Yes, as one family. | Only through one act kind (an intention run). |
| 5 | Prime regulate charges | Prime slows or quickens a family: a bounded charge on its bids. | `orion/physiology/prime_charge.py` | Not counted here (UNVERIFIED) | **Yes: the only path from Prime into the price.** Bounded at 0.5, never a veto. | No. |
| 6 | Curiosity focus requests | Free-text questions queued for a curiosity run. | `curiosity_focus_request` | 14 d: 34 from reverie, 18 from self-questions, 6 from Prime, 3 from Juniper | Via the curiosity family. | **Yes, as text.** All end as one act kind (a curiosity run). |
| 7 | Reverie questions | Questions born in reverie. | `reverie_question`, `orion/situational/reverie_reader.py` | 108, 14 d | Indirect (via row 6). | Yes, as text. |
| 8 | Event wants | An unusual event posts a want with salience (its own percentile). | `orion/physiology/event_wants.py`, `choice.py:537` | 7 d: vision.ask 509, world_pulse_read 301, prime 64, few others | **Yes:** intensity = max(hunger, salience). | No. Event families are fixed. |
| 9 | Family weights | Learned weight per family from evidence: downstream use, Juniper engagement, endorsement. | `orion/physiology/weights.py` | Live; source (c) reads `personality_choice` (14 d: reading 802, prime 211, curiosity 59, outreach 46) | **Yes:** `net = weight x value_rank - prices`. | No. Per family. |
| 10 | Personality care | Text of a want vs Orion's tendencies (care), 20% holdback. | `orion/physiology/personality_values.py` | Binding since 2026-11-13 | Yes: value x (1 + 0.5 care). | No. |
| 11 | Consequence bets | An act bets on a consequence: `output_used`, `juniper_replied`, `promise_kept`. | `orion/grammar/output_used.py`, `grammar_acts.signal_id` | 14 d: artifact_produced 3,541; juniper_replied 352; juniper_answered 129; output_used 62; promise_kept 21 | Through weights (row 9) and outcome. | No. |
| 12 | Temporal-self surprise | Outcome surprisal >= ln 10 on another organ's experience. Feeds need 1's `surprise`. | `temporal_self_event.surprise_nats` | Live | Via need 1 only (so no). | No. |

## What the inventory says

1. **Value is flat because the bets are mostly "it ran".** 3,541 of about 4,100 graded acts in 14 d
   bet only that an artifact was produced (row 11). Their outcome is near 1.0, so value rank barely
   separates wants, and lane price decides (7 d: most deferrals are `lane:agent`).
2. **Prime's needs and the market do not meet.** The only Prime-to-market path is a bounded regulate charge (row 5).
   Needs (row 1) never enter value. This is the join the design must build. It is wiring, not a new organ.
3. **The closed menu is on the act side, not the want side.** Rows 3, 6 and 7 already make free-text
   wants. Each must become a curiosity run or an intention run. When none fits, the concern is
   displaced or dropped with no reason recorded (row 3: 32 of 45 in 30 d). That drop record is
   the existing place to measure "a want with no act". Do not build a new want table.
4. **The concern contest has no score.** 15 displacements in 30 d were "unscored held vs unscored new":
   a new promise always wins. The needs-to-value join should score this contest too.
5. **Learning progress is not competence yet** (row 2). PR #4603's swing D adds social series. Shared list:
   neither doc edits `SERIES` or the `NeedV1` list without the other.

## Not checked (UNVERIFIED)

- How often Prime actually sends regulate charges (row 5).
- (Answered 2026-12-08) Which want_ledger decisions bind: the producer says it (`.binding` suffix,
  `orion/physiology/binding.py:33`). 7 d: 1,334 of 5,677. `shadow` is true on every row.
- Whether a dropped concern was dropped because no act kind fits, or for another reason. No field says so today.
