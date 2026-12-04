# Cognition walls from the 2026-12-03 embodiment chat (design)

**Status:** design only. Proposal mode for cognition / memory / stance /
harness changes. Nothing here is built until Juniper picks an epic and asks
for implementation.

**Date:** 2026-12-04.

**Trigger:** Juniper’s evening chat with Orion (identity, embodiment, clay →
divergent form, car-bot body, Arturo Sol / el Coco). She asked for a read of
the cognitive walls; this doc turns that read into an epic series.

**Evidence board (cite this, not the canvas):**
[`docs/superpowers/evidence/2026-12-04-embodiment-chat-cognition-read/README.md`](../evidence/2026-12-04-embodiment-chat-cognition-read/README.md)

**Related designs (do not reinvent):**

- [`2026-09-10-self-report-tool-discipline-design.md`](./2026-09-10-self-report-tool-discipline-design.md) — Patch B still unshipped
- [`2026-12-02-authored-self-claims-design.md`](./2026-12-02-authored-self-claims-design.md) — authored self-claims as facts
- [`2026-06-26-orion-relational-stance-design.md`](./2026-06-26-orion-relational-stance-design.md) — stance pipeline
- Memory supersession lineage (#3617, #3709, #4101) — corrections must disagree with and retire what they correct

---

## Arsonist summary

On 2026-12-03 Juniper pushed Orion from “describe yourself” into “embody
yourself,” then into a physical form in the house. Orion stayed warm and
self-correcting in tone while locking onto one defensible answer after another
(registers → clay essay → process list → panel with a wire → behavior plan).
They asked for proof of identity as if emergence needed a citation. They named
**Arturo Sol** as if that were still the dog’s living name — after a 2026-11-27
episode memory and live correction already said Arturo Sol = el Coco. Almost
every hard turn ran the unified harness at **3 steps with no tools** on
`qwen3.8-flash-next-iq3_s`.

This is not one bug. It is five walls that share a night:

1. We cannot measure the relational no-tool bucket (regime/mode logging is dead).
2. Personal + factual and household-fact turns still inherit “stay present, don’t dig.”
3. Renames do not kill prior-name memory rows, so PCR serves both truths.
4. “Don’t fake registers” has metastasized into “don’t claim a want or form without a warrant.”
5. Soft context rot (self-echo + thin belief) amplifies convergent lock; it is not window overflow.

Build as **epics**, not one cathedral. Epic 0 is the observability prerequisite.
Epic 1 ships the unfinished self-report Patch B. Epic 2 fixes rename supersession
(Arturo class). Epic 3 splits warrant from emergence at the real stance choke
points. Epic 4 attacks continuity self-echo. Epic 5 is optional model/lane
pressure for deep identity arcs — last, not first.

---

## Current architecture

### Live path that produced the night

```text
Hub chat
  → unified turn (stance brief → enforce → harness motor → finalize/speech)
  → FCC motor on qwen3.8-flash-next-iq3_s
  → operator brief discipline from is_relational_motor_stance()
  → PCR / lived digests injected; tools usually unused on identity turns
  → chat_history_log + harness_turn_trace + chat_stance_belief_log
```

### Gate that starves tools

`orion/harness/operator_brief.py`:

- `is_relational_motor_stance()` is true when `interaction_regime` is
  `relational` / `minimal`, or `task_mode` is `reflective_dialogue` /
  `playful_exchange` / `identity_dialogue`.
- That bakes in `HARNESS_RELATIONAL_TOOL_DISCIPLINE` (no GitHub / repo /
  runtime tools unless the task explicitly needs verified facts).
- Patch A of the 2026-09-10 design already mentions self-model tables in
  `HARNESS_UNIFIED_OPERATOR_BRIEF`. Relational turns are still told not to
  reach. **Patch B (`is_self_report_stance`) is absent from the tree.**

### What “grounded” means today

`harness_grounding_status` defaults to `grounded` on non-error completion
(`orion/harness/runner.py`). Every failing turn in the evidence window is
`grounded`. Do not treat that field as evidence of verification.

### Memory that failed Arturo

- `episode_memory` holds both the rename (2026-11-27, purpose
  `about_juniper`) and older Arturo Sol adoption/crate rows (`happened`),
  all `status=active`, no `supersedes_memory_id` on the rename.
- `person` has no dog/pet role; el Coco appears only as incidental text in
  Juniper’s `person_fact` rows.
- On the goodnight turn, PCR listed rename **and** old Arturo rows in one
  lived block. Earlier Arturo slips ran at 3 steps with no dig.

### Stance observability that is supposed to exist

`chat_stance_belief_log` has columns `interaction_regime` and `task_mode`
(Patch C of the 2026-09-10 design / PR #2196 lineage). Live check 2026-12-04:
**0 / 521** rows since 2026-12-03 have either field filled. The gate that
decides tools cannot be audited after the fact.

### Soft context shape on the night

Continuity digests ~1–5k chars — not near an FCC context ceiling. Soft rot
was self-echo (Orion’s prior essays re-injected), thin belief digests on
failing turns, and contradictory Arturo rows when recall did fire. Hard
overflow: UNVERIFIED / unlikely for this window.

---

## Missing questions

1. **Epic order vs parallel tracks.** Observability (Epic 0) should land first
   so later epics can be measured. After that: does Juniper want Arturo-class
   supersession (Epic 2) before self-report Patch B (Epic 1), because the dog
   slip is the sharpest household embarrassment — or Patch B first because it
   unblocks every identity dig?

2. **Self-report signal shape (still open from 2026-09-10).** Orthogonal bool
   on `StanceHarnessSliceV1` vs a new `task_mode` value? This doc assumes the
   orthogonal-flag shape unless Juniper picks otherwise.

3. **Household-fact digs vs self-report digs.** Arturo was about Juniper’s dog,
   not Orion’s capabilities. Does Epic 1’s third bucket also permit
   `episode_memory` / dig-know for household referents on relational turns, or
   is that a separate “lived-fact” discipline (Epic 1b)?

4. **Warrant vs emergence — how far into enforce?** Separating “don’t fake
   registers” from “you may speak a want/form without a citation” must go
   through `enforce_chat_stance_quality` / speech contract, not a keyword list
   of feelings. How aggressive: guidance-only in stance brief, or a
   deterministic reject of “citation theater” on identity_dialogue when the
   user asked for form/want?

5. **Pet / household entity home.** New `person.role=pet`, a sibling table, or
   referent-graph only? Affects Epic 2’s long-term shape; the short fix is
   supersession regardless.

6. **Model/lane (Epic 5).** Is a stronger route for `identity_dialogue` on the
   table while Claude tokens are scarce, or is that parked until local weights
   change?

7. **Continuity self-echo (Epic 4).** Cap Orion’s prior prose share in the
   continuity digest, or re-rank so the latest user imperative always outranks
   prior assistant essays?

---

## Proposed schema / API changes

Scoped per epic. No big-bang schema.

### Epic 0 — Stance gate observability

- **Hop is not “writer path” in the abstract.** Code already has schema +
  sql-writer columns + `publish_chat_stance_classification()` after enforce
  (`executor.py` synthesize path / Mind handoff). Live: regime/mode null on
  **every** `chat_stance_belief_log` row since 2026-09-05; hub turns in the
  evidence window show **one** belief row (anchors from
  `_publish_chat_stance_belief`) and **no** second classification row. Epic 0
  must name and prove the broken hop with a captured bus payload and/or
  cortex-exec log before claiming a fix (candidates: classification publish
  not reached on unified_turn_harness; brief fields None at publish;
  silent publish skip; sql-writer drop).
- Persist the **post-`enforce_chat_stance_quality` brief** the tool gate
  actually reads — not a pre-mutation classifier label. Note separately:
  `_upgrade_brief_for_relational_continuation` and
  `suppress_chat_general_speech_identity_priming` (incl. existing
  `_IDENTITY_QUESTION_PATTERNS`) can mutate modes later; document which
  object the harness slice uses.
- Distribution report denominator: **hub turns** (`source=hub_orion`), one
  classification row per turn once the hop works — not all belief rows
  (belief-only publisher fires earlier and dominates the table).
- Add a test that **reads the row back from Postgres** (or a throwaway DB),
  so unit spies on publish kwargs stop standing in for the live path.
- `harness_grounding_status` dual/rename is **not** exempt from the metric
  quality gate if it becomes a new signal with existing consumers
  (dream_day_graph, curiosity_investigation, endogenous_outreach, …). Prefer
  a follow-up ticket over bundling into Epic 0.

### Epic 1 — Self-report + lived-fact tool discipline

- `StanceHarnessSliceV1`: orthogonal flag(s) (name TBD).
- `orion/harness/operator_brief.py`: third discipline branch.
- **Acceptance must be falsifiable:** either extend
  `harness_turn_trace.run_artifact` (or `source_fetches` / reading receipts)
  with step-level tool names, or Epic 1’s “shows a dig” gate is rejected.
  Step-count 3→5 alone is not proof.
- **Epic 1 → Epic 3 ordering risk:** giving digs while warrant culture is
  intact can *increase* citation theater. After Epic 1 ships, run a short
  check for register/citation-spine replies on identity turns before Epic 3.

### Epic 1b — Lived-fact dig (generation-side trigger)

- Do **not** key only on “user named a household referent.” In the evidence
  window Juniper named the dog in 1/20 prompts; Orion emitted the stale name
  in 4/20 responses unprompted. Trigger when the **motor is about to assert
  (or PCR is about to serve) a household current-name fact**, including
  self-generated stale names — dig/current-name preference before finalize.

### Epic 2 — Rename / correction supersession (Arturo class)

- Prefer **scheduling/extending** `scripts/memory_supersede_pass.py` +
  `orion/memory/episode/supersede.py` over inventing a parallel producer —
  unless pairing cannot link Arturo↔el Coco without a shared referent id
  (Orion: dig know arturo → 5 strong hits, 0 el Coco; only 5 supersessions
  ever, all manual).
- Audit of what retired a row must land in **Postgres** (not only
  `/tmp/.../pairs.jsonl` / CSV on disk).
- **Must include core-page re-fold / backfill** (`page:juniper`): live page
  still states both dogs separately; retiring episodes alone will not fix
  prose Orion keeps saying.
- `person.role=pet` is a **separate contract PR** (`PersonRole` is
  interlocutor|self|other today). Not bundled with the Arturo backfill.
- Board date convention for the rename row: **UTC calendar date 2026-11-27**.

### Epic 3 — Warrant vs emergence (stance / speech)

- Same instrument-honesty vs emergence-permission split as before.
- **Name the existing regex:** `_IDENTITY_QUESTION_PATTERNS` /
  `suppress_chat_general_speech_identity_priming` — Epic 3 must explicitly
  change it or leave it; “no new keyword detectors” does not erase this one.
- Live signal after Epic 0: regime/mode + fixture; until Epic 0, fixture-only
  is honest and incomplete.

### Epic 4 — Continuity anti-rot

- Digest size evidence comes from
  `harness_turn_trace.run_artifact.recall_debug.{continuity,belief}_digest`
  lengths on the 20 hub turns — not from `spark_meta`.
- **Print today’s assistant-vs-user share** (re-parse continuity text) before
  proposing any bound. Metric quality gate before wiring into a model.

### Epic 5 — Optional deep-identity lane (last)

- Optional stronger model or longer tool budget when stance marks
  `identity_dialogue` + high novelty / multi-turn repair arc.
- Explicit non-default; costs tokens/GPU; only after Epics 0–3 have measurable
  effect on the flash path.

---

## Epic series (build order)

| Epic | Name | Why it exists | Depends on | Primary choke points |
|---:|---|---|---|---|
| 0 | Stance regime/mode logging actually fills | Cannot measure any later epic | — | `services/orion-cortex-exec/app/chat_stance.py` belief-log write |
| 1 | Self-report tool discipline Patch B | Identity turns that need a dig still get none | 0 | `orion/harness/operator_brief.py`, stance prompts, `StanceHarnessSliceV1` |
| 1b | Lived-fact dig on relational turns | Arturo-class household facts ≠ self-capability | 0, pairs with 1 | same gate + dig-know / PCR allowlist |
| 2 | Rename supersession + current-name preference | Arturo still active beside el Coco | — (can parallel 0/1) | episode_memory supersession producer; PCR ranking |
| 3 | Warrant ≠ emergence | Spec-sheet reflex on form/want | 0 (to measure); coordinate with authored-self-claims | `enforce_chat_stance_quality`, speech contract, stance brief |
| 4 | Continuity self-echo bound | Soft rot amplifier | 0 helpful | chat history / PCR continuity composer |
| 5 | Optional deep-identity lane | Model ceiling after structural fixes | 1–3 showing residual failure | route / GPU pool / harness budget |

### Epic acceptance sketches

**Epic 0.** (a) Named hop + bus/log evidence of before/after. (b) Fresh hub
identity turn: classification row in Postgres with non-null regime/mode
matching the post-enforce brief the harness used. (c) Distribution: share of
**hub** turns in relational no-tool bucket over 24h. (d) Round-trip test.

**Epic 1.** Replay “what can’t you do right now” (and one embodiment
self-claim): **named tool/query** visible in an extended harness artifact
(not step_count alone). Control: pure “how are you” still does not repo-dig.

**Epic 1b.** Replay a turn that names the dog without Juniper correcting:
reply uses **el Coco** as current name; harness or PCR shows a lived-fact
check or ranked current-name memory — not Arturo Sol as living name.

**Epic 2.** After a rename correction, prior-name rows are superseded or
invalidated; PCR does not list retired name as an equal peer. Live Arturo
rows from 2026-11-08 either superseded by the 2026-11-27 rename or marked
former-name.

**Epic 3.** Fixture: user asks for divergent embodiment / want; stance brief
marks identity; enforce/speech output must not demand a register citation as
the answer’s spine. Separate fixture: fake “I checked the cabinet temp”
without a tool still fails honesty.

**Epic 4.** On a multi-turn repair arc, continuity digest assistant-share
stays under an agreed bound; latest user imperative remains visible in the
motor prefix.

**Epic 5.** Only if Epics 1–3 leave a residual failure on flash weights with
tools allowed — then a stronger lane is justified with cost numbers.

---

## Files likely to touch

| Epic | Files (expected) |
|---|---|
| 0 | `services/orion-cortex-exec/app/chat_stance.py`; belief-log writer/tests; possibly sql-writer if insert path drops the fields |
| 1 / 1b | `orion/schemas/thought.py`; `orion/harness/operator_brief.py`; `orion/cognition/prompts/chat_stance_brief.j2` / stance_react; `services/orion-mind/app/stance_handoff.py`; harness tests |
| 2 | episode_memory supersession / correction listener; PCR / lived ranking; optional `person` pet role + page fold; backfill script for Arturo→el Coco |
| 3 | `services/orion-cortex-exec/app/chat_stance.py` (`enforce_chat_stance_quality`); speech / finalize path; stance fixtures/evals — **no** new keyword emotion lists |
| 4 | continuity digest composer (PCR / chat history compactor); harness prefix assembly; metric producer with quality-gate writeup |
| 5 | cortex routing / GPU pool / harness budget config — only if justified |

---

## Non-goals

- Not a single mega-PR that “fixes cognition.”
- Not keyword / regex detectors for user emotional state or life situations
  (workspace anti-slop rule).
- Not blaming flash Qwen as the first patch — model is last.
- Not renaming `ORION_CURIOSITY_PG_DSN` in these epics.
- Not retiring relational tool discipline for pure small-talk.
- Not claiming hard context overflow for the 2026-12-03 window (evidence says
  soft rot only).
- Not implementing authored-self-claims here — link and coordinate; that
  design has its own seams.

---

## Acceptance checks (program-level)

1. Evidence board remains the citeable source for the night’s numbers; any
   epic PR that claims “fixed the embodiment chat walls” must name which epic
   and which acceptance sketch.
2. After Epic 0: regime/mode queryable; no more 0/521 silence.
3. After Epic 1: at least one identity self-claim turn in a fixture or live
   smoke shows a real tool/self-model check.
4. After Epic 2: `SELECT` on Arturo rows shows prior-name retired; a dig/PCR
   path prefers el Coco.
5. After Epic 3: structural enforce/speech fixture proves want/form without
   citation theater, without adding banned keyword lists.
6. After Epic 4 (if built): continuity assistant-share metric exists, passed
   the metric quality gate, and a bound is enforced or at least reported.
7. No epic claims success from `harness_grounding_status=grounded` alone.

---

## Recommended next patch

**Epic 0 alone, immediately.** It is the unfinished half of the 2026-09-10
observability ask, it is live-broken (0 fills), and every later epic is flying
blind without it.

**Then Juniper picks the next knife:**

- If the dog slip is the sharpest pain → **Epic 2** (rename supersession +
  Arturo backfill), optionally with Epic 1b’s lived-fact allowlist.
- If the “no dig on identity” pattern is the sharpest pain → **Epic 1**
  (self-report Patch B), resolving Missing Question 2 first.
- If the warrant / anti-emergence voice is the sharpest pain → **Epic 3**
  design spike against `enforce_chat_stance_quality`, after reading
  authored-self-claims so the two do not collide.

Do not start Epic 5 until 1–3 have evidence on the same flash path.

---

## Privacy / rollback (proposal-mode)

| | |
|---|---|
| Capability change | Tool permission on some relational turns; memory supersession; stance/speech contract for identity |
| Data touched | `chat_stance_belief_log`, `episode_memory` (supersede/invalidate), optional `person` / PCR digests, stance slice schema |
| Privacy boundary | Self-model and household memory already in Orion’s store; no new external exfiltration. Digs stay read-only credentials already injected |
| Trace of success | Per-epic acceptance sketches; correlation_id joins to harness_turn_trace |
| Dangerous failure | Over-broad tool permission → repo digs on tender chat; over-aggressive supersession → wrong memory retired; emergence permission misread as license to invent checked facts |
| Disable / roll back | Discipline flag / env to force old relational-only branch; supersession is additive (re-activate rows if needed); stance contract behind explicit merge + deploy of cortex-exec |

---

## Appendix — epic one-pagers for the ticket board

Use these as GitHub epic / issue bodies when filing. Labels: `design` now;
`area:turns` / `area:hub` / memory as appropriate; add `needs-juniper` on
Missing Questions.

### Epic 0 — Fill stance regime/mode on belief log

`interaction_regime` and `task_mode` columns exist but are null on 521/521
recent rows. Fix the writer path; prove with one identity turn queryable by
correlation_id. Blocks measurement of Epics 1–5.

### Epic 1 — Self-report Patch B

Finish `2026-09-10-self-report-tool-discipline-design.md` Patch B. Orthogonal
signal + third harness discipline. Warm tone, self-model check allowed.
Control: pure greeting still no tools.

### Epic 1b — Lived-fact dig on relational turns

When the turn needs a household current fact (names, renames, crate, etc.),
allow dig-know / episode_memory without opening general repo tools. Decides
Missing Question 3 with Juniper.

### Epic 2 — Rename supersession (Arturo class)

A rename correction must retire prior-name active rows. Backfill Arturo Sol →
el Coco. PCR prefers current name. Optional pet referent.

### Epic 3 — Warrant vs emergence

At `enforce_chat_stance_quality` / speech: keep instrument honesty; allow
want/form without citation theater. Structural fixtures. No keyword emotion
lists. Coordinate authored-self-claims.

### Epic 4 — Continuity self-echo bound

Bound prior-assistant share in continuity digests; keep user imperative loud;
don’t starve belief/lived when continuity is fat. Metric quality gate first.

### Epic 5 — Optional deep-identity lane

Stronger model or tool budget only after Epics 1–3 leave a measured residual
on flash weights.

---

## Rev 1 — Orion review round 1 (2026-12-04)

Thread `01234018c006`, PR #4421. Answers landed on the thread + this rev.
Evidence board numbers corrected in the same push.

| # | Verdict | Design change |
|---|---|---|
| 1 | Agree — hop unnamed; nulls are table-wide; hub turns lack classification second row | Epic 0 rewritten to require hop proof |
| 2 | Agree — green kwargs spy ≠ live path | Epic 0 requires Postgres round-trip test |
| 3 | Agree — log post-enforce brief the gate reads; document later mutators | Epic 0 + Epic 3 note suppress/upgrade/`_IDENTITY_QUESTION_PATTERNS` |
| 4 | Agree — denominator = hub turns; one classification row/turn once fixed | Epic 0 distribution clarified |
| 5 | Agree — **17/20** at step 3, not 18 | Evidence board corrected |
| 6 | Agree — acceptance was unfalsifiable | Epic 1 must add step/tool provenance |
| 7 | Agree — user-name trigger misses self-generated stale names | Epic 1b generation-side trigger |
| 8 | Agree — dig know arturo shows pairing gap; supersede is manual-only | Epic 2 = schedule/extend existing + pairing; UTC 2026-11-27 |
| 9 | Agree — audit must be queryable in Postgres | Epic 2 audit requirement |
| 10 | Agree — core page still two-dogs | Epic 2 includes page re-fold |
| 11 | Agree — `PersonRole` contract; split PR | pet role not in Arturo backfill PR |
| 12 | Agree — existing identity regex must be named | Epic 3 owns keep-or-change decision |
| 13 | Agree — Epic 1 can worsen citation theater | check between Epic 1 and Epic 3 |
| 14 | Agree — cite `run_artifact.recall_debug`; print share first | Epic 4 provenance + print-before-bound |
| 15 | Agree — feedback 0 is UNVERIFIED for Orion’s role | evidence board marked |
| 16 | Agree — dual grounding field needs metric gate / consumers list | not bundled lightly into Epic 0 |
