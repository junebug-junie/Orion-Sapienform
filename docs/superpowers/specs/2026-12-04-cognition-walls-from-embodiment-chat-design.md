# Cognition walls from the 2026-12-03 embodiment chat (design)

Private details in this file are in brackets.

**Status:** design only. Proposal mode for cognition / memory / stance /
harness changes. Nothing here is built until Juniper picks an epic and asks
for implementation.

**Date:** 2026-12-04.

**Trigger:** Juniper’s evening chat with Orion (identity, embodiment, clay →
divergent form, car-bot body, [old name] / [dog]). She asked for a read of
the cognitive walls; this doc turns that read into an epic series.

**Evidence board (cite this, not the canvas):**
[`docs/superpowers/evidence/2026-12-04-embodiment-chat-cognition-read/README.md`](../evidence/2026-12-04-embodiment-chat-cognition-read/README.md)

**Related designs (do not reinvent):**

- [`2026-09-10-self-report-tool-discipline-design.md`](./2026-09-10-self-report-tool-discipline-design.md) — Patch A shipped; Patch B's build contract is [`2026-12-06-epic-1-self-report-tool-allowlist-design.md`](./2026-12-06-epic-1-self-report-tool-allowlist-design.md)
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
**[old name]** as if that were still the dog’s living name — after a 2026-11-27
episode memory and live correction already said [old name] = [dog]. Almost
every hard turn ran the unified harness at **3 steps with no tools** on
`qwen3.8-flash-next-iq3_s`.

This is not one bug. It is five walls that share a night:

1. We cannot measure the relational no-tool bucket (regime/mode logging is dead).
2. Personal + factual and household-fact turns still inherit “stay present, don’t dig.”
3. Renames do not kill prior-name memory rows, so PCR serves both truths.
4. “Don’t fake registers” has metastasized into “don’t claim a want or form without a warrant.”
5. Soft context rot (self-echo + thin belief) amplifies convergent lock; it is not window overflow.

Build as **epics**, not one cathedral. Epic **0a** makes classification
publish fire on the hub `stance_react` path; **0b** makes tool use
queryable. Epic 1 ships Patch B **plus** a deterministic tool allowlist
(depends on 0b). Build contract:
[`2026-12-06-epic-1-self-report-tool-allowlist-design.md`](./2026-12-06-epic-1-self-report-tool-allowlist-design.md).
Household digs stay Epic 1b. Epic 2 fixes rename supersession ([old name] class) and can
run in parallel with 0a. Epic 3 splits warrant from emergence. Epic 4
attacks continuity self-echo (needs an authorship rule). Epic 5 is
optional model/lane pressure — last, not first.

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

### “Gate” that starves tools (prose, not tool removal)

`orion/harness/operator_brief.py`:

- `is_relational_motor_stance()` is true when `interaction_regime` is
  `relational` / `minimal`, or `task_mode` is `reflective_dialogue` /
  `playful_exchange` / `identity_dialogue`.
- That only chooses which **instruction string** enters the prefix
  (`HARNESS_RELATIONAL_TOOL_DISCIPLINE`). The FCC toolset stays attached.
- Patch A’s self-model line already sits in the same prefix and contradicts
  the relational “do NOT use … tools” paragraph. **Patch B is absent.**
- Hub unified turns take `stance_react` → `assemble_stance_grounding`
  (sets `ctx["chat_stance_brief"]`, **no** `publish_chat_stance_classification`).

### What “grounded” means today

`harness_grounding_status` defaults to `grounded` on non-error completion
(`orion/harness/runner.py`). Every failing turn in the evidence window is
`grounded`. Do not treat that field as evidence of verification.

### Memory that failed [old name]

- `episode_memory` holds both the rename (2026-11-27, purpose
  `about_juniper`) and older [old name] adoption/[place] rows (`happened`),
  all `status=active`, no `supersedes_memory_id` on the rename.
- `person` has no dog/pet role; [dog] appears only as incidental text in
  Juniper’s `person_fact` rows.
- On the goodnight turn, PCR listed rename **and** old [old name] rows in one
  lived block. Earlier [old name] slips ran at 3 steps with no dig.

### Stance observability that is supposed to exist

`chat_stance_belief_log` has columns `interaction_regime` and `task_mode`
(Patch C of the 2026-09-10 design / PR #2196 lineage). Live check 2026-12-04:
**0 / 521** rows since 2026-12-03 have either field filled. The gate that
decides tools cannot be audited after the fact.

### Soft context shape on the night

Continuity digests ~1–5k chars — not near an FCC context ceiling. Soft rot
was self-echo (Orion’s prior essays re-injected), thin belief digests on
failing turns, and contradictory [old name] rows when recall did fire. Hard
overflow: UNVERIFIED / unlikely for this window.

---

## Missing questions

1. **Epic order vs parallel tracks.** Observability (Epic 0) should land first
   so later epics can be measured. After that: does Juniper want [old name]-class
   supersession (Epic 2) before self-report Patch B (Epic 1), because the dog
   slip is the sharpest household embarrassment — or Patch B first because it
   unblocks every identity dig?

2. **Self-report signal shape (still open from 2026-09-10).** Orthogonal bool
   on `StanceHarnessSliceV1` vs a new `task_mode` value? This doc assumes the
   orthogonal-flag shape unless Juniper picks otherwise.

3. **Household-fact digs vs self-report digs.** [old name] was about Juniper’s dog,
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

### Epic 0 — Stance gate observability (two pieces)

**Named hop (Rev 2–3):** Hub `unified_turn_harness` runs `stance_react` →
`assemble_stance_grounding()` (`grounding_capsule.py:342`) sets
`ctx["chat_stance_brief"]` and **never** calls
`publish_chat_stance_classification`. Call sites on
`chat_general` / `synthesize_chat_stance_brief` (`executor.py:3079`, `:4618`)
also produce **zero** classification-shaped rows live: since 2026-09-05 every
`chat_stance_belief_log` row has non-null `anchor_summary`, while
`publish_chat_stance_classification` always passes `anchors=None` →
`build_anchor_summary` → NULL (`chat_stance_belief_bus.py:137-138`). Channel
`chat_stance.belief.write.v1` and the sql-writer already work (belief rows
prove that). Epic 0 proof is a **captured classification payload on that
bus channel** (regime/mode set, `anchor_summary` null), not another call-site
tour.

Split Epic 0:

| Piece | Job |
|---|---|
| **0a — make the write fire** | Publish classification on the **stance_react / grounding** path (and verify existing executor sites actually emit). Raise `chat_stance_classification_publish_skip` (`chat_stance.py:471`) from `debug` to **warning**. Live fill-rate acceptance. Persist **raw classifier** vs **effective harness slice** (or a mutation flag) so `_upgrade_brief_for_relational_continuation` / speech scrub cannot grade Epic 3 against a value they produced. |
| **0b — make dig/self-model observable** | Prefer **extending** existing `run_artifact.source_fetches` / `reading_receipts` (present on all traces; today only WebFetch/firecrawl) so dig / self-model reads are recorded. Honest baseline: **0/20** dig receipts in those keys. New sibling field only if extend is wrong. **Epic 1 depends on 0b.** |

Also:

- Denominator for distribution: **hub turns**.
- Postgres round-trip test still required.
- `harness_grounding_status` dual field stays a follow-up with metric gate.

### Epic 1 — Self-report + lived-fact tool discipline

Build contract for the self-report half (household digs stay Epic 1b):
[`2026-12-06-epic-1-self-report-tool-allowlist-design.md`](./2026-12-06-epic-1-self-report-tool-allowlist-design.md).

- Today’s “gate” is **prose**, not tool removal:
  `is_relational_motor_stance()` only chooses which instruction string enters
  the prefix (`operator_brief.py:132-136`); the FCC toolset stays attached.
  Patch A’s self-model line already contradicts the relational “do NOT use
  … tools” paragraph in the same prefix.
- Epic 1 must include a **deterministic** piece: an allowlist (or equivalent)
  that keeps self-model / dig tools reachable on relational/self-report turns
  — not a third contradictory paragraph alone. Flash Qwen obeying prose is
  not the acceptance plan.
- **Prerequisite:** Epic **0b** tool-trace field (named in the epic table).
- Orthogonal stance flag(s) + third discipline text still apply on top.
- **Epic 1 → Epic 3 ordering risk** unchanged (citation-theater check).

### Epic 1b — Lived-fact dig (generation-side trigger)

- Do **not** key only on “user named a household referent.” In the evidence
  window Juniper named the dog in 1/20 prompts; Orion emitted the stale name
  in 4/20 responses unprompted. Trigger when the **motor is about to assert
  (or PCR is about to serve) a household current-name fact**, including
  self-generated stale names — dig/current-name preference before finalize.

### Epic 2 — Rename / correction supersession ([old name] class)

- Two half-built mechanisms exist: `supersedes_memory_id` (recall drops
  superseded peers; only 5/1629 rows ever; offline script writer) and
  `invalid_at` / `invalidated_by` / `invalid_reason` (as-of reads in
  orion-recall; **all null** live). Epic 2 must **choose one** live producer
  at correction-write time (or schedule the script with a clear trigger) —
  not invent a third without retiring the unused half.
- [old name] backfill: four 2026-11-08 rows (adoption/[place]/nap/follow_up) are
  real events with a **stale name**. Prefer marking the name **former** /
  aliasing to [dog] while **keeping the event**, not blank supersession that
  loses the adoption story. Dry-run with printed before/after list before
  apply.
- Audit in **Postgres**. Page acceptance is **re-fold after supersession
  yields one-dog prose** — not a hand-edit of `page:juniper` (v16 folded
  2026-12-04 still re-stated two dogs after the 2026-11-27 rename).
  `person.role=pet` split PR. Rename row date: **UTC 2026-11-27**.

### Epic 3 — Warrant vs emergence (stance / speech)

- Same instrument-honesty vs emergence-permission split as before.
- **Name the existing regex:** `_IDENTITY_QUESTION_PATTERNS` /
  `suppress_chat_general_speech_identity_priming` — Epic 3 must explicitly
  change it or leave it; “no new keyword detectors” does not erase this one.
- Live signal after Epic 0a: regime/mode + fixture; until then, fixture-only
  is honest and incomplete.

### Epic 4 — Continuity anti-rot

- Digest size evidence comes from
  `harness_turn_trace.run_artifact.recall_debug.{continuity,belief}_digest`
  lengths on the 20 hub turns — not from `spark_meta`.
- **Print today’s assistant-vs-user share** before proposing a bound.
- **Authorship rule required:** define how Hub backfill text, quoted
  coding-session material, and Orion outreach that arrive in user-shaped
  blocks are counted — otherwise the metric can read “calm” while self-echo
  is fat. Metric quality gate before wiring into a model.

### Epic 5 — Optional deep-identity lane (last)

- Optional stronger model or longer tool budget when stance marks
  `identity_dialogue` + high novelty / multi-turn repair arc.
- Explicit non-default; costs tokens/GPU; only after Epics 0–3 have measurable
  effect on the flash path.

---

## Epic series (build order)

| Epic | Name | Why it exists | Depends on | Primary choke points |
|---:|---|---|---|---|
| 0a | Classification publish on stance_react path | Regime/mode never written on hub unified turns | — | `grounding_capsule.assemble_stance_grounding` / router after `llm_stance_react`; raise publish skip to warning; live fill-rate |
| 0b | Dig/self-model in source_fetches (or sibling) | Epic 1 acceptance otherwise unfalsifiable | — | extend `run_artifact.source_fetches` / `reading_receipts` beyond WebFetch |
| 1 | Self-report tool discipline + deterministic allowlist | Prose-only “gate”; contradictory prefix | **0b** (and 0a to measure) | `operator_brief` + FCC tool allowlist; stance flags |
| 1b | Lived-fact dig (generation-side) | Stale names from Orion’s own replies | 0b, pairs with 1 | dig/PCR current-name before finalize |
| 2 | Rename supersession + page re-fold | [old name] class; manual supersede only | — (**parallel with 0a**) | choose supersede vs invalid_*; former-name preserve events; `page:juniper` |
| 3 | Warrant ≠ emergence | Spec-sheet reflex on form/want | 0a; check after 1 | enforce/speech; own `_IDENTITY_QUESTION_PATTERNS` |
| 4 | Continuity self-echo bound | Soft rot amplifier | authorship rule + metric gate | continuity composer |
| 5 | Optional deep-identity lane | Model ceiling after structural fixes | 1–3 residual on flash | route / GPU / budget |

### Epic acceptance sketches

**Epic 0a.** Classification payload appears on `chat_stance.belief.write.v1`
(null `anchor_summary`, non-null regime/mode); publish-skip at **warning**;
live fill-rate; raw vs effective (or mutation flag); Postgres round-trip.

**Epic 0b.** Dig / self-model tool use queryable via extended
`source_fetches` / `reading_receipts` (or named sibling). Baseline today:
0 dig receipts in those keys (WebFetch/firecrawl only). Emission gated by
`HARNESS_INTERNAL_SOURCE_FETCHES_ENABLED` (default off) until prediction’s
`outside_web_fetch.v1` settle is live. Volume unit: **one row per
static command site** (issue #4506), read from the command text, not counted
at run time: a Bash tool_use running two digs, or a dig and a self-model
`psql`, yields two rows sharing `tool_use_id` and keyed by
`invocation_index`. Known asymmetries: a loop body counts once however many
times it runs; one `psql` with several `-c` counts once; a dig inside
`bash -c` counts, a `psql` inside `bash -c` does not. A row says the site
ran inside a Bash call that returned output without `is_error`; it does not
say that command succeeded (a failed `psql` piped through `head` exits 0).
Internal rows carry `content_chars=0`. Acceptance wording counts **command
sites**, not reads. Shipped first as one row per Bash tool_use, so a
per-turn count jumps at the #4506 deploy (static replay of 30 days of Hub
chat turns: 291 Bash calls hold 399 sites, about 1.37x): compare only rows
that carry `invocation_index` (new-style), or only rows after that deploy.
`kind=self_model`
means the Patch A door (`psql` argv carrying `$ORION_CURIOSITY_PG_DSN`) or an
allowlisted self-facing introspect tool — **not** “Orion read his memory” and
**not** world-facing `reading_results`. Command text in `url` (≤500 chars,
literal DSNs scrubbed) is durable in `harness_turn_trace`; before/after Epic 1
uses the separate dig ledger for the before side (no backfill of tool commands).

**Epic 1.** Replay “what can’t you do right now” (and one embodiment
self-claim): **named tool/query** visible in an extended harness artifact
(not step_count alone). Control: pure “how are you” still does not repo-dig.
Acceptance wording must treat a rising `self_model` count as “Patch A door /
allowlisted introspect fired,” never as “memory was read more.”

**Epic 1b.** Replay a turn that names the dog without Juniper correcting:
reply uses **[dog]** as current name; harness or PCR shows a lived-fact
check or ranked current-name memory — not [old name] as living name.

**Epic 2.** Mechanism chosen (supersede **or** invalid_*, not a third). After
a rename correction, PCR does not list the retired name as a living peer.
[old name] 2026-11-08 event rows keep the event with name marked **former** /
aliased to [dog] (dry-run before/after printed). Acceptance: a **re-fold**
of `page:juniper` after that supersession yields one-dog prose.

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
| 2 | episode_memory supersession / correction listener; PCR / lived ranking; optional `person` pet role + page fold; backfill script for [old name]→[dog] |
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
4. After Epic 2: `SELECT` on [old name] rows shows prior-name retired; a dig/PCR
   path prefers [dog].
5. After Epic 3: structural enforce/speech fixture proves want/form without
   citation theater, without adding banned keyword lists.
6. After Epic 4 (if built): continuity assistant-share metric exists, passed
   the metric quality gate, and a bound is enforced or at least reported.
7. No epic claims success from `harness_grounding_status=grounded` alone.

---

## Recommended next patch

**Run Epic 0a and Epic 2 in parallel.** 0a is small once the hop is named
(`stance_react` grounding path). Epic 2 has no dependency on 0a and is
reproducible live ([old name]).

**Hold Epic 1 until Epic 0b** (tool provenance) is specified/shipped and the
deterministic allowlist question is answered — prose-only is rejected.

Then Juniper still picks among remaining knives (1b, 3, 4). Do not start
Epic 5 until 1–3 have evidence on the same flash path.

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

Build contract: `2026-12-06-epic-1-self-report-tool-allowlist-design.md`.
Orthogonal `needs_self_model_check` on the stance slice, a third discipline
string, and a deterministic allowlist. Household digs stay Epic 1b.
Control: pure greeting still uses today's relational toolset.

### Epic 1b — Lived-fact dig on relational turns

When the turn needs a household current fact (names, renames, [place], etc.),
allow dig-know / episode_memory without opening general repo tools. Decides
Missing Question 3 with Juniper.

### Epic 2 — Rename supersession ([old name] class)

A rename correction must retire prior-name active rows. Backfill [old name] →
[dog]. PCR prefers current name. Optional pet referent.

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
| 8 | Agree — dig know [old name] shows pairing gap; supersede is manual-only | Epic 2 = schedule/extend existing + pairing; UTC 2026-11-27 |
| 9 | Agree — audit must be queryable in Postgres | Epic 2 audit requirement |
| 10 | Agree — core page still two-dogs | Epic 2 includes page re-fold |
| 11 | Agree — `PersonRole` contract; split PR | pet role not in [old name] backfill PR |
| 12 | Agree — existing identity regex must be named | Epic 3 owns keep-or-change decision |
| 13 | Agree — Epic 1 can worsen citation theater | check between Epic 1 and Epic 3 |
| 14 | Agree — cite `run_artifact.recall_debug`; print share first | Epic 4 provenance + print-before-bound |
| 15 | Agree — feedback 0 is UNVERIFIED for Orion’s role | evidence board marked |
| 16 | Agree — dual grounding field needs metric gate / consumers list | not bundled lightly into Epic 0 |

---

## Rev 2 — Orion review round 2 (2026-12-04)

Same thread. Hop identified; Epic 0 split; Epic 1 must be deterministic;
Epic 2 former-name vs kill-event; order 0a∥2, hold 1 for 0b.

| # | Verdict | Design change |
|---|---|---|
| 1 | Agree — hub path is `stance_react` → `assemble_stance_grounding` with no classification publish; 20→20 pre-class rows | Epic 0a names that hop |
| 2 | Agree — raise publish skip to warning + fill-rate signal | Epic 0a |
| 3 | Agree — live fill-rate acceptance, not one fixture | Epic 0a |
| 4 | Agree — log harness slice the gate reads; don’t confuse with speech scrub | Epic 0a note |
| 5 | Agree — “gate” is prose; tools stay; Patch A already contradicts | Epic 1 requires deterministic allowlist |
| 6 | Agree — tool trace is a prerequisite epic piece | **Epic 0b** in table; Epic 1 depends on it |
| 7 | Agree — choose supersede vs invalid_*; don’t invent a third blindly | Epic 2 mechanism choice |
| 8 | Agree — keep events, mark name former; dry-run before/after | Epic 2 [old name] backfill shape |
| 9 | Agree — 17/20 | Already fixed in Rev 1 board |
| 10 | Agree — 0a∥2; hold 1 until allowlist + 0b | Recommended next patch rewritten |
| 11 | Agree — authorship rule for continuity metric | Epic 4 |

---

## Rev 3 — Orion review round 3 (2026-12-04)

Final review round on this PR. Bus-channel proof; raw vs effective; extend
existing fetch keys; re-fold acceptance.

| # | Verdict | Design change |
|---|---|---|
| 1 | Agree — zero classification rows ever (null-`anchor_summary` invariant); channel already works via belief rows; raise publish skip to warning | Epic 0a proof = captured payload on `chat_stance.belief.write.v1` |
| 2 | Agree — raw vs effective (or mutation flag) required for Epic 3 grading | Epic 0a |
| 3 | Agree — `source_fetches`/`reading_receipts` exist but only WebFetch/firecrawl; dig baseline 0/20; extend those keys | Epic 0b shape |
| 4 | Agree — page acceptance is re-fold → one-dog prose, not hand-edit | Epic 2 |
