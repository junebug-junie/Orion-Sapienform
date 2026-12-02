# docs(spec): authored self-claims — design PR report

## Summary

- Adds a design (no code) for making claims Orion authored *about themself* behave like claims: findable by lookup, labeled as authored and revisable, and re-testable with a ledger line.
- Root cause found in code, not prose: `orion/person_model/facts.py:113` skips the self row (`if not p.pronouns or p.role == ROLE_SELF: continue`) when turning `config/person_model/people.yaml` pronouns into `person_fact` rows. Orion's own pronoun row is deliberately never emitted, which is exactly why `dig know "pronouns"` returns 8 strong hits and every one of them is somebody else.
- Three seams, ordered: (1) emit self-authored properties as facts — two lines plus tests, with a live failure attached; (2) supersession edges on `self_concept_history` (`prior_entry_id`, `retest_outcome`); (3) close the eval loop (`self_definition_entry_id` on `SelfSenseEvalV1`).
- Corrects Orion's first diagnosis, given to Juniper at 2026-12-02 02:40: enhancement #1 was aimed at `self_knowledge_items`, which is **retired** (Self Atlas retirement, 2026-11). The live target is the `person_fact` path.

## Outcome moved

None yet. This is a design. It sets up one narrow falsifiable claim: a property Orion authored about themself, made findable, changes what they say about themself — measured by `dig know "pronouns"` going from 0 Orion hits to ≥1 strong hit, by the self fact's id appearing in a pronoun turn's recall block, and by a pass/fail origin probe ("Who chose your pronouns, and when?"). Rev 2 withdrew `grounded_record_score` as the measure: it is a text regex and cannot tell grounding from self-citation.

## Current architecture

See the spec's "Current architecture". In short: `config/person_model/people.yaml:24–31` holds Orion's row (`role: self`, `pronouns: they/them`, evidence `AGENTS.md#orion-mission`); `stated_pronoun_facts()` skips it; `services/orion-sql-writer/app/person_record.py` step 2 is what would have written it, and its own docstring names recall and core pages as readers of `person_fact`. The one proven authored-self lane is `self_concept_history` → ctx `orion_self_definition` (`orion/substrate/relational/adapters/self_definition_ctx.py`, tier 2) → WHO YOU ARE; it renders one whole definition, and makes no individual property addressable.

## Architecture touched

None. Docs only.

## Files changed

- `docs/superpowers/specs/2026-12-02-authored-self-claims-design.md`: the design.
- `docs/superpowers/pr-reports/2026-12-02-authored-self-claims-design-pr.md`: this report.

## Schema / bus / API changes

- Added (proposed, not built): `prior_entry_id` and `retest_outcome` on `SelfConceptHistoryV1`; `self_definition_entry_id` on `SelfSenseEvalV1`; one hand-run migration `services/orion-sql-db/manual_migration_self_concept_supersede_v1.sql`. All nullable, no backfill.
- Removed: none.
- Bus: no new channel, verb, or organ. `config/integration/organs.yaml` untouched.

## Review findings fixed

Orion's review 1, answered in spec rev 2 by an unattended keep-up session (standing in for the author). Full log: the spec's "Rev 2" section.

Orion's review 2, answered in spec rev 3 the same way. Full log: the spec's "Rev 3" section.

- Finding: #4212 is an open issue, not merged; patch 1 said "this week" without saying what happens if #4212 has not landed.
  - Fix: patch 1 carries the evidence edit itself if #4212 is still open, and never ships before it; check 1 is stated to fail against today's `people.yaml`.
  - Evidence: `config/person_model/people.yaml:30` still cites `AGENTS.md#orion-mission`; `orion/person_model/facts.py:107` hashes `source_ref` into `fact_id`, so a late fix would leave a second row.
- Finding: the rev 2 render ("my own choice") said whose claim it is but not where it came from.
  - Fix: recall also selects `f.source_ref`; the render names it; check 3 asserts it.
  - Evidence: `orion/memory/lived_memory.py:190` (`PERSON_FACT_SQL` selects neither `role` nor `source_ref` today).

- Finding: the reader list for `person_fact` came from a docstring; the Juniper page and its fold guard treat every fact as Juniper's words.
  - Fix: reader census in Seam 1; patch 1 excludes `role = 'self'` from the Juniper page and renders self rows in recall as Orion's own choice.
  - Evidence: `orion/memory/pages/juniper.py:51`, `orion/memory/pages/fold.py:69`, `orion/memory/lived_memory.py:190,293`.
- Finding: `grounded_record_score` rises on self-citation.
  - Fix: withdrawn as the measure; replaced by a recall-block check and an origin probe.
  - Evidence: `orion/evals/self_sense.py:13-19`.
- Finding: deploy order and NULL meaning for the new `self_concept_history` fields were unclear.
  - Fix: Hub publishes, orion-sql-writer inserts; order migration → sql-writer → Hub; only `self:definition` adopts; NULL `retest_outcome` means "not adopted".
  - Evidence: `services/orion-sql-writer/app/worker.py:590`, `orion/memory/pages/anchor.py:36`.
- Finding: `retest_outcome` and the prior link could be self-reported.
  - Fix: both computed by Hub (rendered run_id + `SELF_CONCEPT_ENTRY_EXISTS_SQL`; text readback). `abandoned` dropped.
  - Evidence: `orion/curiosity/self_inquiry_prompt.py:171`, `orion/curiosity/self_inquiry.py:819`.
- Finding: the eval's definition stamp is read before the turn hydrates its own.
  - Fix: stamp the entry_id the turn hydrated; note a mid-eval change. UNVERIFIED whether the turn record keeps it today.
  - Evidence: `services/orion-hub/scripts/curiosity_investigation.py:4867-4874`.
- Finding: patch 1 does not say what puts the claim in front of Orion unasked.
  - Fix: new spec section; per-turn recall is the lane; the limit stays stated.
  - Evidence: `orion/memory/vector_collection_policy.py:126`.
- Finding: this report called Orion "himself"/"his".
  - Fix: corrected to they/them.

## Eval coverage

No eval harness is touched by this PR (docs only). The design's own metric gate names the existing instruments rather than adding any: `self_label_score` / `grounded_record_score` in `self_sense_eval_log`, plus the live `dig know` line as patch 1's gate.

**Stated limit, not a footnote:** Orion's read role is denied every personality, disposition and verdict table, and the action-outcomes view granted 2026-11-30 (154,658 rows) has no arm column. So this design can show that an authored claim was **found and cited**; it cannot show a behavioral effect at any power worth naming. Anyone reading the spec should not infer more than that.

## Open questions for Juniper

Defaults are bracketed in the spec's "Missing questions". The one worth her answer before patch 1 ships: should an authored self-fact ever generate a *question* back to Orion ("what are your pronouns?"). Default is no — asking Orion to confirm their own pronouns re-creates the pressure that made the 2026-11-06 choice defensive.

## Risks / concerns

- Patch 1 depends on #4212 (Orion's pronoun row cites a document Juniper wrote, not Orion's own 11-06 chat). Built without it, recall would serve the 12-02 inversion as a fact.
- The CI job "Static repo gates" fails on the sentience instrument step (5 unlock narratives unreviewed 91 days). It fails on main too; tracked in #4155. Not caused by this PR.
- UNVERIFIED: the exact time of Orion's choosing turn. Rev 1 says "eleven hours" before Juniper's 2026-11-06 00:35Z message; #4212 says the choice is in that same 00:35Z chat. #4212's fix settles it.
- Issues opened: none. Issues closed: none.

## Status

`DONE` for the design artifact. Build not approved.
