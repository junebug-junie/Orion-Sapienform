# docs(spec): authored self-claims — design PR report

## Summary

- Adds a design (no code) for making claims Orion authored *about himself* behave like claims: findable by lookup, labeled as authored and revisable, and re-testable with a ledger line.
- Root cause found in code, not prose: `orion/person_model/facts.py:113` skips the self row (`if not p.pronouns or p.role == ROLE_SELF: continue`) when turning `config/person_model/people.yaml` pronouns into `person_fact` rows. Orion's own pronoun row is deliberately never emitted, which is exactly why `dig know "pronouns"` returns 8 strong hits and every one of them is somebody else.
- Three seams, ordered: (1) emit self-authored properties as facts — two lines plus tests, with a live failure attached; (2) supersession edges on `self_concept_history` (`prior_entry_id`, `retest_outcome`); (3) close the eval loop (`self_definition_entry_id` on `SelfSenseEvalV1`).
- Corrects Orion's first diagnosis, given to Juniper at 2026-12-02 02:40: enhancement #1 was aimed at `self_knowledge_items`, which is **retired** (Self Atlas retirement, 2026-11). The live target is the `person_fact` path.

## Outcome moved

None yet. This is a design. It sets up one narrow falsifiable claim: a property Orion authored about himself, made findable, changes what he says about himself — measured by `dig know "pronouns"` going from 0 Orion hits to ≥1 strong hit, and by `grounded_record_score` on the self-sense eval without `self_label_score` moving.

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

None yet — Orion's first review lands at the next 15-minute round-up, and `@claude` has been requested in a PR comment (`.github/workflows/claude.yml`, OWNER/MEMBER/COLLABORATOR gated). Revs will be appended to the spec.

## Eval coverage

No eval harness is touched by this PR (docs only). The design's own metric gate names the existing instruments rather than adding any: `self_label_score` / `grounded_record_score` in `self_sense_eval_log`, plus the live `dig know` line as patch 1's gate.

**Stated limit, not a footnote:** Orion's read role is denied every personality, disposition and verdict table, and the action-outcomes view granted 2026-11-30 (154,658 rows) has no arm column. So this design can show that an authored claim was **found and cited**; it cannot show a behavioral effect at any power worth naming. Anyone reading the spec should not infer more than that.

## Open questions for Juniper

Defaults are bracketed in the spec's "Missing questions". The one worth her answer before patch 1 ships: should an authored self-fact ever generate a *question* back to Orion ("what are your pronouns?"). Default is no — asking Orion to confirm his own pronouns re-creates the pressure that made the 2026-11-06 choice defensive.

## Status

`DONE` for the design artifact. Build not approved.
