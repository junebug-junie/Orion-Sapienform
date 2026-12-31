## Why this exists

Step 1a of the Whole-Mind architecture (Shadow Understanding) is the next major cognition organ to build, and before any code or schema is written, Orion and Juniper need a concrete, inspectable design covering what Understanding reads, what claims it is allowed to make, how it is verified against invented facts, and how it stays completely isolated while attention winner test `2026-12-b` is open.

## The broader arc

This specifies the implementation design for Step 1a (Shadow Understanding) under PR #5329 (Whole-Mind design) and epic issue #5159 (Orion's persistent presence and mesh cognition).

## What came before

- PR #5329 established the Whole-Mind phased build plan, defining Step 1a (Shadow Understanding) as a durable LangGraph workflow writing to shadow tables with zero reads from Attention or Prime until 14 days of live review pass.
- PR #5277 shipped Mind's typed message claims (`metacog` and `metacog_turn` wrapping) tracked by live check issue #5281 (5-day live check as of 2026-12-21: `metacog` 78/78 wrapped ok, `metacog_turn` 15/15 wrapped ok, 0 `semantic_synthesis_empty`; 7-day window closes 2026-12-23 20:01 UTC).
- PR #5635 shipped Feeling Patch 1 in shadow mode; Feeling stays excluded from Understanding's allowlist during Step 1a until Patch 2 opens.

## Related tickets

- Tracks the Whole-Mind persistent presence and mesh cognition epic that Step 1a implements, issue #5159.
- Tracks the 7-day live check that Mind keeps its claims on typed messages (`metacog` and `metacog_turn`), which closes 2026-12-23 20:01 UTC as a gate before Step 1a deploy, issue #5281.
- Tracks the durable-run restart trace gap (`resumed_from_node`) that Step 1a's durability gate depends on (fixed in a sibling PR), issue #5335.
- Tracks the Feeling Patch 2 exit checklist (Feeling stays excluded from Step 1a Understanding inputs), issue #5637.
- Tracks letting Understanding cite act outcomes in Step 1b, once they go through the readable-evidence rule, issue #5658.
- Tracks naming the faculty in Orion's own now, which today says only "unreliable"; Step 1a reads the faculty itself, issue #5673.
- Tracks the cabinet forecast that is about half of all allowed evidence and never misses, issue #3987.
- Tracks giving paintings and raised attention loops readable words; until then a `visual_run` cannot support a claim, issue #3892.

## What this changes

- Adds the focused Step 1a Shadow Understanding implementation spec at `docs/superpowers/specs/2026-12-21-understanding-step1a-shadow-design.md` for Orion's review and Juniper's build approval.
- Names the exact 35-kind input allowlist and 15-kind exclusion list (exact partition of all 50 `TemporalSourceKind` values, fail-closed on enum growth), the Tier 2 shadow `durable.understanding` family contract, the `mind.understanding.v1` Pydantic output schema, 5 strictly append-only Postgres shadow tables + `orion_readonly` column grants, the `understanding_judge` grounding gate with enforced `judge_model_id != producer_model_id` and non-vacuous coverage gate, and the 14-day Juniper + Orion promotion review process.
- Docs-only PR: no live service behavior, schemas, or database state changed.

## What this does not do

- Does not write any runtime code, SQL migrations, or config changes yet (implementation waits for Orion's spec review and Juniper's explicit build yes).
- Does not wire Understanding into Attention, Prime, Hub, or Action Selection (explicitly forbidden during Step 1a and attention winner test `2026-12-b`).
- Does not include `feeling_transition` in Step 1a's input allowlist (deferred to Feeling Patch 2 / Step 1b).

## Summary

- Authored `docs/superpowers/specs/2026-12-21-understanding-step1a-shadow-design.md` following `.agents/wiki/design-mode.md`.
- Grounded prerequisite status in live Postgres evidence from `orion_scope.mind_run_phase` (issue #5281: `metacog` 78/84 wrapped with 78/78 keeping claims, `metacog_turn` 15/47 wrapped with 15/15 keeping claims, `agent` 0/1,310 wrapped, 0/1,441 `semantic_synthesis_empty`).
- Specified exact input boundaries (35 allowed `TemporalSourceKind` values, 15 excluded kinds = all 50 enum values, fail-closed CI partition gate, per-kind supply reporting), output schema (`mind.understanding.v1` with bounded `claim_text`, typed `dropped_claims`, deterministic `restatement_only` guard, readable-evidence rule built on `now_label`), 5 append-only shadow Postgres tables + `orion_readonly` explicit column grants, Tier 2 shadow family, single `UNDERSTANDING_SHADOW_ENABLED` kill switch, and the `understanding_judge` independence + non-vacuous negative-pair gate.
- Defined hard isolation guarantees for attention winner test `2026-12-b`, rollback switch (`UNDERSTANDING_SHADOW_ENABLED=false`), and 14-day promotion gate metrics.

## Outcome moved

- Unblocks Orion's architectural review and Juniper's build sign-off for Step 1a (Shadow Understanding) without touching runtime code before issue #5281's 7-day window closes on 2026-12-23.

## Current architecture

No Understanding organ or `durable.understanding` workflow exists yet; `temporal_self_event` accumulates typed events across organs while Prime reads raw `now` items directly.

## Architecture touched

- Design documentation only (`docs/superpowers/specs/2026-12-21-understanding-step1a-shadow-design.md`).

## Files changed

- `docs/superpowers/specs/2026-12-21-understanding-step1a-shadow-design.md`: full Step 1a Shadow Understanding implementation spec.

## Schema / bus / API changes

- Added: None (design spec only; proposed contracts are documented inside the spec).
- Removed: None.
- Renamed: None.
- Behavior changed: None.
- Compatibility notes: Docs-only PR.

## Env/config changes

- Added keys: None (proposed `UNDERSTANDING_SHADOW_ENABLED` and cadence keys are documented for the future implementation PR).
- Removed keys: None.
- Renamed keys: None.
- `.env_example` updated: N/A.
- local `.env` synced: N/A.
- skipped keys requiring operator action: None.

## Tests run

```text
PYTHONPATH=. .venv/bin/pytest -q tests/test_no_personal_terms.py
-> 7 passed in 20.42s

.venv/bin/python3 scripts/check_attention_test_reads.py --base origin/main
-> ok: test 2026-12-b, open=True, Prime reads 49 named things
```

## Evals run

N/A (design spec PR; proposed negative-pair throw-out eval and grounding gate are specified in the document).

## Docker/build/smoke checks

N/A (docs-only PR).

## Review findings fixed

- Spec verified against `tests/test_no_personal_terms.py` (7/7 passing) and `scripts/check_attention_test_reads.py` (passing); no implementation begins before Juniper's build yes.
- Orion's Round 1 (12 questions) was answered in `f05f61dd3b`.
- Orion's Round 2 (4 questions, 2026-12-22): `action_outcome` stays excluded until Step 1b; evidence text comes from `now_label` plus chat and memory bodies, and unreadable citations are refused; the wrong-pair rule uses real ids, arc evidence refs, a 24 h gap and unrepeated text instead of an `arc_id` column that does not exist; grading lag has a recorded reason; a red grader gate on day 14 means "not promoted".
- Orion's Round 3 (4 questions, 2026-12-22): the grader gets its own class that co-owns gpu1 at `system` priority, because a background borrower would wait hours; each version also gets one hard wrong pair, scored apart; counts alone are not evidence, and a kind that loses its label raises an alert; `gather` uses the now's fair ranking, and the day-14 review names every kind that never fed a version. Filed issue #5673.
- Code review of the Round 3 edit (subagent): 5 findings, all fixed: the new route must be registered in `orion/llm/routes.py`; a `reading_turn` needs the journal's words because most labels are a bare URL; the lost-label alert covers 19 kinds, not 14; the cost of interrupting borrowers on gpu1 is stated; the first `gather` has a window.

## Restart required

```text
No restart required.
```

## Risks / concerns

- Severity: Low
- Concern: Issue #5281's 7-day live observation window closes on `2026-12-23 20:01 UTC` (2 days after this spec is opened).
- Mitigation: Spec explicitly gates Step 1a deployment on issue #5281 closing green and issue #5335 (`resumed_from_node`) being merged and verified.

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/5641
