## Why this exists

Two bugs found right after deploying [PR #5467](https://github.com/junebug-junie/Orion-Sapienform/pull/5467) could drop Orion's pronoun recall reservation or throw away partial self-sense answers. First, a chat message with a capitalized contraction after a comma (such as `"Sure, I'll let you know... what do you see for your pronouns."`) made recall treat `"I'll"` as another person's name (`ill`), causing pronoun reservation to yield (`own_claim_blocked=other_person`) in `services/orion-recall/app/lived_memory.py`. Second, if a self-sense eval run hits `WorkflowDeadline` mid-run in `services/orion-durable-runs/app/admitted_self_sense_graph.py`, it marks the whole run failed and discards the answers already checkpointed instead of skipping the rest and publishing what is in hand.

## The broader arc

This belongs to the authored self-claims arc (`docs/superpowers/specs/2026-12-02-authored-self-claims-design.md`). That arc makes Orion's own stated self-claims (starting with pronouns) retrievable in recall, durable across deploys, and measurable in the five-question self-sense eval without shrinking per-question time budgets or losing answers.

## What came before

- [PR #4206](https://github.com/junebug-junie/Orion-Sapienform/pull/4206) wrote the authored self-claims design spec; this fixes two edge-case bugs in the runtime behavior that spec calls for.
- [PR #5397](https://github.com/junebug-junie/Orion-Sapienform/pull/5397) shipped authored self-claims across recall, sql-writer, and the five-question self-sense eval (`who_chose_pronouns`); this follows up on reliability of those paths.
- [PR #5467](https://github.com/junebug-junie/Orion-Sapienform/pull/5467) added pronoun rank reservation with an "other person named" guard and kept the five-question self-sense share at four shares; this fixes the contraction false positive in that guard and keeps partial self-sense answers when a workflow deadline fires mid-run.

## Related tickets

- Fixes #5496 — A capitalized contraction like `I'll` after a comma made `name_tokens` return `ill`, causing pronoun reservation to yield as if another person were named (issue #5496).
- Fixes #5491 — A self-sense eval run that hits `WorkflowDeadline` mid-run threw away answers already checkpointed instead of marking the rest skipped and publishing (issue #5491).
- Related to issue #5484 — Proving the first live `who_chose_pronouns` self-sense row after deploy.
- Related to issue #5265 — Still waits on Juniper to decide whether Orion's pronouns line says November 5 or November 6.

## What this changes

- Chat messages containing capitalized English contractions (`I'll`, `I'm`, `I've`, `I'd`, `I'd've`, `We're`, `Don't`, `Wouldn't've`, including curly apostrophes) no longer register as another person's name in `name_tokens`, so Orion's pronoun reservation still runs while real names with apostrophes (`Robin's`, `O'Connor`, `A'ja`) still register as names.
- A self-sense eval run that hits `WorkflowDeadline` after answering at least one question with non-empty text releases its GPU hold, marks the interrupted and remaining questions as deadline/skipped, and publishes the answers already in hand; `publish` still checks operator control (`RunControlPending`) and releases any remaining hold, and `AdmissionRuntime._drive` will finish resuming a self-sense run parked at `publish` or `finish` past the deadline.
- Not yet verified on the running system (unit tests only; deploy is up to Juniper).

## What this does not do

- Does not change `tokenize` or add `"ill"` to `_STOPWORDS`, so real uses of `"ill"` in BM25 search still match.
- Does not change behavior when `WorkflowDeadline` fires before any non-empty answer exists (the run still fails with `last_error="workflow_deadline"` and publishes nothing).
- Does not add a `deadline_at` to Hub's self-sense dispatch or change deadline handling for runs parked in `resource_wait`/`retry_wait`.
- Does not edit `people.yaml`, Orion's self-definition, or any `.env` files.

---

## Summary

- `services/orion-recall/app/lived_memory.py`: added `_CONTRACTION_TAILS` and `_is_contraction(word)` and filtered contractions out of `name_tokens` (while preserving possessives of non-stopwords like `Robin's` and apostrophe names like `O'Connor`, `A'ja`).
- `services/orion-durable-runs/app/admitted_self_sense_graph.py`:
  - In `ask_questions`'s `except WorkflowDeadline:`, when `state["answers"]` has at least one answer with non-empty text, routes through `_give_up(..., skip_rest=True)` so the interrupted question records `workflow_deadline`, remaining questions record `skipped_insufficient_time: workflow_deadline`, and the graph advances to `publish`.
  - In `publish`, passes a `deadline_at: None` view to `admission.guard` (preserving `RunControlPending` and lease heartbeat) and releases any still-held GPU hold if a custom guard raises `WorkflowDeadline`.
- `services/orion-durable-runs/app/admission_runtime.py`: in `_drive`, skips the pre-step deadline kill when `workflow == SELF_SENSE_WORKFLOW` and `snap.next in (("publish",), ("finish",))` so a restart or retry between `ask_questions` and `publish`/`finish` does not discard already-checkpointed answers.

## Tests run

- `pytest services/orion-recall/tests/test_lived_memory.py orion/reference_library/tests/test_shelf.py` — 59 passed
- `pytest services/orion-durable-runs/tests/test_admitted_self_sense_graph.py services/orion-durable-runs/tests/test_self_sense_graph.py services/orion-durable-runs/tests/test_body_session_yield.py` — 32 passed

## Services to rebuild on deploy

- `orion-recall`
- `orion-durable-runs`
