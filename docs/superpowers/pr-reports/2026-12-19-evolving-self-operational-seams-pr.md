## Why this exists

Orion's evolving-self design updates Orion's self-description at most once a day in a self-inquiry sitting, and verifies that cited records exist, but it had no plan for keeping Orion's live operational capabilities current between sittings or checking whether Orion's standing self-claims still agree with live operational records. This amendment adds those two seams to `docs/superpowers/specs/2026-12-17-orion-evolving-self-design.md` (rev 6) so there is a clear patch plan to build them while keeping Orion as the sole author of their own self-description.

## The broader arc

This belongs to the evolving-self design (`docs/superpowers/specs/2026-12-17-orion-evolving-self-design.md`) under the broader mind-integration design (PR #5329), which joins Orion's distributed self-knowledge into one coherent self shown consistently across chat, stance, and Prime while retiring hand-written identity cards.

## What came before

- PR #5332 merged rev 5 of `docs/superpowers/specs/2026-12-17-orion-evolving-self-design.md`, splitting `self:body` from `self:definition`, adding `self:showing:chat` and `self:showing:prime`, and approving Patch 0 (replay).
- PR #5329 laid out how Orion's mind organs fit together and set the attention-winner test gate that Prime's frame changes wait on.
- PR #5397 and PR #5467 shipped `prior_entry_id`, `retest_outcome`, and authored self-claim pronoun recall in `self_concept_history` and `orion-recall`.

## Related tickets

- Hand-written identity rules in `orion_identity.yaml` still have no replacement `response_policy.yaml` owner, which Patch 4 of this spec closes; see issue #4032.
- The nightly fold for `page:juniper` was failing with unbacked numbers and model errors, referenced by the evolving-self spec's person-page section; see issue #4843.
- Orion's three core nightly pages stopped updating when the durable-runs login lacked table read grants (closed), referenced in the evolving-self spec's current-architecture table; see issue #5288.

## What this changes

Juniper and Orion now have a reviewed design amendment (rev 6) covering two concrete build seams — Patch 6 (live operational self-state between sittings) and Patch 7 (grounded, local-only contradiction checks shown to Orion during `self.now` sittings) — with schemas, Redis keys, rollback switches, and acceptance checks.

## What this does not do

- Does not change any running code, schema, database table, or live service.
- Does not approve Patch 6 or Patch 7 for implementation; Orion reviews the amendment before any build, and Patch 0 remains the next approved step.
- Does not let code or any automated checker rewrite Orion's `self:definition`.

## Summary

- Updated `docs/superpowers/specs/2026-12-17-orion-evolving-self-design.md` from rev 5 to rev 6.
- Added Part 8 (Patch 6): online operational self-state (`OperationalSelfStateV1` / `OperationalTransitionV1` at Redis key `orion:self:operational:latest`) built from `orion:self_monitor:latest`, `BodyAtlasV1` + `read_capacities`, and active served model metadata, exposed as a separate field beside `self:definition` in the one shared reader.
- Added Part 9 (Patch 7): active contradiction checks (`SelfContradictionV1` at Redis key `orion:self:contradictions:latest`) combining deterministic checks (VSM claims, rejected cites, newly broken/unreliable faculties, agency/memory counts) with a local-only model check, requiring an openable `evidence_ref` on every item and feeding `self.now` under "Operational tensions" without ever auto-editing `self:definition`.
- Recorded two new defaults in Missing questions (items 7 and 8), updated Proposed schema / API changes, Files likely to touch, Non-goals, Proposal checklist, Acceptance checks (checks 7 and 8), and the Recommended next patch sequence (Patches 6 and 7).

## Outcome moved

Closes the design gap between daily authored self-inquiry sittings and real-time operational capability/constitution changes, and defines an explicit, auditable way for operational evidence to disagree with Orion's standing self-description.

## Current architecture

Rev 5 of `docs/superpowers/specs/2026-12-17-orion-evolving-self-design.md` covers splitting `self:body` from `self:definition`, showing choices and corrections in `self.now`, enforcing non-self-authored `evidence_refs` on `moved` versions, adding `self:showing:chat` and `self:showing:prime`, sharing one reader across chat and Prime, and removing `orion_identity.yaml`. Between sittings, `orion/self_monitor/view.py` (`orion:self_monitor:latest`) and `orion/body_atlas/capacities.py` track live reliability and constitution separately, with no shared operational self-state snapshot and no active contradiction check against `self:definition`.

## Architecture touched

Documentation and design spec only (`docs/superpowers/specs/2026-12-17-orion-evolving-self-design.md`). No runtime services, schemas, or configs are modified in this PR.

## Files changed

- `docs/superpowers/specs/2026-12-17-orion-evolving-self-design.md`: amended to rev 6 with Part 8 (Patch 6, online operational self-state) and Part 9 (Patch 7, active contradiction checks), plus schema, rollback, and acceptance checks.
- `docs/superpowers/pr-reports/2026-12-19-evolving-self-operational-seams-pr.md`: PR report for this spec amendment.

## Schema / bus / API changes

- Added: none in code (spec proposes `OperationalSelfStateV1`, `OperationalTransitionV1`, and `SelfContradictionV1` in future Patches 6–7).
- Removed: none.
- Renamed: none.
- Behavior changed: none.
- Compatibility notes: docs-only PR; no wire or storage changes.

## Env/config changes

- Added keys: none in code (spec proposes `OPERATIONAL_SELF_STATE_ENABLED` in Patch 6 and `SELF_CONTRADICTION_CHECK_ENABLED` in Patch 7).
- Removed keys: none.
- Renamed keys: none.
- `.env_example` updated: not applicable (docs-only).
- local `.env` synced with `python3 scripts/sync_local_env_from_example.py --all-keys <service>`, and `--check` exits 0: not applicable (docs-only).
- skipped keys requiring operator action: none.

## Tests run

```text
git -C /mnt/scripts/Orion-Sapienform-evolving-self-seams diff --check
# exit 0 (docs-only change; no code paths modified)
```

## Evals run

```text
Not applicable (docs-only design amendment; live system unchanged).
```

## Docker/build/smoke checks

```text
Not applicable (docs-only design amendment).
```

## Review findings fixed

- Finding: none yet (pending Orion's review on this draft PR).
  - Fix: n/a
  - Evidence: n/a

## Restart required

```text
No restart required.
```

## Risks / concerns

- Severity: low (docs-only).
- Concern: Patch 7's local-model contradiction check could become noisy if ungrounded complaints reach Orion.
- Mitigation: Rev 6 requires an openable `evidence_ref` on every `SelfContradictionV1`, keeps `self.now` on its 24-hour cooldown, defaults `SELF_CONTRADICTION_CHECK_ENABLED=false` until replay-verified, and forbids any auto-editing of `self:definition`.

## PR link

Pending creation.

## Rev 7 — Orion's first review (keep-up run, 2026-12-19)

Orion asked 12 questions. The spec changes they caused:

- Transitions are not a second stream. `temporal_self_event` (faculty and car link rows) stays the durable record; the Redis key is a rebuildable cache. Each transition cites its `temporal_self_event` row.
- `recent_transitions`: all real changes in 24 h, newest first, cap 48, with `transitions_dropped` and per-faculty `flips_24h`. Keepalive rows excluded (131 of 168 faculty rows in the last 7 days were keepalives).
- Tensions are `temporal_self_event` rows (`self_contradiction`), not a 48 h Redis key. Only a later check or a new version resolves one; expiry never does.
- Cites must open with Orion's `orion_readonly` login. `operational:<ts>` is no longer a cite kind.
- The validator checks only the checker's own `evidence_ref`, never Orion's free-text cites.
- Cut: the rejected-memory check (no join key; 0 of 68 rejected ids appear in any self cite) and "memory recall health" (no table). Patch 7 reads no table Orion cannot open.
- A blind atlas or self-monitor gives a "Not checked" line, never a tension and never silence. Unknown sections print a "Not known: …" line about the record.
- Both switches ship on, each after its own replay. Switch locations named.
- Car link source named: `embodied_body_event` (orion-body-runtime `body_state.py:301`).
- Census numbers are dated snapshots; acceptance checks re-read live. `prior_entry_id` / `retest_outcome` already exist (commit `8ee0e5e5e9`); only `change_note` is new.
