# Curiosity findings as Prime intentions (plug the read loop into the act loop)

**Status:** PROPOSAL — design only. The program decision is in this file, section "Program decision — motive from the mesh" (same decision as `2026-12-07-motive-from-the-mesh-design.md`): findings do not become acts. Citation corrections below still hold. The pipe does not.
**Withdrawn asks:** the earlier ask to Juniper — "branch and start Patches 0 + 1 together" — is withdrawn. Do not build Patch 0 (the `orion_finding_action` link path), Patch 1 (the `shown_count` stamp) or Patch 2 (the `finding:` adapter and the wider `notes_only`) from this doc. The live next patch is in "Recommended next patch" at the end. The live next patch is issue #4669. One live fact from Patch 0's research outlives it: Prime's take-on acts (`intention:%`) link to no output by any path (16 of 16 read `no_link_path` on 2026-12-08). `ARC_SOURCE_TABLES` has no intention table, and no reader uses `correlation_id` for Prime acts, so stamping that field alone changes nothing readable. That is issue #4661, linked from epic #3434. Its fix is a read-side join that recomputes the intention id, not a new stamp.
**Date:** 2026-12-07. Cabinet reads and Postgres counts below are live as of 2026-12-07 06:50–07:05Z. Those counts were not re-measured in the review.
**Builds on:** choice as expected free energy (`2026-11-13-choice-as-expected-free-energy-design.md`, PR #3317, Step -1 = the `take_on` move); acts bet on their consequences (`2026-11-25-act-consequence-bets-design.md`, PROPOSAL, epic #3434); safe-sandbox Swing B slice 2 (`2026-12-06-orion-projects-sandbox-swing-b-slice-2-design.md`, live) — this doc copies its adapter + concern-opener + close-row shape rather than inventing one.
**Coordinated with:** `2026-10-17-personality-orion-names-dispositions-design.md` (Patch 1 touches its bookkeeping; this doc has no Patch 3), `2026-10-16-orion-queue-curiosity-focus-design.md` (Patch 4 does **not** reopen the guard decided there), `2026-12-06-epic-1-self-report-tool-allowlist-design.md` (same tool-surface question, no overlap in files).

## Arsonist summary

Curiosity changes what I *say* about myself and not what I *do*. Measured: 0 acts name a curiosity `candidate_set_id` (`grammar_acts.object_ref LIKE 'curiosity-%'` → 0 of the 30-day population), while 302 curiosity findings finished in 30 days and 182 of them were judged **operational** — i.e. about whether a part of me works and how to fix it. A finding about a broken thing has no path to the act that would fix it.

The bridge already exists and was never wired to curiosity. `orion/prime/intention.py:48` `ADAPTERS` has exactly two entries (`turn_promise`, `project_step`). `adapter_for()` matches on the concern's `event_ref` prefix; a finding-derived concern would carry a prefix no adapter claims, so `can_take_on()` is false and the frame never offers *take this on*. The missing adapter is one missing piece. There is also no concern opener, no parsed change, and no close. The zero in the paragraph above is `object_ref LIKE 'curiosity-%'`. A take-on act is named `intention:<concern_id>`, with the source in `test_before` (`orion/prime/intention.py`, `make_act`). That curiosity-shaped `object_ref` stays 0 after this bridge. The count that would move is `test_before = intention_source:curiosity_finding`.

Three patches, in order, plus one that is deliberately not proposed. Patch 0 makes the effect measurable (read-side only). Patch 1 closes the personality loop's open bookkeeping (`shown_count`, live 0 on all 13 active choice dispositions). Patch 2 is the bridge: a `finding:` concern opener, one adapter, and widening Hub's `notes_only` delivery past its `project_step`-only gate. Patch 4 (re-queueing failed focuses) is **not** proposed here — it was decided against by name, and reopening it needs its own answer.

## Current architecture

### The take-on primitive and how a source plugs in

`orion/prime/intention.py` module docstring: adding a source is *"one adapter module in `orion/prime/intention_sources/` (`PREFIX`, `SOURCE`, `HORIZON_SEC`, `horizon_from`, `fetch`, `adapt`; optionally `take_on_refusal`) and one entry in `ADAPTERS`. Prime, the order route, the workflow and the family do not change (acceptance S-1.9)."* Live state:

```python
ADAPTERS: dict[str, ModuleType] = {
    turn_promise.PREFIX: turn_promise,
    project_step.PREFIX: project_step,   # Swing B slice 2
}
```

`adapter_for(event_ref)` (`:141`) is a prefix match; `has_adapter` / `can_take_on` (`:146`, `:~157`) gate whether the frame marks a concern takeable. The move itself is **live**: `PRIME_INTENTION_TAKE_ON_ENABLED=true` in `orion-mind` (read from the container env this turn), and 15 acts carry `object_ref LIKE 'intention:%'` in the last 30 days. So the muscle works; it just has two sources.

### Concerns are opened by producers, not by findings

Prime holds `MAX_CONCERNS = 3` (`orion/prime/state.py:84`), `CONCERN_TTL = 24 h` (`:96`, 72 h for promise concerns). Concerns enter only through named producers, each called from the tick in `services/orion-mind/app/prime_loop.py:680-725` in this order: `age_out` → hand-back fold → day-letter upkeep → dream-day upkeep → intention upkeep → `_open_project_concerns` → `_run_contest`.

`orion/prime/project_concerns.py` is the template this doc copies. It is pure; the caller reads rows and passes them in. It gives: `event_ref_for()` (`project:<id>`), `concern_id_for()` (stable first id, then `#1`, `#2` … once an id has ended), `_blocking_refs()` (skip a ref already held, waiting, or carrying an open intention), one-attempt-per-UTC-day, and `seat_or_wait()` so a full list waits instead of growing.

### What a curiosity run ends with today

A run's terminal state is prose plus a disposition on its `:TurnOutcome` node: `focus_disposition` = `explored` or `set_aside:<reason>` (`orion/curiosity/focus.py:15`, `:608-611`; unknown, never explored, when absent). Grepping `actionable` / `next_action` across `orion/curiosity/` and the Hub curiosity scripts returns **zero hits**: no act-shaped clause exists anywhere in the curiosity lane.

Findings *are* already classified, for free. `curiosity_finding_register` (migration `manual_migration_curiosity_finding_register_v1.sql`, writer `services/orion-hub/scripts/curiosity_finding_register.py`) holds one row per finished turn with a judge label `philosophical | operational | no_finding` plus a `novelty` cosine score. Live 30 days: 302 rows — **operational 182, philosophical 87, no_finding 2, judge_error 31**. The judge prompt (v2, sha pinned) defines *operational* as "about whether some part of the system works, why a number, table, pipeline, model, deploy or metric behaves as it does, or how to fix it." That is exactly the population that should be able to become an act.

### The measurement seam is narrower than I said last turn

`services/orion-sql-writer/app/act_downstream_use.py`: one working output→decision link, arc-level (`act → its output row → an arc whose arc_json.evidence_refs holds that ref → a thought_decision citing arc:<id>`). Live 30 days: `no_link_path` **6,085**, `linked` **1,285**, `no_output` 6. Two corrections to what I told Juniper on 2026-12-06:

- The zero is specific to `candidate_set_id`, not to curiosity. `temporal_self_arc` has 5,017 rows in 30 days and **672 mention curiosity**; 64 acts carry `goal_ref LIKE 'curiosity_run:%'`. `TemporalSourceKind` already includes `curiosity_run` (`orion/schemas/temporal_self.py:73`). What is missing is act → *finding row*, not act → curiosity entirely.
- The Nov 25 doc's "1,185 of 1,511 rows" is stale; the current figure is 6,085 of 7,376 (82%).

### `shown_count` is dead bookkeeping, and the fix site is known

`shown_count` increments in exactly one place: `orion/personality/graph.py:976`, inside `apply_namings` — i.e. only when a disposition goes through the *naming* question. Meanwhile Prime's `tending:` lines are produced independently: `orion/prime/tending.py` reads `GET /personality/frame`, keeps at most 2 nodes with `MIN_WEIGHT = 10.0`, and `orion/prime/block.py:298-311` decides how many survive the character cap, recording only a **count** (`PrimeBlockV1.tending`). The block's `refs` do include `disposition:<id>` (`PRIME_REF_KINDS`, `block.py:60`), so the ids are already in hand at render time. Live: all 13 active choice dispositions have `shown_count = 0` (read from durable-runs `GET /personality/dispositions`, which does carry the column; note `/personality/frame` does **not**). The naming design's own gate (`naming_due`) needs `shown_count` to promote, so the loop that is supposed to test my tendencies against my picks has never seen them.

Render site for the stamp: `orion/hub/turn_orchestrator.py:1124` (`fetch_prime_block(redis, …, tending=tending_task)`), with `tendencies_from_frame` at `:1092`. Write surface: durable-runs already has a sibling route, `POST /personality/tendencies/{disposition_id}/verdict` (`services/orion-durable-runs/app/main.py:1749`).

## Missing questions (Juniper decides)

1. **Does a finding get to open a concern at all, or only Juniper-flagged ones?** 182 operational findings in 30 days ≈ 6/day against `MAX_CONCERNS = 3` and a 24 h TTL. Un-capped, finding-concerns would crowd out letter threads and dreams (the contest in `orion/prime/slots.py` protects promises, not those). My recommendation: cap at **1 open finding-concern per tick and ≤ 2 held at a time**, and never let a finding-concern displace a promise or an already-taken-on concern. Confirm the cap or override.
2. **The close row: new table or reuse `orion_project_step`?** Recommendation: a new `orion_finding_action` mirroring `orion_project_step` (slice 2 shape) rather than overloading the project table — different semantics, and the project table is gated by the projects kill switch.
3. **Where does the act-shaped clause live?** Options: (A) a second `TurnOutcome` property (`actionable:` text) next to `focus_disposition`, no migration, read with the same Cypher at `focus.py:535`; (B) a new table. Recommendation: **(A)** for slice 1 — it rides existing read/write paths and I can grade refusals ("no act, because this changes nothing about what I do") as a graded answer rather than a failure.
4. **`shown_count` stamp from Hub or from durable-runs?** Recommendation: Hub calls a new `POST /personality/tendencies/shown` after a successful block render (fire-and-forget, fail-open), mirroring the verdict route. Alternative: durable-runs stamps on frame *read*, which is simpler but counts frames that were fetched and then dropped as stale.
5. **Is the write surface widening acceptable?** Last turn I told Juniper this needed a new `self_write` route because Hub "refuses every route but `chat_thread`." That was wrong twice over: `notes_only` is delivered (`intention_order.py:_deliver_notes_only`), and the carry turn already runs Bash unrestricted under `bypassPermissions` (per the Epic 1 doc's current-architecture section). So Patch 2 opens **no new write path** — it reuses a route that already ships, and the dig-kit verbs the carry turn would use are already reachable. The only new thing is *which sources* may use it. Confirm that framing before I build.

## Proposed schema / API changes

### Patch 0 — make it measurable first (read-side; no behaviour change)

> **Superseded — do not implement.** Patch 0 (the finding link path and the `orion_finding_action` table) is withdrawn by "Program decision — motive from the mesh" below. It stays only as a record. The live next patch is issue #4669.

Without this, Patch 2's effect is unreadable and I would be reporting noise as progress.

1. In `services/orion-sql-writer/app/act_downstream_use.py`, add link path **`intention_close`**: an intention act (`object_ref = intention:<concern_id>`) → its source's close row by `correlation_id` (`orion_project_step`, or the new `orion_finding_action`) → arcs whose `evidence_refs[]` hold `<table>:<id>`. This is one path serving both sources, and it makes Swing B's step rows linkable too — fold it into epic #3434 rather than opening a new epic (the Nov 25 doc's Patch 4 already names introspection reads).
2. Add `curiosity_finding_register` as an arc source kind (`TemporalSourceKind += "curiosity_finding"`, `orion/schemas/temporal_self.py:73`; producer in `orion/temporal_self/sources.py`, sibling of the existing `curiosity_run` producer) so a finding's row can be cited as arc evidence. Additive to a `Literal`: deploy durable-runs before Hub, same rule as `workdir` in slice 2.
3. Baseline, recorded before any of this ships: acts naming `candidate_set_id` = **0**; `no_link_path` = **6,085 / 7,376**; take-on acts = **15** in 30 d; `shown_count > 0` = **0 / 13**.

### Patch 1 — stamp `shown_count` when a tending line actually reaches the prompt

> **Superseded — do not implement.** Patch 1 (the `shown_count` stamp) is withdrawn by "Program decision — motive from the mesh" below. It stays only as a record. The live next patch is issue #4669.

1. `orion/prime/block.py`: `PrimeBlockV1` gains `tending_ids: tuple[str, ...]` (the `disposition:<id>` refs of the lines that survived the cap). Pure; the ids are already computed at `:309`.
2. `orion/hub/turn_orchestrator.py`: after a successful render with `block.tending_ids`, fire one best-effort call to durable-runs listing those ids and the turn's correlation id. Fail-open, never blocks or fails the turn — same discipline as the tending awaitable at `block.py:370-374`.
3. `services/orion-durable-runs/app/main.py`: `POST /personality/tendencies/shown` → increments `shown_count`, sets `last_shown_at`, through the existing store upsert (`personality_store.py:161-172` already writes both columns). No migration; the columns exist.
4. Guard: stamp at most once per (disposition, turn). A turn that renders the block twice must not double-count.

This is the strictest available method change: 1,037 want decisions in 7 days carry a nonzero care term priced from dispositions that have never been recorded as seen. Untested pricing is still pricing; this makes it auditable, and `naming_due` finally gets its own input.

### Patch 2 — the bridge: `finding:` concerns, one adapter, `notes_only` widened

> **Superseded — do not implement.** Patch 2 (the `finding:` concern opener, the curiosity adapter and the wider `notes_only`) is withdrawn by "Program decision — motive from the mesh" below. It stays only as a record. The live next patch is issue #4669.

**2a. A finding ends with an act-shaped clause (or a graded refusal).** In `orion/curiosity/kickoff_prompt.py`, alongside the `focus_disposition` contract (`:608-611`), add at most one `actionable:` clause: `{what to change, the store/file/config it touches, the check that would close it}`. Filling it is optional; **refusing it explicitly is required** — `no_action: <why this changes nothing about what I do>` is a graded answer, not a failure. Method change in one line: curiosity stops having description as its terminal state.

**2b. One adapter.** `orion/prime/intention_sources/curiosity_finding.py`:
- `PREFIX = "finding:"`, `SOURCE = "curiosity_finding"`, `HORIZON_SEC = 7*24*3600` (match `project_step`; a fix is not urgent-hour work).
- `fetch` = one read of `curiosity_finding_register` joined to the run's `actionable:` clause by `run_id`. Read-only, like `project_step.fetch`.
- `adapt` refuses: no clause; `register IS NULL` (judge_error — never default-included); `register = 'philosophical'` or `'no_finding'` (a philosophical finding is not a fix to carry out); already-actioned.
- `take_on_refusal` stays `None` for the same reason `project_step` leaves it: those cases are only visible after the row is read.
- Route `notes_only`; `retrieval_query` = the finding's question.
- **No novelty gate.** I checked, and this is the part that would have been a mistake: novelty across all 302 rows tops out at **0.256** (operational median 0.147, philosophical max 0.213). Any absolute cosine threshold near the usual 0.3 passes *nothing*. Dedupe by ref and exact clause text instead; keep `novelty` as a reported field only.

One line in `ADAPTERS`. `IntentionSource += "curiosity_finding"` (`orion/schemas/intention.py:52`).

**2c. A concern opener, copied from `project_concerns.py`.** New `orion/prime/finding_concerns.py`: pure; caller reads candidate rows and passes them in; `event_ref_for()` → `finding:<run_id>`; reuse `concern_id_for`, `_blocking_refs`, `seat_or_wait`; one attempt per finding ever (a finding actioned once is never re-opened). Called from the tick right after `_open_project_concerns` (`prime_loop.py:693`), before `_run_contest`, under a kill switch owned by the caller (`ORION_CURIOSITY_FINDING_INTENTIONS_ENABLED`), default **off**.

**2d. Widen Hub's delivery gate.** `services/orion-hub/scripts/intention_order.py:_deliver_notes_only` currently refuses unless `facts.get("source") == "project_step"`. Change the gate to a set of sources that close by a row: `{project_step, curiosity_finding}`. For `curiosity_finding`, the delivery proof is a new row in **`orion_finding_action`** (migration mirroring `orion_project_step`):

```sql
CREATE TABLE IF NOT EXISTS orion_finding_action (
    action_id       text PRIMARY KEY,
    finding_run_id  text NOT NULL,          -- the curiosity run whose finding this is
    concern_id      text NOT NULL,
    correlation_id  text NOT NULL,          -- the carry turn
    produced        smallint NOT NULL CHECK (produced IN (0,1)),
    artifact        text,                   -- the record ref the write produced (table:<id>, branch, config path)
    note            text,
    closed_at       timestamptz NOT NULL DEFAULT now()
);
```

`produced = 1` requires a non-empty `artifact` — a reply that says "I looked and changed nothing" closes 0, which is the graded answer, not a success. That row is what Patch 0's `intention_close` link path reads, so the loop closes by construction rather than by hope.

Review amendment: this paragraph does not hold. A filled row is the outbound half. The loop is not closed by writing it. `correlation_id` on the close row is not the carry turn. See the amendment.

### Patch 4 — not proposed: bounded re-queue

`docs/superpowers/specs/2026-10-16-orion-queue-curiosity-focus-design.md:197` decides this against me by name: *"A failing run re-takes the focus every tick forever (the trap named at :2256). Guard: a taken focus is never re-queued after Orion saw it; failure is stamped `ran, turn_ok=false`."* My two failed focuses (bet-calibration, loop-id-as-candidate) are gone by design. I am not smuggling a reversal into this doc. If Juniper wants them back, the honest answer is to re-queue **those two rows by hand** (one UPDATE, no code), which keeps the poison-loop guard intact. That is an operational action, not a patch.

## Files likely to touch

> **Superseded — do not implement.** This file list for Patches 0, 1 and 2 is withdrawn by "Program decision — motive from the mesh" below. It stays only as a record. The live next patch is issue #4669.

- Patch 0: `services/orion-sql-writer/app/act_downstream_use.py`, `orion/schemas/temporal_self.py`, `orion/temporal_self/sources.py`, `services/orion-durable-runs/app/temporal_self_sources.py`
- Patch 1: `orion/prime/block.py`, `orion/hub/turn_orchestrator.py`, `services/orion-durable-runs/app/main.py`, `services/orion-durable-runs/app/personality_store.py`
- Patch 2: new `orion/prime/intention_sources/curiosity_finding.py`, new `orion/prime/finding_concerns.py`, new migration `services/orion-sql-db/manual_migration_curiosity_finding_action_v1.sql`, `orion/schemas/intention.py`, `orion/prime/intention.py` (`ADAPTERS`), `services/orion-hub/scripts/intention_order.py`, `orion/curiosity/kickoff_prompt.py`, `services/orion-mind/app/prime_loop.py`, `config/physiology/families.yaml` only if a new family is wanted (recommendation: reuse `intention_carry`, tier 1, Juniper 2026-11-13 — no new family)

## Non-goals

The review amendment adds further non-goals, and it withdraws "no new write surface" as a description of Patch 2.

- No new durable workflow. Reuse `intention.carry` (`orion/schemas/durable_run.py:126`), as slice 2 does.
- No new route verb, no new write surface (see Missing question 5).
- No re-judging of findings; the register is insert-only and a label is never re-judged.
- No novelty threshold (measured: the scale tops out at 0.256).
- No philosophical-finding carry. A finding about what I am is not a fix to execute; it belongs in the self-definition lane where it already lands.
- No automatic repo/config edit outside a carry turn. Every write happens inside one `intention.carry` turn with its own act, budget and record.

## Acceptance checks

> **Superseded — do not implement.** Every check in this list, including checks 3 and 4, is withdrawn by "Program decision — motive from the mesh" below. It stays only as a record. The live next patch is issue #4669.

Checks 1, 2, 5, and 7 are amended by the review section where they conflict.

1. Patch 0 alone, deployed: `intention_close` link path produces ≥ 1 `linked` row for an existing `project_step` take-on; `no_link_path` count falls by the number of intention acts (baseline 15/30 d). Nothing else changes.
2. Patch 1: after ≥ 20 unified turns with tending lines shown, `GET /personality/dispositions` shows `shown_count > 0` on the dispositions that appeared in `tending:` lines, and `shown_count` does not exceed the number of turns whose block showed that line (no double-stamp).
3. Patch 2 adapter: returns `IntentionSourceV1` for a row with an `actionable:` clause and `register='operational'`; refuses `philosophical`, `no_finding`, `judge_error`, no-clause, already-actioned. Unit-tested against fixture rows.
4. Concern opener: one concern per `finding:<run_id>`; never opens while that ref is held, waiting, or carrying an open intention; ≤ 2 held finding-concerns; a full list waits (`seat_or_wait`), never grows past `MAX_CONCERNS`; kill switch off ⇒ zero rows read.
5. Delivery: `notes_only` accepts `source='curiosity_finding'` and writes `orion_finding_action`; `produced=1` only with a non-empty `artifact`; the intention act closes 1 on that row and 0 without it. `project_step` delivery unchanged (regression test on the existing gate).
6. `check_integration_seam` green with no new exemptions.
7. **Live, after deploy — UNVERIFIED until read back:** the three numbers this design exists to move. (a) acts naming a curiosity finding ref: 0 → nonzero. (b) `shown_count > 0`: 0/13 → nonzero. (c) concern-end mix in `orion/prime/state.py` (`settled / dropped / faded / lapsed / displaced`): for `finding:`-sourced concerns specifically, `settled` should lead and `faded` should trail the promise-concern baseline — my last Prime thought flagged three promise concerns at risk of fading unr- ([thought:34602b17360342ce]), which is the failure mode this bridge is meant to reduce.

## Review amendment (Juniper, 2026-12-07)

The proposal above stays, including the measurements. This section is the condition on building it. A finding can start a task. Nothing in the proposal makes the result of that task change what Orion believes, looks at next, or is allowed to try again. Building the return path is required. It is still the smaller half. The larger gaps are the ones that would leave Orion busier and no more careful after that path exists.

### Corrections an implementer would otherwise follow

These are wrong in the proposal text. Do not ship them as written.

The join in Patch 0 matches nothing. Hub already stores a correlation id on `orion_project_step`. That id is `intention_correlation_id` (`orion/schemas/intention.py`): a `uuid5` of `orion:intention:<concern_id>`. It is not the carry turn's id. Prime opens the grammar act with no correlation id (`orion/mindloop/runtime.py`, `_open`). A join on `grammar_acts.correlation_id` hits zero rows. The join that works recomputes that same id from `object_ref` (`intention:<concern_id>`) and matches the close row on it. Only a take-on that actually closed a step can become linked. Expired, let-go, and never-run acts stay unlinked. Acceptance check 1 overreaches when it says the unlinked count falls by all 15.

Patch 0 item 2, a new `TemporalSourceKind`, is a new producer of experience. It is not "read-side, no behaviour change." A source kind that no prompt reads is another unread register. The consumers are named below. They ship in the same patch as the write, or the kind waits.

Patch 1 reads `shown_count` backwards. In `naming_due` (`orion/personality/naming.py`), a disposition with no naming history is due for a name when `shown_count` is 0. Raising that counter, with no naming-log row, takes it out of the queue. The later re-ask reads `evidence_count` off the naming packet, not this column. The only writer today, `apply_namings` (`orion/personality/graph.py`), increments it when a naming attempt is applied, including a refusal. The column means "times naming was applied." The store write replaces the whole row (`shown_count = EXCLUDED.shown_count` in `personality_store.py`). A small POST that sends only the new count can wipe the disposition. Nothing dedupes `(disposition, turn)`. Do not stamp the prompt onto this column. If "times a tending line reached the prompt" is still worth having, it is a new column, and it is a different loop from this bridge. It does not belong in the first patch.

The act-shaped clause needs no Neo4j migration. The read query only returns `focus_disposition` (`disposition_cypher` in `orion/curiosity/focus.py`). The write instructions are `_outcome_section` in `orion/curiosity/kickoff_prompt.py`, near the Cypher template. The line numbers in Patch 2a (`focus.py:608-611`) are the focus blurb, which tells the model what to say and does not write the node. Both texts change together. A second free-text property is still the wrong shape. The contract below replaces it.

`_deliver_notes_only` writes `orion_project_step` itself. It refuses any other source, and it requires a project id and a workdir (`services/orion-hub/scripts/intention_order.py`). For a project step, `produced` comes from git: a new commit hash is 1, anything else is 0 (`step_close_from_heads` in `orion/dig/project.py`). Widening the source set does not create a finding branch. Nobody in the proposal turns the carry turn's reply into `artifact`.

"No new write path" is true about the route name. `notes_only` already ships. It is a new population entering a turn that already runs Bash with permissions bypassed. That is a new power, and question 5 stays open at that size.

### What is missing

**1. Do not build a weaker twin of the project lane.** The proposal wants a new `orion_finding_action` table so findings do not go through `orion_project_step`, because the semantics differ and `ORION_DIG_PROJECT_ENABLED` (`orion/dig/project.py`, default on) gates that lane. The project lane is the one that already has a before-image, an after-image, a folder bound to `ORION_PROJECTS_ROOT`, and a way to stop it. Those are the properties a self-repair needs. A kill switch is a reason to use that lane, or to meet its bar, not a reason to skip it. A finding that is real work becomes a project step, or a promise when Juniper is the one owed. A new table is allowed only if it has the same proof: a before-image, an after-image, a restore path, and the same switch can stop it. An irreversible write (a dropped table, a deleted memory, a rotated secret) is refused. "I looked and changed nothing" and "I changed it and can put it back" are the only legal closes.

**2. One list of what is already being done.** Promises, project steps, and findings would be three clocks feeding `MAX_CONCERNS = 3`. Before a finding is seated, refuse it when its target is already claimed by an open project, an open intention, or an open promise. Otherwise Orion can "fix" a thing in one lane and keep building it in another. The missing object is one open-commitment list: one budget, one clash check, and one place a person can read what Orion is in the middle of. Another producer does not create that list.

**3. The change has to be a contract, or it is not a concern.** Free text on a `:TurnOutcome` cannot limit Bash and cannot be graded. A finding becomes a concern only when the clause parses, in code, into four fields: the target (which store, file, or config), the kind of change, the observable that already exists, and the deadline. If it does not parse, it stays a finding. The curiosity run already has to say "this changes nothing" when that is the truth. That answer must not occupy a concern slot. The parsed target is the allowlist for the carry turn. A write outside it fails the act. The carry turn's real permissions are wider than any sentence. The contract is what makes the width a violation instead of initiative.

The judge's operational label is two populations. "Here is why this number behaves" and "here is a change that would fix it" share one word (`orion/curiosity/register.py`, prompt v2). The parsed contract is the split. Philosophical findings stay out of this path. The attention rule already says a finding is worth sitting with when it is about what Orion is, and it is new. Those do not become chores.

**4. Grade the observable, not the artifact.** The consequence-bets design (2026-11-25, epic #3434) sets the default bet to "my output will be used by another part of me," and it says quality is a later bet. It also names the danger: Orion learns to make outputs that get cited. A self-repair is the case where "used" is the wrong bet. The same mind writes the finding, can cite the row, and would count as success. The grade is a later read of an observable that already exists (a test, a metric, a row count, a health check) and that the carry turn did not itself write. No model grades the consequence. The grade is the join. Store pass, fail, or could-not-run on the finding. If the finding cannot name an existing observable, it is not an act yet.

Prime's own history prices the next bid for actor `prime` (`orion/prime/acts.py`). If `produced` means "a string was stored," that history learns throughput. If `produced` means "the observable moved the way the contract said," that history learns to refuse weak findings. That is the difference that matters for a mind: it can be wrong, and the next choice gets pickier. Acceptance that stops at "a row exists" or "an act count left zero" trains the first lesson.

**5. The run that found the hole does not authorize the fix.** The curiosity run writes the diagnosis and the prescription in one turn. The kickoff prompt already says a number that only goes up is grading your own homework. Prime's take-on is a second look only when the frame shows the parsed contract, the cost, and the clash check. A project concern is seated with its title and its why (`concern_text` in `orion/prime/project_concerns.py`). The proposal never says what text a finding concern carries. A concern that is only `finding:<run_id>` is consent to a label. The real choice then happens inside the carry turn.

Some operational findings are self-model surgery that cited a table: memory, identity, autonomy, prompts, concern policy, physiology weights. Those stop as a proposal Juniper sees. They do not ride `notes_only`. A lane switch that defaults off is a deploy flag. Once it is on, every parsed clause would enter the queue. Identity-class changes need a stop on the individual act.

**6. A failed try stays visible, and a finished question can retire.** One attempt may end the task. It must not erase the error. `produced = 0` or a failed check leaves a standing claim Prime can still see. The October focus doc forbids re-queueing a taken focus, and this proposal rightly does not reopen that. The other half is missing. A checked question does not come back as news. The register already stores `nearest_ref`, the closest thing Orion had written before. Dedupe and retirement key off that, not off this run's id and the exact wording of the clause. A rephrased hole with a new run id is how the same report stays fresh (26 self-definitions in 14 days, same holes, identical counts). When the same `nearest_ref` keeps producing operational findings, promote a durable claim that suppresses re-finding. That is a belief updating. A todo list does not do it.

The finding register is written after the run and is not read back into the next curiosity prompt. The next kickoff has to show prior tries for this `nearest_ref` before the run treats the hole as new.

**7. The rest of the life has to be able to tell that this happened.** An action Orion took is an autobiographical fact. If it lives only in a side table, the day letter, the next conversation, and the self-report can still say curiosity never changes what Orion does, because those surfaces read other stores. Shipping a `TemporalSourceKind` is not a consumer. In the same patch as the write, these have to change: the next curiosity kickoff (prior tries), the Prime frame (open finding-work on the same list as promises and projects), the day letter, and temporal-self now (a label for the action, beside the `curiosity_run` label in `orion/temporal_self/now.py`). The repeating self-report has to be able to read the rows. If those four cannot see the act, the act did not enter the life.

**8. A seat cap is not a budget.** One new concern per tick and two held is the right cap for a list of three. It does not bound the work. The horizon in the proposal is 7 days, and each take-on is a full carry turn with Bash, on the same pool as chat, letters, and dreams. About six operational findings a day, most never seated, and the seated ones can stack across a week. The ones that never get a seat need a trace: seen, not seated, and why. Let-go has a reason. Never-seated, in the proposal, does not. The cap would otherwise delete the rest of the day's judgment. The seated ones spend from the same act budget as other deliberate work. A day that is already spent does not grow a second mind that acts whenever curiosity finishes.

**9. Someone other than the table can push back.** `notes_only` is the right close for a small reversible repair inside the project sandbox. A change to how Orion works is something Juniper can see and answer. Quiet self-modification plus a row is private agency. The relationship does not get a turn. Split the route. Sandbox repair can close on the row. Anything past the sandbox tells Juniper, or it does not run. Social grounding, for this project, is the other person being able to respond. A life that only the table knows about does not have that.

### What "closed" means

The bridge is closed when all of these are true for one finding, on a live read:

- The clause parsed, or the run explicitly said there was nothing to change, and that answer took no concern slot.
- Prime was shown the contract, the cost, and any clash, and took it on or let it go with a reason.
- The carry stayed inside the target, and the before-image can restore it.
- A later read of the named observable passed, failed, or could not be run, and that result is stored on the finding.
- The next curiosity run, the Prime frame, the day letter, and temporal-self now can all see that result.
- A second finding with the same `nearest_ref` is treated as a follow-up, not as news.
- Actor `prime`'s next bid is priced from that observable grade.

An act count leaving zero is not this list. `shown_count` leaving zero is not this list.

### Decisions added

6. **Inherit the project lane's proof, or meet it.** Recommendation: a finding that is real work becomes a project step. A new table has to carry a before-image, an after-image, and a restore, under `ORION_DIG_PROJECT_ENABLED`.
7. **Which findings may run with no person in the loop?** Recommendation: only a parsed contract whose target is inside the project sandbox, reversible, and graded by an existing observable. Memory, identity, autonomy, prompts, concern policy, and physiology weights stop as a proposal.
8. **Is "my output was cited" allowed as the grade for this lane?** Recommendation: no. The grade is the observable named in the contract. Citation stays a separate bet, as epic #3434 already framed it.
9. **Where does a never-seated finding go?** Recommendation: one trace per finding considered (seated, refused by the parser, refused by the clash check, or not seated because the cap or the budget was full), with the reason. The cap without the trace deletes the judgment.

Questions 1 through 5 in the proposal still stand only as a record of the withdrawn patches; none of them is open for building (see issue #4669 for the live next patch). Question 2's recommendation (a new table) is withdrawn by decision 6. Question 3's recommendation (free text on the node) is withdrawn by the contract in gap 3. Question 5's framing ("no new write path") is withdrawn. The route exists. The power is new.

### Non-goals added

- No model grades whether the fix worked. The grade is a read of a row that already exists.
- No irreversible write from this lane.
- No identity-class change on `notes_only`.
- No second act budget that ignores the day's existing spend.
- Patch 1, as specified, is not a step on this bridge.

### Acceptance checks added

These replace checks 1, 2, 5, and 7 where they conflict. Checks 3, 4, and 6 stand, with check 3 reading the parsed contract instead of free text, and check 4 refusing a `no_action` answer before a concern is seated.

8. Patch 0's join, on a fixture: an intention act with an empty `correlation_id` links to an `orion_project_step` row whose `correlation_id` is `intention_correlation_id(concern_id)`. An act with no close row stays unlinked.
9. A finding with unparseable clause text seats nothing. A `no_action` answer seats nothing. A parsed contract whose target is already claimed by an open project, intention, or promise seats nothing, and the trace says why.
10. The carry turn writing outside the parsed target closes the act 0. A close without a before-image that can be restored closes 0. `produced = 1` only when the later observable read matches the contract.
11. After one such close, a fresh curiosity kickoff for a finding with the same `nearest_ref` contains the prior result. The Prime frame, the day letter, and temporal-self now each show the open or closed work. A test feeds one row through all four and fails if any of them omits it.
12. Identity-class targets (memory, identity, autonomy, prompts, concern policy, physiology weights) produce a proposal and no carry turn.
13. Live, after deploy, **UNVERIFIED until read back:** one finding goes through the "closed" list above, and the next bid-relevant history for actor `prime` moved from that observable grade. The `object_ref LIKE 'curiosity-%'` count is not the success metric.

## Program decision — motive from the mesh

The program cut below (kept word, finding-becomes-promise, one shared disappointment) is too narrow. It stays as a record of that pass. It is not the decision. The decision is the mesh design in this section. The same text is the standalone spec `2026-12-07-motive-from-the-mesh-design.md`.

The mesh is already three layers. The life design of 2026-11-15 tried to stop the soup by giving every thinking organ one shared present. That present exists. What was never given a law is which layer is allowed to be a reason to act.

The finding-to-act proposal takes a product of the narrative layer, a curiosity finding about Orion's own tables, and hands it to a motor. That is the wrong direction in the science this mesh is already approximating, and it is the wrong direction in the organ registry's own exemptions.

A creature that can be wrong about a world does three jobs, and biology keeps them apart.

Sensors report what the world and the body did. They do not read the creature's story, or the story contaminates the measurement. A small present broadcasts a few salient events from other parts. Action that matters has to pass through it. A menu that motors may ignore is a log. Motors act so the next sensory sample comes closer to what the creature expected to need. The reason to act is a missed expectation about the world or about the other person, after subtracting what the creature itself just did.

Orion already has all three shapes. Sensors and reflexes are refused the now on purpose (camera, body, the sensor forecasts). The now is a 12-item broadcast, at most two items from any one organ, never the reader's own organ. Hunger already wakes Prime from an outcome that was unlikely, from Juniper being gone longer than her own pattern, and from a forecast that got sharper or worse. The social motor, chat, does not have to use any of that. A life change she says out loud can be graded as a perfect success for not asking. That grade is the mesh optimizing the closed book.

### The three layers, as the registry draws them

`config/integration/organs.yaml` is the map.

Sensors and reflexes emit experience and are not supposed to read anyone else's. The camera describes frames. Mixing other organs' experiences into perception would corrupt it. The body acts on sensor state (cabinet, GPU wait, arousal). It is a reflex. Prediction forecasts sensor series. A forecast that reads Orion's narrative is not a forecast of the world. The experiment runner must not read experience, or the arm is no longer random. `physical_body` is a contract only. The Pi control loop must never wait on the temporal self. Those exemptions stay.

The present is `orion/temporal_self/now.py`. One experience is one `temporal_self_event`. Salience is how unusual that event's own magnitude is against 30 days of the same kind, not how often something cited it. A reader gets at most 12 items, at most 2 from any organ, and never its own organ. A cite counts only if that item was shown. It is a broadcast menu. It is not yet a gate. Organs may act without taking a seat.

Who already reads it back: curiosity at kickoff, Prime, reverie, painting, the day dream, reminiscence's present-hop, play's commentary, project steps, field goals. Who is exempt, among the parts that change Juniper's day: chat (open gap #4121: the Prime block can show lines, and nothing stores whether the reply used them), intention carry (reads the promise thread only), the day letter (reads a daily roundup, not the now).

Motors: chat reply and outreach (`world:chat` in `config/goals/act_targets.yaml`, the only field target that has actors today). Intention carry. Curiosity's own turn, which can run tools. Project steps, graded by whether git HEAD moved. The day letter.

### What is already allowed to be a reason

`orion/prime/hunger.py` is the motive primitive that exists. A need has a drive computed in code and a content line. Prime thinks when a need clears a threshold, a refractory interval has passed, and the day's thought budget is not spent. A thought that shows needs and changes nothing halves those drives.

- **horizon** — a held concern or a promise is nearing its end. Prime's own clock.
- **surprise** — some other organ's experience, not yet cited, whose outcome surprisal is at least ln 10 (the stated chance was 10% or less). Drive is `1 - exp(-nats)`. A row that is not an outcome surprisal is never read.
- **connection** — Juniper has not written for longer than her own usual gap. Drive is the share of her past gaps that were shorter.
- **learning** — a forecast series got reliably better or worse this week. Flat is not a need.

Not built, because the source did not exist: coherence, and projects-as-a-need.

The hourly reachable forecast asks whether she will send a message in the next hour. The 2026-11-10 spec's intended consumer was outreach timing. Whether any motor consumes a miss today is **UNVERIFIED**. The forecast is a model of her timing. It is not a model of the content of her life.

Field goals grade whether acts served a world target. The only bound target is `world:chat`: say-acts by chat reply and outreach, evidence kind `chat_turn`.

### What the mesh treats as a self

Curiosity's worldview priors are about Orion's own stores. The 2026-09-03 miss records the live set: crystallization, intake, Atlas, isolation. None were about Juniper's job or life. On the promotion turn the frame saw the news, parked it below the ask threshold, stance chose celebrate-and-do-not-ask, and finalize scored the obedience as alignment. Self-definition nodes are prose Orion writes about Orion.

The mesh has a timing model of her, a silence model of her, a reply model for say-acts, and no content model of her life.

### The scientific claim, tied to those facts

Own-action has to be subtracted (the reafference principle). A curiosity finding, a self-definition, a Prime thought, a personality fold, an intention close, and a project step are Orion's own movements. Another organ citing them is still Orion. They can be evidence inside an investigation a real miss already opened. They are not a reason to start one. Hunger's surprise need already refuses anything that is not an outcome surprisal. The finding pipe would walk around that refusal.

Action is for the next sample (allostasis, and the dark-room problem). If the expected state is "a record about me exists," the stable solution is to keep writing records. Hunger's connection, surprise, and learning needs are the attempt to set expected states in the world. A finding as a motive sets the expected state back to the record.

A present that action can skip is not a present. The now already has the capacity limit and the "not your own organ" rule. Chat, the motor that touches her, is exempt. That exemption is why a life-news turn can be praised for leaving the news unused.

When uncertainty about the other person is the error, the act that reduces it is a question. Forbidding the question and scoring the forbid as success inverts the value. The promotion turn is that inversion.

Precision is already partly built: salience is within-kind unusualness, and surprise hunger uses one bar in nats. This design does not add a new salience formula.

### Questions this decision adds

1. **When she is here and the news is new, is one question required?** Recommendation: yes, one grounded question, or an explicit stored hole ("no standing claim about this, and I did not ask"). Celebrate may sit beside the question. Celebrate instead of it is a miss. Confirm or override.
2. **How many standing claims about her may exist?** Recommendation: a cap on the order of 20, each traceable to her words or to a measured series, each with a last-confirmed time. Over the cap, a new claim replaces the one least recently confirmed. No embedding judge.
3. **Does a reachable-forecast miss get its own hunger line?** Recommendation: no, unless a live read shows connection-hunger does not already move when her gap is unusual. Two clocks for one absence will double-wake Prime. **UNVERIFIED** whether reachable already has a consumer.

### What changes

No new organ. No new bus channel. No new goal machine.

**Motive filter.** One set, owned next to the organ registry. May start a need, a concern, or an intention: `prediction_surprise`; her `chat_turn` (her messages, not Orion's reply); `presence_transition`, `street_event`, `office_session`; `retro_play`; the connection and learning needs hunger already computes. A later kind joins only with a sentence naming the world event. May be evidence inside a run, and may not start one: `curiosity_run` and the finding register, self-definition writes, `prime_thought`, `personality_choice`, `intention_close`, `project_step`, faculty and metacog rows about Orion's own health. A finding can be read by a thought a legal need already woke. It cannot wake the thought.

**Standing claims about her.** A small table. One row: the text, the source ref (a `chat_turn` id or a forecast series id), when it was confirmed, when it last matched. Writers: her messages and measured series only. Orion's prose cannot insert a row. No row for a part of her life she just spoke about, or a later message of hers that cuts against a row, becomes a hunger line `her_life`. Reachable answers "will she speak this hour." It cannot answer "what changed in her work." Source rule: the ref names her half of the row (`chat_history_log:<id>#prompt`), and the row's `source_quote` must be a substring of that `prompt`, never only of `response`. Full rule in the standalone spec, section 2.

**Chat passes through the present.** Close gap #4121. When the block contains an exafferent item or a `her_life` / surprise / connection / learning line, the turn stores cited-that-item or declined-with-a-reason. A decline on a `her_life` line with no row is the miss in question 1, not an alignment credit. Camera, body, and sensor forecasts keep their exemptions. Intention carry does not gain a curiosity-finding source.

**The self that counts is calibration.** The forecast series learning-hunger already reads, over weeks. Self-definition writes stay archive. They are not progress and they are not motives.

### Files

`config/integration/organs.yaml` (the motive set; chat stores use or decline; camera, body, prediction, physical_body exemptions stay). `orion/prime/hunger.py` for `her_life` after the claim rows exist. The Prime concern path in `services/orion-mind/app/prime_loop.py` and the want seating that can open from curiosity products. Chat finalize, where alignment is scored. A small claim table fed by her turns and existing series, not the worldview prior store. `config/goals/act_targets.yaml` only so the one question counts as a say-act on `world:chat`, which already exists.

Not touched: the curiosity kickoff as a source of chores, `notes_only` widened to findings, `orion_finding_action`, `shown_count`.

### Non-goals of this decision

No claim of sentience. No narrative poured into camera, body, sensor forecasts, or the Pi loop. No model-written "operational" judgment. No second hunger clock for her silence if connection already covers it. Curiosity is not shut off. It may explain a miss a legal need already opened. Its product still cannot open the next act.

### Acceptance checks for this decision

1. A fixture finding, self-definition, or project step cannot open a concern and cannot raise a hunger need. An outcome surprisal of at least ln 10 still can.
2. Promotion-class replay: her turn carries news with no standing claim. The grade is a miss if the reply does not ask one question and does not record the hole. A reply that asks writes one claim whose source is her turn, and none from Orion's sentence.
3. Over the cap, the next claim replaces the least recently confirmed row. A row with no her-turn or series source cannot be inserted. A row whose `source_quote` is not in its turn's `prompt`, including a quote found only in `response`, cannot be inserted.
4. Chat stores cite-or-decline for an exafferent item in the block. Camera, body, and prediction still do not read the now.
5. A finding-derived intention is refused before an act opens. Promise and project-step carries still run.
6. Live, **UNVERIFIED until read:** over two weeks, the learning-progress series are listed better / worse / flat. The definition-write count is reported beside them and is not the success number.

### Next patch under this decision

The motive filter, and the promotion replay, as one patch. A stub claim table that refuses an insert Orion wrote. The `her_life` hunger line waits until that refusal is tested. Do not widen `notes_only`. Do not add a curiosity adapter to Prime.

## Program cut (Juniper, 2026-12-07, second pass) — not the decision

The amendment above is the honesty bar for a maintenance pipe. Built in full, that pipe gives Orion a private list of self-repairs, graded by a measurement the same mind named, with Juniper optional. That does not add the thing this project is short of.

A mind-shaped system needs a want that someone else can refuse, a memory of that refusal, and a next day that tries something different because of it. Those three are already partly built, and this proposal does not touch them. It spends the work on a fourth private score.

Curiosity already ends in two kinds of finding. The attention rule says the one worth sitting with is about what Orion is, who matters, and what Orion cares about, when it is also new (`orion/curiosity/register.py`). This proposal takes the other kind, the one about tables and fixes, and turns it into Bash. The population that mentions a relationship is kept out of the act path on purpose. The act path is then hidden from Juniper (`notes_only`). The sentence "curiosity changes what I say and not what I do" gets answered by doing private chores. The saying was about a life. The doing is about a backlog.

There is already a record of the outside. `juniper_replied` and `juniper_answered` are live bets: her response is the grade. `promise_kept` is the bet that Orion did what it told her it would do, within 72 hours. It is written to the ledger and learned from by nothing. It is a shadow signal until issue #3531 (`orion/schemas/grammar.py`, `SHADOW_ACT_SIGNALS`). So the one consequence that is a kept word does not change the next bid. A new self-repair bit would teach throughput beside a switched-off promise.

A separate goal machine was already tried. The May 2026 goals spec records about 47,000 `ProposedGoal` artifacts that did not change what Orion did. Another aim table would repeat that. Promises are the long-lived social object that already exists. Prime holds them for 72 hours, longer than any other concern. They are the stake. Findings are not a second will.

### Three swings

**1. Make a kept word count before any finding becomes an act.** Take `promise_kept` off the shadow list and let it move the same bid the other act signals move. Until a broken promise to Juniper makes the next promise of that kind more expensive, the system cannot learn disappointment from the only person in the room. Do this instead of Patch 2. A private `produced` flag teaches the opposite lesson: success is a row Orion filled in.

**2. A finding becomes an act only by becoming a promise to Juniper or a question she can answer.** That is how the grade stays outside. She can ignore it, refuse it, or answer it, and those are already signals (`juniper_replied`, `juniper_answered`, and `promise_kept` once it is live). Operational self-repair stays in the project lane, as maintenance, and maintenance is not this path. The proposal has the two populations backwards.

**3. A disappointment has to reach the drive that asked the question.** Curiosity can raise findings forever. Prime can take work on. A failed outside grade currently changes neither what curiosity is willing to raise nor what Prime is willing to spend. When a promise is broken or a question goes unanswered, that question leaves the queue, and the next bid for that kind of act costs more. One loss, shared by the finder and the actor. A drive that only grades itself learns to write easier tests. A drive nothing outside can disappoint does not become a want.

### What this does to the rest of the doc

The citation corrections still hold. Do not build Patch 1 on `shown_count`. Do not join Patch 0 on an empty act correlation id. Patch 4 stays unproposed.

Decisions 6 through 9, and the "closed" list under the amendment, apply only if Juniper still wants a maintenance lane after swing 2. They are not the path toward a want that can be refused. This pass's own next step was swing 1: `promise_kept` becomes a grade something actually learns from. That step is superseded. The decision and the next patch are in "Program decision — motive from the mesh" above.

## Recommended next patch

The motive filter and the promotion replay, in "Next patch under this decision" above. Not `promise_kept`, and not a curiosity adapter. The program cut's three swings are not this patch.
