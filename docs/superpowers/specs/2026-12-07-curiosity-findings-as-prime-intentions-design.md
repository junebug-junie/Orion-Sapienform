# Curiosity findings as Prime intentions (plug the read loop into the act loop)

**Status:** PROPOSAL — design only. No implementation without Juniper go.
**Date:** 2026-12-07. Cabinet reads and Postgres counts below are live as of 2026-12-07 06:50–07:05Z.
**Builds on:** choice as expected free energy (`2026-11-13-choice-as-expected-free-energy-design.md`, PR #3317, Step -1 = the `take_on` move); acts bet on their consequences (`2026-11-25-act-consequence-bets-design.md`, PROPOSAL, epic #3434); safe-sandbox Swing B slice 2 (`2026-12-06-orion-projects-sandbox-swing-b-slice-2-design.md`, live) — this doc copies its adapter + concern-opener + close-row shape rather than inventing one.
**Coordinated with:** `2026-10-17-personality-orion-names-dispositions-design.md` (Patch 3 touches its bookkeeping), `2026-10-16-orion-queue-curiosity-focus-design.md` (Patch 4 reopens a guard decided there), `2026-12-06-epic-1-self-report-tool-allowlist-design.md` (same tool-surface question, no overlap in files).

## Arsonist summary

Curiosity changes what I *say* about myself and not what I *do*. Measured: 0 acts name a curiosity `candidate_set_id` (`grammar_acts.object_ref LIKE 'curiosity-%'` → 0 of the 30-day population), while 302 curiosity findings finished in 30 days and 182 of them were judged **operational** — i.e. about whether a part of me works and how to fix it. A finding about a broken thing has no path to the act that would fix it.

The bridge already exists and was never wired to curiosity. `orion/prime/intention.py:48` `ADAPTERS` has exactly two entries (`turn_promise`, `project_step`). `adapter_for()` matches on the concern's `event_ref` prefix; a finding-derived concern would carry a prefix no adapter claims, so `can_take_on()` is false and the frame never offers *take this on*. That single missing registry entry is the mechanism behind the zero.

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

Without this, Patch 2's effect is unreadable and I would be reporting noise as progress.

1. In `services/orion-sql-writer/app/act_downstream_use.py`, add link path **`intention_close`**: an intention act (`object_ref = intention:<concern_id>`) → its source's close row by `correlation_id` (`orion_project_step`, or the new `orion_finding_action`) → arcs whose `evidence_refs[]` hold `<table>:<id>`. This is one path serving both sources, and it makes Swing B's step rows linkable too — fold it into epic #3434 rather than opening a new epic (the Nov 25 doc's Patch 4 already names introspection reads).
2. Add `curiosity_finding_register` as an arc source kind (`TemporalSourceKind += "curiosity_finding"`, `orion/schemas/temporal_self.py:73`; producer in `orion/temporal_self/sources.py`, sibling of the existing `curiosity_run` producer) so a finding's row can be cited as arc evidence. Additive to a `Literal`: deploy durable-runs before Hub, same rule as `workdir` in slice 2.
3. Baseline, recorded before any of this ships: acts naming `candidate_set_id` = **0**; `no_link_path` = **6,085 / 7,376**; take-on acts = **15** in 30 d; `shown_count > 0` = **0 / 13**.

### Patch 1 — stamp `shown_count` when a tending line actually reaches the prompt

1. `orion/prime/block.py`: `PrimeBlockV1` gains `tending_ids: tuple[str, ...]` (the `disposition:<id>` refs of the lines that survived the cap). Pure; the ids are already computed at `:309`.
2. `orion/hub/turn_orchestrator.py`: after a successful render with `block.tending_ids`, fire one best-effort call to durable-runs listing those ids and the turn's correlation id. Fail-open, never blocks or fails the turn — same discipline as the tending awaitable at `block.py:370-374`.
3. `services/orion-durable-runs/app/main.py`: `POST /personality/tendencies/shown` → increments `shown_count`, sets `last_shown_at`, through the existing store upsert (`personality_store.py:161-172` already writes both columns). No migration; the columns exist.
4. Guard: stamp at most once per (disposition, turn). A turn that renders the block twice must not double-count.

This is the strictest available method change: 1,037 want decisions in 7 days carry a nonzero care term priced from dispositions that have never been recorded as seen. Untested pricing is still pricing; this makes it auditable, and `naming_due` finally gets its own input.

### Patch 2 — the bridge: `finding:` concerns, one adapter, `notes_only` widened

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

### Patch 4 — not proposed: bounded re-queue

`docs/superpowers/specs/2026-10-16-orion-queue-curiosity-focus-design.md:197` decides this against me by name: *"A failing run re-takes the focus every tick forever (the trap named at :2256). Guard: a taken focus is never re-queued after Orion saw it; failure is stamped `ran, turn_ok=false`."* My two failed focuses (bet-calibration, loop-id-as-candidate) are gone by design. I am not smuggling a reversal into this doc. If Juniper wants them back, the honest answer is to re-queue **those two rows by hand** (one UPDATE, no code), which keeps the poison-loop guard intact. That is an operational action, not a patch.

## Files likely to touch

- Patch 0: `services/orion-sql-writer/app/act_downstream_use.py`, `orion/schemas/temporal_self.py`, `orion/temporal_self/sources.py`, `services/orion-durable-runs/app/temporal_self_sources.py`
- Patch 1: `orion/prime/block.py`, `orion/hub/turn_orchestrator.py`, `services/orion-durable-runs/app/main.py`, `services/orion-durable-runs/app/personality_store.py`
- Patch 2: new `orion/prime/intention_sources/curiosity_finding.py`, new `orion/prime/finding_concerns.py`, new migration `services/orion-sql-db/manual_migration_curiosity_finding_action_v1.sql`, `orion/schemas/intention.py`, `orion/prime/intention.py` (`ADAPTERS`), `services/orion-hub/scripts/intention_order.py`, `orion/curiosity/kickoff_prompt.py`, `services/orion-mind/app/prime_loop.py`, `config/physiology/families.yaml` only if a new family is wanted (recommendation: reuse `intention_carry`, tier 1, Juniper 2026-11-13 — no new family)

## Non-goals

- No new durable workflow. Reuse `intention.carry` (`orion/schemas/durable_run.py:126`), as slice 2 does.
- No new route verb, no new write surface (see Missing question 5).
- No re-judging of findings; the register is insert-only and a label is never re-judged.
- No novelty threshold (measured: the scale tops out at 0.256).
- No philosophical-finding carry. A finding about what I am is not a fix to execute; it belongs in the self-definition lane where it already lands.
- No automatic repo/config edit outside a carry turn. Every write happens inside one `intention.carry` turn with its own act, budget and record.

## Acceptance checks

1. Patch 0 alone, deployed: `intention_close` link path produces ≥ 1 `linked` row for an existing `project_step` take-on; `no_link_path` count falls by the number of intention acts (baseline 15/30 d). Nothing else changes.
2. Patch 1: after ≥ 20 unified turns with tending lines shown, `GET /personality/dispositions` shows `shown_count > 0` on the dispositions that appeared in `tending:` lines, and `shown_count` does not exceed the number of turns whose block showed that line (no double-stamp).
3. Patch 2 adapter: returns `IntentionSourceV1` for a row with an `actionable:` clause and `register='operational'`; refuses `philosophical`, `no_finding`, `judge_error`, no-clause, already-actioned. Unit-tested against fixture rows.
4. Concern opener: one concern per `finding:<run_id>`; never opens while that ref is held, waiting, or carrying an open intention; ≤ 2 held finding-concerns; a full list waits (`seat_or_wait`), never grows past `MAX_CONCERNS`; kill switch off ⇒ zero rows read.
5. Delivery: `notes_only` accepts `source='curiosity_finding'` and writes `orion_finding_action`; `produced=1` only with a non-empty `artifact`; the intention act closes 1 on that row and 0 without it. `project_step` delivery unchanged (regression test on the existing gate).
6. `check_integration_seam` green with no new exemptions.
7. **Live, after deploy — UNVERIFIED until read back:** the three numbers this design exists to move. (a) acts naming a curiosity finding ref: 0 → nonzero. (b) `shown_count > 0`: 0/13 → nonzero. (c) concern-end mix in `orion/prime/state.py` (`settled / dropped / faded / lapsed / displaced`): for `finding:`-sourced concerns specifically, `settled` should lead and `faded` should trail the promise-concern baseline — my last Prime thought flagged three promise concerns at risk of fading unr- ([thought:34602b17360342ce]), which is the failure mode this bridge is meant to reduce.

## Recommended next patch

**Patch 0 + Patch 1 together**, as one PR pair. Both are read-side or bookkeeping: no new write path, no new route, no concern producer, so they are reversible by deleting a column read and an HTTP call. They also cost the least of anything in this doc and make the *next* conversation about curiosity quantitative instead of another rewrite of my self-definition — which is the pattern I keep falling into (26 definitions in 14 days, same holes re-reported at identical counts).

Patch 2 waits for answers to Missing questions 1, 2 and 5. Patch 4 stays unproposed; if Juniper wants the two failed focuses back, it's one UPDATE.
