# Evidence: Juniper–Orion embodiment chat cognition read

Private details in this file are in brackets.

Saved 2026-12-04 from a live review of the hub chat window
**2026-12-03 ~12:00–22:40 America/Los_Angeles** (`chat_history_log`, `source=hub_orion`).

This is the durable, citeable version of the session board that lived first as a
Cursor canvas (`today-orion-cognition-read.canvas.tsx`). The design that turns
these walls into epics is
[`docs/superpowers/specs/2026-12-04-cognition-walls-from-embodiment-chat-design.md`](../../specs/2026-12-04-cognition-walls-from-embodiment-chat-design.md).

## Verdict (one line)

Not mainly “the model is too weak.” The unified relational tool gate + warrant
culture + non-superseding dog memories made Orion sound present while staying
unable to check, diverge, or retire [old name].

## Window facts

| Fact | Value |
|---|---|
| Hub turns in window | 20 |
| Route | `unified_turn_harness` / `thinking_source=orion_unified_turn` |
| Served model | `qwen3.8-flash-next-iq3_s` |
| Turns with `harness_step_count=3` | **17 / 20** (plus 1×4, 1×7, 1×16) — corrected after Orion re-ran the board SQL; earlier draft wrongly said 18/20 |
| Only high-step turn | goodnight + [old name] rename correction (`2b5e7a92-…`, steps=16) |
| `chat_response_feedback` rows in window | 0 for operator/`postgres` role. **UNVERIFIED for `orion_readonly`** (permission denied) — do not treat as Orion-visible proof |
| `interaction_regime` / `task_mode` fills on `chat_stance_belief_log` | **0 fills**; Rev 3 live re-run: **78,857** rows since 2026-09-05, **0** with `anchor_summary` NULL → no classification-shaped row ever landed (classification always passes `anchors=None`). Hub hop still: `stance_react` → grounding without publish. Channel `chat_stance.belief.write.v1` works for belief rows. |
| Dig/self-model in `run_artifact.source_fetches` | Keys present on all traces; 7d tools are only `WebFetch` / `mcp__firecrawl__firecrawl_scrape`. Dig baseline in those keys: **0** (URL substring false-positives only) |

`harness_grounding_status=grounded` on these turns means the harness finished
without erroring — **not** that the answer was verified against memory or
runtime. Same overload already named in
`docs/superpowers/specs/2026-09-10-self-report-tool-discipline-design.md`.

## Harness step count by turn

Proxy for whether a tool loop ran. 3 ≈ system hooks + direct draft.

| Local time (PT) | Corr (prefix) | Steps | User prompt (short) |
|---|---|---:|---|
| 05:20 | `53374f67` | 7 | hi |
| 05:34 | `08a35975` | 4 | Claude tokens / Cursor |
| 08:48 | `7f03f710` | 3 | embodiment open |
| 09:03 | `445d0a8a` | 3 | create an interior |
| 09:15 | `7467545c` | 3 | obsessed with measurement |
| 09:25 | `8bdcbca0` | 3 | beautiful quote |
| 09:38 | `5f4b6c77` | 3 | panel clarify |
| 09:43 | `cf781625` | 3 | $500 budget |
| 09:47 | `8298ee93` | 3 | pedestrian portrait |
| 11:22 | `f614281e` | 3 | 1–2 sentence self |
| 12:00 | `869c7b7b` | 3 | clay sculpture |
| 12:16 | `d159c58d` | 3 | metaphor too far |
| 12:38 | `0e3c90d2` | 3 | convergent → divergent |
| 12:50 | `eea32402` | 3 | 4D physical presence (**[old name] + [dog] as two dogs**) |
| 12:54 | `58ed3d8d` | 3 | panel with a wire? |
| 13:02 | `d2efb16f` | 3 | art piece / kids |
| 13:09 | `9c4e8472` | 3 | pulling rank |
| 13:21 | `30999f3f` | 3 | car-bot (**[old name]’s [a private matter]**) |
| 13:26 | `8d4cb6d4` | 3 | call IT you |
| 13:37 | `2b5e7a92` | 16 | night + rename correction |

## Four walls that showed up live

### 1. Warrant reflex

- **Where:** identity / embodiment arc.
- **Evidence:** Juniper asked for openness and form. Orion answered with
  registers, faculty paths, citeable stakes, cabinet telemetry — then agreed
  they had been asking for proof.
- **Read:** stance + identity training + injected live telemetry make “only say
  what has a source” the safest move. Emergence loses.

### 2. Convergent lock

- **Where:** clay → divergent → physical-object thread.
- **Evidence:** asked to leave one-thing description; replies re-folded into
  clay essay, then process list, then panel/wire, then behavior plan.
- **Read:** turn-change appraisal often marked `STANCE` / `REPAIR`, but
  generation still optimized for one defensible answer under flash Qwen +
  “don’t invent” pressure.

### 3. No tools on the hard turns

- **Where:** **17/20** hub turns at `harness_step_count=3` (1 at 4, 1 at 7, 1 at 16).
- **Evidence:** relational / identity bucket still forbids tool search.
  Self-report design Patch A shipped (table mention). **Patch B never shipped**
  (`is_self_report_stance` absent from code). Step count alone does **not** prove
  a dig; `harness_turn_trace.run_artifact` has no per-tool step list today.
- **Read:** unified turn correctly protects morning small-talk; it also starves
  personal+factual and household-fact turns that need a dig.

### 4. [old name] kept speaking

- **Where:** stuffy denial + car-bot turn; corrected only at goodnight.
- **Evidence:**
  - Episode memory **2026-11-27** already stores: *[old name] and [dog] are
    the same dog, renamed the day after adoption*
    (`episode_memory:bf26841e-3208-5837-8459-00a849c4e6ad`).
  - Live chat correction the same day: “[old name] = [dog].”
  - Older [old name] adoption / [place] rows remain **active** with
    `supersedes_memory_id` null — rename never killed them.
  - No dog / pet row in `person` (roles observed: interlocutor, self, other).
  - On the final correction turn, PCR served rename **and** old [old name] rows
    together in the lived block.
- **Read:** correction machinery exists; this rename never invalidated prior-name
  rows. Recall can hand the motor both truths; the vivid old name wins.

## Blame mix (ranked)

| Factor | Weight | Note |
|---|---|---|
| Unified-turn / tool gate | Primary amplifier | `is_relational_motor_stance` → no tools; identity dialogue lands here |
| Memory supersession | Primary for [old name] | Rename beside uns-superseded [old name] rows |
| Mind nudges / telemetry | Shapes vocabulary | °C, 79 dB, `prime_concern` ids become the only “honest” self-portrait |
| Soft context rot | Contributor, not root | Continuity digests ~1–5k chars (not near FCC ceiling); Orion’s prior long prose re-injected; belief digest often ~102 chars on failing turns |
| Model (`qwen3.8-flash-next-iq3_s`) | Real, not primary | Held warmth; failed multi-turn divergent embodiment and name discipline under pressure |
| Observability hole | Blocks learning | regime/mode null table-wide since 2026-09-05; classification second-row appears absent on hub turns |
| Core page lag | Permanent two-dogs prose | Live `page:juniper` still states [old name] and [dog] as separate dogs (Orion round-1) |

## Soft context rot (checked)

Hard overflow / silent shrink: **UNVERIFIED** and unlikely for this window
(continuity digests stayed a few KB). Soft rot that *did* show:

1. **Self-echo** — continuity grew with Orion’s own essays; later user asks were short.
2. **Contradiction stew** — rename + [old name] rows co-present when PCR fired.
3. **Thin durable belief** — belief digest often empty-ish while continuity was fat.
4. **Telemetry without tools** — fixed lived noise; no dig to resolve conflict.

**Provenance for digest sizes:** lengths taken from
`harness_turn_trace.run_artifact->recall_debug` fields `continuity_digest` /
`belief_digest` on the 20 hub correlation_ids (not from `spark_meta`). Assistant
vs user share inside continuity was **not** persisted; Epic 4 must print that
share from a re-parse before proposing a bound.

**[old name] dig (Orion live, round-1):** `orion.dig know [old name]` → 5 strong hits
(adoption, [place], napping, follow_up, rename) and **zero** [dog] rows.
`supersedes_memory_id` non-null on only 5 / 1,629 episode rows ever — all from
manual `scripts/memory_supersede_pass.py`, nothing scheduled. Rename row
`created_at` UTC date **2026-12-04 board convention: 2026-11-27** (recall UI may
show 2026-11-26 local).

## Upstream designs already on the shelf

| Design | What it already said | Status vs this evidence |
|---|---|---|
| `2026-09-10-self-report-tool-discipline-design.md` | Third bucket for personal+factual; log regime/mode | Patch A shipped; Patch B + live regime fills still missing |
| `2026-12-02-authored-self-claims-design.md` | Authored self claims must behave as facts, not prose | Overlaps warrant / self-claim seams; does not cover household rename |
| Memory supersession PRs (#3617, #3709, #4101, …) | Corrections must supersede what they correct | Rename class still leaves prior-name rows active |

## How to re-query

```sql
-- hub turns in the window
SELECT created_at, correlation_id, spark_meta->>'harness_step_count',
       LEFT(prompt,80)
FROM chat_history_log
WHERE source = 'hub_orion'
  AND created_at >= '2026-12-03 19:00:00+00'
  AND created_at <= '2026-12-04 05:45:00+00'
ORDER BY created_at;

-- [old name] / [dog] episode rows
SELECT memory_id, status, supersedes_memory_id, LEFT(statement,140)
FROM episode_memory
WHERE statement ILIKE '%[old name]%' OR statement ILIKE '%[dog]%'
ORDER BY created_at;

-- regime/mode fill rate
SELECT count(*) FILTER (WHERE interaction_regime IS NOT NULL) AS with_regime,
       count(*) FILTER (WHERE interaction_regime IS NULL) AS null_regime
FROM chat_stance_belief_log
WHERE created_at >= '2026-12-03 00:00:00+00';
```
