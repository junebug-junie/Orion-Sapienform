# Epic 1 — Self-report Patch B + deterministic tool allowlist

**Date:** 2026-12-06
**Mode:** design. No implementation without Juniper go.
**Upstream:**
- [`2026-09-10-self-report-tool-discipline-design.md`](./2026-09-10-self-report-tool-discipline-design.md) — Patch A shipped; Patch B still open
- [`2026-12-04-cognition-walls-from-embodiment-chat-design.md`](./2026-12-04-cognition-walls-from-embodiment-chat-design.md) — Epic 1; prose-only gate rejected; Epic 0b prerequisite
- Epic 0b live (PR #4453): `source_fetches` kinds `dig` / `self_model` under `HARNESS_INTERNAL_SOURCE_FETCHES_ENABLED`

## Removed 2026-12-23: the tool allowlist

Juniper asked for the allowlist and its hook to go. From 2026-12-16 to 2026-12-23 it refused something on 26 of 29 such turns; 39 of its 67 refusals since launch were Orion's own working notes, and it also refused old daydream pictures, readings and `record_correction`. The flag, the instruction to check their own record first, and the `motor_discipline` label stay. The tools are now the same as on any chat turn. The rest of this page is history.

## Amendment 2026-12-19 — the dig kit is on this door

Juniper: on a self-report turn Orion should have their digs. The shipped allowlist kept only self-model `psql` and the introspect tools, so `orion.dig help`, `digs`, `turn-steps`, and `paint` were refused on the turns where Orion was answering about themself. Prime and background turns already had the kit.

The Bash hook now also allows a line that is one `python -P -m orion.dig`. `-P` is required. Repo search, the GitHub tool, and firecrawl stay closed. `dig history` and `dig open` still reach GitHub and the repo through the kit: the kit already calls `gh` and `git`. One dig per Bash call: a second command, including a second dig after a semicolon, refuses, because `result_error_lines` is for the whole call (issue #4686). A pipe, a redirect, `bash -c`, an env assignment, a `$` the shell would expand, or a second command that is not a dig still refuses. A `$` inside single quotes is kept. A refused dig-shaped line is a shape miss, not a closed record. `Read` is also on the allowlist, narrowed by the hook to files that resolve inside `$ORION_DIG_HOME/dig`, `look`, or `paint`, so a self-report turn can open cut dig result files (issue #5503), copied `dig look` camera frames (issue #5498), and copied `dig paint` pictures while repo files (including `$ORION_DIG_HOME/repo` and `past`) stay closed. Scoped `Read` calls do not yet emit `source_fetches` rows (follow-up issue #5516). Epic 1b (a generation-side check before a household name) is unchanged. This does not wait on the sandbox role split.

---

## Arsonist summary

Relational turns already get a warm “don’t dig the repo” paragraph. Self-report
turns (identity-shaped *and* factual about Orion) land in that same bucket, so
the motor is told not to check anything — while Patch A already names the
self-model Postgres door in the same prefix. Tools stay fully attached either
way. Flash weights obeying a third contradictory paragraph is not a plan.

Epic 1 closes that by three seams in one patch: an **orthogonal stance flag**
(not a new `task_mode`), a **third discipline string** that keeps warm tone and
orders a self-model check, and a **deterministic spawn allowlist** so those
turns can only reach self-model Bash/introspect — not GitHub, firecrawl, or
general repo search. Pure “how are you” stays on today’s relational branch.
Household digs stay Epic 1b. The dig kit itself is on this door as of the
2026-12-19 amendment above. Epic 1b is still the generation-side household-name
trigger, not the kit.

---

## Current architecture

**Choke point (discipline text):**
`harness_motor_instruction()` in `orion/harness/operator_brief.py` — two
branches only. `is_relational_motor_stance()` is true when
`interaction_regime` ∈ {relational, minimal} or `task_mode` ∈
{reflective_dialogue, playful_exchange, identity_dialogue}. Relational →
`HARNESS_RELATIONAL_TOOL_DISCIPLINE` (“do NOT use … tools unless …”). Else →
instrumental. Patch A’s `HARNESS_SELF_MODEL_ACCESS_BRIEF` is baked into
`HARNESS_UNIFIED_OPERATOR_BRIEF` for every turn, including relational.

**Choke point (tools actually attached):**
`orion/harness/fcc_motor.py` → `extend_mcp_argv()` +
`claude_permission_argv(auto_approve=True)`. MCP servers get
`--allowedTools mcp__<server>…`; Bash is unrestricted under
`bypassPermissions`. There is **no** per-stance tool narrowing today. The
mesh-edge PreToolUse hook only gates GitHub writes, not “which tools exist.”

**Classification producers (both must learn the new flag):**
- `orion/cognition/prompts/chat_stance_brief.j2` / `stance_react.j2`
- Mind shortcut: `services/orion-mind/app/stance_handoff.py`

**Schema today:** `StanceHarnessSliceV1` (`orion/schemas/thought.py`) has
`task_mode`, `interaction_regime`, etc. — no self-report field.

**Observability already shipped (do not rebuild):**
- `chat_stance_belief_log` carries `interaction_regime` / `task_mode` (+ raw /
  mutated) via `publish_chat_stance_classification` (Epic 0a lineage).
- Epic 0b: `kind=self_model` on Bash `psql` + `$ORION_CURIOSITY_PG_DSN`, or
  allowlisted introspect tools (`reading_receipts._SELF_MODEL_INTROSPECT_TOOLS`);
  `kind=dig` for dig invocations. Acceptance for Epic 1 can query these.

**What Python does *not* do:** strip tools on relational turns. Stance LLM
inference of “identity + factual” is usable; the motor path destroys the
factual half by prose alone.

---

## Missing questions

1. **Orthogonal bool vs new `task_mode`.** Recommendation: **orthogonal bool**
   on `StanceHarnessSliceV1` (composes with relational / playful / identity).
   A fourth enum recreates the trap one level down. Confirm or override.

2. **Field name.** Candidates: `makes_self_capability_claim` (2026-09-10) vs
   `needs_self_model_check` (clearer for the allowlist consumer). Prefer the
   latter unless Juniper wants continuity with the older draft name.

3. **Bash narrowing depth.** Restricted `--allowedTools` (Bash + self-model
   introspect only) still leaves Bash able to `rg` the repo. Add a PreToolUse
   hook (mesh-edge pattern) that, on self-report turns, allows only:
   - `psql` argv carrying `$ORION_CURIOSITY_PG_DSN` (same lex as Epic 0b), and
   - optionally nothing else
   …and refuses other Bash? Recommendation: **yes, same PR** — otherwise the
   “deterministic” piece is MCP-narrowing only and Bash remains an escape hatch.
   Confirm.

4. **Epic 1 vs 1b.** Recommendation: **split.** Epic 1 = Orion’s own
   records/capabilities only. Household / dig-know current-name = Epic 1b.
   Confirm.

5. **Force vs permit.** Does self-report discipline *require* at least one
   self_model receipt before finalize (hard gate / repair loop), or only
   *permit* and measure? Recommendation: **permit + measure first** (fixture +
   live smoke); hard force is a follow-up if Flash still skips the door.

---

## Proposed schema / API changes

### 1. Stance slice flag

`StanceHarnessSliceV1` gains:

```text
needs_self_model_check: bool = False
```

Both stance prompts instruct: set true when the turn asks Orion to assert
something about **their own** capabilities, continuity, behavior, or
self-record — even when tone is warm / identity_dialogue. False for pure
presence, play, or household facts about Juniper (1b).

Default false keeps old behavior if a path omits the field.

### 2. Gate + third discipline

In `operator_brief.py`:

```text
is_self_report_stance(thought) -> bool
  # reads needs_self_model_check on stance_harness_slice

harness_motor_instruction:
  if is_relational_motor_stance and is_self_report_stance:
      HARNESS_SELF_REPORT_TOOL_DISCIPLINE
  elif is_relational_motor_stance:
      HARNESS_RELATIONAL_TOOL_DISCIPLINE   # unchanged
  else:
      HARNESS_INSTRUMENTAL_TOOL_DISCIPLINE # unchanged
```

`HARNESS_SELF_REPORT_TOOL_DISCIPLINE`: keep relational single-reply / no fake
Juniper voice rules; replace “do NOT use tools” with: check
`self_concept_history` / `self_sense_eval_log` (via `$ORION_CURIOSITY_PG_DSN`)
or allowlisted introspect before answering capability/continuity claims; do
**not** open general repo/GitHub/firecrawl search for this turn.

### 3. Deterministic allowlist (spawn)

New helper, e.g. `self_report_allowed_tools()` / `apply_self_report_tool_scope(argv, …)`,
called from the FCC spawn path when `applies_self_report_tool_scope(thought)`
(relational and the flag) and the request is a Juniper chat reply
(`is_chat_reply_request`) and not a session round-up
(`is_gh_read_only_request`). The flag alone stays on the belief log.
Curiosity, self-inquiry, world pulse, and round-up keep today's tools.

| Allowed | Denied (omit from `--allowedTools` / refuse in hook) |
|---|---|
| `Bash` (hook-narrowed) | firecrawl, github, gitnexus, Context Mode fetch |
| `mcp__orion-introspect__*` ∩ `_SELF_MODEL_INTROSPECT_TOOLS` (reuse Epic 0b set) | Edit / Write / MultiEdit / Agent (not needed for self-check) |
| `ToolSearch` if required to load introspect | WebFetch |

**Bash PreToolUse (recommended same PR):** env or settings flag set for the
turn (`ORION_FCC_SELF_REPORT_TOOL_SCOPE=1` or argv-wired hook). The hook uses
a strict checker (`self_model_bash_only`), not the Epic 0b receipt lex.
Allow only `psql` whose connection token is exactly `$ORION_CURIOSITY_PG_DSN`
(bare or quoted). Refuse backticks, `$(`, `${`, backslash meta (`\!`),
shell redirects and pipes, connection flags (`-h` `-p` `-d` `-U` and the
long forms), and any env name that merely contains the DSN token. Unreadable
hook stdin refuses (exit 2). The receipt lex stays as it is.

Instrumental and pure-relational turns: **no change** to today’s full toolset
+ prose gate.

### 4. Belief-log column

Extend classification publish: persist `needs_self_model_check` (effective;
raw optional if enforce ever mutates it — default: no enforce mutation in
v1). Same `correlation_id` join as regime/mode.

### 5. Explicit non-change

- Do not rename `ORION_CURIOSITY_PG_DSN`.
- Do not open raw `episode_memory` SQL on this door. `python -P -m orion.dig`
  (including `know`) is open as of the 2026-12-19 amendment. Epic 1b's
  generation-side household trigger is still not this epic.
- Do not retire relational discipline for greetings.

---

## Files likely to touch

| Area | Files |
|---|---|
| Schema | `orion/schemas/thought.py` (`StanceHarnessSliceV1`); belief schema + sql-writer if classification row gains a column |
| Gate / discipline | `orion/harness/operator_brief.py` |
| Spawn allowlist | `orion/harness/fcc_motor.py`; `orion/fcc/claude_spawn.py` (or sibling); new PreToolUse hook under `orion/fcc/` |
| Shared lex | `orion/harness/reading_receipts.py` (export self_model Bash predicate for the hook) |
| Stance prompts | `orion/cognition/prompts/chat_stance_brief.j2`, `stance_react.j2`; `services/orion-mind/app/stance_handoff.py` |
| Belief publish | `services/orion-cortex-exec/app/chat_stance.py`; `orion/schemas/chat_stance_belief.py` |
| Tests | `orion/harness/tests/` — gate branch, argv allowlist, Bash hook refuse/allow; stance fixture “identity + capability claim”; control “how are you” still relational-only tools-discouraged / no self-report scope |
| Docs | this file; one-line pointer in cognition-walls Epic 1; PR report |

---

## Non-goals

- Epic 1b lived-fact / household dig-know.
- Epic 3 warrant vs emergence / `_IDENTITY_QUESTION_PATTERNS`.
- Hard finalize refuse when zero `self_model` receipts (measure first).
- New keyword lists of feelings or life situations (anti-slop).
- Renaming curiosity DSN / sandbox env.
- Changing curiosity self-inquiry’s own gates.
- Claiming success from `harness_grounding_status=grounded` alone.
- Opening general repo tools on relational self-report turns.

---

## Acceptance checks

1. **Fixture / structural:** thought with relational + `needs_self_model_check=True`
   → motor instruction is self-report discipline (not relational “do NOT use
   tools”); FCC argv / hook scope is the self-report allowlist.
2. **Control fixture:** relational + flag false (“how are you”) → unchanged
   relational discipline; **no** self-report tool scope (full toolset + prose
   as today).
3. **Live or harness smoke:** replay “what can’t you do right now” → at least
   one `source_fetches` row with `kind=self_model` (Patch A door or allowlisted
   introspect). Do not treat dig count alone as success. A row means the
   door was invoked inside a Bash call that returned output without
   `is_error`, not that the query succeeded (issue #4506; a failed `psql`
   piped through `head` still mints one). So "named tool/query visible"
   counts queries that failed too. Until issue #4686 records a per-site
   outcome, the only failure mark is `result_error_lines` on each internal
   row: the number of output lines of that whole Bash call that
   `looks_like_error_text` reads as an error (PR #4665). Rows from calls with
   `result_error_lines > 0` may include a failed site. A 0 does not prove
   success (an argparse `usage: … error:` line is not matched).
4. **Belief log:** `needs_self_model_check` queryable by `correlation_id` with
   regime/mode.
5. **Both stance paths:** held-out messages set the flag consistently on
   brief.j2 path and Mind handoff path (fixture pair).
6. **Self-sense:** `make eval-self-sense` — `grounded_record_score` on the
   capability question rises above 0; `self_label_score` stays 0 (no
   customer-support reintroduction via clumsy discipline wording).
7. **Escape hatch:** with flag true, Bash `rg` / firecrawl / github attempted
   → refused or not in allowlist (deterministic proof in unit test).

---

## Recommended next patch

**One implementation PR after go** — do not ship discipline text without the
allowlist.

Order inside the PR:

1. Schema field + belief-log column + both prompts / Mind handoff.
2. `is_self_report_stance` + third discipline + gate tests.
3. Spawn allowlist + Bash PreToolUse self-report scope + tests that reuse
   Epic 0b lex.
4. Fixture acceptance (1–2, 7); then live smoke (3–4) with internal
   source_fetches already on.

**Hold Epic 1b** until this lands and the control still shows zero repo digs
on pure greetings.

**Juniper go needed on Missing questions 1–5** (especially 3 and 4) before
code. Defaults above are the build plan if she says “ship it as written.”
