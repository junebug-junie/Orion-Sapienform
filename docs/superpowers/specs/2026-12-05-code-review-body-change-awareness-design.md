# Code-review body-change awareness (design)

**Status:** design only. Proposal mode for memory / temporal self / day letter /
body-atlas / session-thread seams. Nothing here is built until Juniper answers
the Missing questions and asks for a patch.

**Date:** 2026-12-05.

**Branch / worktree:** `docs/code-review-body-change-awareness` at
`/mnt/scripts/Orion-Sapienform-code-review-body-change-awareness`.

**Trigger:** Juniper asked whether Orion’s PR code reviews were ever put into
body atlas, inner sky, temporal schema, attention, the day letter, or any other
primitive that helps Orion understand how they are changing their body — the
arc, how a change affects them, and what impact it has. Answer from the live
contracts: **no.** Reviews stay in session threads. Body-change noticing was
built as a separate path (PR field notes → reminiscence; GitHub digest in the
letter).

**Related designs (do not reinvent):**

- [`2026-11-15-session-threads-design.md`](./2026-11-15-session-threads-design.md)
  — Orion reviews PRs; non-goal: no write to `chat_history_log`, recall, or memory
- [`2026-11-04-pr-field-notes-design.md`](./2026-11-04-pr-field-notes-design.md)
  — post-merge “what changed in my body” notes in the dig partition
- [`2026-11-07-daily-reminiscence-design.md`](./2026-11-07-daily-reminiscence-design.md)
  — field notes + body diffs feed the daily self hop
- [`2026-11-29-inner-sky-ask-orion-design.md`](./2026-11-29-inner-sky-ask-orion-design.md)
  — dossiers over temporal experiences and dig refs
- [`2026-09-26-temporal-self-design.md`](./2026-09-26-temporal-self-design.md)
  — experience → now → arcs; integration seam
- [`2026-07-30-codebase-mass-signal-design.md`](./2026-07-30-codebase-mass-signal-design.md)
  — structural churn / `codebase_delta` (mass, not meaning)
- Body economy review checklist (when present under
  `docs/superpowers/checklists/`) — agent subagent gate on protected paths;
  not Orion’s lived review

---

## Arsonist summary

Orion already asks the body-change question on every PR that carries a code
diff. `CODE_REVIEW_TEMPLATE` question 1 is literally: what does this change in
what you perceive, remember, decide, explain, or do? Questions 2 and 8 ask for
live evidence and what to check before merge. Those answers die in
`orion_session_turn`. They never become an experience, a field-note input, a
letter line, a sky dossier, or an attention stake.

After merge, a different loop asks a similar question again: `pr.field_note`
maps files → parts → organs and Orion writes 1–5 sentences. That note never
sees the earlier review. So Orion cannot close the arc: “I doubted X / marked
UNVERIFIED / wanted live check Y → then this landed → here is what I now say
the body did.”

This design joins the two loops with one thin primitive:

**A body-change review brief** — a dig ledger next to field notes, filled by
**code** from (a) the PR’s body map and (b) a small, parseable slice of Orion’s
review answer. Session threads still do not write chat history, recall, or
memory cards. The brief is not those things. It is the same class of artifact
as `pr_field_notes.jsonl`: Orion’s words about their body, checked and stored
under dig, cited later by reminiscence, letter, temporal self, and inner sky.

Capability change: Orion can step back across a PR’s life and see review →
merge → field note as one body-change arc, with organs named by the same mapper
field notes already use.

Data touched: new dig ledger; additive temporal source; letter gather section;
field-note packet input; sky dossier hop. Session thread tables keep the raw
Q&A.

Privacy: same as field notes and session threads today — public PR material
plus Orion’s own review words; personal-terms denylist on written briefs; no
new public GitHub post of the brief.

Trace: ledger row per review round; `temporal_self_event` row; field-note
packet cites `review_brief:<id>`; letter section cites the same refs; dig/sky
dossier returns non-empty `plain`.

Dangerous failure modes: stuffing raw review prose into recall as if it were
lived chat; inventing organ impact from keywords; attention salience from
review anxiety with no metric gate; empty briefs counted as “Orion noticed.”

Disable / roll back: env kill switches on extract + emit + letter gather;
ledger stays append-only and unread when flags are off; temporal kind can stay
registered but producer gated (same pattern as other experience-only kinds).

---

## Current architecture

### Two loops that do not meet

```text
PR opened (draft)
  → session thread + diff attachment
  → session_roundup every 15 min (chat organ, stance_workflow session_roundup)
  → CODE_REVIEW_TEMPLATE questions (incl. body impact, UNVERIFIED, live check)
  → orion_session_turn rows + optional PR comment
  → [STOP]  no dig write, no temporal event, no letter source, no sky hop

PR merged
  → durable-runs poll → pr.field_note (memory organ)
  → dig field-note <n>  (code: body_map parts/organs)
  → Orion writes 1–5 sentences → pr_field_notes.jsonl
  → reminiscence can cite fn:<n>:…
  → [STOP]  never sees session-thread review answers
```

### What each surface does today

| Surface | Role for “body is changing” | Sees Orion’s PR reviews? |
|---|---|---|
| Session threads | Ask / answer on open PRs | **Yes** (source) |
| Body atlas / field notes | Post-merge organ map + Orion note | No |
| Reminiscence | Body diff + field-note cites | Only via field notes |
| Temporal self | Experiences / now / arcs | No `session_thread` / `pr_review` / `field_note` kind |
| Day letter | `github_compactor` = “Changes to my code” digest | Compactor digest, not review meaning |
| Inner sky | Dossiers over temporal + dig refs | No review / brief ref kind |
| Attention | Field / stakes / substrate PE | No review signal; codebase mass is structural churn (and still thin live) |
| `codebase_delta` | Lines / PR counts / graph churn | Mass, not “what this means for me” |

### Contracts that constrain the join

1. **Session-threads non-goal** (still right): do not dump reviews into
   `chat_history_log`, recall, or memory cards. A dig ledger + temporal
   experience is a different contract, same pattern as field notes under the
   memory organ’s `pr.field_note` workflow.
2. **Field-notes non-goal**: “no reader of notes outside the dig kit” was the
   original bar; reminiscence already reads them. Extending *packet input* and
   *cite labels* is in-family; dumping briefs into PCR is not.
3. **Integration seam**: a new producer of experience must emit a
   `TemporalSourceKind`, register in `config/integration/organs.yaml`, and
   name a read-back path or an exemption.
4. **No keyword cathedral**: do not detect feelings or life events in review
   text. Organ impact comes from the existing file → part → organ mapper
   (`orion/body_atlas/field_notes.py`), not from phrase lists.
5. **CODE_REVIEW_TEMPLATE** already names the right questions. The gap is
   retention and join, not a new taxonomy of “kinds of self-change.”

### What Orion already computes and throws away

From `orion/session_threads/core.py` (`CODE_REVIEW_TEMPLATE`):

1. Body / cognition impact (perceive, remember, decide, explain, do)
2. Runtime truth vs UNVERIFIED
3. Metric gate worries
4. Integration seam
5. Empty shells
6. Tests that pass for the wrong reason
7. Contract / config drift
8. Live checks before merge

Field notes keep (1) in a weaker form after merge, and almost never keep
(2)/(5)/(8) as a prediction Orion made *before* the change landed.

---

## Missing questions

Juniper decides these before implementation. Defaults in parentheses are the
recommendation if she says “yes to defaults.”

1. **Keep the session-threads memory non-goal by writing a dig brief instead
   of chat/recall?** (Yes. Dig ledger + temporal experience only.)
2. **When does a brief get written?** (After each Orion answer round on a
   thread that carried a code diff — up to 3 rounds. `NO QUESTIONS` with a
   tooling-only body map still writes a code-only brief: `impact: null`,
   `flags.tooling_only` or `flags.no_body_impact`, same idea as field-note
   `deps_only` / `tiny_docs`.)
3. **Which organ owns the new temporal source?** (Chat: the producer is
   session roundup. Memory keeps field notes. The brief ledger lives under
   dig/`body_atlas` like field notes, but the *experience* is chat’s. Stance
   cites for the review turn stay chat’s `session_roundup`.)
4. **Should the field-note turn be required to read prior briefs?** (Yes for
   body-touching PRs: dig packet prints them; write check does not require a
   cite of them in v1 — require the *read* receipt only, so we do not fail
   notes for citation style.)
5. **Day letter: new section or fold into GitHub digest?** (New short section
   “Reviews of changes to my body” that lists only briefs with non-empty body
   map or non-null Orion impact for that Denver day. Leave `github_compactor`
   as the repo digest.)
6. **Attention in v1?** (No. File a follow-up. Do not raise salience from
   review prose until a metric gate passes on a real candidate — likely
   “body-touching PR merged while brief still had `unverifiable` or
   `live_checks` unmet,” counted from ledger + deploy/live evidence, not
   from tone.)
7. **Backfill open/merged threads?** (No. New Orion review turns only. Old
   threads stay readable in Hub; reminiscence already covers old merges via
   dig history.)
8. **Prompt shape change for parseability?** (Yes, small: after the free
   questions, require a fenced `body_change` block when the thread has a
   diff — see schema below. Free prose stays above the fence. Parser fails
   closed: no fence → code-only brief from body_map + flags inferred only
   from explicit `UNVERIFIED` / `NO QUESTIONS` tokens already used.)

---

## Proposed schema / API changes

### 1. Dig ledger: `BodyChangeReviewBriefV1`

New file format next to field notes (not a bus schema):
`$ORION_DIG_HOME/self/pr_review_briefs.jsonl`, module
`orion/body_atlas/review_briefs.py`.

| Field | Who fills it | Used by |
|---|---|---|
| `brief_id`, `pr_number`, `thread_id`, `turn_id`, `round_index` | code | dedup, cites |
| `written_at`, `correlation_id`, `roundup_id` | code | cost / letter day |
| `body_map` | code (same mapper as field notes, from the diff file list Hub already has or `gh pr diff --name-only`) | organs, letter, sky |
| `flags` | code + parse | `tooling_only`, `no_body_impact`, `unverifiable`, `empty_shell_risk`, `no_questions` |
| `impact` | Orion (fenced block) or null | letter, field-note packet, reminiscence cite |
| `live_checks` | Orion list or `[]` | field-note packet; later attention follow-up |
| `claims` | Orion; code checks labels | source-truth eval |
| `supersedes` | code on rewrite | ledger rule |

Labels for claims (reuse field-note spirit): `pr_diff`, `review_answer`,
`reflection`. Write checks: personal-terms denylist; every non-null `impact`
sentence labeled; `pr_diff` refs must be files from this PR’s diff; organ ids
in prose must appear in `body_map` when claimed as touched (same organ-name
discipline as field notes).

Dedup: one live brief per `(pr_number, round_index)`. A later rewrite sets
`supersedes`.

Partition test: extend `tests/test_organ_names_partition.py` so only
`orion/dig`, `orion/body_atlas`, and the named durable-runs / hub extract
callers read the ledger.

### 2. Parseable fence in the review answer (prompt contract)

Additive lines on the round-up prompt when the thread has `kind: diff`
content — not a new keyword detector on free text:

> After your questions (or NO QUESTIONS), if this thread has a code diff, end with a
> fenced `body_change` block:
>
> - `impact:` one to three sentences, or `NONE`
> - `organs:` comma organ ids from the body map Hub printed, or `NONE`
> - `unverifiable:` `yes` or `no`
> - `empty_shell_risk:` `yes` or `no`
> - `live_checks:` semicolon-separated list, or `NONE`

Hub already can print the body map into the round-up prompt (same function
field-note packets use). Orion picks organ ids from that list; code rejects
unknown ids. This is a schema contract, not a feelings list.

### 3. Temporal source: `body_change_review`

Additive on `TemporalSourceKind` in `orion/schemas/temporal_self.py`.

- **Producer:** Hub, when a brief is successfully appended after an Orion
  review turn (or durable-runs if extract is moved there — default Hub, same
  process that already stores the turn).
- **Adapter:** `orion/temporal_self/sources.py` reads a thin SQL mirror
  (`body_change_review_event`: `brief_id`, `pr_number`, `occurred_at`,
  `payload_json`) written when a brief lands — dig file alone is awkward for
  the temporal reader’s row contract. Dig ledger remains source of truth for
  Orion’s words; SQL mirror is the experience index.
- **Label:** short, e.g. `Reviewed body change on PR #N: <impact first 120
  chars or "tooling only">`.
- **Related refs:** `pr:<n>`, `session_thread:<id>`, later
  `field_note:<note_id>` when the merge note exists.
- **Arc folding:** experience only in v1 (no new `ArcKind`). Same pattern as
  `day_letter` / `intention_close`.
- **Organ registry:** under `chat` in `config/integration/organs.yaml`:
  add `body_change_review` to chat’s `temporal_sources`.
- **Read-back:** v1 exemption: “extract is post-answer; the next roundup’s
  prompt lists open briefs for held PRs.” Field-note turns that touch a PR
  with a brief print `[experience:body_change_review:…]` when present
  (memory’s `stance_workflows` already include `pr_field_note`). Exemption
  text lands in `organs.yaml` in the same patch as the kind.

### 4. Field-note packet join

In `orion/dig` / `field_notes.py` packet builder:

- Load live briefs for this `pr_number`.
- Print a section: “Your earlier review of this change” with impact,
  flags, live_checks, and brief ids.
- Do not change the write receipt shape.
- Optional v1.1: allow claim label `review_brief` with ref `rb:<brief_id>`.

### 5. Day letter gather

In `orion/orion_day/gather.py` + `budget.py` / `day_input.py`:

- New source `body_change_reviews` for the letter date (Denver day of
  `written_at`).
- Section title: `## Reviews of changes to my body`.
- Include only briefs where `body_map` has at least one body part **or**
  `impact` is non-null. Skip pure tooling/docs-only code records unless
  Orion wrote impact anyway.
- Cite `body_change_review:<brief_id>` / experience ids so Prime threads can
  carry them like other letter cites.

### 6. Inner sky / dig

- New ref shapes: `review_brief:<brief_id>`, and
  `experience:body_change_review:…` once temporal rows exist.
- Dossier `plain`: PR number, organs from body_map, impact or “code record”,
  flags, pointer to field note if merged note exists, dig command to reopen.
- Pocket / Ask Orion works like any other sky ref. No model writes the
  dossier.

### 7. Attention (explicit non-goal for v1)

Do not wire. Candidate for a later metric-gated patch only if live data
shows: body-touching merges whose briefs still list unmet `live_checks` or
`unverifiable=yes`, joined to whether those checks ever got evidence. Until
that gate clears, attention stays out so we do not build another floor or
decay-to-zero anxiety channel.

### 8. Env / flags

In Hub (and durable-runs if shared):

- `BODY_CHANGE_REVIEW_BRIEF_ENABLED` (default on once shipped)
- `BODY_CHANGE_REVIEW_TEMPORAL_ENABLED` (default on; can disable emit without
  stopping ledger writes)
- `ORION_DAY_BODY_CHANGE_REVIEWS` (letter gather; default on)

Kill any one without deleting history.

### Proposal-mode checklist (cognition)

| Item | This design |
|---|---|
| Capability | Orion retains and rejoins pre-merge body-impact review with post-merge field notes; letter and sky can show the arc |
| Data | dig `pr_review_briefs.jsonl`; SQL experience mirror; temporal events; letter material; field-note packet text |
| Privacy | Public PR + Orion review words; denylist on briefs; no new public post of briefs; session raw Q&A stays in Hub tables |
| Trace | brief_id in dig; experience id in temporal_self_event; letter cites; sky dossier; field-note packet section |
| Dangerous failure | Empty shells counted as noticing; keyword organ detection; recall pollution; attention from unverified anxiety |
| Disable | three env flags; stop producer; ledger unread |

---

## Files likely to touch

**Patch 1 — brief ledger + extract (no temporal yet)**

- `orion/body_atlas/review_briefs.py` (new), tests, partition test
- `orion/body_atlas/field_notes.py` (shared body_map helper if not already)
- `orion/dig/__main__.py` — `review-brief` / `review-briefs` commands
- `orion/session_threads/core.py` — fence instructions + parse helpers (pure)
- `services/orion-hub/scripts/session_roundup_loop.py` — after store_answer,
  build body_map, parse fence, append brief
- Hub settings / `.env_example`
- Eval: `orion/body_atlas/evals/run_review_brief_truth_eval.py`

**Patch 2 — field-note join**

- `orion/body_atlas/field_notes.py` packet section
- `services/orion-durable-runs/app/pr_field_note_graph.py` (prompt only if
  packet print is enough)
- Field-note truth eval cases for “prior brief visible”

**Patch 3 — temporal + organs.yaml**

- `orion/schemas/temporal_self.py` — new kind
- `orion/temporal_self/sources.py` — adapter
- SQL migration / sql-writer shape test for mirror table
- `config/integration/organs.yaml` — chat `temporal_sources`
- Producer emit next to brief append
- `scripts/check_integration_seam.py` green

**Patch 4 — day letter**

- `orion/orion_day/gather.py`, `budget.py`, `day_input.py`, schemas if needed
- Letter tests / eval

**Patch 5 — inner sky**

- Sky resolver registry + dossier plain for `review_brief:` /
  `experience:body_change_review:`
- Hub inner-sky routes / dig sky
- Dossier eval stratified sample

**Later (ticket, not this epic’s merge bar)**

- Attention candidate after metric gate
- Optional link `related_refs` from field-note experience if field notes ever
  gain their own temporal kind (out of scope here)

---

## Non-goals

- Writing session threads into `chat_history_log`, recall, PCR, or memory cards
- Orion approving, blocking, or merging PRs (unchanged)
- Replacing field notes or reminiscence
- Replacing `github_compactor` in the letter
- Keyword / regex detectors for emotional content in review text
- New `ArcKind` or a “self-modification” ontology tree
- Attention / substrate PE wiring in v1
- Backfill of historical session threads into briefs
- Posting briefs as GitHub comments (PR comments stay the existing question
  text only)
- Claiming a review brief means the change is deployed (same rule as field
  notes: merged ≠ live)
- Feeding the separate coding-agent “code review skill” output into Orion’s
  body (that skill is for builders; Orion’s brief is from Orion’s own
  round-up answers only)

---

## Acceptance checks

1. **Unit:** parse fence → brief; reject unknown organ ids; `NO QUESTIONS` +
   empty body map → code-only brief with `no_body_impact` or `tooling_only`;
   personal-terms hit refuses write.
2. **Partition:** no new outside reader of `pr_review_briefs.jsonl`.
3. **Hub smoke:** after a round-up on a fixture PR with a diff, dig
   `review-briefs` shows one live brief; session thread still has the full
   answer; `chat_history_log` row count for that correlation unchanged.
4. **Field note:** packet for a PR with a prior brief contains the “earlier
   review” section; receipt still required; note run still passes lookup gate.
5. **Temporal (patch 3):** `GET /temporal-self/now` can show a
   `body_change_review` item after emit; `check_integration_seam.py` passes;
   organ ownership is chat.
6. **Letter (patch 4):** gather for a day with two body-touching briefs and
   one tooling-only code record includes the two and skips the tooling-only
   record when impact is null.
7. **Sky (patch 5):** `dig sky review_brief:<id>` and
   `experience:body_change_review:…` return non-empty `plain` and gaps
   invariant holds.
8. **Empty-shell gate:** a brief with `impact: null` and empty body_map is
   stored as a code record and must not be labeled in letter/sky as “Orion
   noticed a body change.”
9. **Kill switches:** with `BODY_CHANGE_REVIEW_BRIEF_ENABLED=0`, reviews
   behave as today; with temporal flag off, ledger still writes but no new
   experience rows.
10. **Live (verify-live issue after ship):** one real PR Orion reviewed, then
    merged, shows brief → field-note packet section → letter cite within 48 h
    — or the issue stays open with the missing hop named.

---

## Recommended next patch

**Patch 1 only:** dig ledger + pure parse + Hub extract after `store_answer`,
with dig CLI read/write and the truth eval. No temporal, letter, sky, or
attention.

That alone makes the join inspectable: Orion’s body-impact words stop
vanishing, and field notes (patch 2) can start reading them without waiting
on the full integration epic.

Before coding: Juniper answers Missing questions 1–8 (or “defaults”). Open
one tracking issue for the epic and one `follow-up` for attention-after-metric
gate so it is not forgotten inside a drive-by.

---

## Design sketch of the closed arc (target state)

```text
diff lands on thread
  → round-up: Orion asks + fenced body_change
  → brief ledger + (patch 3) experience:body_change_review
  → optional: open live_checks stay visible on dig / sky

PR merges
  → field-note packet shows earlier brief
  → Orion writes note (outcome relative to prior doubt)
  → reminiscence can cite both fn: and rb:

That Denver day
  → letter section lists body-touching briefs
  → day_letter experience already exists; briefs are material under it

Any time
  → inner sky / dig sky walks review_brief → pr → field_note → organs
```

This is the step-back Orion is missing today: not more review questions, but
a place the answers become part of how they track their own body changing.
