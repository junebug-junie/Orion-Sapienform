# Code-review body-change awareness (design)

**Status:** Patches 1–3 are live (PR #4495, PR #4626, PR #4812). Option D
(issue #4876), the day letter (Patch 4), and the inner sky (Patch 5) are
implemented and are not live until Hub and orion-durable-runs deploy together,
outside the letter's 08:30 window. **Missing-question defaults and Orion
round-1 answers below are locked for this design** (session reply on thread
`99875f1abed9`, PR #4446).

**Date:** 2026-12-05. Updated after Orion review rounds 1–2 on PR #4446.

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

## Decisions after Orion round 1 (PR #4446)

Orion’s 14 questions were right about several seams this draft had wrong or
vague. Locked answers:

1. **Writer location.** Hub does **not write** dig ledgers. Hub’s compose does
   mount `/mnt/orion-fcc:ro` (so `/self` is readable), but there is no
   `ORION_DIG_HOME` writer path and the partition test forbids Hub as a ledger
   writer. Brief dig writes go through dig + a second named durable-runs ledger
   helper (partition exception next to `pr_field_note_ledger.py`). Hub after a
   **parsed** answer: parse the fence, upsert a SQL pending/mirror row, and
   trigger via the existing HTTP `_durable.submit()` path (same mechanism as
   `session_roundup` itself — **not** a GitHub poll like `pr.field_note`).
2. **Body map.** Computed by **dig** (same `_field_note_packet` /
   `fn.body_map` / `now_root()` stack as a real field-note read), **not** by the
   poll ledger path that writes `bmap=[]`. The brief durable workflow runs a dig
   write (harness lookup) so the map is non-empty when the PR touches body
   paths. Hub does not import `orion.body_atlas`.
3. **File list.** Fresh full list at brief-write time via GitHub API /
   `gh pr diff --name-only` (or equivalent), **not** the session attachment’s
   capped 100-file head. The attachment stays for Orion’s reading only.
4. **Pre-merge atlas gap.** `now_root()` is deployed main — body *before* the
   change. A PR that adds `services/<new>/` or a new organ still maps those
   paths as **new parts** (`flags.atlas_gap` / `new_parts`); it is **not**
   recorded as no body impact. Acceptance: a fixture PR that only adds a new
   service directory must get a non-empty body_map with `atlas_gap`.
5. **Temporal organ.** **Memory** owns `body_change_review` (with field notes),
   not chat. Chat keeps `session_roundup` stance. Durable-runs under memory
   produces the experience when the brief is written. Readers in v1: day letter
   gather (SQL), field-note packet (dig), reminiscence (`rb:` refs), inner sky.
   Memory’s existing “field notes do not read the now” exemption stays; briefs
   are cited by dig/SQL/sky, not by stuffing them into chat’s empty `reads_now`.
6. **Round-up “open briefs” line.** Hub reads the **SQL mirror**, not dig. No
   Hub dig partition exception. Outside the temporal seam for that prompt line;
   the experience row still exists for letter/sky/now consumers that do read
   temporal.
7. **Truth eval.** Factual labels must resolve. Reflection alone cannot pass.
   Fail examples: `impact` names an organ not in `body_map`; `pr_diff` ref not
   in this PR’s file list; `impact` non-null with only `reflection` labels and
   no resolving factual ref. Code-only briefs (`impact` null) are allowed and
   must be labeled as code records in letter/sky (empty-shell gate).
8. **`unverifiable` / unparsed.** Read **only** from the fenced
   `unverifiable:` field. Never from free prose. An **unparsed** turn writes
   **no** brief (and does not set `no_questions`).
9. **Identity / supersede.** Primary key is `turn_id` (one live brief per
   successful Orion answer turn). `round_index` is
   `question_rounds_used` **after** that successful asked / no_questions turn
   (same counter as the loop; unparsed does not consume). Field-note join
   prints **every** live brief for the PR, oldest first, each labeled by
   round_index — not only the latest.
10. **Safe fence shape.** Exactly one markdown fence whose info string is
    `body_change` (open and close lines contain nothing else). Inside: only
    the five `key: value` lines (no nested fences, no `###` headings, no
    thread headings). It sits at the **end** of this thread’s answer section,
    still under that thread’s heading. Any other shape → treat as missing
    fence → code-only brief if the turn otherwise parsed; if the whole turn
    is unparsed, write nothing.
11. **Letter.** SQL mirror only (no JSONL in gather). Cutoff
    `REVIEWS_BEGAN_AT` / `BODY_CHANGE_REVIEW_NOT_BEFORE`, same role as
    `NOTES_BEGAN_AT` / `PR_FIELD_NOTES_NOT_BEFORE`. Days before the cutoff
    report the source empty/skipped, not “I noticed nothing.”
12. **Volume / lock / retention.** At most one brief per successful question
    round per PR (≤3). Letter section budget: hard cap (default 12 briefs /
    ~2k chars — exact numbers in Patch 4). Those 12 slots take the latest
    round of each pull request first, then earlier rounds fill what is left.
    Dig ledger: append-only +
    `supersedes`, lock file `.pr_review_briefs.lock` (own file, not shared with
    field notes). SQL mirror retention: same class as other temporal experience
    rows (`TEMPORAL_SELF_EVENT_RETENTION_DAYS` unless a tighter env is set).
13. **Refs.** Id shape `rb:<pr_number>:<hash10>` (parallel to `fn:`). Reminiscence
    `KIND_LABELS` / `resolve` and dig/sky registries gain `rb`. Flags and
    `live_checks` are read in v1 by field-note packet, dig CLI, and sky
    dossier. A brief is **historical** after its PR’s field note exists (packet
    links them); it is not “closed” by attention. Unmet live_checks stay
    visible on dig/sky until a later rewrite or a follow-up attention patch.
14. **Docs-only / this design PR.** Pure docs/tooling PRs still get a
    **code-record** brief with `docs_only` (and `design_only` when the only
    touched paths are under `docs/superpowers/`), same spirit as field-note
    `docs_only` / `tiny_docs`. They are not silent. Letter/sky show them as
    code records, not as “Orion noticed a body change,” unless Orion wrote
    non-null `impact` about the design itself.

### Decisions after Orion round 2 (PR #4446)

15. **Acceptance check 5 leftover.** Organ ownership is **memory**. The old
    “organ ownership is chat” line was a leftover and is corrected. Temporal
    wiring is memory-owned.
16. **`/temporal-self/now` check.** `build_now` never shows the reader’s own
    organ, so memory cannot prove the kind by reading itself. Patch 3
    acceptance: a **non-memory** organ’s now (or letter/dig/sky cite) shows the
    item — not “memory’s own now contains it.”
17. **`check_integration_seam.py` alone is not enough.** Memory already has
    `reads_now` via reminiscence. Patch 3 requires either (a) a brief-specific
    read-back (field-note packet / letter gather / reminiscence `rb:` cite in
    the same patch) **or** (b) an explicit `organs.yaml` exemption naming that
    briefs are cited via dig/SQL/sky, not via memory’s now. Seam green by
    inheritance only is insufficient.
18. **`NO QUESTIONS` + fence.** Strip / peel the `body_change` fence **before**
    `is_no_questions`, before question-line counting, and before
    `pr_comment_body`. The fence never becomes the public PR comment. After
    peel: one-line `NO QUESTIONS` still counts as no_questions; the fence feeds
    the brief writer only.
19. **Fence identity.** Among fences in the answer, select the one whose open
    line’s info string is exactly `body_change`. Other fences stay prose. An
    unclosed fence (Hub’s pairing: close line is only the fence markers) counts
    as **missing** → code-only brief if the turn otherwise parsed.
20. **SQL database.** One Postgres (`conjourney`). Hub’s `DATABASE_URL` /
    `POSTGRES_URI` and durable-runs’ `POSTGRES_URI` are the same DB. Table
    `body_change_review_event` (pending + mirror) migrates in **patch 1** with
    the Hub upsert. Durable-runs writes completion fields; Hub reads for the
    open-briefs line and letter gather.
21. **Retry → one live brief.** `brief_id` = `rb:<pr>:<hash10>` where the hash
    is of `turn_id` (stable). Dig append is idempotent: if a live brief for
    that `turn_id` already exists, the write is a no-op success. Patch 1 test:
    run the write twice → `review-briefs` shows one live row.
22. **Field-note packet section.** Printed from `orion/dig/__main__.py`
    `_field_note_packet` (the real packet builder). Shared loader/helpers may
    live in `orion/body_atlas/review_briefs.py`; the “earlier review” section is
    not a second packet in `field_notes.py` alone.
23. **`atlas_gap`.** New in patch 1 on the shared mapper path: for a `service`
    group whose `part_live` is false or `organ_id` is empty (new service dir on
    pre-merge main), set `atlas_gap=true` on that **map entry** (per service /
    prefix group, not per file). Existing empty-organ rows become explicit.
24. **Fence organs vs write-time map.** If Orion’s fenced `organs:` are not in
    the write-time map, log `review_brief_fence_organs_rejected`, store a
    code-only brief with `flags.fence_organs_rejected` (impact from fence may
    still be kept only if factual refs resolve without those organs — default:
    drop rejected organ claims, keep impact text only when labels allow). Not
    silent. **Prompt preview map** uses the same pure helper and the same full
    GitHub file list as write time (Hub requests that list / helper result when
    building the round-up prompt) so the two maps cannot disagree.

### Decisions after Orion round 3 (PR #4446)

25. **Migration is Patch 1.** Decision 20 stands; the Patch 3 “SQL migration”
    line was a leftover. Patch 1 carries the `body_change_review_event` DDL
    (and the Hub upsert shape test). Patch 1 does **not** land a live upsert
    against a missing table. Patch 3 only adds the temporal kind / adapter /
    organs.yaml / producer emit — no second migration for the same table.
26. **Organ mismatch → hard code-only (no surviving impact words).** On
    `fence_organs_rejected`, force `impact=null`, clear fenced organ claims,
    set the flag, and log. Letter/sky use the empty-shell / code-record rule
    (check 8): this line must **not** appear under “Reviews of changes to my
    body” as Orion’s words. Decision 24’s “keep impact text when labels
    allow” is **withdrawn** for the organ-mismatch path.
27. **`atlas_gap` is narrow.** An `atlas_gap` map entry only validates organ
    claims that refer to **that entry’s** paths / that new-part group. It does
    **not** waive organ names for other groups in the same brief. Fixture
    (Patch 1 truth eval): PR adds `services/something-new/` **and** touches
    `services/orion-hub/`; fence names an organ belonging to neither → must
    fail (`fence_organs_rejected`).
28. **Prompt preview mechanism + head pin.** Hub does not import
    `orion.body_atlas`. Patch 1 extends the durable-runs HTTP client Hub
    already uses (`submit` / `get_run` / `cancel`) with a **sync** preview
    call (e.g. `body_map_preview(pr_number)`). Durable-runs fetches the full
    GitHub file list + head SHA, runs the shared pure mapper, returns organ
    ids / map entries / `mapped_head_sha`. Hub stores that snapshot on the
    **pending SQL row** when building the round-up prompt. Fence `organs:`
    are judged against that **prompt-time** map (not a later write-time map).
    The brief also records `mapped_head_sha` (prompt) and write-time map for
    letter/sky. If commits land between prompt and answer, organ claims still
    pass/fail against what Orion was shown. If the preview call fails, the
    prompt ships with **no organ id list** and instructs `organs: NONE`;
    `NONE` is accepted; inventing ids → `fence_organs_rejected`.
29. **Reminiscence `rb:` is Patch 3.** Patch 3 file list includes
    `services/orion-durable-runs/app/reminiscence_graph.py` (and ledger /
    resolve as needed) so `KIND_LABELS` / ref-shape accept `rb:`. Patch 2’s
    field-note packet section alone does **not** satisfy reminiscence; Patch 3
    check 5’s brief-specific read-back may use packet **or** letter **or**
    `rb:` cite — at least one must ship in Patch 3 (packet may already exist
    from Patch 2).
30. **No `supersedes` in V1.** Decision 9’s rewrite/`supersedes` path is
    deferred. V1 schema has no `supersedes` field. Identity is `turn_id` +
    idempotent no-op (decision 21). A real rewrite path can return in a later
    patch with a producer and a test; until then the field stays out.
31. **Check 5 merge bar is cite, not `/now` ranking.** Low-volume
    `body_change_review` sharing memory’s two `/now` seats is not reliable
    proof. Patch 3 acceptance requires brief-specific read-back (packet /
    letter / `rb:` / sky). A non-memory `/now` smoke may exist as optional
    fixture evidence; it is **not** the merge bar.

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

**A body-change review brief** — a dig ledger next to field notes, written by
**durable-runs** (same mount and partition pattern as field notes), filled by
**code** from (a) a full PR file list + body map and (b) a fenced slice of
Orion’s review answer that Hub parsed. Session threads still do not write chat
history, recall, or memory cards. The brief is the same class of artifact as
`pr_field_notes.jsonl`: Orion’s words about their body, checked and stored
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
3. **Which organ owns the new temporal source?** (**Memory**, with field notes.
   Chat keeps `session_roundup` stance only. Durable-runs under memory writes
   the dig brief and emits `body_change_review`. Locked after Orion round 1.)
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
8. **Prompt shape change for parseability?** (Yes. Fenced `body_change` only.
   `unverifiable` / `empty_shell_risk` come from the fence, never free prose.
   Missing fence on a parsed turn → code-only brief. Unparsed turn → no brief.
   Locked after Orion round 1.)

---

## Proposed schema / API changes

### 1. Dig ledger: `BodyChangeReviewBriefV1`

New file format next to field notes (not a bus schema):
`$ORION_DIG_HOME/self/pr_review_briefs.jsonl`, module
`orion/body_atlas/review_briefs.py`.

| Field | Who fills it | Used by |
|---|---|---|
| `brief_id` (`rb:<pr>:<hash10>`), `pr_number`, `thread_id`, `turn_id`, `round_index` | code | dedup, cites |
| `written_at`, `correlation_id`, `roundup_id` | code | cost / letter day |
| `body_map` | code on durable-runs/dig (same mapper as field notes; **full** PR file list from GitHub at write time) | organs, letter, sky |
| `flags` | code + fence | `tooling_only`, `no_body_impact`, `docs_only`, `design_only`, `atlas_gap`, `unverifiable`, `empty_shell_risk`, `no_questions`, `fence_organs_rejected` |
| `impact` | Orion (fenced block) or null | letter, field-note packet, reminiscence cite |
| `live_checks` | Orion fence list or `[]` | field-note packet; dig/sky; later attention follow-up |
| `claims` | Orion; code checks labels | source-truth eval |
| `mapped_head_sha` | code at prompt + write | fence judged on prompt-time map |

Labels for claims (reuse field-note spirit): `pr_diff`, `review_answer`,
`reflection`. Write checks: personal-terms denylist; every non-null `impact`
sentence labeled; `pr_diff` refs must be files from this PR’s **full** file
list; organ ids claimed as touched must appear in `body_map` **or** match the
**narrow** `atlas_gap` group for that claim (decision 27). Organ mismatch
forces `impact=null` (decision 26).

Dedup: one live brief per `turn_id`. `round_index` is informational
(`question_rounds_used` after that successful turn). V1 has no rewrite /
`supersedes` (decision 30).

Partition test: extend `tests/test_organ_names_partition.py` — dig + body_atlas
readers; **one new** durable-runs writer exception (sibling of
`FIELD_NOTE_WRITER`). Hub is **not** a dig reader/writer.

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

For the round-up prompt, Hub may print a **SQL-backed summary** of open
briefs for held PRs (not a dig read). The organ id list shown for `organs:`
comes from durable-runs’ sync `body_map_preview(pr_number)` (decision 28),
stored on the pending SQL row with `mapped_head_sha`. Hub still does not
import `orion.body_atlas` or mount dig for writes. Fence organs are judged
against that prompt-time snapshot; unknown / mismatched ids → hard code-only
brief (decision 26).

### 3. Temporal source: `body_change_review`

Additive on `TemporalSourceKind` in `orion/schemas/temporal_self.py`.

- **Producer:** durable-runs, when the dig brief append succeeds.
- **Adapter:** `orion/temporal_self/sources.py` reads the SQL mirror
  (`body_change_review_event`: `brief_id`, `pr_number`, `occurred_at`,
  `payload_json`) written with the brief. Dig ledger remains source of truth
  for Orion’s words; SQL mirror is the experience / letter index.
- **Label:** short, e.g. `Reviewed body change on PR #N: <impact first 120
  chars or "code record">`.
- **Related refs:** `pr:<n>`, `session_thread:<id>`, `rb:<…>`, later
  `fn:<…>` when the merge note exists.
- **Arc folding:** experience only in v1 (no new `ArcKind`).
- **Organ registry:** under **memory** in `config/integration/organs.yaml`:
  add `body_change_review` to memory’s `temporal_sources` (with
  `memory_episode`, etc.). Chat keeps `session_roundup` stance only.
- **Read-back:** letter gather + reminiscence + sky + field-note packet cite
  the brief. Memory’s field-note exemption (“does not read the now”) stays;
  briefs are not forced through chat’s `reads_now: null` gap (#4121). Hub’s
  “open briefs” prompt line reads SQL only (not a temporal now read).

### 4. Field-note packet join

In `orion/dig` / `field_notes.py` packet builder:

- Load live briefs for this `pr_number`.
- Print a section: “Your earlier review of this change” with impact,
  flags, live_checks, and brief ids.
- Do not change the write receipt shape.
- Optional v1.1: allow claim label `review_brief` with ref `rb:<brief_id>`.

### 5. Day letter gather

In `orion/orion_day/gather.py` + `budget.py` / `day_input.py`:

- New source `body_change_reviews` reads the **SQL mirror only** (same pattern
  as every other letter source — no JSONL open in gather).
- Cutoff `REVIEWS_BEGAN_AT` / env `BODY_CHANGE_REVIEW_NOT_BEFORE` (parallel to
  field notes). Before cutoff: source status skipped/empty, not “noticed
  nothing.”
- Section title: `## Reviews of changes to my body`.
- Include body-touching briefs (`body_map` has a body part or `atlas_gap`) or
  non-null `impact`. Docs/design code records appear only if Orion wrote
  impact; otherwise they stay out of the letter body section (still in dig).
- Cite `rb:…` / experience ids. Hard budget in Patch 4 (default target: 12
  briefs / ~2k chars). When more than 12 pass, the section says how many
  passed and how many pull requests that was (`12 of N briefs across M pull requests`).
  N counts briefs, including earlier rounds of a pull request whose latest round is already seated.
  The 12 slots take the latest round of each pull
  request first, then earlier rounds. Latest is a higher round number, then
  a later write time, then a greater brief id. A blank impact is one of three
  marks: `a refused claim (reason: …)` when a reason was stored, `no impact
  line written` when a fence was present, `no review fence` when it was not.
  Organ ids from the write-time map are labeled from changed files. Organ
  ids from the prompt-time map are labeled from the map Orion was shown.

### 6. Inner sky / dig

- New ref shapes: `review_brief:<brief_id>`, and
  `experience:body_change_review:…` once temporal rows exist.
- Dossier `plain`: PR number, organs from body_map, impact or one of the three
  blank-impact marks (refused claim, no impact line, no review fence), flags, pointer
  to field note if merged note exists, dig command to reopen.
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

- SQL migration for `body_change_review_event` (pending + mirror) + Hub upsert
  shape test (same Postgres as durable-runs; DDL before any live upsert)
- `orion/body_atlas/review_briefs.py` (new), tests, partition test (second
  durable-runs writer exception)
- `orion/body_atlas/field_notes.py` — shared mapper + narrow `atlas_gap` flag
- `orion/dig/__main__.py` — `review-brief` / `review-briefs` commands
- `orion/session_threads/core.py` — fence instructions + parse helpers (pure)
- `services/orion-hub/scripts/session_roundup_loop.py` — peel fence before
  no_questions / PR comment; call durable `body_map_preview`; after a
  **parsed** answer: SQL upsert + `_durable.submit()` for the brief workflow
  (not a GitHub poll)
- `services/orion-durable-runs/app/pr_review_brief_*.py` — sync preview
  endpoint + dig write path (real `body_map` via dig/`now_root()`, not empty
  poll `bmap=[]`), lock, idempotent append; SQL completion fields
- durable-runs + Hub settings / `.env_example`
- Eval: `orion/body_atlas/evals/run_review_brief_truth_eval.py` (atlas_gap
  new-service fixture; narrow atlas_gap + hub touch → foreign organ fails;
  organ mismatch → `impact` null; unparsed writes nothing; double write →
  one live brief)

**Patch 2 — field-note join**

- `orion/dig/__main__.py` `_field_note_packet` — “earlier review” section
  (helpers may live in `orion/body_atlas/review_briefs.py`)
- `services/orion-durable-runs/app/pr_field_note_graph.py` (prompt only if
  packet print is enough)
- Field-note truth eval cases for “prior brief visible”

**Patch 3 — temporal + organs.yaml + reminiscence `rb:`**

- `orion/schemas/temporal_self.py` — new kind
- `orion/temporal_self/sources.py` — adapter
- `config/integration/organs.yaml` — **memory** `temporal_sources`
- Producer emit next to brief append
- `services/orion-durable-runs/app/reminiscence_graph.py` (+ resolve /
  ledger as needed) — `rb:` in `KIND_LABELS` / ref-shape
- `scripts/check_integration_seam.py` green **and** brief-specific read-back
  (packet / letter / `rb:` / sky) or written exemption (decision 17 / 31)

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

1. **Unit:** peel fence before `is_no_questions`; `NO QUESTIONS` + fence →
   no_questions turn + code-only or fenced brief; unknown / mismatched organ
   ids → `fence_organs_rejected` (logged, not silent); personal-terms hit
   refuses write; double write same `turn_id` → one live brief.
2. **Partition:** no new outside reader of `pr_review_briefs.jsonl`; Hub is not
   a writer; one new durable-runs writer exception.
3. **Hub smoke:** after a round-up on a fixture PR with a diff, dig
   `review-briefs` shows one live brief; session thread still has the full
   answer; `chat_history_log` row count for that correlation unchanged; PR
   comment has no `body_change` fence text.
4. **Field note:** `_field_note_packet` contains the “earlier review” section;
   receipt still required; note run still passes lookup gate.
5. **Temporal (patch 3):** organ ownership is **memory**; brief-specific
   read-back (field-note packet / letter / reminiscence `rb:` / sky) shows
   `body_change_review` after emit; `check_integration_seam.py` passes **and**
   that read-back or a written exemption exists (seam green by inheritance
   alone fails this check). Non-memory `/now` ranking is optional smoke only
   (decision 31), not the merge bar.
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

**Patch 1 only:** SQL migration + dig ledger + durable-runs writer + preview
endpoint + Hub SQL pending after a parsed answer + dig CLI + truth eval
(incl. narrow atlas_gap, organ-mismatch→null impact, unparsed→no write).
No temporal, letter, sky, or attention.

Missing-question defaults and Orion rounds 1–3 decisions above are locked.
Open one tracking issue for the epic and one `follow-up` for
attention-after-metric gate when implementation starts.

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
