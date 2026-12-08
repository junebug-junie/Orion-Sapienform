# Continuity self-echo: measurement, authorship rule, metric gate (Epic 4)

Saved 2026-12-08. Epic 4 of
[`2026-12-04-cognition-walls-from-embodiment-chat-design.md`](../../specs/2026-12-04-cognition-walls-from-embodiment-chat-design.md).
Evidence board for the arc: [`2026-12-04-embodiment-chat-cognition-read`](../2026-12-04-embodiment-chat-cognition-read/README.md).

## Answer first

Orion's own words filled about half of the continuity thread on Hub turns. The cause was one
line of code, not a design choice.

- 2026-12-03 evening window (20 Hub turns): Orion share **0.44**. 17 of 20 turns carried a
  leaked Orion reply. 8 of 18 turns with a thread were over half Orion.
- Last 7 days (57 Hub turns, 2026-12-01 03:40Z .. 2026-12-07 21:56Z): Orion share **0.48**.
- Every one of the 78 leaked replies had the same cause. Recall cut each candidate to 800
  characters (`fusion.py`, `snippet=str(snippet)[:800]`) **before** the user-only render ran.
  The cut removed the reply's closing quote. The user-only regex
  (`snippet_dedupe.transcript_snippet_user_lean`) then failed to match, and the whole pair --
  with Orion's reply -- went into the prompt.
- With the leak closed, the share on the same turns would be 0.036 (window) and 0.15 (week).
  What is left is Orion's unprompted messages (outreach, consult briefs, intention carries).

This PR closes the leak, takes authorship from the database row, caps Orion's share of the
thread, and stamps the measurement on every turn.

## What "continuity" means here

The continuity digest is PCR phase 1: `chat.continuity.v1`, the last 120 minutes of
`chat_history_log` rows (at most 6), rendered by `render_continuity_bundle`
(`services/orion-recall/app/fusion.py`), plus the lived-memory block that
`_add_lived_memories` appends after it. Cortex-exec puts it in the grounding capsule; the
motor prefix renders it under `DURABLE MEMORY / CONTINUITY`. The verbatim
`RECENT CONVERSATION` block (Hub's websocket history, `format_recent_turns`) is a different
block. It is **not** measured here (see "Not covered").

The profile already said `render_transcript_user_only: true`. The design intent was that
Orion's past replies help ranking but never render back as text to repeat (docstring of
`transcript_snippet_user_lean`). The intended rest state of the share is 0.

## Measurement (how the numbers above were made)

`python3 scripts/measure_continuity_self_echo.py --since 2026-12-03T19:00 --until 2026-12-04T05:45`
and `--since 2026-12-01T03:40`. Read-only. For turns before this PR it rebuilds the split
from `harness_turn_trace.run_artifact.recall_debug.continuity_digest` and matches each line
back to its `chat_history_log` row to read the author from the columns. After deploy it reads
the stamp instead.

| | 12-03 evening (20 turns) | last 7 days (57 turns) |
|---|---:|---:|
| Juniper chars in thread | 20,973 | 43,688 |
| Orion reply chars (leaked) | 15,606 | 32,610 |
| Orion unprompted chars | 793 | 7,733 |
| Peer (Claude in the room) chars | 0 | 459 |
| Pasted (fenced) chars inside Juniper's turns | 0 | 0 |
| **Orion share** | **0.439** | **0.480** |
| Turns with a thread / with no thread | 18 / 2 | 50 / 7 |
| Turns at share 0 (calm) | 1 | 9 |
| Turns over 0.5 | 8 | 21 |
| Turns carrying a leaked pair | 17 | 37 |
| Leaked pairs cut at 800 chars (no closing quote) | 43 of 43 | 78 of 78 |
| Share if the leak were closed | 0.036 | 0.150 |
| Lived-memory block chars (outside the share) | 14,091 | 30,028 |

By day (share / turns with a leak): 12-01 0.26/3, 12-02 0.46/5, 12-03 0.64/11, 12-04 0.41/18,
12-06 1.00/0 (3 turns, outreach only), 12-07 0.34/0.

Belief digest on the same window: median 102 chars. The bound does not touch it.

## Authorship rule

The author of a continuity line comes from the `chat_history_log` row it was rendered from.
Never from the label in front of the text, and never from where the text sits.

1. **Juniper's turn.** A row with a non-empty `prompt` renders as the prompt only. Author:
   `user`.
2. **Quoted coding-session material.** Fenced blocks (``` ... ```) inside Juniper's prompt
   are pasted text: Claude Code output, logs, another agent's words. They count as `quoted`,
   not as Juniper and not as Orion, and they sit outside the share. Without this, a long paste
   would raise the Juniper side and make a fat Orion side read calm. The test is structural
   (fence markers), not a word list.
3. **Orion outreach in a user-shaped block.** A row with an empty `prompt` renders under
   `ExactUserText: ""` -- a user-shaped block -- but its text is the `response` column. It
   is never `user`. Author: `orion_unprompted` when `client_meta.unsolicited` is true
   (every unprompted door sets it: `curiosity_outreach`, `reading_finding_outreach`,
   `retro_commentary`, `consult_brief`, `intention_carry`, `office_reach_out`,
   `strain_report`, and untagged endogenous outreach), else `orion_reply`.
4. **Peer AI in the room.** A row whose `client_meta.external_responder` names a responder
   (Claude in the Hub room) is `peer`. Before this PR recall labelled those lines `Orion:`,
   so Claude's words read as Orion's own. Peer text sits outside the share.
5. **Hub backfill / rehydrated text.** Hub's history rehydrate and any backfill write or read
   the same `chat_history_log` columns. The columns decide, so a backfilled row counts exactly
   like the live row it copies. No label, header, or block position can change the author.
6. **AI Town** rows are `npc` (already excluded from Juniper's continuity by #3461).
7. **Lived memory** (episode / stance / person_fact lines) is Orion's durable memory, not a
   prior turn. It is reported by recall separately and sits outside the share and the bound.

**The share.** `orion_share = (orion_reply + orion_unprompted) / (orion_reply +
orion_unprompted + user)`. With no Juniper and no Orion chars the share is `null` -- an empty
thread is unmeasured, not calm.

Code: `services/orion-recall/app/continuity_authorship.py` (`row_line_author`, `measure`).

## Metric quality gate

1. **Provenance.** Producer: `continuity_authorship.measure`, called from
   `fusion._bound_continuity_self_echo` inside `render_continuity_bundle`, on the lines that
   actually rendered (`render_items(..., emitted_out=...)`; budget stops and deduper skips are
   not counted). Per-line author: `row_line_author(prompt, response, client_meta)` in
   `sql_chat.fetch_chat_history_pairs`, carried as `author:*` tags on the candidate. The
   stamp travels `recall_debug.pcr.continuity_authorship` -> cortex-exec
   `executor.run_recall_step` hoist -> `pcr_chat_memory.run_pcr_phase0_and_1` (ctx) ->
   `grounding_capsule.build_grounding_capsule` (`provenance.continuity_authorship`) ->
   harness-governor `bus_listener._recall_fields_from_thought` ->
   `harness_turn_trace.run_artifact.recall_debug.continuity_authorship`.
2. **Independence.** Nearest existing signals: `continuity_digest_chars` (length, in
   `debug.pcr`), recall's `duplicate_orion_reply_drop_count` and `transcript_novelty`
   drops. The share is a ratio of authors, not a size: over the 50 week turns with a thread its
   Pearson correlation with digest length is **0.15**. The duplicate counters count near-identical
   replies; a single unique leaked reply moves the share and not those counters. Not
   redundant.
3. **Theory anchor.** Self-reinforcement in autoregressive generation: the probability that a
   model repeats a sentence rises with the number of times that sentence already sits in its
   context (Xu et al., "Learning to Break the Loop", NeurIPS 2022; Holtzman et al., "The
   Curious Case of Neural Text Degeneration", ICLR 2020). The share is the dose of the
   model's own prior text in the continuity context. The repo's own prior decision says the
   same: past Orion replies are ranking signal and "should not be pasted back into the prompt
   as if it were script to repeat" (`transcript_snippet_user_lean`).
4. **Live-data sanity.** Not flat: per-turn share ranges 0.0 to 1.0, median 0.40, over the
   week. **Can it read calm?** Yes, and calm is a real state: 9 live turns sat at exactly 0.0
   with a non-empty thread (Juniper-only lines), and with the leak closed 40 of 50 turns read
   0.0. It is computed fresh each turn from the rows (no decay loop, no carried state), so a
   0.0 is not a decayed artifact. **Can absence read calm?** No: an empty thread stamps
   `orion_share: null`, and the 7 thread-less turns are counted apart.
5. **Existing mechanism.** `render_transcript_user_only` (profile flag),
   `OrionDigestDeduper`, `_sanitize_transcript_for_recall`. They already aimed at share 0
   for replies; the 800-char cut defeated them. This PR fixes that mechanism (lean before the
   cut) rather than adding a second one, and adds only what it lacked: authorship from
   columns, a share measurement, and a cap for unprompted lines.
6. **Reversibility.** The stamp is an additive key in free-form debug dicts
   (`recall_debug`, `capsule.provenance`); no schema, migration, or training default.
   `RECALL_CONTINUITY_SELF_ECHO_BOUND_ENABLED=false` turns the cap and relabel off and keeps
   the measurement. Removing the module is one revert.

Verdict: passes. The bound is built.

## The bound (what changed)

In `render_continuity_bundle`, after fusion picks the lines:

1. **Leak closed.** For profiles with `render_transcript_user_only`, fusion now applies the
   user-only render **before** the 800-char cut. Replies no longer render. (Regression test:
   `test_long_pair_renders_user_only_past_the_800_char_cut`.) For the same profiles, the
   novelty and duplicate-reply checks now compare the user's words only, so two different
   questions that got the same Orion reply both stay. The same fix reaches
   `assist.light.v1` and `chat.story.kids.v1`, which share the flag: their rendered text
   stops leaking long replies too, and their `recall_fragments` item snippets hold only the
   user line (they no longer carry the Orion reply text).
2. **Relabel by author.** Unprompted lines render as `Orion (reached out unprompted): ...`;
   peer lines as `Claude (in the room, not Orion): ...`.
3. **Cap.** Orion lines may hold at most `RECALL_CONTINUITY_MAX_ORION_SHARE` (0.25) of the
   share, but never less than `RECALL_CONTINUITY_ORION_FLOOR_CHARS` (280) in total -- one
   Juniper turn's worth -- so an outreach she is answering stays visible even when she has
   said nothing else in the window. Newest Orion line is kept first; lines are cut at a
   sentence end; a line left under 60 chars is dropped.
4. **Juniper loudest.** The bound never cuts or drops a user line. (Each one is still capped
   at 280 chars by the older user-only render; the share counts what renders.) The thread now
   renders oldest first, so it reads in the order it happened, and Juniper's newest line is
   last whenever it is the newest line. The stamp's `latest_user_line_kept` reads false if
   the render budget ever drops her newest line. In the motor prefix the live
   `User message:` still renders after both the digest and `RECENT CONVERSATION` (pinned by
   `orion/harness/tests/test_prefix_latest_user_after_continuity.py`).
   An Orion row with no text is dropped, never shown as a bare label.
5. **Belief and lived are not touched.** The lived block is appended after the bound; the
   belief digest is a separate phase.
6. **Stamp.** `run_artifact.recall_debug.continuity_authorship`: chars per author on the
   rendered lines, `orion_share` (after), `orion_share_before_bound`, `bound_fired`,
   `bound_enabled`, lines clamped / dropped, `rendered_lines`, `latest_user_line_kept`,
   `max_share` (clamped to 0..0.95), `floor_chars`.
7. **Message-table rows.** If `RECALL_SQL_MESSAGE_TABLE` is ever set (empty today), its
   rows are tagged by their `role` column (`assistant` -> Orion reply), so they cannot
   bypass the share.

**Why 0.25.** The design intent for replies is 0. The only Orion lines left after the fix are
unprompted messages. 0.25 lets them hold up to a third of Juniper's own words. On the replayed
week (`services/orion-recall/evals/run_continuity_self_echo_replay_eval.py`, same line kinds
and lengths as the live turns) the share drops from 0.48 to **0.089** (window: 0.44 to
**0.020**); the bound fires on 8 of 50 turns; the only turns over 0.25 are ones where Juniper
had no words in the window and the outreach sits at the 280-char floor. The value is a
setting, and the stamp shows what moving it would change.

## Acceptance (Epic 4 sketch)

- Multi-turn repair arc: continuity assistant-share stays under the bound -- replay eval,
  plus `test_bound_caps_outreach_and_keeps_the_user_line_whole`.
- Latest user imperative visible in the motor prefix -- prefix order test above.
- Live: **UNVERIFIED** until recall, cortex-exec and harness-governor are deployed. Check with
  `python3 scripts/measure_continuity_self_echo.py --since <deploy time>`:
  `stamped_turns` > 0, `orion_reply_chars` = 0, `turns_with_leaked_pairs` = 0.

## Not covered

- The `RECENT CONVERSATION` block (Hub websocket history, `HUB_CONTEXT_TURNS` pairs,
  verbatim prior Orion replies) is a second route for Orion's own text into the prompt. It is
  not in `run_artifact`, so it is not measured here. Filed as issue #4668.
- Other profiles that cut at 800 chars without the user-only flag still render full pairs by
  design (belief recall). Out of scope.

## Orion review round 1 (PR #4679): what changed and what it showed

- **The floor, not the share, sets Orion's room on today's threads.** Juniper's lines in the
  6-row window total about 355 chars, so 25% gives Orion ~118 chars and the 280-char floor wins.
  Kept at 280 on evidence: over 30 days of 407 unprompted rows (median 669 chars), the whole
  opening sentence fits in 280 chars for 315 (77%); its median is 206. Scaling the floor to the
  669 median would let one Orion line be about twice Juniper's whole window (share ~0.65), the
  echo this bound exists to stop. The stamp now says which term governed: `allowance_chars`,
  `allowance_from` (`share` | `floor`).
- **Which numbers are live.** "Before" (0.44 window, 0.48 week) and "share if the leak were
  closed" (0.036, 0.15) are live: stored digests matched back to their rows' columns. "After"
  (0.020, 0.089) is the replay eval: live line kinds, lengths and authors, synthetic filler text.
  The leak fix's proof is the regression test plus that replay. Live "after" is UNVERIFIED until
  deploy.
- **The eval runs the live profile.** It loads `chat.continuity.v1` from YAML (6 rows, 4 per
  source) and applies the worker's overrides (budget 1200, 120 minutes). Same results. The YAML's
  `render_budget_tokens: 96` is overridden live; the YAML now says so.
- **Untagged lines.** The continuity profile reads only Hub `chat_history_log` rows, and every
  such row gets an author, so the untagged share today is 0 (`unknown_chars` 0 on all 57 week
  turns). The stamp is now written even when no line is tagged, with `unknown_lines` /
  `unknown_chars`; untagged lines are never capped.
- **Read path.** `scripts/measure_continuity_self_echo.py` now reads through
  `scripts/orion_sql_read.py` (orion_readonly, one SELECT, READ ONLY). Same numbers.
- **Off.** `RECALL_CONTINUITY_SELF_ECHO_BOUND_ENABLED=false` is the only off. The leak fix
  stays on either way; it follows the profile's `render_transcript_user_only`.
- **Unclosed fence.** Only closed fences count as quoted now. An unclosed one is usually
  Juniper's line cut at 280, so it counts as her words.
- **Read log.** `recall_telemetry.selected_ids` is built from `bundle.items` after the bound,
  so a capped-out line is not in it (not seen); a clamped line is (seen in part). Lived ids are
  appended after and are unaffected. The stamp's `not_rendered_ids` lists what fusion picked
  but the prompt did not show.


## Orion review round 2 (PR #4679)

1. **The 280 floor, re-argued on the last 7 days.** Unprompted Orion rows (empty prompt,
   client_meta.unsolicited true), 2026-12-01 .. 2026-12-08: 69 rows, median length 1,923, 67 over
   280. The opening sentence still fits: median 204 chars, 53 of 69 (77%) within 280, 67 of 69
   within 400. Day by day (rows / opening within 280): 12-01 8/6, 12-02 9/7, 12-03 19/15,
   12-04 11/10, 12-05 8/5, 12-06 7/4, 12-07 6/5, 12-08 1/1. So the 77% holds for the week, but
   with one shared floor the newest long line used it all. Replayed week, old rule: the bound
   fired on 8 turns and dropped 9 older Orion lines (per turn dropped 0,2,1,3,0,0,0,3).
   Change: every Orion line keeps its opening sentence (capped at floor_chars) first. Orion's room
   is the largest of the share term, floor_chars, and the sum of those openings. What is left
   goes to the newest lines. No Orion line with text is dropped. Replayed week, new rule: 8 fired
   turns, 0 lines dropped, Orion chars per fired turn 246..279, share 0.093, 0 turns over the
   allowance. Stamp adds `orion_openings_chars` and `allowance_from: "openings"`.
2. **Leaked reply chars in a user line.** The bound now re-leans a user line that still carries
   `ExactUserText: ... OrionResponse:` back to Juniper's words before it counts anything. The
   leak is removed, not charged to Orion's room. Stamp: `leaked_reply_chars_removed`,
   `user_lines_releaned`.
3. **selected_ids keeps its meaning.** recall_telemetry.selected_ids stays fusion's picks
   (the issue #3533 read log and evals/run_memory_scoreboard.py read it as a series). The stamp
   adds `fusion_selected_ids` and `rendered_ids`; the worker reads the first for selected_ids.
4. **Untimed lines** sort as oldest when the bound hands out room past the openings.
5. **measure_continuity_self_echo.py** counts a row as peer only when external_responder is an
   object with participant_kind or participant_id, the live rule.

## Orion review round 3 (PR #4679)

1. **The measure script reads jsonb, not text.** It reads run_artifact.recall_debug.continuity_authorship
   (the harness-governor copy), falling back to recall_debug.pcr.continuity_authorship. It never
   matches text in draft_text / final_text. It now prints turns_with_continuity_block,
   turns_without_continuity_block and stamped_turns first, so a 0 reads as "nothing to judge".
   Live check 2026-12-07 onward (before deploy): 9 turns, 9 with a block, 0 stamped.
2. **Acceptance compares chars to the allowance, not share to max_share.** Replayed week, 8 fired
   turns: 0 over the allowance. Post-bound share is undefined on 4 (no Juniper words) and over 0.25
   on 3 (0.91 with 26 user chars, 0.56 with 214, 0.99 with 2). All 3 come from the 280-char floor,
   none from the openings term. The stamp keeps allowance_from and adds over_allowance.
   opening_sentence_len is capped at floor_chars, so a body with no sentence end cannot raise the
   openings term past floor_chars per line.
3. **Outreach-only turns.** orion_share is None when Juniper has no words in the thread, and
   outreach_only is true. The script and the replay eval count these turns apart
   (turns_outreach_only), never as failures. Replayed week: 4 of 50.
4. **selected_ids series boundary.** fusion_selected_ids is captured before the bound, every time
   the bound can run. recall_debug.selected_ids_source says which list selected_ids came from:
   fusion_pre_bound, fusion_unbounded (no continuity bound ran) or post_bound_fallback (should not
   happen; logged as a warning).

**Deploy record (filled in at deploy):** merge sha: TBD; deploy time (UTC): TBD. selected_ids
before this time came from bundle.items before any bound existed, so the series meaning does not
change across it; selected_ids_source starts appearing at this time.

## Live gap after deploy (2026-12-08, fix/continuity-stamp-and-falkor)

PR #4679 deployed at 14:37Z (recall), 14:33Z (cortex-exec), 14:36Z (governor). Two gaps:

1. **No stamp on live turns.** 0 of ~103 harness_turn_trace rows after 14:37Z carried
   continuity_authorship. recall's bus reply attached debug only when `options.diagnostic` was
   set (worker.handle_recall), and the chat path never sets it, so cortex-exec's hoist had
   nothing to read. Fix: the reply always carries the stamp alone; the full payload stays
   diagnostic-only.
2. **FalkorDB copies bypassed the bound and the leak fix.** `RECALL_FALKOR_IN_CHAT=true` live,
   and chat.continuity.v1 did not turn it off. falkor_chat lines are not transcript sources in
   fusion (no user-only lean) and carry no author tags (counted unknown, never capped). On
   Juniper's turns 74e983da, beef7d21, 4cfbce70 the thread held turn 7a687d88 as
   `ExactUserText ... OrionResponse ...` (720 Orion chars): Orion 0.95 of the thread (45-56
   Juniper chars, 1,128 Orion chars). They are duplicates: recall_telemetry for turn 74e983da
   selected 7a687d88 twice (sql_chat and falkor_chat, same turn id; falkor text is read back from
   the same chat_history_log row). Fix: `enable_falkor_chat: false` in chat.continuity.v1 only.
   The bound itself was live: chat-log outreach lines carried the bound's relabel and the
   openings allowance (turn 7a687d88: 408 chars, outreach only).
3. measure_continuity_self_echo.py now counts a line from any source other than sql_chat as
   unknown (`unknown_source_lines`, `turns_with_unknown_lines`). Run after 14:37Z: 5 Hub turns,
   3 with unknown lines (the falkor copies).

### Orion r1 on PR #4741 (same day)

- falkor_chat candidates now carry author tags (recency feed and entity injector); the measure
  script treats falkor_chat as a tagged source. Lines from any other source still count as unknown.
- Belief lane: `enable_falkor_chat` in chat.continuity.v1 does not reach belief recall, which runs on
  its own belief profile; entity injection there is unchanged. The belief lane still renders FalkorDB
  turns with Orion's reply. Measured 2026-12-08: Hub chat 2 digests, 233 Juniper / 503 Orion-reply
  chars; session_roundup 28 digests, 3,168 / 1,026 (7,245 unattributed by the window cut). Whether to
  strip it is a memory decision: issue #4743.
- Governor: a continuity thread that arrives with no stamp logs `continuity_authorship_missing` and
  sets `run_artifact.recall_debug.continuity_authorship_missing`.

### Orion r2 on PR #4741: does turning FalkorDB off lose any turns?

Checked from live data. For every chat.continuity.v1 recall in the 24 hours to 2026-12-08 19:55Z
(459 rows of recall_telemetry), I rebuilt the set the chat-log fetch returns (the 6 newest
chat_history_log rows in the 120 minutes before the recall, minus the active turn) and compared it
with the chat ids recall selected. Turns that reached continuity only through FalkorDB: **0**.
Every selected chat id was in the chat-log set; the FalkorDB lines were second copies (the same
turn id appears twice in selected_ids). Limit: this checks selected lines, not FalkorDB candidates
that fusion did not pick.
