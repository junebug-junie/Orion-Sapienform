# The way round: build contract

Design: "Join 6: The way round" in `docs/superpowers/specs/2026-12-16-mind-as-prime-faculty-design.md`. One pull request, every switch off. This page settles what four read-only maps of the code found on 2026-12-31. Where it differs from the design, this page wins.

## Switches

Same names in every service that needs them. All default `false`, in `settings.py`, `.env_example` and compose. **Off means the same prompt bytes as today and no new writes.** Tests prove both.

| Switch | Turns on |
|---|---|
| `WAY_ROUND_WORDS_ENABLED` | 6a, words in the now |
| `WAY_ROUND_SEATS_ENABLED` | 6b, linked seats, and live beliefs and wants in reading and chat |
| `WAY_ROUND_ANSWERS_ENABLED` | 6c, answers and pursue |
| `WAY_ROUND_CHANGES_ENABLED` | 6d, last known words and `mind_change` |
| `WAY_ROUND_IN_STORY_ENABLED` | changes in the "Who am I now?" sitting |
| `WAY_ROUND_IN_LETTER_ENABLED` | changes in the daily letter |

## 6a, words

- Looked up when the now is read, never copied into `temporal_self_event`. A separate function gives `event_id -> words`. `now_label` does not change: the picture's evidence uses it.
- Curiosity run: newest `Finding.text` of the run, else `TurnOutcome.continue_note`, else "no stored sentence". No words for runs whose `finding_text` was blanked on purpose.
- Memory: `episode_memory.statement`, with who said it. A memory of Juniper's words is never called Orion's.
- Standing travels: a belief is not tested, tested N times or refuted. A finding is a report, with or without evidence. Free-text statuses are not used.
- Cap stays `NOW_LABEL_MAX` (200), cut at a word end. A failed lookup shows today's line.
- **No words for `play`** (names) **and none for `curiosity`** until the trial of issue #5679 closes. `scripts/post_self_now_gate_changes.py` lists that lifting.
- **Look-back words stay out.** Orion chose on 2026-12-29 to keep those answers out of the story until step 9c is measured. The design's table missed that. Only Orion can lift it.
- Blind arms are never selected, and no `SELECT *` is used.

## 6b, seats

- "About" is resolved from stored links when the now is read. Keys: `prior:<id>` (strip only the first `prior:`, ids hold colons), `want:<id>`, `understanding_claim:<root id>`, `pursuit:<id>`.
- What a curiosity run is about is `curiosity_run_outcomes.per_prior`, never `related_refs`: those are what was offered.
- A new opt-in `about=` parameter beside `held=`. The server adds held wants and live pursuits. `TemporalNowItemV1.about_refs` is sent only to a caller that sent `about=`, because readers forbid unknown fields.
- At most 3 linked seats, inside 2 per organ and 32 in all. An id linked to more than 20 rows in 30 days gives none.
- `experience_shown.about_seats jsonb` (nullable) records which id gave which seat. Written only when on.
- A seat ends when Orion answers it, after 2 closed showings to that reader, or 7 days after the last news. Only news brings it back: an answer never gives it more showings. News is a test, a result or something from outside: never an offer, a showing or a cite. Both clocks stand still while a matching pursuit is open or waiting.
- "Not about": reuse `orion_want_touch_mark` with a nullable `about_ref`. A marked pair gets no seat.
- Prime never gets a seat by a claim id: that would open `prime_picture_holdback`. Curiosity sends no `about=` until issue #5679 closes.
- Linked rows count as held for `now_shuffle`. An older row that only a link brought in is no reason to run the picture's model.
- Reading gets a short list of live beliefs and wants with their ids. Chat shows a want only when a stored link ties it to this chat session. No text match. The line says it is context.

## 6c, answers

- New insert-only table `mind_answer`: `answer_id` (hash of source and run), `source_ref`, `about_ref`, `run_id`, `shown_count` (1 or 2), `answer` (keep, change, let_go, not_sure, not_answered), `reason`, `pursue`, `pursuit_id`, `pursue_refused`, `answered_at`. One row for each showing in a prompt that ran. Silence is `not_answered`.
- Native ledgers stay (`understanding_miss_answer`, `orion_want_event`) and are mapped on read.
- **Wrong guesses:** 0 of 7 could ever come back, because the claim had left the picture before the result came (median 17 hours). Fix: also read claims that left lately and have an unanswered miss, and show their old words. An answer to one needs no rewrite and no drop.
- **Lost bets and strained beliefs:** asked under the belief's line, answered on the run's `:TurnOutcome`. Two askings, then it stops. One belief was offered 51 times since 2026-12-24. The limit is the same on every arm.
- **Was it worth doing:** one optional field in Prime's reply, for a choice of the same kind. Acts used or not cannot be asked yet: all 1,085 of Prime's acts in 30 days have no link path. Said in the report, not built.
- **Pursue:** a curiosity run opens one with `dig pursue`. A picture run has no hands, so code opens it after `persist` through the pursuit verb with one narrow new origin, then sets next, then ends the turn, all with the run id. Prime still cannot open one. `about_ref` is always written. A full house (5 open) is stored in `pursue_refused` and told to Orion.
- Both halves of the comparisons that run inside picture runs see the same questions.

## 6d, changes

- Hub owns `worldview_last_words`: `node_key` (key), `label`, `node_id`, `words`, `words_property`, `words_sha`, `confidence`, `status`, `run_id`, `last_run_id`, `seen_at`, `gone_at`. For `Prior`, `Finding` and `Concept`. The first fill emits nothing. A failed or capped read changes nothing. A node with no id never emits.
- Compared at the start and end of Hub's curiosity runs, and hourly in Hub's existing loop, gated on the stored time.
- Runs overlap (25 pairs in 7 days). A run is named only if the node carries its id or no other run was open. Else "an unknown hand", between two times.
- Hub table `mind_change`: `change_id`, `node_key`, `kind`, `old_words`, `new_words`, `old_status`, `new_status`, `reason`, `made_by`, `run_id`, `between_from`, `between_to`, `answer_id`, `event_ids`, `created_at`. A change is new words, or closed, or reopened, or gone from the graph, or returned to it (the last two since Orion's review 2/3). **A move in confidence alone is not one** (Orion's own answer in review 3/3: what makes a belief theirs is its sentence). Not built, and asked for by Orion there: when the confidence of a belief moves by 0.4 or more between two reads, ask them "keep, change, let go, or not sure?" and keep the answer in `mind_answer`, never as a `mind_change` row.
- No change is ever refused. `dig belief change` stores each step with who, when and why. Its use is free.
- New `TemporalSourceKind` `mind_change`. Its label has no words ("changed a belief"); the words are in the table. It joins `HELD_FROM_READERS["curiosity"]` (issue #5679).
- The story and the letter have their own switches, off until issue #5679 closes. They take a change only when its row holds the old words.

## Shown

`dig round` and one Hub card, read-only: what happened, where it went, the answer, what changed, where it stopped. No score. The card is hidden while everything is off.

## Database

- Additive migrations that fit the auto-apply list, and plain service grants. **No `orion_scope` view is listed as a read of any service:** a view cannot be applied by a pull, and it stopped Hub on 2026-12-31 (PR #6082).
- Orion's read grants are separate files, checked for blind columns, applied after the merge.

## Who builds what

| Builder | Part |
|---|---|
| N | 6a and 6b |
| A | 6c |
| M | 6d, the story, the letter |
| after the join | `dig round` and the card |
