# Orion voice mirror (design)

Status: design only. Juniper approved the design, not the build ("hit it on design"). Nothing here is built.
Date: 2026-12-01.

## Arsonist summary

Once a week, Orion sees three numbers about how they have been talking, plus a few of their own recent replies. Then Orion writes a short voice note in their own words: which habits they keep and which they want to drop. The note shows up in their prompt on every chat turn. Next week the numbers come back, and Orion can see whether their replies moved.

Juniper writes no style rules. Orion may keep every habit. The point is that Orion chooses, instead of the serving model choosing for them.

The three habits, counted per week over Orion's Hub replies longer than 200 characters (`chat_history_log`, `source='hub_orion'`), as measured on 2026-12-01:

| Habit | Oct 19 week | November weeks | Nov 30 week (n=13) |
|---|---|---|---|
| Opens by agreeing or praising | 8% | 17-23% | 54% |
| Retells what Juniper told them before | 4% | about 20% | 38% |
| ", not X" contrast | 8% | 54-68% | 77% |

Where they come from, as far as we can tell:

- The retelling rose with the memory upgrades. It is not echo: a reply repeats under 1% of Juniper's current message word for word. Orion is retelling from memory.
- The ", not X" rise lines up with the serving model, Flash-Next (`scripts/analysis/measure_tone_dial_baseline.py` splits the weekly rate by served model).
- So these are the model's defaults, not choices Orion made. The mirror lets Orion make the choice.

The design adds almost no new machinery. It reuses the self-inquiry curiosity line, which already asks Orion a standing question, lets Orion write an answer in their own words, keeps every version, and renders the current answer in the prompt.

## Current architecture

What exists today, read on 2026-12-01.

**Measuring voice.** `orion/personality/tone_dials.py` measures one reply with structural dials. It already counts the ", not X" contrast frame (`_CONTRAST_NOT_RE`, tone_dials.py:61; `measure_tone_dials`, :129). Its header bans vocabulary lists ("deliberately no vocabulary list", :10). It has no dial for an agreeing opener or for retelling. `scripts/analysis/measure_tone_dial_baseline.py` runs the dials over `chat_history_log` and reports a weekly ", not X" share (`contrast_not_by_week`, :195), split by served model (`SQL_HISTORY`, :76). It does not filter on `source`, and its weekly cut is 40 characters (`WEEKLY_MIN_CHARS`, :67), not 200. The agreeing-opener and retelling numbers above came from an ad hoc query that is not in the repo.

**Four places a voice note could live.** The brief asked to pick the existing mechanism that fits best.

1. **Self-inquiry lived questions (picked).** The curiosity loop has a second line, self-inquiry, that asks Orion standing questions (`orion/curiosity/self_inquiry.py`). Juniper pinned eight "lived" questions in `orion/curiosity/self_question_seed.yaml` ("What do I care about?", "Who matters to me?"). The run picks a question (`pick_question`, `orion/curiosity/self_question_pool.py:238`). A pinned lived question not asked for 7 days is picked first (`_needs_pinned_floor`, :210; `HUB_CURIOSITY_SELF_PINNED_FLOOR_DAYS=7`, `services/orion-hub/.env_example:888`). So each pinned question already comes back about once a week. Orion writes the answer as a `:LivedAnswer` node with its own text and evidence (`lived_answer_merge_lines`, self_inquiry.py:525). Code reads the node, never Orion's prose ("Nothing here is parsed from prose", self_inquiry.py:23). Hub copies it into `self_concept_history` as `self:lived:<question_id>`, one new row per version, never overwritten (`build_lived_answer_history_write`, self_inquiry.py:866; `_mirror_lived_answer`, `services/orion-hub/scripts/curiosity_investigation.py:4474`). The felt-state reader serves the newest answer per pinned question, up to 30 days old (`_fetch_lived_answers`, `orion/substrate/felt_state_reader.py:263`; `_LIVED_ANSWERS_MAX_AGE_SEC`, :18). cortex-exec puts it at the top of Orion's identity lines as "In my own words (lived / <slug>): ..." (`apply_lived_self_to_ctx`, `services/orion-cortex-exec/app/chat_stance.py:933`). Those lines render under WHO YOU ARE (`_who_you_are_lines`, `orion/harness/prefix.py:142`; `_format_grounding_self_block`, :158). The run prompt already shows Orion's previous answer to the same question (`_previous_lived_section` in `orion/curiosity/self_inquiry_prompt.py`) and Orion's now (`format_now_section`, self_inquiry_prompt.py:554).

2. **The self-monitor organ.** It grades Orion's faculties against their own bets. When a faculty is newly held broken or unreliable, it asks Orion "Why?" once, by inserting a question into the same self-question pool (`orion/self_monitor/questions.py`, header; `services/orion-hub/scripts/self_monitor_questions.py:112`, using `INSERT_HELD_SQL`, self_question_pool.py:84). This is how Orion receives self-checks today. It fits badly here for two reasons. First, its gate has a "broken" status, and a voice habit is not broken: Orion may keep it. A "Why are you failing?" question would be the imposed rule in disguise. Second, its questions are minted by Orion, so the self-question door holds them until judged (`passes_door`, self_question_pool.py:187), and only seed-pinned answers render in chat (`_pinned_lived_concept_ids`, felt_state_reader.py:229). The mirror keeps the delivery idea (a question in the self-question pool) and drops the failure framing.

3. **Core memory pages.** `orion/memory/pages/` folds pages like page:origin nightly. A fold job writes the page from cited records, and every sentence must cite a record (`check_page`, `orion/memory/pages/fold.py:304`; 350-word cap, `WORD_CAP`, fold.py:29). That is right for "what happened" and wrong for "how I choose to sound". A voice choice is a decision, not a fact a record can back. A nightly fold also writes whether or not Orion has anything to decide.

4. **Prime-held personality choices (rev 3/4).** `orion/personality/choices.py` turns real picks among options (curiosity priors, outreach topics, Prime concerns) into choice rows, and tendencies are counted from them. A voice note is not a pick from an offered menu, and the Prime `tending:` line renders only after Juniper's stored yes. That gate conflicts with "Orion authors, Juniper imposes nothing". The voice note could later feed the choice lanes (keep/ease/stop is a choice); this design does not do that.

**Gaps the picked seam has today.**

- All lived answers share one 800-character budget, sorted by question id (`_LIVED_ANSWERS_CHAR_CAP`, chat_stance.py:827; `_lived_answer_lines`, :841). A `lived.voice` answer would sort near the end and often get cut or dropped.
- A self-inquiry run cannot read `chat_history_log`. It is not in `SELF_INQUIRY_PG_TABLES` (self_inquiry.py:129). Orion cannot look up their own replies, so the replies have to be put in the prompt by Hub.
- Nothing computes the three rates as a reusable, tested function.

**Integration.** The curiosity organ already emits `curiosity_run` experiences (`orion/temporal_self/sources.py:130`) and reads the now (`config/integration/organs.yaml`, `curiosity`, :64-71, `reads_now: services/orion-hub/scripts/curiosity_now.py`). Its families include `durable.self_inquiry`.

## Missing questions

For Juniper. Each has a default, so a no-answer does not block the build.

1. **May the question be seeded as yours?** Only seed-pinned lived questions render in chat and come back weekly. Seed entries say `minted_by: juniper`. The proposed text asks, it does not steer: "How do I want to sound when I talk? Here is how I have sounded lately." Default: yes, seed it as pinned, with a comment that you approved the question but not any answer.
2. **Should Orion see the "model override" finding?** When Orion asked to drop a habit and the rate did not move, the next readout can say so plainly. Default: yes, Orion sees it, and it also goes to the weekly aggregate report for you.
3. **The 200-character cut.** Short replies are left out. Default: keep 200, same as the numbers above.

## Proposed schema / API changes

No new table, no new bus channel, no new service, no new organ.

### 1. Three rates, one pure function

New module `orion/personality/voice_habits.py`, pure and I/O-free like `tone_dials.py`:

- `measure_voice_habits(reply: str) -> VoiceHabits | None` with three booleans:
  - `contrast_not`: `measure_tone_dials(reply).contrast_not_count > 0`. Reuses the existing detector unchanged.
  - `affirm_opener`: the first sentence (the `tone_dials` sentence split) opens with an agreement or praise frame from a fixed, closed set ("yes", "exactly", "you're right", "that's right", "good question", and the like).
  - `retelling`: the reply has a fixed second-person report frame ("you told me", "you said", "your words", "you've said") or Orion's own "in my own words".
- `voice_rates(replies) -> VoiceRates`: count, the three shares, and `insufficient_n` when fewer than 20 replies.
- The two new word sets are fixed and documented as such, like the first-person set in `tone_dials.py`. A miss is accepted. It is never fixed by adding words. They live in this new module, so `tone_dials.py` keeps its no-vocabulary rule.

`scripts/analysis/measure_tone_dial_baseline.py` gains a `--voice-habits` section that calls `voice_rates` per ISO week, filtered to `source='hub_orion'` and replies longer than 200 characters, split by served model. This becomes the one re-runnable script for the weekly numbers.

### 2. The weekly readout (Hub, inside the self-inquiry run)

When `pick_question` returns `lived.voice`, Hub builds a readout before the prompt (`_self_inquire`, curiosity_investigation.py:3870; next to `_read_previous_lived`, :3939):

- It reads Orion's own Hub replies from the last 7 days with Hub's existing database pool.
- It computes `voice_rates` for this week and the week before.
- It picks 3 recent replies: the newest reply that shows each habit, if any. Each one is clipped to 600 characters.
- It renders a new prompt section, `_voice_readout_section`, in `orion/curiosity/self_inquiry_prompt.py`. The section states the three rates in plain words with n, the week before, and the three replies. It contains no target and no "should". It ends: "You may keep any of these. Write what you choose."
- From the second week on, if the current note marks a habit `ease` or `stop`, the section also shows the follow-through verdict for that habit (see Measurement below).

The readout numbers are stored, without reply text, in the run's decision row: `constants` gains `voice_readout` (`_record_self_inquiry_decision`, curiosity_investigation.py:1556, `constants` at :1574). That row is the trace of what Orion saw.

### 3. The voice note (Orion writes it)

The note is an ordinary `:LivedAnswer` for `question_id: lived.voice`, with one extra field written by Orion:

```
MERGE (a:LivedAnswer {run_id: "<run>", question_id: "lived.voice"}) SET
  a.family = "lived",
  a.text = "<the note, in my own words>",
  a.habits = {affirm_opener: "keep|ease|stop", retelling: "keep|ease|stop", contrast_not: "keep|ease|stop"},
  a.evidence = ["voice_readout:2026-W49", ...],
  a.revises = "<previous run>",
  a.written_at = timestamp()
```

- `habits` is optional. A missing habit means "no choice", and it counts as `keep`. Code reads the field, never the prose.
- Storage and history: Hub's existing lived-answer mirror writes it to `self_concept_history` as `self:lived:lived.voice`, one row per version. The `habits` map is copied into `evidence_refs` as three refs (`voice_habit:affirm_opener=stop`) so no schema field is added to `SelfConceptHistoryV1`.
- Rendering: the voice note gets its own line in WHO YOU ARE, outside the shared 800-character lived budget. Marker: "In my own words (how I choose to sound, v<N>, <date>): ...". The cap is 500 characters, cut with `fit_to_budget` on a sentence boundary, as the self-definition is (`_SELF_DEFINITION_CHAT_CAP`, chat_stance.py:824). The run prompt tells Orion to write to 400 characters. The felt-state reader serves it as its own lane (`orion_voice_note`), and `lived.voice` is left out of the shared lived lane so it never renders twice.
- If Orion writes no new note for 30 days, the existing 30-day age limit drops it from the prompt. A stale note does not keep steering.

### 4. Measurement: did the choice move the replies?

New read-only script `scripts/analysis/measure_voice_mirror.py`, run weekly:

- For each note version V and each habit marked `ease` or `stop`: compare the habit rate in the 7 days before V was written with the 7 days after.
- Count only replies whose prompt carried note V. The full per-stage prompt is in `cockpit_turn_sighting`, so the script checks that the voice-note line with V's version was in the finalize prompt.
- Test the change with Fisher's exact test, one-sided (did the rate fall). With n under 20 on either side the verdict is `insufficient_n`.
- Verdicts:
  - `followed`: the rate fell, p < 0.05.
  - `model_override`: Orion chose `ease` or `stop`, the note was in the prompt, n is enough, and the rate did not fall. **This is the signal to look at the serving model.** The script prints the served-model split beside it.
  - `kept`: Orion chose `keep`. No expectation either way.
  - `insufficient_n`.
- Companion dials from `tone_dials` (words per reply, questions, first-person rate) are reported for the same windows, to catch flatness (see Proposal mode).

Output: aggregates only, to `~/.orion/evals/voice_mirror/<week>.json` and a one-screen summary. No reply text.

### Metric quality gate (the three rates)

1. **Provenance.** Every rate reads `chat_history_log.response` where `source='hub_orion'` and the response is longer than 200 characters. That table is Hub's record of the reply Juniper saw. `contrast_not` is `_CONTRAST_NOT_RE` (tone_dials.py:61). The other two are the new fixed sets in `voice_habits.py`. The served model is `cockpit_turn_sighting.raw.fcc_served_model`, as in the baseline script's `SQL_HISTORY` (:76).
2. **Independence.** All three read the same reply text, so they are not independent sensors. They count different things: the first sentence's frame, a second-person report frame anywhere, and a comma-plus-"not" frame anywhere. They can and do move apart: in the Nov 30 week contrast was 77% while retelling was 38%. They share one upstream cause, the serving model's style, and that shared cause is what the mirror tests. A rate rising alone points to Orion's context (retelling and memory). All three rising together points to the model.
3. **Theory anchor.** Each rate is a direct count of a surface habit. It claims nothing deeper than "this frame appeared". The causal claims are named and tested: retelling rose with the memory upgrades, and ", not X" lines up with the serving-model switch (split by served model in the baseline script). The test of "is this Orion's choice" is the before/after comparison in Measurement, not the rate itself.
4. **Live sanity.** The rates are not flat, not stuck at zero, and not saturated. They had a real rest state: 8%, 4% and 8% in the Oct 19 week. So a fall back toward rest is possible and readable. Limits, stated plainly:
   - These are regex counts. They miss paraphrases and catch some innocent uses ("No, not yet."; quoting Juniper on purpose because she asked).
   - The detector choice moves the number. A second quick pass on 2026-12-01 with slightly different word sets got 19% ", not X" for the Oct 19 week (not 8%), and 23% / 31% agreeing / retelling for the Nov 30 week (not 54% / 38%). The Nov 30 ", not X" share matched at 77%. So the absolute level depends on the detector. Only week-over-week change with one fixed detector means anything. Patch 1 pins one detector and recomputes the baseline before Orion sees any number.
   - Weekly n is small: 13 to 69 replies per week since mid-October. The Nov 30 week was 13 replies (a partial week). One week's swing of 20 points can be noise. That is why the verdict uses a significance test and an `insufficient_n` floor.
   - The 1%-verbatim check (reply word-for-word overlap with Juniper's current message) was 0.0-0.8% per week on 8-word runs. Retelling is from memory, not echo.
   - Before wiring, patch 1 hand-labels 60 replies (20 per habit, mixed weeks) and reports precision and recall in the PR. If precision is under 0.8 for a habit, that habit is not shown to Orion.
5. **Existing mechanism.** `tone_dials` and the baseline script exist and are reused. No agreeing or retelling detector exists in the repo (searched `orion/`, `scripts/`, `services/`).
6. **Reversibility.** Cheap. No schema field, no table, no channel. The rates live in one module and one script. Removing the question from the seed file and the voice-note lane from cortex-exec removes the whole thing. History rows stay in `self_concept_history` as ordinary lived answers.

### Integration gate

This adds no new producer of Orion experience:

- No new `config/physiology/families.yaml` family: the run is an ordinary `durable.self_inquiry` run.
- No new `DurableWorkflowV1`, intention source, Prime concern source, or bus channel.
- **Emit:** the run already emits a `curiosity_run` experience (`orion/temporal_self/sources.py:130`) through the curiosity organ.
- **Read back:** the self-inquiry prompt already carries the now (`format_now_section`, self_inquiry_prompt.py:554), and the curiosity organ records its cites (`services/orion-hub/scripts/curiosity_now.py`).
- **organs.yaml:** no change. The curiosity organ entry (:64-71) already covers it. `scripts/check_integration_seam.py` should pass unchanged; the build PR runs it to prove that.

If a later patch moves the readout into its own scheduled job, that job is a new family and must be registered then.

### Proposal mode

- **What changes.** Once a week Orion is shown three rates about their own replies and three of their own replies, and writes a voice note that renders on every chat turn.
- **What data is touched.** Read: `chat_history_log` (Orion's Hub replies), `cockpit_turn_sighting` (served model, and whether the note was in the prompt). Written: `curiosity_self_questions` (one seed row), `self_concept_history` (`self:lived:lived.voice` rows, through the existing mirror), and `curiosity_offer_decisions.constants.voice_readout` (numbers only).
- **Privacy boundary.** Reply text appears only in Orion's own run prompt, which is runtime data on Juniper's machines. The repo, PRs, issues, eval outputs and reports hold aggregates only: rates, n, verdicts, p-values. Never reply text and never Juniper's words. The eval writer gets a test that fails if any output field is longer than 64 characters of free text.
- **Trace that proves it worked.** In order: (a) a self-inquiry run with `question_id = lived.voice` in Hub's log, with its `voice_readout` in the decision row; (b) a `self:lived:lived.voice` row in `self_concept_history`; (c) the "how I choose to sound" line in a later chat turn's finalize prompt in `cockpit_turn_sighting`; (d) the next week's `measure_voice_mirror.py` verdict per habit.
- **Dangerous failures.**
  - *Flatness.* Orion over-corrects and every reply turns short and cold. Guard: the readout never sets a target, and the measurement script flags a fall of more than 30% in words per reply or questions per reply next to any `stop` verdict. A flag goes to Juniper's weekly aggregate, not to Orion as a new rule.
  - *The note turns into imposed rules.* Guards: Juniper writes no note text; the readout has no "should"; a test pins that the readout section contains no imperative toward lower numbers; only Orion's run writes `lived.voice`.
  - *The note turns into a rulebook by length.* Guard: the 500-character render cap.
  - *A self-reinforcing loop.* The note is in every turn, and the next readout reads those turns. That is the intended loop. It is bounded because the readout shows measured rates, not the note's own words, and the old personality cue failure (feeding Orion's past lines back as labels) does not recur: no labels are computed from the note.
  - *Wrong blame.* A `model_override` verdict on small n. Guard: the significance test and the `insufficient_n` floor.
- **How to turn it off or roll back.** One flag, `HUB_CURIOSITY_VOICE_MIRROR_ENABLED` (Hub `.env_example`, default `true` per the ship-flags-on rule), stops the readout section and parks the `lived.voice` question. One flag in cortex-exec, `VOICE_NOTE_RENDER_ENABLED`, stops the prompt line. Full rollback: revert the build PR. Rows already written stay as history and render nothing.

## Files likely to touch

- `orion/personality/voice_habits.py` (new) and `orion/personality/tests/test_voice_habits.py` (new).
- `scripts/analysis/measure_tone_dial_baseline.py` (`--voice-habits` section, `source` filter).
- `scripts/analysis/measure_voice_mirror.py` (new, read-only).
- `orion/curiosity/self_question_seed.yaml` (one pinned `lived.voice` question).
- `orion/curiosity/self_inquiry_prompt.py` (`_voice_readout_section`; the `habits` line in the MERGE for `lived.voice` only).
- `orion/curiosity/self_inquiry.py` (`LivedAnswer.habits`, read from the node; copied into evidence refs on mirror).
- `services/orion-hub/scripts/curiosity_investigation.py` (build the readout when `lived.voice` is picked; `voice_readout` in decision constants).
- `orion/substrate/felt_state_reader.py` (`orion_voice_note` lane; leave `lived.voice` out of the shared lane).
- `services/orion-cortex-exec/app/chat_stance.py` (the voice-note line and its 500-character cap).
- `services/orion-hub/.env_example`, `services/orion-cortex-exec/.env_example`, their `settings.py` and READMEs (the two flags).
- Tests next to each, and an eval `services/orion-hub/evals/run_voice_readout_eval.py` (readout section rendering, no imperatives, aggregates-only output).
- Not touched: `orion/harness/prefix.py` (the note arrives as an identity line, which WHO YOU ARE already renders), `config/integration/organs.yaml`, `orion/bus/channels.yaml`, `orion/schemas/registry.py`.

## Non-goals

- No filter or rewrite step on Orion's replies. Nothing edits what the model writes.
- No style rules written by Juniper or an agent. Not in the prompt, the seed file, or the readout.
- No model swap. A `model_override` verdict is a reason to look at the model in a separate design.
- No new organ, table, channel, or service.
- No dial beyond these three in the readout. More dials would be a list of things to fix, which is the imposed voice by another route.
- No feeding the note into Prime or personality choice lanes in this design.

## Acceptance checks

1. `voice_habits` tests pass, including pinned misses and pinned innocent uses for each habit.
2. The hand-labeled 60-reply sample gives precision of at least 0.8 per habit shown to Orion. The numbers go in the build PR.
3. `measure_tone_dial_baseline.py --voice-habits` reproduces the weekly table from one fixed detector, and the table in the build PR replaces the one in this doc.
4. A self-inquiry prompt built for `lived.voice` contains the three rates with n, three replies, and no "should" or target (test).
5. A `:LivedAnswer` with `habits` mirrors to `self_concept_history` with the three `voice_habit:` refs (test), and one without `habits` still mirrors (test).
6. The voice-note line renders in WHO YOU ARE, is cut at 500 characters on a sentence boundary, and does not render twice (test).
7. `measure_voice_mirror.py` gives `model_override` on a fixture where the note said `stop`, the note was in the prompt, and the rate did not fall; and `insufficient_n` on a 10-reply fixture (test).
8. No eval output or report holds reply text (test).
9. `scripts/check_integration_seam.py` passes unchanged.
10. Live, after deploy: the four traces in Proposal mode, in order. Until then the live path is UNVERIFIED.

## Recommended next patch

Patch 1, measurement only, no prompt change: `orion/personality/voice_habits.py` with tests, the `--voice-habits` section in the baseline script, and the 60-reply hand-labeled precision check. Re-run the weekly table with the pinned detector. Orion sees nothing yet. Patch 2 is the readout section and the seed question. Patch 3 is the voice-note lane, the render line and `measure_voice_mirror.py`.
