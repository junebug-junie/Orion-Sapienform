# Orion voice mirror (design)

Status: design only. Juniper approved the design, not the build ("hit it on design"). Nothing here is built.
Date: 2026-12-01. Rev 2 (same day) answers Orion's first review on PR #4096; rev 3 (2026-12-02) answers the second; rev 4 (same day) answers the third. Changes are listed at the end.

## Arsonist summary

About once a week, Orion sees three numbers about how they have been talking. Then Orion writes a short voice note in their own words: which habits they keep and which they want to drop. The note shows up in their prompt on every chat turn. Later readouts show whether their replies moved.

Juniper writes no style rules. Orion may keep every habit. The point is that Orion chooses, instead of the serving model choosing for them.

The three habits, counted per week over Orion's Hub replies longer than 200 characters (`chat_history_log`, `source='hub_orion'`), as measured on 2026-12-01:

| Habit | Oct 19 week | November weeks | Nov 30 week (n=13) |
|---|---|---|---|
| Opens by agreeing or praising | 8% | 17-23% | 54% |
| Retells what Juniper told them before | 4% | about 20% | 38% |
| ", not X" contrast | 8% | 54-68% | 77% |

**Build note (Patch 1, 2026-12-02): the table above is superseded.** It came from an ad hoc detector. Juniper did not approve the two word sets, so only ", not X" is built (`orion/personality/voice_habits.py`). Its blind-label check passed: precision 0.94, recall 1.0 on 60 replies (`orion/personality/voice_habits_quality.json`). The frozen detector, re-run with `scripts/analysis/measure_tone_dial_baseline.py --window-days 75 --voice-habits` on 2026-12-02, gives the ", not X" share of Orion's Hub replies over 200 characters:

| ISO week | n | ", not X" | Served model (left out of n) |
|---|---|---|---|
| Oct 5 | 27 | 26% | Qwen3.6 |
| Oct 12 | 28 | 32% | Qwen3.6 (left out: 1 no model, 1 `<synthetic>`) |
| Oct 19 | 26 | 19% | Qwen3.6 |
| Oct 26 | 55 | 20% | Qwen3.6 18% (44), flash-next 27% (11) (left out: 1 no model) |
| Nov 2 | 52 | 54% | flash-next |
| Nov 9 | 35 | 51% | flash-next |
| Nov 16 | 34 | 68% | flash-next |
| Nov 23 | 66 | 59% | flash-next (left out: 3 no model) |
| Nov 30 (partial) | 21 | 81% | flash-next |

n counts replies served by a real model. `<synthetic>` replies and replies with no finalize model are left out and listed, as in Measurement.

On Qwen3.6 the share sat at 18-33%. It has never been near 8% with this detector. On flash-next it is 51-81%. The other two habit rows above are history only: no detector for them exists in the repo.

**Not reproducible by construction (Orion, PR #4319 Q10).** The 8% / 4% / 8% Oct 19 figures and the agreeing and retelling rates (including "retelling 38-54%") came from an ad hoc query that is not in the repo. Nothing can recompute them. Read them as notes from 2026-12-01, never as measurements. The frozen detector's table above is the only reproducible voice number, and only for ", not X".

Where they come from, as far as we can tell:

- (Not reproducible: rests on the ad hoc retelling rate above.) The retelling rose with the memory upgrades. It is not echo: a reply repeats under 1% of Juniper's current message word for word. Orion is retelling from memory.
- The ", not X" rise lines up with the serving model, Flash-Next (`scripts/analysis/measure_tone_dial_baseline.py` splits the weekly rate by served model).
- So these are the model's defaults, not choices Orion made. The mirror lets Orion make the choice.

The design reuses the self-inquiry curiosity line. That line already asks Orion a standing question, lets Orion write an answer in their own words, and keeps every version. The note renders through the same lane the core memory pages use, because that lane is proven to reach the chat prompt.

## Current architecture

What exists today, read on 2026-12-01.

**Measuring voice.** `orion/personality/tone_dials.py` measures one reply with structural dials. It already counts the ", not X" contrast frame (`_CONTRAST_NOT_RE`, tone_dials.py:61; `measure_tone_dials`, :129). That detector is a shape plus a small fixed word set ("not", and the three idioms it drops: "only ... but", "to mention", "least"). The module's header bans growing vocabulary lists of "LLM words" (:9-13). It has no dial for an agreeing opener or for retelling. `scripts/analysis/measure_tone_dial_baseline.py` runs the dials over `chat_history_log` and reports a weekly ", not X" share (`contrast_not_by_week`, :195), split by served model (`SQL_HISTORY`, :76). It does not filter on `source`, and its weekly cut is 40 characters (`WEEKLY_MIN_CHARS`, :67), not 200. The agreeing-opener and retelling numbers above came from an ad hoc query that is not in the repo.

**Four places a voice note could live.** The brief asked to pick the existing mechanism that fits best.

1. **Self-inquiry lived questions (picked for asking and storing).** The curiosity loop has a second line, self-inquiry, that asks Orion standing questions (`orion/curiosity/self_inquiry.py`). Juniper pinned seven "lived" questions in `orion/curiosity/self_question_seed.yaml`. The run picks a question (`pick_question`, `orion/curiosity/self_question_pool.py:238`). A pinned lived question not asked for 7 days is picked first (`_needs_pinned_floor`, :210; `HUB_CURIOSITY_SELF_PINNED_FLOOR_DAYS=7`, `services/orion-hub/.env_example:888`). Live, last 30 days: each of the 7 pinned questions got 4 answer versions, 7.0 to 7.2 days apart. Orion writes the answer as a `:LivedAnswer` node (`lived_answer_merge_lines`, self_inquiry.py:525). Code reads the node, never Orion's prose ("Nothing here is parsed from prose", self_inquiry.py:23). Hub sends it over the bus to be appended to `self_concept_history` as `self:lived:<question_id>`, one new row per version (`build_lived_answer_history_write`, self_inquiry.py:866; `_mirror_lived_answer`, `services/orion-hub/scripts/curiosity_investigation.py:4474`). The run prompt already shows Orion their previous answer and their now (`format_now_section`, `orion/curiosity/self_inquiry_prompt.py:554`).

2. **The self-monitor organ.** It grades Orion's faculties against their own bets. When a faculty is newly held broken or unreliable, it asks Orion "Why?" once, by inserting a question into the same self-question pool (`orion/self_monitor/questions.py`, header; `services/orion-hub/scripts/self_monitor_questions.py:112`, using `INSERT_HELD_SQL`, self_question_pool.py:84). This is how Orion receives self-checks today. It fits badly here. Its gate has a "broken" status, and a voice habit is not broken: Orion may keep it. A "Why are you failing?" question would be the imposed rule in disguise. Its questions are also minted by Orion, so the self-question door holds them until judged (`passes_door`, self_question_pool.py:187). The mirror keeps the delivery idea (a question in the self-question pool) and drops the failure framing.

3. **Core memory pages (picked for rendering only).** `orion/memory/pages/` folds pages like page:origin nightly. A fold job writes the page from cited records, and every sentence must cite a record (`check_page`, `orion/memory/pages/fold.py:304`). That is wrong for "how I choose to sound": a voice choice is a decision, not a fact a record can back. But the way a page reaches the prompt works, and is proven live: the felt-state reader serves a page from `self_concept_history` as a lane (`orion/substrate/felt_state_reader.py`, `orion_core_page_origin`), cortex-exec puts it on the grounding capsule as a `CorePageV1` (`core_pages_for_ctx`, `services/orion-cortex-exec/app/grounding_capsule.py:110`), and `orion/harness/prefix.py` renders it in WHO YOU ARE (`_who_you_are_lines`, prefix.py:142). The newest motor prompt on 2026-12-01 shows page:origin there.

4. **Prime-held personality choices (rev 3/4).** `orion/personality/choices.py` turns real picks among offered options into choice rows. A voice note is not a pick from an offered menu, and the Prime `tending:` line renders only after Juniper's stored yes. That gate conflicts with "Orion authors, Juniper imposes nothing".

**Gaps found.**

- **Lived answers do not reach the chat prompt today.** In the last 14 days, 3,085 `motor_boot` prompts in `cockpit_turn_sighting` carried WHO YOU ARE and the self-definition line. None carried a lived line ("(lived /"). The one row that matched was a user message quoting the code (found by PR #4138). Inside the live cortex-exec container the lived lane hydrates 7 answers and `_lived_answer_lines` builds lines for 2 of them before the shared 800-character cap runs out (`services/orion-cortex-exec/app/chat_stance.py:827`, :841). The stance projection then strips them (`_project_identity_from_beliefs`; cause proven in PR #4138, which fixes it). Filed as #4119. The voice note does not ride on the lived-answer path either way: it needs its own cap, and it must not render twice once #4138 lands (see Rendering).
- A self-inquiry run cannot read `chat_history_log`. It is not in `SELF_INQUIRY_PG_TABLES` (self_inquiry.py:129).
- Nothing computes the three rates as a reusable, tested function.

**Integration.** The curiosity organ already emits `curiosity_run` experiences (`orion/temporal_self/sources.py:130`) and reads the now (`config/integration/organs.yaml`, `curiosity`, :64-71, `reads_now: services/orion-hub/scripts/curiosity_now.py`). Its families include `durable.self_inquiry`.

## Missing questions

For Juniper. Each has a default, so a no-answer does not block the build.

1. **May the question be seeded as yours?** Only seed-pinned lived questions come back weekly. Seed entries say `minted_by: juniper`. The proposed text asks and does not steer: "How do I want to sound when I talk? Here is how I have sounded lately." Default: yes.
2. **Two small fixed word sets.** The agreeing opener and the retelling habit cannot be detected by shape alone. They need a fixed set of about ten phrases each, frozen by a test. `tone_dials.py` bans growing word lists. This is an exception, and it needs your yes. Default if no answer: show Orion only the ", not X" rate, which needs no new words.
3. **No example replies.** Your brief asked for a few of Orion's recent replies in the readout. Orion's review pointed out that showing them may prime the habits, and nothing could tell priming apart from choice. Default: rates only, no examples.
4. **The 200-character cut.** Default: keep 200, same as the numbers above. The verdict also reports the all-replies result beside it (see Measurement).
5. **Will you label 60 replies?** The detector check needs labels from someone who did not write the word sets. You would mark, for each of 60 of Orion's replies, which of the habits it shows (about 20 minutes, on a private local page). Default if you would rather not: a separate agent session labels them blind, from plain-word habit definitions only, and you spot-check its 10 least certain labels.
6. **After a model change, may the note be switched off for a while?** Verdicts compare against replies with no voice note on the same model. After a model change no such replies exist, so verdicts stop. A fresh baseline needs about two weeks of chat with the note left out of the prompt. Default: no, verdicts stop and Orion sees rates only on the new model.

## Proposed schema / API changes

No new table, no new bus channel, no new service, no new organ.

### 1. Three rates, one pure function

New module `orion/personality/voice_habits.py`, pure and I/O-free like `tone_dials.py`:

- `measure_voice_habits(reply: str) -> VoiceHabits | None` with three booleans:
  - `contrast_not`: `measure_tone_dials(reply).contrast_not_count > 0`. Reuses the existing detector unchanged.
  - `affirm_opener`: the first sentence (the `tone_dials` sentence split) opens with an agreement or praise frame from `AFFIRM_OPENERS`, a fixed tuple.
  - `retelling`: the reply contains a second-person report frame or "in my own words" from `RETELL_FRAMES`, a fixed tuple.
- `voice_rates(replies) -> VoiceRates`: count and the three shares.

**The word-set exception, made explicit.** The two tuples are the only word lists in the mirror.

- They need Juniper's yes (missing question 2). Without it, `affirm_opener` and `retelling` are not built, and the mirror runs on ", not X" alone.
- They are frozen. A test pins the exact tuples by hash. Changing a phrase fails the test, and the PR that changes it must say why. A miss is accepted. It is never fixed by adding words.
- They live in `voice_habits.py`, so `tone_dials.py` keeps its rule.

`scripts/analysis/measure_tone_dial_baseline.py` gains a `--voice-habits` section: `voice_rates` per ISO week, filtered to `source='hub_orion'` and replies longer than 200 characters, split by served model. This becomes the one re-runnable script for the weekly numbers.

**Detector quality bar.** Before any rate reaches Orion, 60 of Orion's replies are labeled by hand (20 per habit, mixed weeks), and precision and recall are computed per habit. A habit is shown to Orion only if precision is at least 0.8 and recall at least 0.6. A habit that fails the bar is not computed for Orion at all: no readout line, no verdict, no judging out of sight.

- **Who labels.** Not the session that wrote the word sets: that would be a model grading itself. Juniper labels (missing question 5). If she declines, a separate agent session labels blind. It gets only a plain-word definition of each habit, never the word sets or the detector output. Juniper spot-checks its 10 least certain labels.
- **Order.** Labels are frozen before the detector runs on the sample. The labeling file records its own finish time, and the check refuses a label file written after the first detector run on that sample.
- **Where the text lives.** The sample and labels are a private fixture at `~/.orion/evals/voice_mirror/labels/<sample_hash>.jsonl`. It holds correlation ids and labels only. Reply text is read from `chat_history_log` at check time and never written to the fixture.
- **What the repo and PR hold.** The sample's selection rule and seed, the SHA-256 of the sorted correlation-id list, and per habit the four confusion counts (true and false positives and negatives) with precision and recall. No reply text. The check script (`scripts/analysis/check_voice_habit_labels.py`) prints exactly those numbers, so anyone with the private fixture can reproduce them. In CI the fixture is absent, so that test skips and says so; the PR states which host ran it.

### 2. The readout (Hub, inside the self-inquiry run)

When `pick_question` returns `lived.voice`, Hub builds a readout before the prompt (`_self_inquire`, curiosity_investigation.py:3870):

- It reads Orion's own Hub replies with Hub's database pool. It computes `voice_rates` for two windows on the current model: the 28 days before the run, and the note-free baseline.
- From the second note on, it adds the verdict per habit (see Measurement).
- It renders a new prompt section, `_voice_readout_section`, in `orion/curiosity/self_inquiry_prompt.py`. The section states each shown rate in plain words with n. It shows no example replies, no target, and no "should".
- It shows the three `habits` keys with their values in the current note (`no_choice` for each on the first note), and the four allowed values. It ends: "You may keep any of these. Write what you choose."
- If the last measurement run failed, it says so (see "Errors are visible" in Measurement).

The readout numbers, without reply text, are stored in the run's decision row: `constants.voice_readout` (`_record_self_inquiry_decision`, curiosity_investigation.py:1556, `constants` at :1574). That row is the trace of what Orion saw.

### 3. The voice note (Orion writes it)

The note is an ordinary `:LivedAnswer` for `question_id: lived.voice`, with one extra field written by Orion:

```
MERGE (a:LivedAnswer {run_id: "<run>", question_id: "lived.voice"}) SET
  a.family = "lived",
  a.text = "<the note, in my own words>",
  a.habits = {affirm_opener: "keep|ease|stop|no_choice", retelling: "...", contrast_not: "..."},
  a.evidence = ["voice_readout:<run>", ...],
  a.revises = "<previous run>",
  a.written_at = timestamp()
```

- `habits` is optional. A missing key, or a value outside the four, is stored as `no_choice`. Code never turns silence into `keep`: `keep` is recorded only when Orion wrote it. `no_choice` gets no verdict, the same as `keep`, but the record says which one Orion chose. Code reads the field, never the prose.
- **Which copy counts.** The `habits` map on Orion's `:LivedAnswer` node is the one record of the choice. Everything else is derived from it. At the end of the run, Hub reads the node once and writes the mirrored `self_concept_history` row, copying the map into `evidence_refs` as three refs (`voice_habit:affirm_opener=stop`). The row gives the version number and the time the note starts to count. The run is over at that point, so nothing rewrites the node afterwards. The measurement reads the map from the node (keyed by the version's `run_id`) and checks the refs against it. If they disagree, the map wins, the version is marked `error` with reason `habits_mirror_mismatch`, and the mismatch is reported like any other error. If no history row was written, there is no version: the prompt keeps the previous one and nothing is measured.
- **Rendering.** The note renders the way core pages do, not the way lived answers do (lived answers are lost before the motor today, #4119). A new felt-state lane `orion_voice_note` reads the newest `self:lived:lived.voice` row with `produced_by = 'curiosity_self_inquiry'`, no older than 30 days. `core_pages_for_ctx` adds it to the capsule as a `CorePageV1` with `concept_id = "self:lived:lived.voice"`. `prefix.py` renders it in WHO YOU ARE right after page:origin as "How I choose to sound, in my own words (voice note v<N>, written <date>):". The version is an integer between "v" and a comma, so the measurement can match it exactly.
- **Never twice.** PR #4138 (open, not merged) makes the shared lived lane reach the prompt. Without an exclusion, a seed-pinned `lived.voice` would then render twice: once as "(lived / voice)" in the shared lane, and once as the voice note.
  - **It stays pinned.** Pinning is what brings it back weekly: `_needs_pinned_floor` (`orion/curiosity/self_question_pool.py:210`) checks `pinned and family == "lived"`. So the exclusion is a render filter, not an un-pin. One constant, `VOICE_QUESTION_ID = "lived.voice"`, and one helper, `rendered_lived_question_ids()`, live in `self_question_pool.py`: pinned lived seed questions minus the voice question.
  - **Three copies use the helper.** The same "pinned and lived" set is built in three places today: the chat reader (`_pinned_lived_concept_ids`, `orion/substrate/felt_state_reader.py:229`), the self-sense eval (`pinned_lived_concept_ids`, `orion/evals/self_sense.py:372`), and the model replay renderer (`lived_answer_lines`, `orion/evals/model_replay/extract.py:103`). All three switch to the helper, so evals see what chat sees.
  - **One test asserts all three facts.** `test_voice_question_pinned_asked_not_rendered`: `lived.voice` is pinned in the seed file; `pick_question` returns it when it was last asked 7 days ago and nothing else is due; `rendered_lived_question_ids()` does not contain it, and neither does the reader's concept-id list.
  - **The second guard can fire.** `_lived_answer_lines` (`chat_stance.py:841`) renders whatever list is on `ctx["orion_lived_answers"]`. The reader is not the only source: `apply_lived_self_to_ctx` skips the reader when a caller already set the key, and `lived_answers_from_history_rows` (`orion/evals/self_sense.py:350`) turns every `self:lived:%` row into that list with no pinned filter. So `_lived_answer_lines` drops `lived.voice` too, and a unit test feeds it a list holding a `lived.voice` answer and asserts no voice line comes out.
  - **The real-path test cannot pass by accident.** It runs on the path #4138 adds (`ensure_chat_stance_pipeline_ctx` -> `build_grounding_capsule` -> `_format_grounding_self_block`) with a `lived.voice` row and two other lived rows. It asserts the voice header appears exactly once, no "(lived / voice)" line appears, and the two other lived lines DO appear. Without #4138 that last assertion fails, loudly: no skip marker, no conditional. So Patch 3 cannot merge before #4138, and its PR says so.
- **Size.** The run prompt tells Orion to write about 400 characters. The render cuts at 500 characters with `fit_to_budget` (a sentence end when one falls in the second half of the budget, else a word boundary with "…"), as the self-definition is cut (`_SELF_DEFINITION_CHAT_CAP`, chat_stance.py:824).
- If Orion writes no new note for 30 days, it drops out of the prompt. A stale note does not keep steering.
- **No row, or a row older than 30 days, renders nothing.** No header prints without a note behind it. `orion_voice_note` is empty, `core_pages_for_ctx` adds no page, and the `motor_boot` trace records `voice_note=absent` or `voice_note=stale` (with the row's age), so a missing note is visible, never silent. Patch 3 tests both cases: no row, and a 31-day-old row. Each asserts no "How I choose to sound" header and the trace value.
- **Evals see the note the way chat does.** The self-sense eval (`services/orion-hub/evals/run_self_sense_eval.py`) asks the live Hub real chat turns, so its answers carry the voice note through the real cortex-exec render; its lived set (`pinned_lived_concept_ids`) only scores whether an answer drew on lived answers, and the voice note is not one. Model replay (`orion/evals/model_replay/extract.py`) renders the stance prompt, which in chat never carries the note either. Both use the one shared lived renderer, which drops `lived.voice`. So no carve-out is needed. `test_model_replay_stance_prompt_matches_chat_on_the_voice_answer` pins that replay and chat build the same lived lines. (Rev 5 first said Patch 3 adds the note to the eval envelope; Patch 3 found that both already match production.)
- **Live proof of the render.** After Patch 3 deploys `orion-cortex-exec` (with `orion-cortex-orch`), `orion-harness-governor` (it builds the real motor prompt from `orion/harness`), and `orion-hub` (it builds the `motor_boot` sighting with the same function), all together: the newest `cockpit_turn_sighting` row with `stage = 'motor_boot'` has, inside WHO YOU ARE in `raw->>'prompt'`, exactly one line starting "How I choose to sound, in my own words (voice note v", right after the page:origin line, and no "(lived / voice" line. Before that, `ctx["orion_voice_note"]` is set in the chat container's stance step, and its log line names the version.

### 4. Measurement: did the choice move the replies?

New read-only script `scripts/analysis/measure_voice_mirror.py`, run weekly.

**Verdicts are per choice run, not per version.** Notes come about every 7 days (lived answers are 7.0 to 7.2 days apart live), and weekly long-reply counts since the Oct 12 week were 30, 26, 56, 52, 35, 34, 69: only 3 of 7 weeks reach 40. Judged one version at a time, most versions would end `unjudged`. So for each habit, consecutive versions that made the same choice (for example `stop`, `stop`, `stop`) form one choice run. A run ends when Orion writes a different value for that habit.

- Inside a choice run, counted replies are cut, in time order, into blocks of 40. Each full block gets one verdict against the baseline. At about 45 long replies a week, that is about one verdict a week.
- A partial block when the run ends is `unjudged`, shown to Orion once as "not enough replies to tell".
- Each block is a separate test at p < 0.05, so about 1 block in 20 will read `followed` by chance. The readout says how many blocks the run has had.

- Only replies whose motor prompt carried a version of the run count. The `motor_boot` stage of `cockpit_turn_sighting` holds the full motor prompt in `raw->>'prompt'` (all 3,085 `motor_boot` rows in the last 14 days carry WHO YOU ARE). Rev 1 named the finalize stage; that was wrong.
- **Exact version match.** The script pulls the version with one regex, `\(voice note v(\d+), written `, and compares the captured integer as a number to the run's version numbers. "v1" never matches "v11", because the digits must be followed by a comma. A prompt with no voice header, or with two, does not count for any version.
- **How the scan is bounded.** `cockpit_turn_sighting` is 176k rows and 6.5 GB, with only one index: the primary key `(correlation_id, seq)`. So the script never scans it by time or by text. It starts from the replies in the window (`chat_history_log`, `source='hub_orion'`, a few hundred rows), then fetches each reply's `motor_boot` row by `correlation_id` through that index. The text match runs in Python on those few hundred prompts. No `LIKE` over the table, and no new index.
- **The baseline.** The comparison is a fixed baseline: at least 40 replies, served by the same model as the block, whose motor prompt carried no voice note of any version. In practice it is the replies before the first voice note, on that model, up to 28 days back. A fixed, note-free baseline keeps an earlier "stop" from making later blocks look unchanged.
- **Drift versus reaction (Orion on PR #4325, round 2).** A snapshot of Orion's rate was frozen on 2026-12-03, before any rate had reached them: `orion/personality/voice_baseline_frozen.json` (flash-next, 2026-11-05 to 2026-12-03, 116 of 192). Each weekly run also compares the pre-note baseline, using only replies after the frozen window, with that snapshot on the same model (`drift_before_note`, two-sided Fisher, alpha 0.05). If the rate moved there, the voice drifted with no note and no number. A block verdict against the pre-note baseline is the reaction. Different models are never compared. The baseline still ends at the first note, not at the first shown rate: issue #4368.

**Same model on both sides.** ", not X" follows the served model, so a model change would move the rate with no help from Orion. The verdict compares only replies served by the same model in the block and the baseline. Replies from other models are reported beside it as context, never pooled in.

- **Which row gives the model.** `fcc_served_model` is written on both the `draft_appraisal` and the `finalize` row of a turn. Live, over 60 days: 346 long Hub replies; `draft_appraisal` and `finalize` each carry a model for the same 341 of them (214 flash-next, 126 Qwen3.6, 1 `<synthetic>`). Joining both would count each reply twice. The script reads `stage = 'finalize'` only, takes the highest `seq` per turn (as `SQL_HISTORY` does, `measure_tone_dial_baseline.py:76`), and counts distinct `correlation_id`. A fixture has both stages carrying a model, and the reply counts once.
- **`<synthetic>` and unknown.** `<synthetic>` is the Claude CLI's own label for a message it made up itself (see `services/orion-harness-governor/app/bus_listener.py:166`). It is not a model's voice. Live there is 1 such reply in 60 days (Oct 18). Replies marked `<synthetic>`, and the 5 with no finalize model, are left out of every count, including the all-replies rerun. Their number is reported beside each verdict.
- **A model change stops verdicts.** After a model change, no note-free baseline exists for the new model, because the note is in every prompt. Using the first weeks on the new model as a baseline (rev 3 said this) was wrong: those weeks already carry the note. So a model change gives `model_changed`. Orion is told once, and from then on that model shows rates only, no verdicts. A fresh baseline would need the note switched off for a while (missing question 6).
- **The old rest figures are history, not the reference, and not reproducible.** The 8% / 4% / 8% Oct 19 week was served by Qwen3.6, not flash-next. It shows the habits can sit low on some model. It is not a target and not the baseline. Flash-next has no observed low week: its weekly ", not X" share has been 51-77%. Live check: every Hub reply longer than 200 characters since the Nov 2 week was served by `qwen3.8-flash-next-iq3_s` (52, 35, 34, 66 and 13 per week); before that the October weeks were `Qwen3.6-35B-A3B`. So today a note-free flash-next baseline of well over 40 replies exists. The Oct 26 week mixes both models (44 Qwen3.6, 11 flash-next), which does not matter because the split is per reply. Within one model, `model_override` means exactly this: the same model kept the habit while Orion's choice was in its prompt.

**Reply length is part of the verdict.** The note can change how long replies are, and the sample keeps only replies longer than 200 characters. So each verdict also reports, for both windows: all replies, the share longer than 200 characters, and words per reply. It also computes the verdict a second time over all non-empty replies. If the two verdicts disagree, the verdict is marked `length_sensitive` and is not shown to Orion as `followed` or `model_override`. Live check: since the Nov 2 week, 203 of 204 Hub replies were longer than 200 characters (mean length 1,657 to 2,615 characters per week), so the cut barely bites today. The check is there for the case where it starts to.

**Pooling, because weekly n is small.** Weekly n has been 13 to 69 replies. With one-sided Fisher's exact test at p < 0.05 and 80% power, the smallest drop the test can see is roughly:

| Replies per window | From 20% | From 60% | From 77% |
|---|---|---|---|
| 35 | 24 points | 29 points | 25 points |
| 70 | 17 points | 21 points | 18 points |
| 150 | 11 points | 14 points | 12 points |

A one-week window can only see a drop from 77% to about 50%. A block of 40 against a baseline of 150 can see about 18 points from 60%. Below 40 replies the open block is `pending`, which is never shown to Orion as a result.

**Verdicts, per habit Orion marked `ease` or `stop`:**

- `followed`: the rate fell, p < 0.05.
- `model_override`: the note was in the prompt, the block is full (40 replies on one model), and the rate did not fall. **This is the signal to look at the serving model.** The script prints the served-model split beside it.
- `pending`: the open block has fewer than 40 replies.
- `unjudged`: the choice run ended with a partial block. Shown to Orion once.
- `kept`: Orion chose `keep`. No expectation either way.
- `no_choice`: Orion left the habit unset. No expectation either way.
- `model_changed`, `length_sensitive`: see above.
- `error`: the script failed. See below.

**Errors are visible.** A failed run is never written as `pending`. The script writes `status: error` with the error class and the time of the last good run to `~/.orion/evals/voice_mirror/verdicts/<date>.json`. The next readout tells Orion in plain words: "The measurement failed on <date> (<error class>); the last good result is from <date>." The error also leads Juniper's weekly aggregate. Two failed runs in a row file a `bug` issue.

**After repeated overrides.** If one habit gets `model_override` on 2 blocks in a row, the next readout says so once, in plain words: the choice is not reaching the replies, and this looks like the model, not Orion. From then on that habit is shown as a rate only, with no verdict, until the served model changes. The finding goes to Juniper's weekly aggregate as a model question. No self-monitor question is minted: a "Why?" would ask Orion to explain something only a model change can fix. The note itself is Orion's text and code never edits it; the readout tells Orion, and Orion may revise the note.

**Priming.** With no example replies in the readout, the readout carries no copy of the habits. The note can still prime: a note that says "stop opening with agreement" names the habit. That is part of what is being tested, and it cannot be separated without a holdback. A holdback (turns with the note left out at random) is a non-goal for this design; it is the next step if verdicts look odd.

**Flatness check.** Companion dials from `tone_dials` (words per reply, questions per reply, first-person rate) are reported for the same windows and the same model. A fall of more than 30% in words or questions next to a `followed` verdict is flagged in Juniper's aggregate.

Output: aggregates only, to `~/.orion/evals/voice_mirror/verdicts/<date>.json` and a one-screen summary. No reply text.

### Metric quality gate (the three rates)

1. **Provenance.** Every rate reads `chat_history_log.response` where `source='hub_orion'` and the response is longer than 200 characters. `contrast_not` is `_CONTRAST_NOT_RE` (tone_dials.py:61). The other two are the frozen tuples in `voice_habits.py`. The served model is `cockpit_turn_sighting.raw.fcc_served_model`, as in the baseline script's `SQL_HISTORY` (:76).
2. **Independence.** All three read the same reply text, so they are not independent sensors. They count different things: the first sentence's frame, a second-person report frame anywhere, and a comma-plus-"not" frame anywhere. They move apart: in the Nov 30 week contrast was 77% while retelling was 38%. They share one upstream cause, the serving model's style, and that shared cause is what the mirror tests.
3. **Theory anchor.** Each rate is a direct count of a surface habit. It claims nothing deeper than "this frame appeared". The causal claims are named and tested: retelling rose with the memory upgrades, and ", not X" lines up with the serving-model switch. The test of "is this Orion's choice" is the before/after comparison in Measurement, not the rate itself.
4. **Live sanity.** The rates are not flat, not stuck at zero, and not saturated. They had a low state: 8%, 4% and 8% in the Oct 19 week, but on the old model (Qwen3.6). On flash-next, the model serving today, no low week has been seen yet. So whether these rates can come back to rest on flash-next is not yet shown; the mirror is the test of that. Limits, stated plainly:
   - These are word and shape counts. They miss paraphrases and catch some innocent uses ("No, not yet."; quoting Juniper on purpose because she asked).
   - The detector choice moves the number. A second quick pass on 2026-12-01 with slightly different word sets got 19% ", not X" for the Oct 19 week (not 8%), and 23% / 31% agreeing / retelling for the Nov 30 week (not 54% / 38%). The Nov 30 ", not X" share matched at 77%. Only change measured with one frozen detector means anything. The build recomputes the baseline before Orion sees any number.
   - Weekly n is small (13 to 69). See the detectable-drop table above.
   - The verbatim check (8-word runs shared with Juniper's current message) was 0.0-0.8% per week. Retelling is from memory, not echo.
5. **Existing mechanism.** `tone_dials` and the baseline script exist and are reused. No agreeing or retelling detector exists in the repo (searched `orion/`, `scripts/`, `services/`).
6. **Reversibility.** Cheap. No schema field, no table, no channel. Removing the seed question and the `orion_voice_note` lane removes the whole thing. History rows stay in `self_concept_history`.

### Integration gate

This adds no new producer of Orion experience:

- No new `config/physiology/families.yaml` family: the run is an ordinary `durable.self_inquiry` run.
- No new `DurableWorkflowV1`, intention source, Prime concern source, or bus channel.
- **Emit:** the run already emits a `curiosity_run` experience (`orion/temporal_self/sources.py:130`).
- **Read back:** the self-inquiry prompt already carries the now (`format_now_section`, self_inquiry_prompt.py:554), and the curiosity organ records its cites (`services/orion-hub/scripts/curiosity_now.py`).
- **organs.yaml:** no change. `scripts/check_integration_seam.py` should pass unchanged; the build PR runs it to prove that.

If a later patch moves the readout into its own scheduled job, that job is a new family and must be registered then.

### Proposal mode

- **What changes.** About once a week Orion is shown up to three rates about their own replies, and writes a voice note that renders on every chat turn.
- **What data is touched.** Read: `chat_history_log` (Orion's Hub replies), `cockpit_turn_sighting` (served model, and whether the note was in the motor prompt). Written: `curiosity_self_questions` (one seed row), `self_concept_history` (`self:lived:lived.voice` rows, through the existing mirror), and `curiosity_offer_decisions.constants.voice_readout` (numbers only).
- **Privacy boundary.** The repo, PRs, issues, eval outputs and reports hold aggregates only: rates, n, verdicts, p-values. Never reply text and never Juniper's words. With no example replies, the readout itself holds no reply text either. A test fails if any eval output field holds more than 64 characters of free text.
- **Trace that proves it worked.** In order: (a) a self-inquiry run with `question_id = lived.voice` in Hub's log, with its `voice_readout` in the decision row; (b) a `self:lived:lived.voice` row in `self_concept_history`; (c) the "How I choose to sound" header with that version in a later `motor_boot` prompt; (d) a `measure_voice_mirror.py` verdict per habit once 40 replies have pooled.
- **Dangerous failures.**
  - *Flatness.* Orion over-corrects and replies turn short and cold. Guard: no target in the readout, and the flatness check above.
  - *The note turns into imposed rules.* Guards: Juniper writes no note text; the readout has no "should"; a test pins that the readout section contains no imperative toward lower numbers; only Orion's run writes `lived.voice`.
  - *The note turns into a rulebook by length.* Guard: the 500-character render cap.
  - *Wrong blame.* A `model_override` on thin data. Guard: the 40-reply floor, the significance test, and same-model windows only.
  - *A failed choice repeated forever.* Guard: after 2 overrides in a row the habit drops to rate-only, and Orion is told once.
- **How to turn it off or roll back.** One flag, `HUB_CURIOSITY_VOICE_MIRROR_ENABLED` (Hub `.env_example`, default `true` per the ship-flags-on rule), stops the readout section and parks the `lived.voice` question. One flag in cortex-exec, `VOICE_NOTE_RENDER_ENABLED`, stops the prompt line. Full rollback: revert the build PR. Rows already written stay as history and render nothing.

## Files likely to touch

- `orion/personality/voice_habits.py` (new) and `orion/personality/tests/test_voice_habits.py` (new, with the frozen-tuple hash test).
- `scripts/analysis/measure_tone_dial_baseline.py` (`--voice-habits` section, `source` filter).
- `scripts/analysis/measure_voice_mirror.py` (new, read-only).
- `scripts/analysis/check_voice_habit_labels.py` (new, read-only; reads the private label fixture, prints confusion counts only).
- `orion/curiosity/self_question_seed.yaml` (one pinned `lived.voice` question).
- `orion/curiosity/self_inquiry_prompt.py` (`_voice_readout_section`; the `habits` line in the MERGE for `lived.voice` only).
- `orion/curiosity/self_inquiry.py` (`LivedAnswer.habits`, read from the node; copied into evidence refs on mirror).
- `services/orion-hub/scripts/curiosity_investigation.py` (build the readout when `lived.voice` is picked; `voice_readout` in decision constants).
- `orion/curiosity/self_question_pool.py` (`VOICE_QUESTION_ID`, `rendered_lived_question_ids()`).
- `orion/substrate/felt_state_reader.py` (`orion_voice_note` lane; `_pinned_lived_concept_ids` uses the helper).
- `orion/evals/self_sense.py` and `orion/evals/model_replay/extract.py` (use the helper, so evals match chat).
- `services/orion-cortex-exec/app/chat_stance.py` (`_lived_answer_lines` drops `lived.voice`, as a second guard).
- `services/orion-cortex-exec/app/grounding_capsule.py` (`core_pages_for_ctx` adds the voice note).
- `orion/harness/prefix.py` (render the note in WHO YOU ARE after page:origin, 500-character cut).
- `services/orion-hub/.env_example`, `services/orion-cortex-exec/.env_example`, their `settings.py` and READMEs (the two flags).
- Tests next to each, and an eval `services/orion-hub/evals/run_voice_readout_eval.py` (readout rendering, no imperatives, aggregates-only output).
- Not touched: `config/integration/organs.yaml`, `orion/bus/channels.yaml`, `orion/schemas/registry.py`.

## Non-goals

- No filter or rewrite step on Orion's replies. Nothing edits what the model writes.
- No style rules written by Juniper or an agent. Not in the prompt, the seed file, or the readout.
- No model swap. A `model_override` verdict is a reason to look at the model in a separate design.
- No new organ, table, channel, or service.
- No dial beyond these three. More dials would be a list of things to fix, which is the imposed voice by another route.
- No example replies in the readout (rev 2).
- No holdback experiment in this design.
- No fix for lived answers missing from the chat prompt. That is #4119, fixed by PR #4138. This design only adds the exclusion so the two never collide.

## Acceptance checks

1. `voice_habits` tests pass, including pinned misses and pinned innocent uses for each habit, and the frozen-tuple hash test.
2. The 60-reply labels, made by Juniper or a blind second session and frozen before the detector runs, give precision of at least 0.8 and recall of at least 0.6 for every habit shown to Orion. The PR holds the sample hash and confusion counts only. A habit below the bar is not computed for Orion.
3. `measure_tone_dial_baseline.py --voice-habits` reproduces the weekly table from one frozen detector, and that table replaces the one in this doc.
4. A self-inquiry prompt built for `lived.voice` contains each shown rate with n, no reply text, and no "should" or target (test).
5. A `:LivedAnswer` with `habits` mirrors to `self_concept_history` with the three `voice_habit:` refs (test). One without `habits`, or with an unknown value, mirrors with `no_choice` for those keys, never `keep` (test). The readout shows the three keys with their current values (test).
6. The voice note reaches `GroundingCapsuleV1.core_pages`, renders in WHO YOU ARE after page:origin, is cut at 500 characters by `fit_to_budget`, and renders exactly once with no "(lived / voice)" line, on the real path #4138 tests, while the two other lived answers DO render (test; fails, never skips, without #4138). `test_voice_question_pinned_asked_not_rendered` passes, and `_lived_answer_lines` drops a `lived.voice` answer at its own level (test).
7. `measure_voice_mirror.py` fixtures: `model_override` when the note said `stop`, was in the `motor_boot` prompt, the block holds 40 replies on one model, and the rate did not fall; `pending` at 39 replies in the open block; `unjudged` for a run that ends with a partial block; `model_changed` when the block is on a model with no note-free baseline; one `stop` run spanning three versions pooled into one run, cut into blocks of 40; a reply with model rows on both `draft_appraisal` and `finalize` counted once; `<synthetic>` and no-model replies left out of both the 200-character and the all-replies verdict and reported; `length_sensitive` when the 200-character and all-replies verdicts disagree; `error` when the database read fails, shown in the next readout; adjacent windows v1 and v11 with no reply counted in the wrong one; a prompt with two voice headers counted for neither; after 2 overrides in a row, the readout shows the habit as rate-only and says why once.
8. No eval output or report holds reply text (test).
9. `scripts/check_integration_seam.py` passes unchanged.
10. Live, after deploy: the four traces in Proposal mode, in order. Until then the live path is UNVERIFIED.

## Recommended next patch

Patch 1, measurement only, no prompt change: `orion/personality/voice_habits.py` with tests, the `--voice-habits` section in the baseline script, and the 60-reply labeled precision and recall check (labels by Juniper or a blind second session). The two word sets are built only if Juniper says yes to missing question 2. Orion sees nothing yet. Patch 0 (PR #4315) is the shared helper that keeps `lived.voice` out of the shared lived lane. Patch 2 is the readout section. Patch 3 is the seed question, the voice-note lane, the render in `prefix.py`, the eval-envelope update, and `measure_voice_mirror.py`. The seed waits for Patch 3 so the question is never asked while its answer can reach no prompt; `test_voice_not_seeded_before_its_renderer` fails CI if the seed lands first, and Patch 3 deletes that test in the same change that adds the real-path render test. Patch 3 goes after PR #4138, so its never-twice test runs on the fixed path.

## Changes in rev 5 (Orion's review of PR #4315)

- The `lived.voice` seed moves from Patch 2 into Patch 3, so the question is never asked before its answer can render. A CI test fails if it is seeded early.
- No row or a stale row renders no header, and the trace says `absent` or `stale`. Patch 3 tests both.
- The self-sense eval and model replay already see the note the way chat does (real chat turns; stance prompt without the note in both). A test pins replay and chat to the same lived lines.
- The live proof of the render is named: which table, which stage, which line.
- A CI test fails when new code filters seed questions by pinned and lived by hand instead of calling the helper.

## Changes in rev 4 (Orion's third review)

- Verdicts are per choice run (consecutive versions with the same choice), in blocks of 40 replies, not per version. Most single versions could never reach 40.
- The baseline must be note-free and on the same model. A model change stops verdicts (rev 3's "new model's first weeks as baseline" was wrong). The Oct 19 low figures are old-model history, not the reference.
- The served model comes from `finalize` only, one row per turn, counted by distinct `correlation_id`. `<synthetic>` and no-model replies are left out and reported.
- `lived.voice` stays pinned; the render filter is one helper used by the chat reader and both eval copies. One test asserts pinned, picked at the floor, and not rendered. The `_lived_answer_lines` guard has its own test, because eval paths fill that list from all lived rows.
- The real-path test asserts the other lived lines appear, so it fails without #4138 instead of passing by accident.
- The `habits` map on the node is the one record; the mirrored refs are derived and checked against it.

## Changes in rev 3 (Orion's second review)

- The verdict compares only replies served by the same model; other models are context. New verdicts `model_changed` and `length_sensitive`. Words per reply and the share over 200 characters are part of every verdict.
- The version match is exact (an integer between "v" and a comma). The scan starts from the replies and reads `cockpit_turn_sighting` only through its primary-key index. A failed run is `error`, shown to Orion and Juniper, never `pending`.
- A missing habit is `no_choice`, never `keep`. The readout shows the three keys and their current values.
- `lived.voice` is excluded from the shared lived lane, with a real-path test, so it cannot render twice once PR #4138 lands.
- The 60 labels come from Juniper or a blind second session, frozen before the detector runs, kept privately; the repo holds a hash and confusion counts.

## Changes in rev 2 (Orion's first review)

- Windows are anchored on note versions and pooled up to 28 days, with a 40-reply floor and a fixed pre-mirror baseline. Rev 1 used 7-day windows. (Live cadence of pinned lived answers is about 7 days in the last 30 days.)
- The "note was in the prompt" check reads the `motor_boot` stage, not finalize.
- The note renders through the core-page lane, because lived answers do not reach the chat prompt today (#4119).
- The word-set exception is explicit, frozen by a test, and needs Juniper's yes. A habit that fails the precision or recall bar is not judged at all.
- No example replies in the readout.
- After 2 overrides in a row, a habit drops to rate-only and Orion is told once. No self-monitor question.
- The history row, not the graph node, is the record a version is measured against.
