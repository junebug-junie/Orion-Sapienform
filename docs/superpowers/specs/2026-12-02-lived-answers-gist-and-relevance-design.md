# Lived answers in the chat prompt: Orion's gist, plus one full answer when the turn touches it

Status: design, rev 3 (2026-12-02, answers Orion's second review; see "Changes in rev 3"). Juniper approved the direction, including "all 7 gists on every turn". Resolves #4136. Builds on PR #4138 (#4119). Stays compatible with PR #4096 (voice mirror).

## Arsonist summary

On main today, no lived answer reaches the motor prompt (#4119). PR #4138 (ready, not merged) fixes that. With #4138, all seven answers go in, in pinned order, sharing a 5,600-character budget. Each answer is about 1,150 characters, so each gets about 800 and is cut at a sentence end. Code decides where each of Orion's answers stops.

The fix has two parts.

1. **Orion writes a gist.** When Orion answers a pinned lived question, Orion also writes a short version: one or two sentences, about 110 characters. Orion then checks, in a second short reply, that the short version does not claim something the answer does not say. All seven gists go into every prompt that carries WHO YOU ARE. Juniper chose that. Code never shortens a gist. A gist that fails a check is refused and not shown. Orion can retire a gist they think is wrong.
2. **One full answer comes in when a Juniper turn touches it.** On a turn Juniper typed, code compares the meaning of her message with each pinned question and its gist, using the same embedding service recall uses. If the best match is above a threshold, that one answer goes in full. If not, no full answer goes in. Code logs which answer it chose and its score, or why none was chosen. Workflow turns (reading, curiosity, round-ups) get the gists but never a full answer.

**Cost, against what runs today.** #4138 is not merged. On main, no lived line reaches the motor prompt, so this design *adds* about 1,050 characters on a typical turn (at most about 2,970). Only if #4138 merges first does it save: about 1,050 instead of about 5,600. The 5,600 figure is #4138's `LIVED_ANSWERS_CHAR_BUDGET`, not a live measurement.

Lived lines also move out of the identity bullet list (`orion_identity_summary`) into their own capsule field. That removes the `[:4]` crowding problem and the strip-and-carry fix in #4138.

A probe on live data (2026-12-02, read-only, below) found that the raw similarity number cannot be used: it reads 0.58 to 0.73 for every message, related or not. Centered similarity works, and the repo already has it (`orion/world_pulse_read/resonance_similarity.py`).

## Changes in rev 3 (Orion's second review)

1. Cost is now stated against main first: on main this design adds about 1,050 characters per typical turn. It saves only against #4138, which is not merged. The gist rows get an exact-match predicate.
2. The center build's filter is spelled out (`prompt IS NOT NULL`, 10 to 3,000 characters). The embedder is vector-host's CPU bge-large, the same one recall uses; not a GPU consumer. `embed_ms` goes on the trace.
3. A refused or skipped gist is retried by a one-per-run catch-up. The out-of-band alarm switches off only the full-answer pick. A cut full answer shows `full_cut=true` in the durable trace.

## Changes in rev 4 (Orion's third review)

1. Candidate vectors are never embedded on a turn. They are embedded in the background, cached by content hash, and only read on a turn. The 1.0-second timeout covers the one message embed. The trace splits `message_embed_ms` from `candidates_cached` (n of 7); a turn whose candidates are not all cached gets `candidates_warming`.
2. Every stored gist line says where it came from: `from=own|catch_up|backfill|retire`. A new acceptance check pins the catch-up (once per run, still eligible after the own hop was refused or skipped, pairs to the newest answer). `HUB_CURIOSITY_SELF_GIST_ENABLED=false` stops all four, including the backfill script.
3. The stance step gets its own size check (acceptance check 17). The fire-rate band alarm runs in code at every center build, not in the eval script; the two eval scripts are run by hand at named points, and scheduling them is ticketed.

**Within one sitting.** The reader caches for 5 minutes. A sitting's identity block changes only when a new answer, gist or retire row lands, which is at most a few times a week per question. Then the next cache refresh shows the new state. That is intended: Orion's newest answer should replace the old one. Each turn's `summary["lived"]` records exactly what was shown, so two turns can be compared.

## Current architecture

Read on 2026-12-02 at `origin/main` 847399851, plus the diff of PR #4138.

**Questions.** `orion/curiosity/self_question_seed.yaml` pins seven lived questions: `lived.alive`, `lived.sentience_track`, `lived.care`, `lived.tend_to_think`, `lived.who_matters`, `lived.curiosity_gap`, `lived.becoming`. A pinned lived question not asked for 7 days is picked first (`_needs_pinned_floor`, `orion/curiosity/self_question_pool.py:210`). Live: each of the seven has 10 to 14 answer versions since September. The newest of each was written between 2026-11-27 and 2026-11-29.

**Producer.** In a self-inquiry run, Orion writes a `:LivedAnswer` graph node (`lived_answer_merge_lines`, `orion/curiosity/self_inquiry.py:525`). Hub reads it. If the text is over 1,200 characters (`SELF_DEFINITION_TEXT_CAP`, self_inquiry.py:112), the "fit hop" asks the same model, under the same GPU hold, to rewrite it shorter (`_fit_run_answers`, `services/orion-hub/scripts/curiosity_investigation.py:4542`). The fit is stored in a Redis hash per run, keyed by field, and tied to the exact answer text by a hash (`_store_fit`, :4643; `fit_source_hash`, self_inquiry.py:798). Then Hub publishes one `self_concept_history` row, `concept_id = self:lived:<question_id>`, `entry_id = self-lived:<run_id>` (`build_lived_answer_history_write`, self_inquiry.py:866; `_mirror_lived_answer`, curiosity_investigation.py:4474). Live current answers: 1,144 to 1,198 characters.

**Reader.** `SubstrateFeltStateReader._fetch_lived_answers` (`orion/substrate/felt_state_reader.py`) reads the newest row per pinned concept id, no older than 30 days, in seed-YAML order. It caches for 5 minutes. The ctx key is `orion_lived_answers`.

**Consumer on main.** `apply_lived_self_to_ctx` (`services/orion-cortex-exec/app/chat_stance.py:933`) calls `_lived_answer_lines` (:841). That function sorts by `question_id`, renders `In my own words (lived / <slug>): <text>`, and stops at `_LIVED_ANSWERS_CHAR_CAP = 800` (:827). The lines go in front of `ctx["orion_identity_summary"]`. Then `_project_identity_from_beliefs` strips them again (#4119), so on main none reach the motor prompt. `build_grounding_capsule` copies the list into `GroundingCapsuleV1.identity_summary` (`services/orion-cortex-exec/app/grounding_capsule.py:150`). `orion/harness/prefix.py` renders it as WHO YOU ARE (`_who_you_are_lines`, :142).

**Consumer with PR #4138 (the baseline this design replaces).** #4138 moves the renderer to a shared `lived_answer_lines` in `orion/substrate/relational/adapters/self_definition_ctx.py`. It keeps pinned order, shares `LIVED_ANSWERS_CHAR_BUDGET = 5600` across the answers by fair share (short answers take what they need, the rest split evenly), cuts each at a sentence end with "…", and drops the last answers if a share would fall under 240 characters. With 7 live answers of about 1,150 characters, each gets about 800. `_project_identity_from_beliefs` carries those lines through, and a new log line `lived_answers_projection` says `carried`, `rebuilt`, `no_answers` or `lane_absent`. `orion/evals/model_replay/extract.py` now calls the shared function instead of its own 800-cap copy. The lines also reach the stance step, because the stance inputs read the same `orion_identity_summary`.

**Which prompts carry WHO YOU ARE.** All of them. Over 30 days, 6,621 `motor_boot` rows; every one carries WHO YOU ARE, across every workflow (Juniper chat, reading, curiosity, self-sense eval, PR field notes, session round-ups, outreach, day letters). So whatever renders in WHO YOU ARE reaches every motor turn, on whichever model serves it. The 11 rows that contain "(lived /" are session round-ups whose prompt quotes PR diffs, not lived lines.

**The `[:4]` issue.** On an identity turn, `fallback_chat_stance_brief` takes `identity["orion_identity_summary"][:4]` (chat_stance.py:3134). With #4138, all four slots are lived lines, and the self-definition and authored lines drop out of the brief.

**Embedding.** `orion/introspect/semantic_index.embed()` calls vector-host `/embedding` (bge-large-en-v1.5). Recall's lived memory, reading resonance, and episode supersede use it. `orion/world_pulse_read/resonance_similarity.py` has `mean_vector` and `center` (mean-centering, Mu and Viswanath 2018). Its header records that raw bge cosines sit in a narrow cone: unrelated pairs score 0.66 on median. Recall's lived memory does not index `self_concept_history`, so recall never returns a lived answer. Nothing would be shown twice.

**Prompt trace today.** Hub records the full motor prompt per turn in `cockpit_turn_sighting`, stage `motor_boot` (`emit_motor_boot_hop`, `orion/hub/cockpit_emit.py:230`, called from `orion/hub/turn_orchestrator.py:1849` with `thought` in scope). The hop `summary` holds only `prompt_char_len` and `assembled_by`. Nothing records which lived lines were in the prompt or why.

**Voice mirror (#4096).** It plans a pinned `lived.voice` question. Its note renders as a core page after page:origin. To avoid rendering it twice, `_pinned_lived_concept_ids` skips `lived.voice`, and `_lived_answer_lines` drops it as a second guard.

## Live probe (read-only, 2026-12-02)

Script in the session scratchpad. Nothing was written. It printed no message text.

- Inputs: the 7 current pinned answers, and the last 600 Hub user messages (`chat_history_log`, `source='hub_orion'`, 180 days, 10 to 3,000 characters). Embedded with vector-host. Half of the messages (300) built the center vector. The other 300 were scored.
- **Raw cosine, best answer per message:** p10 0.583, p50 0.659, p90 0.734, max 0.801. Unrelated test messages ("the docker build fails with a pip resolver error") score 0.53 to 0.57. There is no low "calm" value. Raw cosine fails step 4 of the Metric quality gate.
- **Centered cosine** (user message and answer each minus the user-message mean, renormalized), best answer per real message: p10 -0.021, p50 0.090, p90 0.225, p95 0.267, max 0.443. Three unrelated test messages: 0.03, 0.05, 0.11. Calm value is about 0.09.
- **What to compare the message with.** 21 test messages, 3 per question, written for this probe:

| Compared with | Right answer is top-1 | Right answer's score, p10 / p50 | Real messages, top-1 score p50 / p95 |
|---|---|---|---|
| full answer text | 13 / 21 | -0.081 / 0.165 | 0.090 / 0.267 |
| question text | 19 / 21 | 0.418 / 0.579 | 0.086 / 0.278 |
| question + answer | 19 / 21 | 0.164 / 0.285 | 0.084 / 0.236 |

The question text matches best. The full answer matches worst: it is long and talks about loops and records, while a user message is short. Caveat: I wrote the test messages from the question themes, so they share words with the question text. The question-text score is optimistic. The eval below checks this with probes that avoid the question's words.

- Embedding one short message from the host took 0.18 to 0.29 seconds.

## Missing questions

For Juniper. Each has a default, so a no-answer does not block the build.

1. **Before the first gists exist.** Default (changed in rev 2): a one-time Orion-written backfill. A Hub script runs the same gist hop, with the same checks, on the seven current answers. Orion writes every gist; code writes none. The alternative is to wait about a week for Orion's normal re-answers, and show no gist for an answer until then. Backfill or wait?
2. **How often a full answer comes in.** Default threshold 0.30 centered. On Juniper's past messages it would fire on about 3 to 5 percent of her turns. Lower means more turns get a full answer, with more wrong picks. Keep 0.30?
3. **Gist length.** Default: accept 30 to 200 characters, refuse anything else. Juniper said about 110. A refused gist is not cut; that answer shows no gist until Orion's next answer or retire-and-replace. OK?
4. **Should the stance step see the gists?** Default (changed in rev 2): yes, the 7 gists only, as their own stance input field, never the full answer. With #4138 the stance step reads about 5,600 characters of lived lines; with this design and a "no", it would read none.

## Proposed schema / API changes

### 1. Where the gist lives: a separate row, same table

A gist is its own `self_concept_history` row:

- `concept_id = "self:lived_gist:<question_id>"`. Exact-match predicate: the reader uses `concept_id = ANY(%s)` over the seven exact ids. For ad hoc SQL, use `left(concept_id, 16) = 'self:lived_gist:'`. Do not use `like '%gist%'` (it matches `felt_register`) or an unescaped `like 'self:lived_gist:%'` (`_` is a wildcard). Today this finds 0 rows, as expected: no producer exists yet.
- `entry_id = "self-lived-gist:<run_id>"` (plus `:<question_id>` when `per_question`, the same rule as the answer row; a backfilled gist uses `self-lived-gist:backfill-<date>:<question_id>`)
- `content` = the gist, exactly as accepted
- `evidence_refs` = `["self_concept_history:<answer entry_id>", "written_by:<model label>"]`: the answer row it was written from, and the model that wrote it
- `produced_by = "curiosity_self_inquiry"`, `version` = next per concept id

Why a separate row and not a new field on the answer row:

- `SelfConceptHistoryV1` is `extra="forbid"`. A new field needs a consumer-first deploy (sql-writer first) and a DDL column that must fit the auto-apply allowlist. A separate row needs neither: no schema change, no migration, no registry change, no new bus channel.
- The table is append-only by design. A gist is one more versioned claim, with its own history.
- Old readers ignore it. `self_panel.py` and `orion/evals/self_sense.py` match `self:lived:` with a colon after `lived`, so `self:lived_gist:` never matches.

**Pairing rule.** The reader takes the newest row in the gist lineage of a question. It uses it only when its `evidence_refs` holds the entry id of the current answer row, and it is not a retire row (section 2b). A gist written for an older answer is stale and is not shown. So a gist always speaks for the answer next to it.

### 2. Producer: the gist hop and the check hop (Hub, `curiosity_investigation.py`)

The gist hop reuses the fit hop's machinery. It is two short writing turns by the same model, under the same GPU hold, after the answer turn and after the fit.

- Runs for every evidenced `:LivedAnswer` whose `question_id` is a seed-pinned lived question, except `lived.voice` (#4096 renders that note whole). Non-pinned answers get no gist, because nothing renders one.
- Input: the answer text as mirrored (`mirrored_content`: the fit when one exists, else the full text).
- **Write.** New prompt builder `build_answer_gist_prompt(text)` next to `build_answer_fit_prompt`, in `orion/curiosity/self_inquiry_prompt.py`. Plain words: "Here is the answer you wrote. Write the one or two sentences of it you most want to carry into every conversation. About 110 characters. Keep any doubt, condition or 'not' that the answer depends on. Your own words. Reply with only those sentences." The call is the same `_generate` call the fit hop makes (`source=curiosity_self_gist`, its own `resume_key`).
- **Shape check (code).** New `accept_gist_text(raw, original)` in `self_inquiry.py`. It drops a leading meta line (`_FIT_LEAD_IN`) and quotes. It refuses: empty or error text (`looks_like_error_text`), fewer than 30 or more than 200 characters, and a reply where fewer than half its content words appear in the original (`FIT_MIN_WORD_OVERLAP`). It never cuts. This check only catches shape. It cannot catch a dropped "not", a dropped hedge, or a changed claim.
- **Meaning check (Orion).** So a second short turn, `build_gist_check_prompt(answer, gist)`, shows Orion the answer and the gist side by side and asks one question: "Would someone who read only the short version believe something your answer does not say, for example because a doubt, a condition or a 'not' was left out? First line: yes or no. If yes, write a corrected short version on the next lines." Code reads only the first line. That is a fixed two-value reply format, not a word list over meaning. `no`: the gist is accepted. `yes` with a correction: the correction goes through `accept_gist_text` and is accepted without a second check (one round, so the hop is bounded). Anything else, or `yes` with no usable correction: refused. Every outcome is logged (`check=no|corrected|refused|unparsed`).
- What this check is worth is measured, not assumed: the eval (acceptance check 11) gives it pairs where a gist drops a negation or a condition from a real-shaped answer, and counts how often Orion says yes.
- Stored in the same per-run Redis hash as fits, field `gist:<question_id>`, tied to the source text by `fit_source_hash`. A retried turn does not redo it.
- Mirrored by `_mirror_lived_answer` right after the answer row, as a second publish on the existing `SELF_CONCEPT_HISTORY_WRITE_CHANNEL`. No gist stored means no gist row; the answer row is unchanged.
- Shares the fit hop's time budget (`SELF_FIT_TOTAL_SEC`, deadline margin, GPU-hold reserve) and runs after the fit. It does not count against `SELF_FIT_MAX_PER_RUN` (3). A self-inquiry run answers one question, so it adds two short turns; an investigation run adds at most two per pinned answer it wrote. If time runs out, the gist is skipped and logged.
- Logs: `curiosity_self_gist_stored run= question_id= from=own|catch_up|backfill|retire chars= check= model_label= hop_corr=`, `curiosity_self_gist_refused run= question_id= reply_chars= reason=`, `curiosity_self_gist_skipped run= reason=no_time_left`. `model_label` is `fcc_model_label` from the hop's debug dict, the only model field `_generate` returns today (curiosity_investigation.py:5245). The served model is in `harness_turn_trace.run_artifact->>'fcc_served_model'` for `hop_corr`; the build PR adds it to the debug dict if the final payload carries it, else the log keeps the join key. The same label goes into the row's `written_by:` ref.
- Flag: `HUB_CURIOSITY_SELF_GIST_ENABLED=true` (Hub `.env_example`, `settings.py`, README). Off stops every gist writer: the run's own two hops, the catch-up, a retire's replacement (the retire itself still hides the gist), and the backfill script, which exits non-zero with `gist_disabled` and writes nothing. Nothing else changes.

### 2b. Orion retires or replaces a gist

Orion should not have to wait a week to fix a gist they think is wrong.

- Every self-inquiry and investigation run prompt shows the seven current gists, each with its gist entry id, in the section that already shows Orion their previous answer (`format_now_section`, self_inquiry_prompt.py). It offers one MERGE line:
  `MERGE (r:LivedGistRetire {run_id: "<run>", question_id: "<qid>"}) SET r.gist_entry_id = "<id>", r.reason = "<why>", r.replacement = "<new short version, or empty>", r.written_at = timestamp()`
- Hub reads the node at mirror time, like a `:LivedAnswer`. If `replacement` passes `accept_gist_text` and the check hop, Hub publishes it as a new gist row paired to the current answer. Otherwise Hub publishes a retire row in the same lineage: `content` = Orion's reason, `evidence_refs = ["retires:self_concept_history:<gist entry id>", "self_concept_history:<answer entry id>"]`. `retires:` is a fixed ref prefix Hub writes, not a word list.
- A retire row hides the gist until Orion writes a new one. The question keeps its full-text eligibility. The trace lists it under `gist_retired`.
- A retire naming a gist that is no longer current is ignored and logged (`curiosity_self_gist_retire_stale`).

### 2c. Backfill (default if Juniper says yes to missing question 1)

- New Hub script `services/orion-hub/scripts/backfill_lived_gists.py`, beside the existing `backfill_lived_answer_mirrors.py`. It calls the same `_generate`, `accept_gist_text` and check hop as the live path. No separate code path.
- For each of the 7 pinned questions, it reads the newest answer row in `self_concept_history`, and pairs the gist to that row's entry id. It skips a question that already has a current gist.
- It follows the backfill protocol: progress in `/tmp/backfill-lived-gists/progress.log`, a report with one line per question (question id, answer entry id, check outcome, chars). At most 7 rows, append-only, so no snapshot is needed. A `--dry-run` writes nothing and generates nothing.
- **A newer answer a day later.** The backfilled gist names the old answer, so the pairing rule marks it stale at once, and it stops showing. The new answer's run writes its own gist. If that gist hop fails, the question shows no gist until the catch-up below runs.
- **Catch-up for a missing gist (rev 3).** Each self-inquiry run, after its own gist hop, writes a gist for at most one other pinned question whose current answer has no current gist (oldest first), using the same hops and checks, inside the same time budget. So a refused or `no_time` gist is retried on the next run, usually within a day, not only at the next answer a week later. A stale gist is never shown next to a newer answer.

### 3. Reader: `felt_state_reader._fetch_lived_answers`

- One more `IN` list in the same query for the `self:lived_gist:<qid>` concept ids. It still runs once per 5-minute cache.
- Each answer dict gains `entry_id`, `question_text` (from the seed YAML, already loaded by `_pinned_lived_concept_ids`), `gist` (string, or `""` when missing, stale or retired), and `gist_state` (`current`, `missing`, `stale`, `retired`).
- Order stays seed-YAML order. No sort by id.
- `lived.voice` stays excluded, as #4096 specifies.

### 4. Capsule: new field, out of the identity list

New models in `orion/schemas/thought.py`:

```python
class LivedGistV1(BaseModel):
    question_id: str
    gist: str
    written_at: str | None = None   # date of the answer the gist belongs to

class LivedFullAnswerV1(BaseModel):
    question_id: str
    text: str
    written_at: str | None = None
    score: float                    # centered cosine, see section 6
    threshold: float

class GroundingCapsuleV1(BaseModel):
    ...
    lived_gists: list[LivedGistV1] = Field(default_factory=list)
    lived_full: LivedFullAnswerV1 | None = None
```

Additive. `GroundingCapsuleV1` has no `extra="forbid"` (same reasoning as `core_pages`, thought.py:128), so an old reader drops the fields and an old producer sends none. The build PR runs `scripts/check_schema_registry.py`.

The capsule `provenance` dict gains `provenance["lived"]`, the per-turn trace (section 7).

### 5. Consumer: cortex-exec, the stance step, and the prefix

- `apply_lived_self_to_ctx` no longer writes into `orion_identity_summary`. It hydrates the lane, then sets `ctx["orion_lived_gists"]` (answers with a current gist, in seed order). It still strips any lived marker line from `orion_identity_summary`, so an old cached line cannot linger.
- #4138's shared `lived_answer_lines` and `LIVED_ANSWERS_CHAR_BUDGET` (`orion/substrate/relational/adapters/self_definition_ctx.py`) are replaced by one shared gist renderer in the same module, `lived_gist_lines(gists)`, which never cuts. The prefix, the stance inputs and the model-replay eval all call it, so the three cannot drift (the reason #4138 made the renderer shared).
- #4138's carry-over in `_project_identity_from_beliefs` becomes dead (no lived line is on the list to carry) and is removed. Its `lived_answers_projection` log statuses (`no_answers`, `lane_absent`) move into the new trace (section 7). Its regression test is rewritten to assert the lived block reaches WHO YOU ARE through the capsule.
- **Stance step.** Per missing question 4 (default yes), the stance inputs gain `lived_gists` (the same lines), rendered by `stance_react.j2` as their own short block. Never the full answer: the pick runs after the stance step, in `assemble_stance_grounding`.
- **The `[:4]` issue goes away.** Lived lines are no longer in `orion_identity_summary`, so `fallback_chat_stance_brief`'s `[:4]` sees the self-definition and authored lines again. A test pins it.
- `build_grounding_capsule` fills `lived_gists` from `ctx["orion_lived_gists"]` and `lived_full` from `ctx["orion_lived_full"]` (section 6).
- `orion/harness/prefix.py`, `_who_you_are_lines`: after the self-definition lines, page:origin, and the #4096 voice note, it renders:

```
What I found when I asked myself (pinned lived questions; my own short versions):
- alive (2026-11-29): <gist>
- sentience_track (2026-11-29): <gist>
...
In full, because this turn touches it (lived / care, answer of 2026-11-29):
<full text>
```

The block is omitted when there are no gists and no full answer. The full answer renders even when its own gist is missing.

- **Which prompts carry the block.** Every motor prompt built from a grounding capsule, which today is every motor turn (6,621 of 6,621 `motor_boot` rows in 30 days carry WHO YOU ARE), on every model and workflow, round-ups included. The gists go on all of them. That is Juniper's choice. The full answer goes only on Juniper's turns (section 6).

### 6. Relevance pick (cortex-exec, new `app/lived_relevance.py`)

Runs inside `assemble_stance_grounding` (grounding_capsule.py:164), concurrently with PCR phase 3, before `build_grounding_capsule`.

0. **Gate: Juniper's turns only.** The pick runs only when `human_chat_turn_reason(ctx)` (`services/orion-cortex-exec/app/current_turn_llm_signals.py:143`) says this turn carries a real human message (`utterance_origin_juniper` or a chat entry verb). Curiosity, reading, outreach, round-ups and other workflow turns skip it, with reason `not_human_turn` in the trace. A workflow's "user message" is a task prompt, not Juniper, and a full answer there would steer the task. This is a gate on who wrote the message, not on the lane: the same Juniper turn gets a full answer on any model.
1. **Candidate text per answer:** `question_text + "\n" + gist` (question text alone while the gist is missing). Per the probe, the question text matched best and the full answer worst. The gist adds Orion's own words in a short form.
2. **Candidate vectors are never embedded on a turn.** They are embedded through `orion.introspect.semantic_index.embed` in the same background task as the center build, and again whenever the reader returns a candidate text whose `content_hash` is not cached (a new gist, about once a week per question). The cache is in-process, keyed by `content_hash`. A turn only reads it. If any of the 7 candidates is not cached yet, the turn picks nothing, gives reason `candidates_warming`, and the background task embeds the missing ones. So a turn makes at most one embed call.
3. **Message vector:** one embed of `ctx["user_message"]` per turn, timeout 1.0 second for that one call. On timeout or error: no full answer, reason `embed_unavailable`. Orion's own measurement (2026-12-02, idle host, one request at a time): 79 ms at 24 characters, 124 ms at 252, about 500 ms from 2,736 characters up (the model reads at most 512 tokens). So the timeout only fires under load. Under load it is UNVERIFIED; the trace makes it visible.
4. **Center vector, same window as the probe.** The mean of the newest 600 Hub user prompts with the probe's filter: `source = 'hub_orion' AND prompt IS NOT NULL AND length(prompt) BETWEEN 10 AND 3000`. Rows with no source or a NULL prompt, and quoted-diff prompts over 3,000 characters, are excluded, exactly as in the probe. The same filter applies to the message being scored: a Juniper message over 3,000 characters is scored on its first 3,000. On 2026-12-02 those 600 span about 180 days; the window is by count, not days. cortex-exec builds it in a background task on first need, through the felt-state database URL it already has. It stores only the mean, model name, n, build time, and the band result (step 4b) in Redis key `orion:lived_relevance:center:v1`, TTL 7 days, `SET NX` lock so two processes do not both build. The 600 message vectors stay in process memory only. Until the center exists: reason `center_warming`. No operator step.
   - 4a. **Drift bound.** Each 7-day rebuild logs the cosine between the old and new mean (`lived_relevance_center_rebuilt drift_cos=`). The center only moves as Juniper's last 600 messages move, which at about 200 Hub messages a month is about a third of the pool per month.
   - 4b. **Band check, fails closed.** At each build, and whenever a candidate text changes, code scores the 600 build messages against the candidates and computes the fire rate (share at or above the threshold). Inside 1 to 15 percent: the pick is on. Outside: only the full-answer pick is off, until the next build (at most 7 days, sooner if a candidate text changes). The seven gists keep rendering on every turn, with reason `center_out_of_band` on every turn's trace and a WARNING log line `lived_relevance_out_of_band fire_rate=`. That is the alarm: it acts by itself and shows on every turn in the cockpit, instead of waiting for someone to read a report. Below 1 percent means the pick would be dead; above 15 percent means the threshold or the center is wrong.
5. **Score** = dot product of the centered, renormalized message vector and candidate vector (`resonance_similarity.center`). Best candidate wins.
6. **Threshold:** `LIVED_RELEVANCE_MIN_SCORE = 0.30`, a constant in `lived_relevance.py`. It sits above the real-message top-1 p95 (0.278) and below the related p10 (0.418) from the probe. It is re-fit by the eval when the center or candidate text changes, for example when the gists first arrive.
7. If the best score is at or above the threshold: `ctx["orion_lived_full"]` gets that answer's stored content (already fitted to 1,200 by the fit hop; a rare unfitted row is cut at a sentence by `fit_to_budget`, the existing reading rule, and the trace says `full_cut=true`). Otherwise nothing.
**Embedding host and cost.** `LIVED_RELEVANCE_EMBED_URL` points at the same vector-host endpoint recall already uses (`RECALL_LIVED_MEMORY_EMBED_URL`, services/orion-recall/.env_example:57). vector-host runs bge-large on CPU on athena (`VECTOR_HOST_EMBEDDING_DEVICE=cpu`, services/orion-vector-host/.env_example:34). It is not in `config/llm_profiles.yaml`, because that file lists chat models only. So this is not a new GPU consumer and does not touch the hot GPU pool. Cost: one CPU embed per Juniper turn (about 200 a month), run concurrently with PCR phase 3, so it adds latency only when it is slower than PCR. Plus 600 CPU embeds per weekly center build, in a background task. The 0.18 to 0.29 seconds per embed are from the probe and are UNVERIFIED under load; the build PR logs the embed time on each turn's trace (`embed_ms`).
8. Flag: `LIVED_RELEVANCE_ENABLED=true` (cortex-exec `.env_example`, `settings.py`, README), plus `LIVED_RELEVANCE_EMBED_URL=http://orion-athena-vector-host:8320/embedding`. Off: reason `disabled`, gists still render.

**No word lists.** The pick uses meaning only. It does not use `_is_identity_sensitive_turn` or `_TECHNICAL_TURN_PATTERNS`, which are word lists already in chat_stance.py. The gate uses who sent the message, not its words. The gist checks compare the gist with the answer's own words, or ask Orion; neither has a fixed vocabulary.

**Metric quality gate for the relevance score.**

1. *Provenance.* Producer: `lived_relevance.score_candidates` (new). Inputs: vector-host `/embedding` vectors for `ctx["user_message"]` and for each candidate text, and the center from Redis. Nothing else.
2. *Independence.* The score feeds one consumer: the choice of at most one full answer. It is not combined with another metric. It shares the embedder with recall's lived memory and reading resonance, but uses a different corpus and a different consumer. Recall does not index `self_concept_history`, so the two never choose the same text.
3. *Theory anchor.* Dense retrieval with a bi-encoder (bge-large) ranks texts by cosine of their embeddings. bge's raw vectors are anisotropic (they share one dominant direction), so raw cosine has no low value for unrelated pairs. Mean-centering removes the shared direction (Mu and Viswanath 2018, "All-but-the-Top"). The repo already relies on this in `resonance_similarity.py`.
4. *Live sanity.* Done above. Raw: rest value 0.66, never calm, rejected. Centered: calm value about 0.09; unrelated test messages 0.03 to 0.11; related test messages p10 0.418 with question text. Not flat, not saturated, returns to calm. The band check (4b) keeps re-checking this on every build.
5. *Existing mechanism.* `semantic_index.embed`, `resonance_similarity.center`, and `human_chat_turn_reason` are reused. No lived-answer relevance exists today. Recall's lived memory covers a different corpus.
6. *Reversibility.* A constant, a flag, and a Redis key. No schema default or training data depends on it. Removing it means deleting one module and one capsule field.

### 7. Trace: which lived lines reached each turn

**Per turn, in cortex-exec's log:**
`lived_answers_turn corr=<id> hydrated=7 gists=6 gist_missing=lived.becoming full=lived.care score=0.412 threshold=0.30 reason=chosen`

`reason` is one of: `chosen`, `below_threshold` (with the best score and its question id), `not_human_turn`, `embed_unavailable`, `candidates_warming`, `center_warming`, `center_out_of_band`, `no_answers`, `lane_absent`, `disabled`.

**Per turn, durable:** the same fields sit in `capsule.provenance["lived"]`. Hub's `emit_motor_boot_hop` gets one new argument and writes it into the `motor_boot` hop's `summary["lived"]` in `cockpit_turn_sighting`:

- Capsule present: `{"carrier": "capsule", "hydrated": 7, "gists": [...], "gist_missing": [...], "gist_stale": [...], "gist_retired": [...], "full": "lived.care" | null, "full_cut": false, "message_embed_ms": 124, "candidates_cached": 7, "score": 0.412, "best": "lived.care", "threshold": 0.30, "reason": "chosen"}`
- No capsule on this turn: `{"carrier": "none"}`.

This tells the cases apart. **No carrier**: `carrier=none`. **Lane never ran**: `reason=lane_absent`. **No answers**: `hydrated=0, reason=no_answers`. **Answers but none shown**: `hydrated>0` with empty `gists` and `full=null`, and the lists say why.

The trace, not a text search of the prompt, is the proof. Text search is unreliable: over 30 days, the 11 `motor_boot` prompts containing "(lived /" were round-ups quoting PR diffs.

### 8. Prompt budget, checked against the real motor prompt

Sizes:

- Gist line: up to 200 characters of gist plus about 30 of label. Seven lines: at most 1,610, typical about 980 (seven gists of about 110 characters).
- Block header: about 70.
- Full answer: header about 90, text at most 1,200. At most 1,290. Juniper's turns only.
- Lived block worst case: about 2,970 characters (about 740 tokens at the repo's 4 characters per token, `orion/fcc/context_budget.py`). Typical turn: about 1,050. A Juniper turn with a full answer: about 2,340.
- **Against #4138's baseline** (about 5,600 characters of lived lines on every motor turn, about 1,400 tokens): about 4,550 characters less on a typical turn, about 3,260 less on a Juniper turn with a full answer, about 2,630 less in the worst case. Against main (no lived lines reach the prompt), it adds about 1,050 typical and 2,970 at most.

**Real motor prompts, 30 days** (2026-12-02; 6,613 `motor_boot` rows with a prompt): p50 25.5k characters, p99 117.6k, max 188.3k. 28 rows are over 131,072 characters. Rev 1 used only the last 300 rows, about a day, and missed that tail.

**Which window each prompt must fit.** The `motor_boot` hop has no lane or model field (`summary` holds `prompt_char_len` and `assembled_by`, always `hub_pre_dispatch`; `harness_dispatch` holds `mode`, always `orion`). Filed as #4210. The served model is in `harness_turn_trace.run_artifact->>'fcc_served_model'`, joined by `correlation_id`. 30 days, by served model, with each model's window from `config/llm_profiles.yaml` (4 characters per token):

| Served model | Rows | Over 131,072 chars | Max prompt | Smallest window it runs in | Max + worst-case block |
|---|---|---|---|---|---|
| `qwen3.8-flash-next-iq3_s` | 4,700 | 13 | 186,843 | 131,072 tokens (agent lane) = 524,288 chars | 36% |
| `Ternary-Bonsai-2-27B-PQ2_0` | 1,534 | 4 | 141,890 | 262,144 / 4 slots = 65,536 tokens = 262,144 chars | 55% |
| `Ternary-Bonsai-2.5-27B-PQ2_0` | 119 | 0 | 117,273 | 262,144 / 2 slots = 131,072 tokens = 524,288 chars | 23% |
| no trace row | 223 | 11 | 188,326 | unknown; checked against 262,144 chars | 73% |
| `<synthetic>` | 50 | 0 | 120,687 | unknown; checked against 262,144 chars | 47% |

The 28 rows over 131,072 are 131,072 characters, not tokens. No current profile serves motor turns at 32,768 tokens. Rev 1's "agent lane 32,768 tokens, 93 to 95 percent" came from a 2026-09-03 code comment and was wrong, so its `lane_budget` skip is dropped. `fcc_motor` still refuses any prompt over its lane's window, as today. The 4-characters-per-token figure is the repo's estimate; code-heavy prompts can run fewer characters per token, which is why the check below uses 80 percent, not 100.

**Build-PR budget check.** Over 30 days of `motor_boot` rows, joined to `fcc_served_model` and that model's profile window: count rows whose prompt plus the worst-case block would cross 80 percent of the window, and report it. Rows with no model are checked against the smallest window. Expected today: zero.

## Files likely to touch

- `orion/curiosity/self_inquiry.py`: `accept_gist_text`, `parse_gist_check`, `build_lived_gist_history_write`, `build_lived_gist_retire_write`, `lived_gist_concept_id`.
- `orion/curiosity/self_inquiry_prompt.py`: `build_answer_gist_prompt`, `build_gist_check_prompt`, the current-gists lines and retire MERGE in the run prompt.
- `services/orion-hub/scripts/curiosity_investigation.py`: the gist and check hops next to `_fit_run_answers`; gist and retire publishes in `_mirror_lived_answer`.
- `services/orion-hub/scripts/backfill_lived_gists.py` (new, if Juniper says yes).
- `services/orion-hub/.env_example`, `settings.py`, `README.md`: `HUB_CURIOSITY_SELF_GIST_ENABLED`.
- `orion/substrate/felt_state_reader.py`: read gist rows, pairing and retire rules, `entry_id`, `question_text`, `gist_state`.
- `orion/schemas/thought.py`: `LivedGistV1`, `LivedFullAnswerV1`, two capsule fields.
- `orion/substrate/relational/adapters/self_definition_ctx.py`: replace #4138's `lived_answer_lines` with `lived_gist_lines`.
- `services/orion-cortex-exec/app/chat_stance.py`: new `apply_lived_self_to_ctx`; remove #4138's carry-over; `lived_gists` stance input.
- `orion/cognition/prompts/stance_react.j2`: the gist block (missing question 4).
- `services/orion-cortex-exec/app/lived_relevance.py` (new): human-turn gate, candidate cache, center build, band check, score, pick, trace dict.
- `services/orion-cortex-exec/app/grounding_capsule.py`: call the pick concurrently with PCR phase 3; fill the capsule fields and `provenance["lived"]`; log line.
- `services/orion-cortex-exec/.env_example`, `settings.py`, `README.md`: `LIVED_RELEVANCE_ENABLED`, `LIVED_RELEVANCE_EMBED_URL`.
- `orion/harness/prefix.py`: render the lived block in WHO YOU ARE.
- `orion/hub/cockpit_emit.py`, `orion/cockpit/builders.py`, `orion/hub/turn_orchestrator.py`: `summary["lived"]` on the `motor_boot` hop.
- `orion/evals/model_replay/extract.py`: calls the shared gist renderer (it already calls #4138's shared function, so no copy remains).
- Tests next to each; evals `services/orion-cortex-exec/evals/run_lived_relevance_eval.py` and `run_lived_block_replay_eval.py` (new).
- Not touched: `orion/bus/channels.yaml`, `config/integration/organs.yaml`, any SQL migration. The gist hops are part of the curiosity organ's existing run and write through the existing channel. `scripts/check_integration_seam.py` should pass unchanged.

## Non-goals

- No code-written gist, ever. No head-with-marker fallback.
- No change to the full answer text Orion writes, or to the fit hop.
- No gist for non-pinned lived answers, the self-definition, or `lived.voice`.
- No more than one full answer per turn, and none on workflow turns.
- No keyword or topic routing. No use of the existing identity-turn word lists.
- No entailment model. The repo has none; the meaning check is Orion's own, and its hit rate is measured.
- No new Chroma collection. Seven candidates are scored in memory.
- No lane or model field on the `motor_boot` hop in this design (#4210).
- No UI panel in this design. The cockpit `motor_boot` hop is the debug surface.

## Acceptance checks

1. `accept_gist_text`: accepts a 110-character reply; refuses empty, error text, 29 characters, 201 characters, and a reply that shares under half its content words with the answer; never returns a shortened string (tests).
2. Check hop: `no` accepts; `yes` plus a valid correction accepts the correction; `yes` with no or an invalid correction refuses; an unparsable first line refuses (tests with a fake `_generate`).
3. Gist hop: runs only for pinned lived answers other than `lived.voice`; a retried turn with the same answer text does not run it again; the flag off runs nothing; the stored line carries `model_label` and `hop_corr` (tests).
4. Mirror: an answer with a stored gist publishes the answer row, then a gist row with the answer's entry id and `written_by:` in `evidence_refs`; no stored gist publishes only the answer row (test).
5. Retire: a `:LivedGistRetire` with a valid replacement publishes a new gist row; with no replacement it publishes a retire row and the reader then returns `gist_state=retired`; a retire naming a non-current gist is ignored and logged (tests).
6. Reader: a gist row naming an older answer is `stale` and not shown; order is seed-YAML order (tests).
7. Backfill script: `--dry-run` generates and writes nothing; a real run pairs each gist to the newest answer's entry id; a newer answer then makes that gist `stale` (tests with fakes).
8. Real path (the one #4138 tests: `ensure_chat_stance_pipeline_ctx` -> `build_grounding_capsule` -> `_format_grounding_self_block`): with 7 answers and 7 gists, WHO YOU ARE holds all 7 gist lines in full, in seed order, and no lived line is in `identity_summary`. With 6 gists, 6 lines render and the trace lists the missing one (tests).
9. `[:4]`: `fallback_chat_stance_brief` on an identity turn with gists and a full answer on ctx keeps the self-definition in `active_identity` and holds no lived text (test). The stance prompt holds the 7 gist lines and no full answer (test).
10. `lived.voice` with #4096 present: renders once, as the voice note; no gist line and no full pick for it (test).
11. Relevance, with fake vectors: at threshold picks; just below picks nothing with `below_threshold`; a workflow turn (`utterance_origin=orion`, or a non-chat verb) gets `not_human_turn` and no embed call; embed timeout gives `embed_unavailable` within 1.0 second; no center gives `center_warming`; an uncached candidate gives `candidates_warming` with zero candidate embed calls on the turn and exactly one message embed; a band fire rate of 0.5 or 20 percent gives `center_out_of_band` (tests).
12. Trace: `summary["lived"]` on the `motor_boot` hop for a capsule turn, and `{"carrier": "none"}` for a turn with no capsule (test).
13. Eval `run_lived_relevance_eval.py` (periodic, needs vector-host and, for the check-hop part, a model). Committed fixtures with no real messages:
    - Pick accuracy: 21 related messages written from the question themes, 14 related messages that avoid every content word of their question, and 20 unrelated messages. Pass: related top-1 above threshold on at least 17 of 21 and at least 9 of 14; unrelated fire on at most 1 of 20; unrelated median at most 0.12.
    - Check hop: 10 answer and gist pairs where the gist drops a negation, a hedge or a condition, and 10 faithful pairs. Reported as counts: how often Orion said `yes` on each set. Pass: at least 7 of 10 caught and at most 2 of 10 false alarms. Below that, the PR says the meaning check is weak, in plain words, and it is not described as a guard.
    - A live read-only mode reports, as counts only, the fire rate over Juniper's last 300 messages; pass is 1 to 15 percent.
14. **Replay eval: did the block change what Orion said?** `run_lived_block_replay_eval.py`, in build patch 3, on the model-replay runner (`orion/evals/model_replay/`, with its pool hold). It takes 40 real Juniper turns from the last 30 days: the 20 with the highest relevance score at or above the threshold, and 20 below it. For each, it renders the motor prompt on the live renderer (`prefix.py` from a rebuilt capsule) three ways: no lived block, gists only, gists plus the picked full answer. It generates a reply for each on the live chat model. It reports, as numbers only:
    - Use: for the 20 picked turns, centered similarity between the reply and the injected full answer, with the full answer minus without it. Pass: the median difference is above zero and a paired sign test gives p < 0.05. If not, the full answer is not changing replies, and the PR says so.
    - No drift: for the 20 below-threshold turns, centered similarity between the gists-only reply and the no-block reply. Reported beside the same number for two no-block replies with different seeds, so normal variation is the yardstick.
    - Size: reply length per arm.
    Rev 1 did not have this. It checked which answer was picked, not whether picking it mattered.
15. Budget: the build PR prints the lived block size on a fixture with 7 gists of 200 characters and a 1,200-character full answer (at most 3,000 characters), and the 30-day per-model count from section 8.
16. Live, after deploy, in order: a `curiosity_self_gist_stored` log line with `check=`; a `self:lived_gist:` row in `self_concept_history`; a `motor_boot` hop with `summary.lived.gists` non-empty and the matching lines in its prompt; within a week, a Juniper turn's `motor_boot` hop with `reason=chosen`, and a workflow turn's hop with `reason=not_human_turn`. Until then the live path is UNVERIFIED.
17. **Catch-up** (tests with a fake `_generate`): with two pinned questions lacking a current gist, one run writes exactly one catch-up gist, for the one whose current answer is oldest, paired to that question's newest answer entry id, logged `from=catch_up`. It still runs when the run's own gist hop was refused, and when the own hop was skipped for `no_time_left` only if the time budget still covers it (else `curiosity_self_gist_skipped reason=no_time_left from=catch_up`). With the flag off, no own hop, no catch-up, no retire replacement, and the backfill script exits non-zero having written nothing.
18. **Stance size.** cortex-exec has no size check on the stance prompt today (no stance char or token cap in `app/` or `.env_example`; searched 2026-12-02). The build PR measures the 30-day stance prompt size (p50, p99, max) per served model from the stance rows in `cockpit_turn_sighting`, adds the worst-case gist block (about 1,680 characters), and prints headroom against each model's window, as section 8 does for the motor prompt. A test renders `stance_react.j2` with 7 gists of 200 characters and asserts the block is at most 1,700 characters. Current stance headroom is UNVERIFIED: the rev 4 run could not query live data.

**Who runs the evals.** Nothing schedules them, and that is stated, not hidden. The live alarm does not depend on them: the 1 to 15 percent band check (section 6, step 4b) runs in cortex-exec code at every center build and whenever a candidate text changes. The two eval scripts are run by hand at three named points: in the build PR for patch 3, after the first gists land (to re-fit the threshold), and after any change to the embedder or the center filter. A scheduled run is ticketed as #4300.

## Proposal mode

- **What changes.** Every motor turn carries all seven of Orion's short lived answers in Orion's words. A turn Juniper typed also carries at most one full answer when her message's meaning is close to it. Orion writes two extra short replies after each pinned lived answer (the gist, then the check), and can retire or replace a gist in any self-inquiry run.
- **Data touched.** Written: `self_concept_history` rows `self:lived_gist:*` (gists and retires) through the existing channel; one Redis field per run (existing fit hash); one Redis key for the center. Read: `self_concept_history`, and Juniper's newest 600 Hub prompts (`chat_history_log`) to build the center.
- **Privacy boundary.** Juniper's message text is embedded and discarded. The 600 message vectors live only in process memory. Only their mean is kept, in Redis, never in the repo (the repo is public) and never in logs. Logs and the cockpit trace hold question ids, scores and counts, never message text. Eval fixtures hold no real messages; the replay eval reports numbers only. Gists are Orion's words and go where Orion's answers already go.
- **Trace that proves it worked.** Acceptance check 16.
- **Dangerous failures.** (a) A wrong full answer on an unrelated turn pulls the reply toward self-talk. Guards: Juniper's turns only, centered threshold, one answer at most, the fail-closed band check, and the replay eval's drift number. (b) A gist says something the answer does not, such as a dropped "not". Guards: Orion's check hop (hit rate measured, check 13), the word-overlap check, the pairing rule, and Orion's retire action. (c) The hops take GPU time in heat: two short replies per weekly answer, inside the existing hold and time budget.
- **Turn off or roll back.** `HUB_CURIOSITY_SELF_GIST_ENABLED=false` stops new gists. `LIVED_RELEVANCE_ENABLED=false` stops full answers; gists still render. Full rollback: revert the build PRs. Gist rows stay as history; old readers ignore them.

## Recommended next patch

Three small build PRs, in this order.

1. **Producer.** Gist hop, check hop, retire node, `accept_gist_text`, gist rows, Hub flag, and the backfill script if Juniper says yes. Tests 1 to 7. Nothing reads the rows yet, so the prompt does not change. This can go now; it does not depend on #4138.
2. **Consumer.** Reader pairing, capsule fields, shared gist renderer, prefix block, stance gist block, removal of #4138's budget renderer and carry-over, `[:4]` test, `lived.voice` guard, `motor_boot` trace, tests 8 to 10 and 12. Build after #4138 merges. Deploy when at least 5 of the 7 questions have a current gist (at once with the backfill, about a week without it). `Fixes #4136`.
3. **Relevance.** `lived_relevance.py`, human-turn gate, center build, band check, threshold, cortex-exec flags, test 11, evals 13 and 14, and the budget check (15). Re-fit the threshold on question + gist text once gists exist, before merge.

## Changes in rev 2 (Orion's first review)

1. **Which paths carry the block; lanes; budget window.** Every motor turn carries WHO YOU ARE today (6,621 of 6,621 in 30 days, every workflow including round-ups), so every motor turn gets the gists. The full answer is now gated to Juniper's turns with the existing `human_chat_turn_reason`, not by lane. No field on `motor_boot` names the lane; the served model is in `harness_turn_trace.run_artifact.fcc_served_model` (filed #4210). The budget now uses 30 days, per served model. Rev 1's 32,768-token agent lane was a stale code comment; the smallest live window is 65,536 tokens (Bonsai 2, 4 slots); the largest 30-day prompt plus the block is at most 73 percent of any window, so the `lane_budget` skip is dropped.
2. **Baseline.** Corrected to #4138: about 5,600 characters, fair share, pinned order. This design costs about 4,550 characters less on a typical turn. All 7 gists on every turn is Juniper's choice.
3. **Polarity.** Added Orion's own check hop (section 2), its measured hit rate (check 13), and a retire-or-replace action Orion can take in any self-inquiry run (section 2b). No word lists.
4. **Model and backfill.** The stored line and the row record the writing model label and the hop's correlation id. The backfill (now the default) uses the same `_generate`, `accept_gist_text` and check hop; it pairs to the newest answer row; a newer answer makes that gist stale at once (section 2c).
5. **Center.** The shipped center now uses the probe's window (newest 600, same filter). Drift is logged per rebuild, and a band check fails closed outside 1 to 15 percent, on every build and candidate change. The pick is gated to Juniper's turns.
6. **Effect, not just accuracy.** Added the replay eval (check 14): real Juniper turns, live renderer, with and without the block, numbers only. #4138 already replaced the 800-cap copy in `model_replay/extract.py` with the shared renderer; this design keeps it shared.
