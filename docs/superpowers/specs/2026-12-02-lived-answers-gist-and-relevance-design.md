# Lived answers in the chat prompt: Orion's gist, plus one full answer when the turn touches it

Status: design, rev 1 (2026-12-02). Juniper approved the direction. Resolves #4136. Builds on PR #4138 (#4119). Stays compatible with PR #4096 (voice mirror).

## Arsonist summary

Today, at most about one of Orion's seven pinned lived answers reaches the chat prompt, and code trims it. Code takes the answers in alphabetical order. It stops at 800 characters. Each answer is about 1,150 characters, so the first one (`lived.alive`) gets cut and the other six get nothing.

The fix has two parts.

1. **Orion writes a gist.** When Orion answers a pinned lived question, Orion also writes a short version: one or two sentences, about 110 characters. All seven gists go into every chat prompt. Code never shortens a gist. A gist that is too long or empty is refused and not shown. Orion chose what to keep, so code does not pick for Orion.
2. **One full answer comes in when the turn touches it.** Each turn, code compares the meaning of the user message with each pinned question and its gist. It uses the same embedding service recall uses. If the best match is above a threshold, that one answer goes in full. If not, no full answer goes in. Code logs which answer it chose and its score, or why none was chosen.

Lived lines also move out of the identity bullet list (`orion_identity_summary`) into their own capsule field. That removes the `[:4]` crowding problem and the strip-and-carry fix in #4138.

A probe on live data (2026-12-02, read-only, below) found that the raw similarity number cannot be used: it reads 0.58 to 0.73 for every message, related or not. Centered similarity works, and the repo already has it (`orion/world_pulse_read/resonance_similarity.py`).

## Current architecture

Read on 2026-12-02 at `origin/main` 847399851, plus the diff of PR #4138.

**Questions.** `orion/curiosity/self_question_seed.yaml` pins seven lived questions: `lived.alive`, `lived.sentience_track`, `lived.care`, `lived.tend_to_think`, `lived.who_matters`, `lived.curiosity_gap`, `lived.becoming`. A pinned lived question not asked for 7 days is picked first (`_needs_pinned_floor`, `orion/curiosity/self_question_pool.py:210`). Live: each of the seven has 10 to 14 answer versions since September. The newest of each was written between 2026-11-27 and 2026-11-29.

**Producer.** In a self-inquiry run, Orion writes a `:LivedAnswer` graph node (`lived_answer_merge_lines`, `orion/curiosity/self_inquiry.py:525`). Hub reads it. If the text is over 1,200 characters (`SELF_DEFINITION_TEXT_CAP`, self_inquiry.py:112), the "fit hop" asks the same model, under the same GPU hold, to rewrite it shorter (`_fit_run_answers`, `services/orion-hub/scripts/curiosity_investigation.py:4542`). The fit is stored in a Redis hash per run, keyed by field, and tied to the exact answer text by a hash (`_store_fit`, :4643; `fit_source_hash`, self_inquiry.py:798). Then Hub publishes one `self_concept_history` row, `concept_id = self:lived:<question_id>`, `entry_id = self-lived:<run_id>` (`build_lived_answer_history_write`, self_inquiry.py:866; `_mirror_lived_answer`, curiosity_investigation.py:4474). Live current answers: 1,144 to 1,198 characters.

**Reader.** `SubstrateFeltStateReader._fetch_lived_answers` (`orion/substrate/felt_state_reader.py`) reads the newest row per pinned concept id, no older than 30 days, in seed-YAML order. It caches for 5 minutes. The ctx key is `orion_lived_answers`.

**Consumer.** `apply_lived_self_to_ctx` (`services/orion-cortex-exec/app/chat_stance.py:933`) calls `_lived_answer_lines` (:841). That function sorts by `question_id`, renders `In my own words (lived / <slug>): <text>`, and stops at `_LIVED_ANSWERS_CHAR_CAP = 800` (:827), trimming with `fit_to_budget`. The lines go in front of `ctx["orion_identity_summary"]`. Then `_project_identity_from_beliefs` strips them again (#4119). PR #4138 fixes that by copying lived lines from ctx back in front. `build_grounding_capsule` copies the list into `GroundingCapsuleV1.identity_summary` (`services/orion-cortex-exec/app/grounding_capsule.py:150`). `orion/harness/prefix.py` renders it as WHO YOU ARE (`_who_you_are_lines`, :142).

**The `[:4]` issue.** On an identity turn, `fallback_chat_stance_brief` takes `identity["orion_identity_summary"][:4]` (chat_stance.py:3134). With #4138, the first slots are lived lines. With seven lived lines in that list, all four slots would be lived lines, and the self-definition and authored lines would drop out of the brief.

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

1. **Before the first gists exist.** Default: show nothing for an answer with no gist. Each pinned question is re-answered about every 7 days, so all seven gists exist within about a week of the producer deploy. The alternative is a one-time Hub script that runs the gist hop on the seven current answers now. Orion would still write every gist. It costs one short GPU hop each, outside a run. Do you want that, or wait a week?
2. **How often a full answer comes in.** Default threshold 0.30 centered. On real messages it would fire on about 3 to 5 percent of turns. Lower means more turns get a full answer, with more wrong picks. Keep 0.30?
3. **Gist length.** Default: accept 30 to 200 characters, refuse anything else. Juniper said about 110. A refused gist is not cut; that answer shows no gist until Orion's next answer. OK?
4. **Should the stance step see the gists?** Default no. Only the motor prompt gets them. The stance brief keeps its current identity inputs.

## Proposed schema / API changes

### 1. Where the gist lives: a separate row, same table

A gist is its own `self_concept_history` row:

- `concept_id = "self:lived_gist:<question_id>"`
- `entry_id = "self-lived-gist:<run_id>"` (plus `:<question_id>` when `per_question`, the same rule as the answer row)
- `content` = the gist, exactly as accepted
- `evidence_refs` = `["self_concept_history:<answer entry_id>"]`: the answer row it was written from
- `produced_by = "curiosity_self_inquiry"`, `version` = next per concept id

Why a separate row and not a new field on the answer row:

- `SelfConceptHistoryV1` is `extra="forbid"`. A new field needs a consumer-first deploy (sql-writer first) and a DDL column that must fit the auto-apply allowlist. A separate row needs neither: no schema change, no migration, no registry change, no new bus channel.
- The table is append-only by design. A gist is one more versioned claim, with its own history.
- Old readers ignore it. `self_panel.py` and `orion/evals/self_sense.py` match `self:lived:` with a colon after `lived`, so `self:lived_gist:` never matches.

**Pairing rule.** The reader uses a gist only when its `evidence_refs` holds the entry id of the current answer row. A gist written for an older answer is stale and is not shown. So a gist always speaks for the answer next to it.

### 2. Producer: the gist hop (Hub, `curiosity_investigation.py`)

The gist hop reuses the fit hop's machinery. It is one more short writing turn by the same model, under the same GPU hold, after the answer turn.

- Runs for every evidenced `:LivedAnswer` whose `question_id` is a seed-pinned lived question, except `lived.voice` (#4096 renders that note whole). Non-pinned answers get no gist, because nothing renders one.
- Input: the answer text as mirrored (`mirrored_content`: the fit when one exists, else the full text).
- New prompt builder `build_answer_gist_prompt(text)` next to `build_answer_fit_prompt`, in `orion/curiosity/self_inquiry_prompt.py`. Plain words: "Here is the answer you wrote. Write the one or two sentences of it you most want to carry into every conversation. About 110 characters. Your own words. Reply with only those sentences." The call is the same `_generate` call the fit hop makes (`source=curiosity_self_gist`, its own `resume_key`). If the lane's model thinks by default, reasoning can eat the reply; the acceptance check below refuses an empty or reasoning-shaped reply, and the build PR confirms from one live hop that the reply is the gist and not reasoning text.
- New `accept_gist_text(raw, original)` in `self_inquiry.py`. It drops a leading meta line (`_FIT_LEAD_IN`) and quotes. It refuses: empty or error text (`looks_like_error_text`), fewer than 30 or more than 200 characters, and a reply where fewer than half its content words appear in the original (`FIT_MIN_WORD_OVERLAP`, the fit hop's same shape check). It never cuts. Refused means no gist row.
- Stored in the same per-run Redis hash as fits, field `gist:<question_id>`, tied to the source text by `fit_source_hash`. A retried turn does not redo it.
- Mirrored by `_mirror_lived_answer` right after the answer row, as a second publish on the existing `SELF_CONCEPT_HISTORY_WRITE_CHANNEL`. No gist stored means no gist row; the answer row is unchanged.
- Shares the fit hop's time budget (`SELF_FIT_TOTAL_SEC`, deadline margin, GPU-hold reserve) and runs after the fit, because it reads the fitted text. It does not count against `SELF_FIT_MAX_PER_RUN` (3). A self-inquiry run answers one question, so it adds one gist hop; an investigation run adds at most one per pinned answer it wrote. If time runs out, the gist is skipped and logged.
- Logs: `curiosity_self_gist_stored run= question_id= chars=`, `curiosity_self_gist_refused run= question_id= reply_chars= reason=`, `curiosity_self_gist_skipped run= reason=no_time_left`.
- Flag: `HUB_CURIOSITY_SELF_GIST_ENABLED=true` (Hub `.env_example`, `settings.py`, README). Off stops the hop. Nothing else changes.

**Backfill.** No code ever writes a gist. Until Orion's next answer to a question, that question shows no gist line. Reasons: (a) a head with a marker is still code choosing Orion's words, which is what this design removes; (b) the pinned floor re-asks each question about every 7 days, so the gap is short; (c) the answer stays eligible for the full-text pick, so a touched topic still gets Orion's words; (d) the trace lists `gist_missing` per turn, so the gap is visible. Missing question 1 offers the one-time Orion-written backfill instead.

### 3. Reader: `felt_state_reader._fetch_lived_answers`

- One more `IN` list in the same query for the `self:lived_gist:<qid>` concept ids. It still runs once per 5-minute cache.
- Each answer dict gains `entry_id`, `question_text` (from the seed YAML, already loaded by `_pinned_lived_concept_ids`), and `gist` (string, or `""` when missing or stale by the pairing rule).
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

Additive. `GroundingCapsuleV1` has no `extra="forbid"` (same reasoning as `core_pages`, thought.py:128), so an old reader drops the fields and an old producer sends none. Registry entry is unchanged in name; the build PR runs `scripts/check_schema_registry.py`.

The capsule `provenance` dict gains `provenance["lived"]`, the per-turn trace (section 7).

### 5. Consumer: cortex-exec and the prefix

- `apply_lived_self_to_ctx` no longer writes into `orion_identity_summary`. It hydrates the lane, then sets `ctx["orion_lived_gists"]` (answers with a gist, in seed order). It still strips any lived marker line from `orion_identity_summary`, so an old cached line cannot linger.
- `_lived_answer_lines`, `_LIVED_ANSWERS_CHAR_CAP` and `_LIVED_ANSWER_MIN_CHARS` are deleted. The 800 cap is gone, not raised.
- The #4138 carry-over in `_project_identity_from_beliefs` becomes dead code (no lived line is on the list to carry) and is removed in the same patch. Its regression test is rewritten to assert the lived block reaches WHO YOU ARE through the capsule.
- **The `[:4]` issue goes away.** Lived lines are no longer in `orion_identity_summary`, so `fallback_chat_stance_brief`'s `[:4]` sees the self-definition and authored lines again, as before #4138. A test pins it: on an identity turn with 7 gists and a full answer on ctx, `active_identity` holds the self-definition line and no lived text.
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

- Model-replay eval extraction (`orion/evals/model_replay/extract.py:104`) copies `_lived_answer_lines`' shape today. It moves to the new block.

### 6. Relevance pick (cortex-exec, new `app/lived_relevance.py`)

Runs inside `assemble_stance_grounding` (grounding_capsule.py:164), concurrently with PCR phase 3, before `build_grounding_capsule`.

1. **Candidate text per answer:** `question_text + "\n" + gist` (question text alone while the gist is missing). Per the probe, the question text matched best and the full answer worst. The gist adds Orion's own words in a short form.
2. **Candidate vectors** are embedded through `orion.introspect.semantic_index.embed` and cached in-process, keyed by `content_hash` of the candidate text. They change about once a week per question.
3. **Message vector:** one embed of `ctx["user_message"]` per turn, timeout 1.0 second. On timeout or error: no full answer, reason `embed_unavailable`. The turn never waits longer.
4. **Center vector:** the mean of 300 recent Hub user-message vectors, built by cortex-exec itself in a background task on first need. It reads the newest 300 `chat_history_log` prompts (`source='hub_orion'`) through the felt-state database URL it already has, embeds them, and stores only the mean, model name, n and build time in Redis key `orion:lived_relevance:center:v1` (TTL 7 days, `SET NX` lock so two processes do not both build). Until the center exists: no full answer, reason `center_warming`. No operator step.
5. **Score** = dot product of the centered, renormalized message vector and candidate vector (`resonance_similarity.center`). Best candidate wins.
6. **Threshold:** `LIVED_RELEVANCE_MIN_SCORE = 0.30`, a constant in `lived_relevance.py`. It sits above the real-message top-1 p95 (0.278) and below the related p10 (0.418) from the probe. The value is tied to the center vector and the candidate text. It is re-fit by the eval when either changes, for example when the gists first arrive.
7. If the best score is at or above the threshold: `ctx["orion_lived_full"]` gets that answer's stored content (already fitted to 1,200 by the fit hop; a rare unfitted row is cut at a sentence by `fit_to_budget`, the existing reading rule, and the trace says `full_cut=true`). Otherwise nothing.
8. Flag: `LIVED_RELEVANCE_ENABLED=true` (cortex-exec `.env_example`, `settings.py`, README), plus `LIVED_RELEVANCE_EMBED_URL=http://orion-athena-vector-host:8320/embedding`. Off: reason `disabled`, gists still render.

**No word lists.** The pick uses meaning only. It does not use `_is_identity_sensitive_turn` or `_TECHNICAL_TURN_PATTERNS`, which are word lists already in chat_stance.py. No new word list anywhere. The gist acceptance check compares the gist with the answer's own words; it has no fixed vocabulary.

**Metric quality gate for the relevance score.**

1. *Provenance.* Producer: `lived_relevance.score_candidates` (new). Inputs: vector-host `/embedding` vectors for `ctx["user_message"]` and for each candidate text, and the center from Redis. Nothing else.
2. *Independence.* The score feeds one consumer: the choice of at most one full answer. It is not combined with another metric. It shares the embedder with recall's lived memory and reading resonance, but uses a different corpus and a different consumer. Recall does not index `self_concept_history`, so the two never choose the same text.
3. *Theory anchor.* Dense retrieval with a bi-encoder (bge-large) ranks texts by cosine of their embeddings. bge's raw vectors are anisotropic (they share one dominant direction), so raw cosine has no low value for unrelated pairs. Mean-centering removes the shared direction (Mu and Viswanath 2018, "All-but-the-Top"). The repo already relies on this in `resonance_similarity.py`.
4. *Live sanity.* Done above. Raw: rest value 0.66, never calm, rejected. Centered: calm value about 0.09; unrelated test messages 0.03 to 0.11; related test messages p10 0.418 with question text. Not flat, not saturated, returns to calm.
5. *Existing mechanism.* `semantic_index.embed` and `resonance_similarity.center` are reused. No lived-answer relevance exists today. Recall's lived memory covers a different corpus.
6. *Reversibility.* A constant, a flag, and a Redis key. No schema default or training data depends on it. Removing it means deleting one module and one capsule field.

### 7. Trace: which lived lines reached each turn

**Per turn, in cortex-exec's log:**
`lived_answers_turn corr=<id> hydrated=7 gists=6 gist_missing=lived.becoming full=lived.care score=0.412 threshold=0.30 reason=chosen`

`reason` is one of: `chosen`, `below_threshold` (with the best score and its question id), `embed_unavailable`, `center_warming`, `no_answers`, `disabled`.

**Per turn, durable:** the same fields sit in `capsule.provenance["lived"]`. Hub's `emit_motor_boot_hop` gets one new argument and writes it into the `motor_boot` hop's `summary["lived"]` in `cockpit_turn_sighting`:

- Capsule present: `{"carrier": "capsule", "hydrated": 7, "gists": [...], "gist_missing": [...], "full": "lived.care" | null, "score": 0.412, "best": "lived.care", "threshold": 0.30, "reason": "chosen"}`
- No capsule on this turn (unified grounding off, or a path that builds none): `{"carrier": "none"}`.

This tells the three cases apart. **No carrier**: `carrier=none`. **No answers**: `carrier=capsule, hydrated=0, reason=no_answers`. **Answers but none shown**: `hydrated>0` with empty `gists` and `full=null`, and the reason says why.

The motor prompt itself, stored on the same row, is the cross-check: the block header and the `- <slug> (` lines in WHO YOU ARE must match `summary.lived.gists`.

### 8. Prompt budget, checked against the real motor prompt

Sizes:

- Gist line: up to 200 characters of gist plus about 30 of label. Seven lines: at most 1,610, typical about 980 (seven gists of about 110 characters).
- Block header: about 70.
- Full answer: header about 90, text at most 1,200. At most 1,290.
- Lived block worst case: about 2,970 characters (about 740 tokens at the repo's 4 characters per token, `orion/fcc/context_budget.py`). Typical turn: about 1,050. A turn with a full answer: about 2,340.
- Today's cap is 800. The worst-case increase is about 2,170 characters, about 540 tokens.

Real motor prompts, last 300 `motor_boot` rows (2026-12-02): median 36,535 characters, p90 107,073, p99 120,942, max 121,790. WHO YOU ARE today is about 3,770 characters.

- Chat lane, 131,072 tokens: `max_context_chars` = 524,288 characters. The worst case adds 0.6 percent of the window. The largest real prompt plus the worst-case block is 124,760 characters, 24 percent of the window, and about 41 percent of the lane's auto-compact point (about 76k tokens, `autocompact_trigger_tokens`).
- Agent lane, 32,768 tokens (value from the 2026-09-03 note in `context_budget.py`; today's value UNVERIFIED): 131,072 characters. The largest real prompt already uses 93 percent of it before this change. The worst-case block adds 1.7 percentage points, to 95 percent. `fcc_motor` refuses a prompt at or over the window, so the build PR reads the live pool-state window and reports how many of the last 300 prompts would cross it with the block added. If any would, the full answer is skipped on that lane (reason `lane_budget`) and the gists still render.
- A full answer comes in on about 3 to 5 percent of turns, so the average cost is close to the typical 1,050.

## Files likely to touch

- `orion/curiosity/self_inquiry.py`: `accept_gist_text`, `build_lived_gist_history_write`, `lived_gist_concept_id`.
- `orion/curiosity/self_inquiry_prompt.py`: `build_answer_gist_prompt`.
- `services/orion-hub/scripts/curiosity_investigation.py`: the gist hop next to `_fit_run_answers`; second publish in `_mirror_lived_answer`.
- `services/orion-hub/.env_example`, `settings.py`, `README.md`: `HUB_CURIOSITY_SELF_GIST_ENABLED`.
- `orion/substrate/felt_state_reader.py`: read gist rows, pairing rule, `entry_id`, `question_text`.
- `orion/schemas/thought.py`: `LivedGistV1`, `LivedFullAnswerV1`, two capsule fields.
- `services/orion-cortex-exec/app/chat_stance.py`: new `apply_lived_self_to_ctx`; delete `_lived_answer_lines`, the 800 cap, and the #4138 carry-over.
- `services/orion-cortex-exec/app/lived_relevance.py` (new): candidate cache, center build, score, pick, trace dict.
- `services/orion-cortex-exec/app/grounding_capsule.py`: call the pick concurrently with PCR phase 3; fill the capsule fields and `provenance["lived"]`; log line.
- `services/orion-cortex-exec/.env_example`, `settings.py`, `README.md`: `LIVED_RELEVANCE_ENABLED`, `LIVED_RELEVANCE_EMBED_URL`.
- `orion/harness/prefix.py`: render the lived block in WHO YOU ARE.
- `orion/hub/cockpit_emit.py`, `orion/cockpit/builders.py`, `orion/hub/turn_orchestrator.py`: `summary["lived"]` on the `motor_boot` hop.
- `orion/evals/model_replay/extract.py`: new block shape.
- Tests next to each; eval `services/orion-cortex-exec/evals/run_lived_relevance_eval.py` (new).
- Not touched: `orion/bus/channels.yaml`, `config/integration/organs.yaml`, any SQL migration. The gist hop is part of the curiosity organ's existing run and writes through the existing channel. `scripts/check_integration_seam.py` should pass unchanged.

## Non-goals

- No code-written gist, ever. No head-with-marker fallback.
- No change to the full answer text Orion writes, or to the fit hop.
- No gist for non-pinned lived answers, the self-definition, or `lived.voice`.
- No more than one full answer per turn.
- No keyword or topic routing. No use of the existing identity-turn word lists.
- No new Chroma collection. Seven candidates are scored in memory.
- No lived block for paths that build no grounding capsule. They show `carrier=none` in the trace. The unified turn is the chat path that matters.
- No change to the stance step's inputs (missing question 4).
- No UI panel in this design. The cockpit `motor_boot` hop is the debug surface.

## Acceptance checks

1. `accept_gist_text`: accepts a 110-character reply; refuses empty, error text, 29 characters, 201 characters, and a reply that shares under half its content words with the answer; never returns a shortened string (tests).
2. Gist hop: runs only for pinned lived answers other than `lived.voice`; a retried turn with the same answer text does not run it again; the flag off runs nothing (tests with a fake `_generate`).
3. Mirror: an answer with a stored gist publishes the answer row, then a gist row with `concept_id=self:lived_gist:<qid>` and the answer's entry id in `evidence_refs`; no stored gist publishes only the answer row (test).
4. Reader: a gist row whose `evidence_refs` names an older answer is treated as missing (test). Order is seed-YAML order (test).
5. Real path (the one #4138 tests: `ensure_chat_stance_pipeline_ctx` -> `build_grounding_capsule` -> `_format_grounding_self_block`): with 7 answers and 7 gists, WHO YOU ARE holds all 7 gist lines in full, in seed order, and no lived line is in `identity_summary` (test). With 6 gists, 6 lines render and the trace lists the missing one (test).
6. `[:4]`: `fallback_chat_stance_brief` on an identity turn with gists and a full answer on ctx keeps the self-definition in `active_identity` and holds no lived text (test).
7. `lived.voice` with #4096 present: renders once, as the voice note; no gist line and no full pick for it (test).
8. Relevance, with fake vectors: score at threshold picks; just below picks nothing with reason `below_threshold`; embed timeout gives `embed_unavailable` within 1.0 second; no center gives `center_warming` (tests).
9. Trace: `summary["lived"]` on the `motor_boot` hop for a capsule turn, and `{"carrier": "none"}` for a turn with no capsule (test).
10. Eval `run_lived_relevance_eval.py` (periodic, needs vector-host). Committed fixture with no real messages: 21 related messages written from the question themes, 14 related messages that avoid every content word of their question, and 20 unrelated messages (code, weather, errands). Pass: related top-1 above threshold on at least 17 of 21, and at least 9 of 14 on the no-shared-words set; unrelated fire on at most 1 of 20; unrelated median score at most 0.12 (calm state). A live read-only mode reports, as counts only, the fire rate over the last 300 Hub messages; pass is between 1 and 15 percent. Below 1 percent means the lane is dead; above 15 percent means the threshold or center is wrong.
11. Budget: the build PR prints the lived block size on a fixture with 7 gists of 200 characters and a 1,200-character full answer (at most 3,000 characters), and the lane-window count from section 8.
12. Live, after deploy, in order: a `curiosity_self_gist_stored` log line; a `self:lived_gist:` row in `self_concept_history`; a `motor_boot` hop with `summary.lived.gists` non-empty and the matching lines in its prompt; within a week, a `motor_boot` hop with `reason=chosen`. Until then the live path is UNVERIFIED.

## Proposal mode

- **What changes.** Every chat turn carries all seven of Orion's short lived answers in Orion's words, and at most one full answer when the turn's meaning is close to it. Orion writes one extra short reply after each pinned lived answer.
- **Data touched.** Written: `self_concept_history` rows `self:lived_gist:*` through the existing channel; one Redis key per run field (existing fit hash); one Redis key for the center. Read: `self_concept_history`, the newest 300 Hub user prompts (`chat_history_log`) to build the center.
- **Privacy boundary.** User-message text is embedded and discarded. Only the mean vector is kept, in Redis, never in the repo (the repo is public) and never in logs. Logs and the cockpit trace hold question ids, scores and counts, never message text. The eval fixture holds no real messages. Gists are Orion's words and go where Orion's answers already go.
- **Trace that proves it worked.** Acceptance check 12.
- **Dangerous failures.** (a) A wrong full answer on an unrelated turn pulls the reply toward self-talk. Guard: centered threshold measured on real messages, one answer at most, and the live fire-rate band in the eval. (b) A gist says something the answer does not. Guard: the word-overlap check and the pairing rule. (c) A full answer pushes an agent-lane prompt over its window. Guard: the `lane_budget` skip. (d) The gist hop takes GPU time in heat. It is one short reply per weekly answer, inside the existing hold and time budget.
- **Turn off or roll back.** `HUB_CURIOSITY_SELF_GIST_ENABLED=false` stops new gists. `LIVED_RELEVANCE_ENABLED=false` stops full answers; gists still render. Full rollback: revert the build PRs. Gist rows stay as history; old readers ignore them.

## Recommended next patch

Three small build PRs, in this order.

1. **Producer.** Gist hop, `accept_gist_text`, gist rows, Hub flag, tests 1 to 3. Nothing reads the rows yet, so the prompt does not change. This can go now; it does not depend on #4138.
2. **Consumer.** Reader pairing, capsule fields, prefix block, delete the 800 cap and the #4138 carry-over, `[:4]` test, `lived.voice` guard, `motor_boot` trace, tests 4 to 7 and 9. Build after #4138 merges. Deploy when at least 5 of the 7 questions have a gist (about a week after patch 1), so the prompt does not lose lived lines in the gap. `Fixes #4136`.
3. **Relevance.** `lived_relevance.py`, center build, threshold, cortex-exec flags, test 8, the eval (check 10), and the budget check (check 11). Re-fit the threshold on question + gist text once gists exist, before merge.
