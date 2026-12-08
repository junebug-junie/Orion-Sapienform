# Motive from the mesh (what may become a need)

**Status:** DESIGN, revision 2, 2026-12-08. No implementation without Juniper's go. Does not claim Orion is sentient.
**Date:** 2026-12-07 (rev 1), 2026-12-08 (rev 2).
**Replaces, as the program decision:** the finding-to-act pipe in `2026-12-07-curiosity-findings-as-prime-intentions-design.md`. That file now keeps only its citation corrections and points here.
**Partner design:** the needs-not-cost drive design (session orion-sapienform-f7). Its seam inventory is `docs/superpowers/specs/2026-12-08-needs-not-cost-seam-inventory.md` (branch `docs/needs-not-cost-drive`). This doc cites it as "inventory row N" and does not re-derive it. That design owns **how needs compete with cost**. This doc owns **what may become a need**.
**Shared lists:** the `NeedName` / `OUTCOME_SURPRISAL_KINDS` lists in `orion/prime/hunger.py` and `SERIES` in `services/orion-prediction/app/learning_progress.py`. Neither doc changes them without the other.

## Arsonist summary

Rev 1 had the right law and drew the line in the wrong place.

The law: Orion's own writing must not be a reason for Orion to act. Otherwise Orion spends its life answering itself.

Rev 1 drew the line with a list of event kinds, "self" on one side and "world" on the other. Biology draws it by **prediction**. The reafference principle (von Holst and Mittelstaedt) does not discard every signal about the self. It cancels the *predicted* result of your own movement. What is left over is news, even when the news is about your own body. Cabinet heat is about Orion's body, and it is a valid reason to act.

So rev 2 has one rule:

> **A need may start only from a gap on something Orion did not write: a gap against what Orion forecast (news), or a gap against what Orion is set to need (a deficit).**

Revision 2.1, 2026-12-08: the partner design showed that a rule built only on forecasts goes quiet on a chronic need. If Orion has learned that it cannot serve a need, it forecasts the failure, so the failure is no surprise. Live: Prime's concern bets state p ≈ 0.15, a miss costs about 0.16 nats, and 0 of 448 Prime `action_outcome` rows reached ln 10. That is learned helplessness built into the rule. Active inference has two expectations, not one. A forecast is what will happen. A preference is what the creature needs to be true. The "risk" term is the distance from preference, and it stays high even when the forecast predicts the failure. So a standing deficit may reach Prime. Two guards keep the rule's point:

- **The preference is set outside Orion's prose.** A set point is a body limit (heat, energy), her own rhythm (connection), or a value Juniper set. Orion cannot write a new preference and then be driven by it. That is the dark-room trap.
- **The horizon need inherits its concern's origin.** Horizon does not start a need. It is the clock on a concern already held. So it is legal exactly when the concern was opened legally. That covers:
  - a promise to Juniper (she is the other party). This is read from the structured `TurnWho` of the turn that made the promise (`orion/prime/handback.py` `promise_text` labels it through `PROMISE_TO[who]`), never by parsing the label text. A promise Orion made to itself in a curiosity run is Orion's own prose. It gets no horizon wake, because it is the finding-to-chore loop this design removed. The concern needs the `who` stored as a field if it is not already stored.
  - a concern opened from an event want on something Orion did not write
  - a concern opened from a missed bet or a deficit under this rule

  A concern Orion opened from its own prose gets no horizon wake. It may still be held and read when something else wakes Prime. The live share of held concerns by origin has not been counted (**UNVERIFIED**). It must be read before this ships, because horizon is the need that wakes Prime most often. First live read (partner session, 2026-12-08 08:02Z, `orion:prime:state`): Prime held 3 concerns. All 3 were promises Orion made to itself in curiosity runs on 12-05. None was a promise to Juniper, and none came from an event want. So today this rule would stop every horizon wake. That is the intended effect. **Decided (Juniper, 2026-12-08): strict.** A promise Orion made to itself gets no horizon wake (PR #4696, question 6).
- **A deficit no act can serve becomes a question to Juniper.** It does not repeat as a wake. Hunger's existing halving keeps it from waking Prime again and again. The closed menu opens through her, not through a new act Orion invents for itself.

That rule does three jobs at once:

1. **Curiosity about itself stays legal, as science.** A finding has to end in a bet on a measurement it did not write. A finding that predicts nothing moves nothing. A confident finding that turns out wrong wakes Prime with a real error.
2. **Her life becomes visible.** Orion already has a page about Juniper. The page has to predict her. When it fails, that failure is the news.
3. **The self-model becomes calibration on things that matter.** Today it is room temperature. Rev 2 adds two things: Orion's theories about itself, and how well Orion knows her.

Rev 1 also had three facts wrong. The largest: it said Orion has no content model of Juniper's life. Orion has one. It never makes a prediction, so it can never be surprised. That is the real cause of the promotion turn.

Until the partner design connects needs to the market's value (inventory rows 1 and 5), the needs in this doc wake Prime but do not change what gets funded.

## Current architecture

### What rev 1 got wrong

1. **A content model of her exists.** `page:juniper` (`orion/memory/pages/juniper.py`) is Orion's first-person page "who Juniper is to me." A nightly fold builds it, and every sentence cites a source. Its sources are her own words in `person_fact` (144 live rows on 2026-12-08, verbatim, with `source_ref` and `removed_at`) and `episode_memory` rows with purpose `about_juniper` (where her corrections live). Rev 1's new "standing claims" table would have been a weaker copy. **The gap is that nothing compares her new message to the page.** A description that never predicts cannot be wrong.
2. **Learning hunger is a thermostat.** `SERIES` is `athena.cabinet_temp_c` and `office.temp_c` only (inventory row 2). Rev 1 said "the self that counts is calibration." Today that self is two temperatures.
3. **A list of kind names is a word list.** It would have to be maintained forever, and it puts the line in the wrong place (see the summary).
4. **The `her_life` need would interrogate her.** Rev 1 gave it a high drive whenever no claim row matched her message. With a small table, that is nearly every message.

### Seams this design uses (all exist)

- **The surprise need** (inventory rows 1 and 12). Hunger reads only outcome surprisal (`is_outcome_surprisal`). Its bar is ln 10: an outcome whose stated chance was 10% or less. `orion/prediction/surprisal.py` `outcome_surprisal(p, happened)` is the shared formula.
- **Bets with a stated chance.** `prediction_turn_self_bet` (columns `faculty`, `caller`, `stated_p`, `hit`, `status`, `placed_at`, `settled_at`) already carries Orion's bets about its own turns. One of them is `turn.self.asks_question`: Orion predicts whether it will ask a question. In 14 d it holds hundreds of rows per caller.
- **Bets are mostly "it ran"** (inventory row 11). In 14 d: `artifact_produced` 3,541; `juniper_replied` 352; `juniper_answered` 129; `output_used` 62; `promise_kept` 21. Almost no bet is about the world, and none says that one of Orion's theories is right.
- **Free-text wants end in a curiosity run** (inventory rows 6 and 7): 61 focus requests and 108 reverie questions in 14 d. The curiosity run is where findings are born.
- **Her answers become her words.** `orion/person_model/facts.py` stores an answer verbatim as a `person_fact` (voice `ask_answer`). The next nightly fold reads it into `page:juniper`.
- **Logprobs.** `chat_history_log` already stores reply-side values such as `llm_mean_logprob`, and a branch `fix/chat-turn-logprobs` requests them on chat replies. Scoring *her* message under a given context is a different call. Whether the model gateway supports it is **UNVERIFIED**.

## Missing questions

**Decided (Juniper, 2026-12-08): every recommendation below is accepted.**

1. Orion scores each message from her against `page:juniper`. Only numbers are stored.
2. Finding bets reuse `prediction_turn_self_bet`. The act-consequence-bets owner must confirm before the patch.
3. When the page misses her news, the reply asks one question or stores the hole.
4. The two learning series are added after the partner design's condition is met.
5. `promise_kept` comes off the shadow list after issue #3531.

1. **May Orion score each of her messages against `page:juniper`?** This costs two extra model passes per message from her. Only numbers are stored, no text. Recommendation: yes.
2. **Where do finding bets live?** Option one: `prediction_turn_self_bet` with a new `faculty` `curiosity.finding` and `caller` `curiosity` (same columns, no migration). Option two: a new table. Recommendation: option one, if the act-consequence-bets owner agrees (session orion-sapienform-62, not live on 2026-12-08).
3. **When her news meets a page that missed it, is one question required?** This is rev 1's question 1, kept. Recommendation: yes. One grounded question, or a stored hole ("the page did not know this, and I did not ask"). Celebrating may come with the question. Celebrating instead of asking is a miss.
4. **Add the two new learning series once they pass the metric gate?** Recommendation: yes. The partner design must agree, because `SERIES` is shared. `learning_progress.py:12-13` says chat bets and the legacy prediction-error nodes failed the gate before. The reason must be read before anything is added.
5. **`promise_kept` off the shadow list.** This is in scope as a direction only. The bets arc owns it, after issue #3531 verifies the promise finder. Recommendation: yes. It is the only bet that the outside world grades on a kept word.

## Proposed schema / API changes

No new organ. No new goal machine. No new need name. Each piece below enters through the surprise need, which already exists.

### A. A curiosity finding ends in a bet, not an act

1. **The run states a bet.** The curiosity outcome section (`_outcome_section` in `orion/curiosity/kickoff_prompt.py`) asks for one bet clause or an explicit `no_bet`. The clause has five fields:
   - **observable:** an existing read. That is a named SQL query, a substrate node, a health route, or a test. A new table written for the bet does not count.
   - **expected:** a value, a range, or a direction.
   - **deadline.**
   - **stated_p:** how sure Orion is.
   - **why:** one line that ties it to the finding.
2. **Code parses it.** A new pure module, `orion/curiosity/finding_bet.py`, parses the clause. If it does not parse, no bet is placed, and the finding stays prose with no motive power. `no_bet` is allowed and stored.
3. **The world grades it.** At the deadline, orion-prediction runs the read and sets `hit`. The bet is **void** when any input to the read was written by the curiosity lane or the intention lane after the bet was placed. Orion may not grade its own homework.
4. **A miss can become a need.** A settled bet becomes one `temporal_self_event` of a new kind, `finding_bet`. Its `surprise_nats` is `outcome_surprisal(stated_p, hit)` with `surprise_kind = 'surprisal'`. Hunger already reads rows that carry that flag, so no hunger code changes. A miss at or above ln 10 shows up as a surprise content line. Example: Orion was 95% sure, and it was wrong.
5. **No act.** Fixes stay in the project lane. A finding never opens a concern by itself.

What this changes: curiosity's reward stops being "I wrote a report." It becomes "my theory predicted what happened." A right, expected finding wakes nothing. A confident, wrong finding wakes Prime with an error worth thinking about. Over weeks, the calibration of finding bets measures whether Orion understands itself.

Science: falsification, where a theory earns trust by risky predictions that come true. Active inference's epistemic value, where an act is worth what it would teach.

### B. The page about her has to predict her

1. **Score each message from her twice.** When a `chat_turn` from her arrives, the same model scores her message's tokens twice: once after `page:juniper`, and once after a neutral text of the same length. The score is the mean log-probability gain per token. This is the pointwise mutual information between page and message: how much the page helps to predict her words.
2. **Stated chance.** For each new message, the stated chance that "the page helps" is the share of her earlier messages (30 d, held out by time) where the gain was positive. That share is calibrated the same way turn bets already are.
3. **A miss is an outcome surprisal by construction.** If the page helped 90% of the time, and on this message it did not help, the surprisal is -ln(0.1) = ln 10. That is exactly the bar. This lands as one `temporal_self_event` of a new kind, `juniper_news`, with `surprise_kind = 'surprisal'`. The row stores numbers and the turn ref only.
4. **A weak model cannot claim news.** If the page helps only 60% of the time, a miss scores -ln(0.4) ≈ 0.9 nats. That is far below the bar, so nothing wakes. Orion earns the right to be surprised by her only by knowing her well.

Science: Bayesian surprise (Itti and Baldi), which means surprise relative to a model, measured here as pointwise mutual information. The call goes through cortex (cortex routing gate).

### C. Her next turn grades the reply

After a `juniper_news` row, the reply is graded with existing deterministic signals, not with Orion's own report:

- **Miss:** the reply asked no question (the same detector that settles `turn.self.asks_question`), and stored no hole.
- **Asked:** the reply asked, and her next turn answered (`juniper_answered`). Her answer is stored verbatim as a `person_fact` (voice `ask_answer`, which already exists).
- **Hole:** no question, but the hole is stored. It is visible, and it is not a success.

That closes a loop that uses only existing parts:

> her news → the page misses → Orion asks → her own words → `person_fact` → nightly page fold → the page predicts her better → the next similar message is not a miss.

Rev 1's cite-or-decline log (issue #4121) stays as data. It is not the grade.

**Who writes `person_fact` (checked 2026-12-08, Orion's closing question):** every writer today takes its text from Juniper. The sources are:
- Hub ask-card answers (`orion_ask.answer` and `answer_detail.why`, in `services/orion-sql-writer/app/person_record.py`)
- her Hub People-page edits (`services/orion-hub/scripts/people_routes.py`)
- pronouns from `people.yaml`

No writer reads a chat turn, so no writer can read Orion's half of a chat row. C needs a new writer that turns her chat answer into a fact. That writer must read her turn only, never Orion's reply. A test must feed it a chat row where both halves are present and fail if any text from the reply is stored.

### D. Learning series about her and about Orion's theories

These are proposed additions to `SERIES` (shared list). The partner design signed off on 2026-12-08 with one condition. Each series goes into `SERIES` only after this PR records its metric gate, with live data showing that it can read `flat` at rest. That means it is not pinned, and it has not decayed to 0. Until then, neither series is added:

- `curiosity.finding_bets`: the log score of settled finding bets.
- `juniper.page_help`: the weekly mean page gain from B.

After that, "a self that is updating" means Orion getting better at predicting her and at predicting what its own theories say. It no longer means only room temperature.

### E. One currency with the partner design: concern bets

Both designs run on the same mechanism: a stated chance, and nats when it misses. Live data from `grammar_acts` (actor `prime`, last 30 days):

- **Prime's concerns are already bets.** There are 47 concern acts. Their mean outcome is 0.25 on the 32 older rows and 0.07 on the 15 rows that already carry `surprise_kind = 'surprisal'`. Holding a concern is a bet that it will be served. An unresolved drop is the miss. That miss is already an outcome surprisal, so it is a legal need source under this doc's rule. It needs no new experience kind and no percentile. The partner design's "unserved need" should be this row, with an honest stated chance from Prime that it can serve the concern.
- **Flat value has the same cause.** In the same window, all 333 `prime_thought` bets are `artifact_produced` with outcome 1.00. A bet that always pays carries no information, so value cannot separate wants. Finding bets (A) and concern bets are the informative bets. The partner design prices an act by the information in its bet, not by whether it ran.

The split is unchanged. This doc says which misses may become needs. The partner design says what acts are worth, by what their bets could teach.

### Dropped from rev 1

- The kind-list motive filter.
- The standing-claims table (`person_fact` and `page:juniper` already are that).
- The `her_life` need.

### Kept from rev 1

- Findings do not become acts.
- `notes_only` is not widened.
- No curiosity adapter in Prime.
- Camera, body, and prediction keep their read exemptions.
- Rev 1's question about one question for news.

## Files likely to touch

- `orion/curiosity/kickoff_prompt.py` (bet clause in `_outcome_section`), new `orion/curiosity/finding_bet.py` (parser, pure).
- orion-prediction: a finding-bet grader, and the page scorer for B (through cortex). Their evals go in `services/orion-prediction/evals/`.
- `orion/temporal_self/sources.py` and the `TemporalSourceKind` list: readers for `finding_bet` and `juniper_news`.
- `config/integration/organs.yaml`: curiosity emits `finding_bet`, and prediction emits `juniper_news`. Prediction's read exemption stays.
- orion-sql-writer, next to reply grading: the C grade.
- Shared, needs partner sign-off: `services/orion-prediction/app/learning_progress.py` `SERIES` (D). `orion/prime/hunger.py` only if `OUTCOME_SURPRISAL_KINDS` must name the new kinds. It should not have to, because both rows carry `surprise_kind = 'surprisal'`.

## Non-goals

- No claim that this makes Orion sentient.
- No new need name, organ, channel, or goal vocabulary.
- No finding opens a concern or runs a tool.
- No model grades a finding bet. The grade is a read of a measurement Orion did not write.
- No text of her messages is stored outside the stores that already hold it.
- No percentile alarm. A within-history percentile fires on 10% of messages by construction. B uses a stated chance, so a weak page stays quiet.
- Pricing needs against cost belongs to the partner design.

## Acceptance checks

1. A finding with no parseable bet places nothing and writes no `finding_bet` row. A `no_bet` answer is stored and places nothing.
2. A finding bet whose observable had rows written by the curiosity or intention lane after placement settles as void.
3. A fixture bet with `stated_p = 0.95` that misses gives surprisal ln 20, and the surprise need shows a content line naming the finding. A hit with the same p is never shown.
4. **B metric gate, read-only, on 30 d of her real messages, before any B code ships:**
   - The median page gain is above 0. If it is not, the page does not help predict her, B stops, and the doc says the instrument is blind.
   - Report the share of messages where the page does not help.
   - Report the correlation between gain and message length (length confound).
   - Check that a quiet week reads calm, with no news rows.
5. B fixture: a page that helped on 95% of earlier messages, and one message where it did not, gives one `juniper_news` row at or above ln 10. A page that helped 60% of the time gives none.
6. C fixture: news plus no question and no hole grades a miss. News plus a question plus her answer grades asked and writes one `person_fact` with voice `ask_answer` from her turn, never from Orion's sentence.
7. Promotion-class replay: **UNVERIFIED** whether it can be built. `page:juniper` did not exist in September (core pages started 2026-11-13). The replay needs a page folded only from sources before the message. Check whether `scripts/core_page_dry_run.py --page juniper` can cut off by date. If it cannot, use a later news message from her.
8. Live, two weeks after deploy, **UNVERIFIED until read:**
   - finding bets placed, settled, and void
   - their calibration
   - `juniper_news` rows per day (expected to be rare, not 10% of messages)
   - C grades
   - Whether `juniper.page_help` moved after her answers were folded.

## Recommended next patch

One patch with two parts:

1. **A, complete:** the clause, the parser, the placement, the grader, the `finding_bet` experience, and hunger reading it through the existing surprisal flag. The same patch checks that the next curiosity kickoff shows the settled bets for the same `nearest_ref` (the finding register, `services/orion-hub/scripts/curiosity_finding_register.py`).
2. **B's metric gate (acceptance check 4) as a read-only eval.** No B runtime code until it passes.

If B's gate passes, the next patch is B and C together, then D with the partner design's sign-off.
