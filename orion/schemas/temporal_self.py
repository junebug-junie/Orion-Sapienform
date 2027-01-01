"""Temporal Self: Orion's own day as a chronology of arcs (PR #2369 rev 4, patch 2).

Stored models only. Nothing here is a bus payload in v1, so these live in ``_REGISTRY``
(``resolve()``) and not in ``SCHEMA_REGISTRY``. The reducer that builds them is
``orion/temporal_self/`` (pure, no I/O, no LLM).

Every enum value below has a producer in ``orion/temporal_self/``. Values the spec listed
whose source is dead or missing on 2026-10-10 were dropped rather than kept as names with
no producer (see docs/superpowers/pr-reports/2026-10-10-temporal-self-chronology-reducer-pr.md):

* ``town_exchange`` / arc kind ``town``: zero ``aitown_chat_history_log`` rows since 09-17.
* ``unresolved_percept`` (1 row ever), ``attention_worthy_sighting`` (walkway not live).
* ``prior_revision`` / ``peer_ask``: FalkorDB reads, deferred to the patch-3 driver.
* ``situation_revision``: Redis keeps only the latest revision, no history to replay.
* ``immune_finding`` / ``drive_reading``: regulation lane, not here.
* ``ArcSelfModelSummaryV1``: acceptance check 9 requires reproducing the calibration
  script's 66.0% on the same rows first; those rows aged out (168 h retention). Not bound.

Seam S1 (2026-10-14) added ``presence_transition`` / arc kind ``company`` / closed reason
``source_stale`` once ``vision_presence_transition`` existed. Consumer-first rollout: these
models forbid unknown values, so every reader of frames/arcs (orion-thought, orion-hub) must
deploy before the producer (orion-durable-runs) folds a company arc.

Strain loop part 1 (2026-10-20, docs/superpowers/specs/2026-10-20-strain-loop-design.md) added
``arousal_transition`` / arc kind ``strain`` and ``episode_began_at``: the regulation step's own
level-change and cause rows (already in ``temporal_self_event``) become one arc per strain
episode. Same consumer-first rollout: orion-thought and orion-hub before orion-durable-runs.

Orion plays Zelda (2026-10-22, docs/superpowers/specs/2026-10-22-orion-plays-zelda-design.md
section F) added ``retro_play`` / arc kind ``play``: one finished Retro session
(``retro_play_sessions``, written by orion-hub) is one process arc, labelled with its deterministic
summary. Same consumer-first rollout: orion-thought and orion-hub before orion-durable-runs.

Episodes from the street (2026-10-23, walkway follow-ups spec PR #2763 item 1) added
``street_event`` / arc kind ``street``: a notable outside event (a published motion story that passed
Juniper's spot-check gate, a doorbell ring, a graded handoff that passed the street attention gate)
is one closed process arc, labelled "Outside (<camera>): ..." so it is never read as room company.
Same consumer-first rollout: orion-thought and orion-hub before orion-durable-runs.

``causes_now`` (2026-10-23, on the arc and its summary) follows the same order: every stored frame
carries it (``null`` on non-strain arcs), so an orion-thought or orion-hub still on older code
rejects the whole frame and the stance cue goes dark until they are rebuilt.

Felt state, "where Orion sees it" (2026-11-03, body economy design Organ 5,
docs/superpowers/specs/2026-10-23-organism-body-economy-design.md) added ``body_binding`` / arc kind
``binding`` and ``binding`` (``ArcBindingV1``) on the arc and its summary: the physiology node's own
rows (one per onset, bound-state change, keepalive and release of a body-economy constraint whose
price binds) become one arc per constraint episode. Same consumer-first rollout: every stored arc
and frame now carries ``binding`` (``null`` on other kinds), so orion-thought and orion-hub deploy
before orion-durable-runs.

Self-monitor organ patch 2 (2026-11-03, docs/superpowers/specs/2026-10-20-self-monitor-organ-design.md)
added ``faculty_status_changed`` / arc kind ``faculty``: the self_monitor node's own status-change rows
(already in ``temporal_self_event``) become one arc per stretch a faculty spends broken, unreliable or
miscalibrated ("my walkway grading broke on day X and came back on day Y"). ``episode_began_at`` holds
when the status began. Same consumer-first rollout: orion-thought, orion-hub and orion-dream before
orion-durable-runs.
"""

from __future__ import annotations

import logging
import re
from datetime import datetime, timezone
from typing import Any, Literal, Mapping, Optional

from pydantic import (AwareDatetime, BaseModel, ConfigDict, Field, GetJsonSchemaHandler, SerializerFunctionWrapHandler,
                      ValidationError, field_validator, model_serializer, model_validator)

_logger = logging.getLogger(__name__)

TEMPORAL_SELF_REDUCER_VERSION = "temporal_self.reducer.v1"

TemporalSourceKind = Literal[
    # process boundaries
    "chat_turn",
    "curiosity_run",
    # retired 2026-11-24 (reveries that ask, Patch 1): no producer; kept so history rows still parse
    "reverie_chain",
    "visual_run",
    "dream_cycle",
    "field_dominance_run",
    "attention_loop_raised",
    "attention_loop_verdict",
    # expectations and self-change
    "dream_hypothesis",
    # retired 2026-11-24 with the room-camera expectations: no producer; kept so history rows still parse
    "expectation_verdict",
    "action_outcome",
    # constraints
    "visual_deferral",
    "gpu_wait",
    # context (subject-less, bound by time or by reference)
    "metacog_observation",
    "consolidation_window_close",
    "attention_row",
    "vision_percept",
    "memory_episode",
    # the room camera's presence state machine (seam S1)
    "presence_transition",
    # the regulation step's strain level changes and cause rows (strain loop part 1)
    "arousal_transition",
    # one finished Retro (game) session, orion-hub's retro_play_sessions (Orion plays Zelda, F)
    "retro_play",
    # one note Orion stored while a person played (orion-hub retro_watch_look) that a line turn checked
    # against frames of the same moment and found to hold (game company patch 3, spec rev 4 section 8).
    # Opens/refreshes the sitting's play arc; the human_play retro_play row closes it. No salience.
    # ADDITIVE on TemporalNowItemV1 (forbid): deploy the now's readers (orion-thought, orion-hub, orion-mind,
    # orion-prediction) before orion-durable-runs writes the first retro_look event.
    "retro_look",
    # one notable outside (walkway / doorbell) event: story, ring, or gated handoff (PR #2763 item 1)
    "street_event",
    # debounced room arrival (vision_events event_type=room_arrival, issue #4537)
    "room_arrival",
    # Juniper has a Hub tab open / is paging around (substrate_hub_presence browse ping)
    "hub_browse",
    # the physiology node's binding-constraint rows (felt state: onset, change, keepalive, release)
    "body_binding",
    # Expecting (docs/superpowers/specs/2026-12-24-expecting-loop-design.md): one settled guess of Orion's, made with the
    # understanding picture (orion-prediction mind_expectation_result). Label: what I expected, and what came of it. A guess with an
    # act_id, and a forecast, carry no surprise here: the act or the forecast's own row has it. Experience only (no arc folds it).
    # ADDITIVE on TemporalNowItemV1 (forbid): deploy the now's readers (orion-thought, orion-hub, orion-mind) before
    # orion-prediction writes the first one.
    "expectation_result",
    # the self-monitor's held faculty status changes and keepalives (self-monitor organ patch 2)
    "faculty_status_changed",
    # one final office visit (sql-writer vision_office_session): labels the office company arc
    "office_session",
    # Orion's now, patch 1 (docs/superpowers/specs/2026-11-15-orion-integration-and-a-life-design.md
    # A1): experiences only. No arc folds them (arcs._fold_event falls through); they are read back
    # through GET /temporal-self/now. The spec's other three (intention_close, day_letter,
    # personality_choice) landed in patch 7a, below.
    # one finished reading: a closed hub.world_pulse_read act on the act ledger (grammar_acts)
    "reading_turn",
    # one scored exceedance forecast (orion-prediction prediction_exceedance), with its surprisal
    "prediction_surprise",
    # one Prime thought: a closed prime/infer act on the act ledger, its outcome note as label
    "prime_thought",
    # one finished randomised experiment run (orion-prediction prediction_effect_estimate, estimator
    # family_c_pooled_run): "I held my town sessions to see what they cost: GPU3 +x W, tier-1 +y s"
    # (Family C Experiment 1, docs/superpowers/specs/2026-11-16-family-c-first-experiment-economy-native.md)
    "experiment_result",
    # one night's day dream (orion-durable-runs dream_day, the day-dream spec Patch 2): the paragraph of what the
    # day was, and the ids of the memories Orion kept of it. Experience only (no arc folds it).
    # ADDITIVE on TemporalNowItemV1 (forbid): deploy the now's readers (orion-thought, orion-hub, orion-mind,
    # orion-prediction) before orion-durable-runs writes the first dream_day row (~01:00 Denver).
    "dream_day",
    # one reverie (orion-thought, reveries that ask Patch 1): a reverie_question row -- the question it left,
    # or why there was none, or why code refused it. Experience only (no arc folds it).
    # ADDITIVE on TemporalNowItemV1 (forbid): deploy the now's readers (orion-thought, orion-hub, orion-mind,
    # orion-prediction) before orion-durable-runs writes the first reverie_question event.
    "reverie_question",
    # Integration patch 7a (#3429): the last three organs emit. Experience only (no arc folds them).
    # ADDITIVE on TemporalNowItemV1 (forbid): deploy the now's readers (orion-thought, orion-hub, orion-mind,
    # orion-prediction) before orion-durable-runs writes the first of these events.
    # one intention closing: Prime's closed make intention:<concern_id> act (produced / not_produced)
    "intention_close",
    # one written day letter (orion_day_letter), its threads as related refs
    "day_letter",
    # one Prime choice the personality loop folded (personality_evidence, lane prime)
    "personality_choice",
    # Act consequence bets Patch 2 (#3953): one goal episode that got its verdict (field_goal_episode: completed /
    # failed / void, with the target's failure discount after it). Experience only (no arc folds it).
    # ADDITIVE on TemporalNowItemV1 (forbid): deploy the now's readers (orion-thought, orion-hub, orion-mind,
    # orion-prediction) before orion-durable-runs writes the first goal_episode event.
    "goal_episode",
    # Swing B slice 2: one closed project step (orion_project_step). Verdict is produced when the
    # step left a commit, not_produced when it did not. Experience only (no arc folds it).
    "project_step",
    # Layer A1 close (#4503): one daily clock census. The measure pass writes rhythm_clock_measure;
    # the chronicle reads one row per window_end. Experience only (no arc folds it). The payload
    # holds each clock's rate, spread, and phase so the now can perceive the census.
    "rhythm_measure",
    # Swing A (motive from the mesh, PR #4603): one settled curiosity finding bet (prediction_turn_self_bet,
    # faculty curiosity.finding). surprise_nats = outcome_surprisal(stated_p, hit), payload surprise_kind
    # 'surprisal', so Prime hunger reads it as an outcome surprisal. Experience only (no arc folds it).
    "finding_bet",
    # Issue #4257 (rhythm-topology design R35, PR #4204): one curiosity-replica thought, a CLOSED act of actor
    # curiosity.replica (a plan for a replica-arm run, or a reply thought to Prime) or curiosity.replica.answer (its
    # support / challenge / refuse to Prime). Label: the act's own outcome note. Experience only (no arc folds it).
    # ADDITIVE on TemporalNowItemV1 (forbid): deploy the now's readers (orion-thought, orion-hub, orion-mind,
    # orion-prediction) before orion-durable-runs writes the first replica_thought event.
    "replica_thought",
    # Body car Phase 4 (docs/superpowers/specs/2026-12-08-body-car-phase4-experience-spec.md section 4.3), organ
    # physical_body. Context kinds (arcs.CONTEXT_KINDS): bound to the arc open when they happened.
    # embodied_action: one CONSEQUENTIAL terminal embodied_action row (failure, timeout, safety stop, takeover, a gate
    # refusal of an Orion-source action, or a witnessed drive). A completed unwitnessed drive emits nothing.
    # Phase 6 (2026-12-09 spec 6.5, D4): every terminal row of an ADMITTED Orion-source move is one too, unwitnessed
    # included; a refusal with reason "admission:..." never is. session_ended body events are not emitted.
    # embodied_body_event: link_lost, a faulted session_opened, control_changed to RC_CONTROL / E_STOP, fault.
    # ADDITIVE on TemporalNowItemV1 (forbid): deploy the now's readers (orion-thought, orion-hub, orion-mind,
    # orion-prediction) before orion-durable-runs writes the first of these events (Phase 4 deploy step 1).
    "embodied_action",
    "embodied_body_event",
    # Body car free roam (docs/superpowers/specs/2026-12-25-body-car-free-roam-and-operator-panel-spec.md), organ
    # physical_body: one ended roam, built from its stored segments and the planner's decisions. Emitted when the
    # roam's last segment is stored. Context kind, ordered by stored_at like the two above.
    # ADDITIVE on TemporalNowItemV1 (forbid): deploy the now's readers (orion-thought, orion-hub, orion-mind,
    # orion-prediction) before orion-durable-runs writes the first of these events.
    "embodied_roam",
    # Code-review body-change awareness Patch 3 (docs/superpowers/specs/2026-12-05-code-review-body-change-awareness-design.md
    # section 3, issue #4463), organ memory: one written review brief, read from the SQL mirror body_change_review_event
    # (status written). Label is Orion's checked impact words, or "code record" when the brief kept none. Experience only
    # (no arc folds it). ADDITIVE on TemporalNowItemV1 (forbid): deploy the now's readers (orion-thought, orion-hub,
    # orion-mind, orion-prediction) before orion-durable-runs writes the first body_change_review event.
    "body_change_review",
    # Orion's wants (issue #4693, docs/superpowers/specs/2026-12-09-orions-wants-design.md): one act on one want,
    # in Orion's own words (orion_want_event: spoke | changed | dropped), with the turn it was said in. Experience
    # only (no arc folds it). ADDITIVE on TemporalNowItemV1 (forbid): deploy the now's readers (orion-thought,
    # orion-hub, orion-mind, orion-prediction) before orion-durable-runs writes the first orion_want event.
    "orion_want",
    # Rest mode (docs/superpowers/specs/2026-12-15-orion-rest-mode-design.md), organ body: one host of Orion's went to
    # rest, started waking, or is awake again. Written from the rest record by orion-durable-runs app/rest_transitions.py.
    # Experience only (no arc folds it). ADDITIVE on TemporalNowItemV1 (forbid): deploy the now's readers
    # (orion-thought, orion-hub, orion-mind, orion-prediction) before orion-durable-runs writes the first one.
    "rest_transition",
    # Prime presence Stage D (issue #5158), organ exploration: one finding of the explorers that came on Prime's agenda
    # (prime_agenda_item). It holds the finding's id and label; the content stays in exploration_finding. Only a deviation (an
    # unusual change a sentinel saw) also carries surprise_kind, surprise_nats and independent. Experience only (no arc folds
    # it). ADDITIVE on TemporalNowItemV1 (forbid): deploy the now's readers (orion-thought, orion-hub, orion-mind,
    # orion-prediction) before orion-durable-runs writes the first one.
    "exploration_finding",
    # A chore (docs/superpowers/specs/2026-12-18-orion-chores-design.md): one moment of an open GitHub issue
    # Prime may take (offered, refused, taken, review, blocked, done). Hub inserts the row (source_table hub).
    # Experience only (no arc folds it). No magnitude: salience NULL. ADDITIVE on TemporalNowItemV1 (forbid).
    # Deploy orion-thought, orion-prediction, and orion-mind first. Then orion-durable-runs, which can
    # put this kind on the now. Hub is last: it accepts the order and writes the first row. An older
    # now reader drops a chore item and keeps the rest of the now. It does not answer 422.
    # `done` is a verdict on this same kind, not a new kind. The chronicle adapter
    # drops a verdict it does not know and keeps the rest of that read. The sky,
    # the letter's organ roundup, the now, and catch-up read the stored row and
    # do not use that list. It does not answer 422.
    # An older Hub 422s the order; Prime retries.
    "chore",
    # Pursuits (docs/superpowers/specs/2026-12-25-orion-pursuit-design.md), organ pursuit: one moment of something Orion took up on
    # purpose (opened, picked_up, waiting, paused, starved, finished, let_go, stopped; turn_ended only for a turn that started by
    # itself). Not named "pursuit": every kind is also a graph node, and that name is the lasting one. Experience only (no arc folds
    # it). ADDITIVE on TemporalNowItemV1 (forbid): deploy the now's readers (orion-thought, orion-hub, orion-mind, orion-prediction)
    # before orion-durable-runs writes the first one.
    "pursuit_moment",
    # Map and ways (docs/superpowers/specs/2026-12-28-orion-map-and-ways-design.md), organ pursuit: one moment when a way is born,
    # rewritten, or rested (not one per use). Experience only (no arc folds it). Held from Curiosity while issue #5679 is open.
    "way_moment",
    # One moment of a fix picked from a written daily letter (orion/chores/letter_chore.py): offered, refused, taken,
    # review, nothing_to_fix, blocked, unclear, never_ran. Hub inserts the row (source_table hub). Experience only, no
    # magnitude: salience NULL. ADDITIVE on TemporalNowItemV1 (forbid): deploy the now's readers (orion-thought,
    # orion-prediction) and orion-durable-runs before orion-hub writes the first one.
    "letter_chore",
    # Juniper turned one of Orion's cameras off or on with Hub's button (orion/vision/camera_switch.py). Hub inserts the
    # row (source_table hub) after the camera itself confirmed. Experience only, no magnitude: salience NULL. ADDITIVE on
    # TemporalNowItemV1 (forbid): deploy the now's readers (orion-thought, orion-mind, orion-prediction) and
    # orion-durable-runs before orion-hub writes the first one. An older reader drops this item and keeps the rest.
    "camera_switch",
    # Feeling Patch 1 shadow transition (docs/superpowers/specs/2026-12-21-feeling-appraisal-quadrant-design.md):
    # one budgeted feeling transition (onset, escalation, valence_up, valence_shift, stagnation, recovered)
    # written by orion-durable-runs' feeling shadow node (source_table 'feeling'). Experience only (no arc folds it).
    # Feeling Patch 2: in the now, catch-up, explorers, Understanding and Attention. No quadrant region words.
    "feeling_transition",
    # The weekly integration measure (issue #3296, patch 3; docs/superpowers/specs/2026-12-22-integration-over-now-organs-design.md):
    # one row of integration_measure per 27-day window, could_not_measure included. Experience only (no arc folds it), no
    # magnitude: salience NULL. Kept out of GET /temporal-self/now, Prime catch-up and the explorers while attention winner
    # test (config/attention_win_test.json) is open.
    "integration_measure",
    # Issue #5348: one sitting in which Orion chose something outside Prime (personality_choice, lanes reading, curiosity,
    # outreach): one event per sitting, however many options they picked. Prime's own choices stay personality_choice.
    # Experience only (no arc folds it), no magnitude: salience NULL. Not shown to curiosity
    # (orion/temporal_self/now.py HELD_FROM_READERS). ADDITIVE on TemporalNowItemV1: an older reader drops the item and logs temporal_now_item_dropped, so deploy the now's readers
    # (orion-thought, orion-hub, orion-mind, orion-prediction) before orion-durable-runs writes the first one.
    "choice_sitting",
    # Recognize anyone (PR #5913), Juniper's yes of 2026-12-25. name_told: a turn carried a camera's name for somebody to Orion, once per
    # person and visit. name_correction: Juniper said a camera's name was wrong; taken back, the same row says so (revised in place).
    # Both hold private names. Experience only (no arc folds them), no magnitude: salience NULL.
    # ADDITIVE on TemporalNowItemV1: deploy the now's readers (orion-thought, orion-hub, orion-mind, orion-prediction) before
    # orion-durable-runs writes the first one.
    "name_told", "name_correction",
    # Juniper said who somebody was that no camera could name (a "Who is this?" card of the sitting, vision_who_told; her yes of 2026-12-29).
    # Taken back, the same row says so (revised in place). It holds private names. Experience only (no arc folds it), no magnitude: salience
    # NULL. ADDITIVE on TemporalNowItemV1 (forbid): an older reader of the now drops the item and keeps the rest, and Prime's catch-up
    # holds this kind back from an orion-mind that does not say it knows it (orion/temporal_self/catchup.py ASKED_FOR_KINDS): it stays
    # unread until orion-mind is new, so the deploy order does not matter.
    "who_told",
    # What one still picture showed when Prime asked a camera a question (docs/superpowers/specs/2026-12-25-prime-looks-design.md): the
    # camera, the time of the picture, the question and the answer, "could not tell" included. orion-durable-runs inserts the row when
    # orion-mind sends the answer (source_table prime_look). Experience only, no magnitude: salience NULL. No row while
    # PRIME_LOOK_ENABLED is false in orion-mind. ADDITIVE on TemporalNowItemV1 (forbid): deploy the now's readers (orion-thought,
    # orion-hub, orion-mind, orion-prediction) before the first one is written. An older reader drops this item and keeps the rest.
    "camera_answer",
    # Understanding Step 1b (docs/superpowers/specs/2026-12-16-mind-as-prime-faculty-design.md, "Where it appears"): one new
    # version of Orion's standing picture. The label counts claims and never quotes one, because Prime's picture is held back
    # on a share of thoughts. Experience only (no arc folds it), no magnitude: salience NULL. No row while
    # UNDERSTANDING_REACHES_PRIME_ENABLED is off or the attention winner test is open. ADDITIVE on TemporalNowItemV1 (forbid):
    # deploy the now's readers (orion-thought, orion-hub, orion-mind, orion-prediction) before orion-durable-runs writes one.
    "understanding_version",
    # One finished wonder sitting (docs/superpowers/specs/2026-12-25-orion-wonders-design.md).
    # Experience only, no magnitude: salience NULL. The label never quotes the page or a position.
    "wonder_sitting",
    # One day on which Orion looked back at things they did and said whether each was worth doing (docs/superpowers/specs/2026-12-24-ask-orion-
    # was-it-worth-doing-design.md). orion-durable-runs inserts the row itself (app/look_back_event.py, source_table look_back): the day and
    # the act ids, never a grade or a word of an answer. Experience only, no magnitude: salience NULL. ADDITIVE on TemporalNowItemV1
    # (forbid): deploy the now's readers (orion-thought, orion-hub, orion-mind, orion-prediction) before orion-durable-runs writes one.
    "look_back_day",
    # One chat turn that had lines on autopilot (table chat_autopilot_line, docs/superpowers/specs/2026-12-30-quick-ack-repair-design.md):
    # how many, how the turn ended, and if the reply left something of the quick ack standing. Never a word that was said. Experience
    # only, no magnitude: salience NULL. Not on Prime's catch-up. ADDITIVE on TemporalNowItemV1 (forbid): deploy the now's readers
    # (orion-thought, orion-hub, orion-mind, orion-prediction) before orion-durable-runs writes one. An older reader drops the item.
    "autopilot_turn",
    # A feeling change that won Orion's attention (docs/superpowers/specs/2026-12-30-noticing-a-feeling-design.md): the change, the run or
    # chat it reached, and Orion's own words if they gave any. orion-durable-runs writes one row a win (source_table feeling). Experience
    # only, no magnitude: salience NULL. No row while FEELING_NOTICED_ENABLED is off. ADDITIVE on TemporalNowItemV1 (forbid): an older
    # reader of the now drops the item and keeps the rest, and Prime's catch-up holds it back (ASKED_FOR_KINDS).
    "feeling_noticed",
    # A belief, finding or concept of Orion's that got new words, was closed, or was opened again (table mind_change, written by orion-hub;
    # docs/superpowers/plans/2026-12-31-way-round-build.md, part 6d). The label and the payload hold no words. Experience only, no
    # magnitude: salience NULL. No row while WAY_ROUND_CHANGES_ENABLED is off. ADDITIVE on TemporalNowItemV1 (forbid): deploy
    # orion-thought, orion-hub, orion-dream, orion-mind, orion-prediction and orion-sql-writer before orion-durable-runs writes one.
    # Prime's catch-up holds it back from an older reader (ASKED_FOR_KINDS).
    "mind_change",
    # Something Orion said about somebody they opened (dig someone; docs/superpowers/specs/2026-12-30-someone-else-is-here-design.md): opened,
    # matters, let_go or did_not_survive (orion_someone_event), in Orion's own words, with the turn it was said in. It can hold a private name.
    # Experience only (no arc folds it), no magnitude: salience NULL. ADDITIVE on TemporalNowItemV1 (forbid): an older reader of the now drops
    # the item and keeps the rest, and Prime's catch-up holds it back (ASKED_FOR_KINDS).
    "someone_moment",
    # One event of a with-you ask (opened, replied, answered, pin lost, pin stale, withdrawn). Hub writes
    # orion_with_you_event. Experience only, no magnitude: salience NULL. ADDITIVE on TemporalNowItemV1 (forbid):
    # an older reader of the now drops the item and keeps the rest, and Prime's catch-up holds it back (ASKED_FOR_KINDS).
    "with_you_ask",
    # Issue #5646: one marker a local day that feeling_daily_rollup failed to write while the rest of the
    # temporal_self loop ran. Diagnostic, not a feeling. ADDITIVE on TemporalNowItemV1 (forbid): deploy the
    # now's readers before orion-durable-runs writes the first one. Kept out of every now.
    "feeling_rollup_lane_failed",
]

ArcKind = Literal[
    "attention",
    "concern",
    "interoception",
    "conversation",
    "curiosity",
    "reverie",
    "imagery",
    "sleep",
    "company",
    "strain",
    "play",
    "street",
    "binding",
    "faculty",
    # Something Orion took up on purpose (docs/superpowers/specs/2026-12-25-orion-pursuit-design.md). ADDITIVE on the frame and the arc
    # (forbid): deploy the frame's readers before orion-durable-runs folds the first one.
    "pursuit",
    # Missing chronology arcs (docs/superpowers/specs/2026-12-27-mind-surface-integration-and-chronology-arcs-design.md, PR 2).
    # ADDITIVE on the frame and the arc (extra="forbid"): deploy consumers before orion-durable-runs folds the first one.
    "review",
    "roam",
    "carry",
]

ArcStatus = Literal["open", "suspended", "closed"]
# source_stale: the instrument went dark (a company arc closed by ``unknown`` or a producer restart).
ClosedReason = Literal["process_ended", "verdict", "day_boundary", "return_window_expired", "source_stale"]
PrivacyClass = Literal["orion_internal", "juniper_chat"]

LABEL_MAX = 300
EVIDENCE_CAP = 256
CONTEXT_CAP = 64
SEGMENTS_CAP = 256
PERCEPT_CAP = 16
ARCS_IN_FRAME_CAP = 64


class _Forbid(BaseModel):
    model_config = ConfigDict(extra="forbid")


class TemporalSelfEventV1(_Forbid):
    """One sparse fact from one source row. Never prose: ``label`` is the row's own label."""

    schema_version: Literal["temporal_self.event.v1"] = "temporal_self.event.v1"
    event_id: str  # deterministic: f"{source_kind}:{source_ref}"
    day_id: str  # local calendar date of occurred_at
    occurred_at: AwareDatetime  # UTC; the cast for each source is documented in sources.py
    # Process events are emitted only once complete, so their interval is known on arrival.
    ended_at: AwareDatetime | None = None
    source_kind: TemporalSourceKind
    source_table: str
    source_ref: str  # the row's own primary key, verbatim
    correlation_id: str | None = None
    subject_ref: str | None = None  # one canonical ref; None for context events
    related_refs: list[str] = Field(default_factory=list)
    label: str = Field(default="", max_length=LABEL_MAX)
    # An OUTWARD boundary only: juniper_chat is readable by every Orion consumer, never sent
    # to contractor peers or published artifacts.
    privacy_class: PrivacyClass = "orion_internal"
    verdict: str | None = None  # the source's own word, never normalised
    payload: dict[str, Any] = Field(default_factory=dict)

    @field_validator("occurred_at", "ended_at")
    @classmethod
    def _utc(cls, v: datetime | None) -> datetime | None:
        # One clock for ordering keys and ids: any aware input is converted to UTC.
        return v.astimezone(timezone.utc) if v is not None else None

    @model_validator(mode="after")
    def _check(self) -> "TemporalSelfEventV1":
        if self.event_id != f"{self.source_kind}:{self.source_ref}":
            raise ValueError("event_id must be f'{source_kind}:{source_ref}'")
        if self.ended_at is not None and self.ended_at < self.occurred_at:
            raise ValueError("ended_at precedes occurred_at")
        return self


class ArcAttentionSummaryV1(_Forbid):
    """Folded from substrate_attention_schema rows inside the arc. Counts, never per row."""

    rows_by_lane: dict[str, int] = Field(default_factory=dict)
    reasons_by_lane: dict[str, list[str]] = Field(default_factory=dict)  # unnormalised words


class ArcBodySummaryV1(_Forbid):
    """Existing body sensors at arc altitude (orion/temporal_self/body.py). No feeling claim.

    Two spec fields failed the metric gate's live check on 10-09 and were not built:
    ``peak_pressure_max`` (disk_capacity pins the cluster peak at 0.813 on 78% of rows and
    power saturates it at 1.0, so it can never read calm) and ``cooling_switch_changes``
    (``home_cooling_sample.switch_on`` has been true on every sample since 09-26).
    """

    cluster_sample_count: int = 0
    chassis_watts_mean: float | None = None
    cabinet_sample_count: int = 0
    cabinet_temp_c_min: float | None = None
    cabinet_temp_c_max: float | None = None
    ambient_spike_count: int = 0
    thermal_refusals: int = 0


# The body-economy price states that mean a constraint binds (orion/physiology/budget.py
# price_constraint; the same set the body report calls BINDING, orion/physiology/report_text.py).
BindingState = Literal["binding", "exogenous_bind", "stuck_at_ceiling"]


class ArcBindingV1(_Forbid):
    """A binding arc's constraint as of its newest row (the physiology node's priced reading)."""

    constraint: str  # heat | energy | lane:<role> | attention:juniper | claude
    bind_state: BindingState
    unit: str | None = None
    level: float | None = None
    line: float | None = None  # the reading's budget: soft line, envelope, capacity, daily cap
    price: float | None = None
    ceiling: float | None = None
    # Orion spending its own budget (orion.physiology.budget.SELF_SPENT_CONSTRAINTS), not the world.
    self_spent: bool = False
    why: str = Field(default="", max_length=LABEL_MAX)
    # True once a release row (slack for 240 s) ended the arc. A closed arc without it ended by the
    # stale timeout (unread): its real end is unknown, so readers say "last read binding at".
    released: bool = False


class ArcSegmentV1(_Forbid):
    """One uninterrupted stretch of an arc. Dwell is the sum of segment spans."""

    began_at: AwareDatetime
    ended_at: AwareDatetime


class TemporalSelfArcV1(_Forbid):
    schema_version: Literal["temporal_self.arc.v1"] = "temporal_self.arc.v1"
    arc_id: str  # sha256(day_id|kind|subject_ref|first_evidence_ref)[:16]
    day_id: str
    kind: ArcKind
    subject_ref: str
    subject_label: str = Field(default="", max_length=LABEL_MAX)
    began_at: AwareDatetime
    ended_at: AwareDatetime | None = None
    last_seen_at: AwareDatetime
    status: ArcStatus
    closed_reason: ClosedReason | None = None
    attention_returns: int = 0  # resumes after a suspension, same day
    # Resumes after a broadcast RECORDER gap (outage/restart): not attention, so not a return.
    source_gap_resumes: int = 0
    suspended_by_gap: bool = False
    cumulative_dwell_sec: float = 0.0
    segments: list[ArcSegmentV1] = Field(default_factory=list)
    segments_merged: int = 0  # point segments folded into their neighbour past the cap
    interruptions: list[str] = Field(default_factory=list)  # arc_ids that suspended this one
    interruptions_overflow: int = 0
    # OUTWARD boundary only: juniper_chat when the label or subject comes from Juniper's turns.
    privacy_class: PrivacyClass = "orion_internal"
    carried_from_previous_day: bool = False
    carried_from_arc_id: str | None = None
    # A strain arc carried over midnight begins at the day boundary; this keeps when the episode
    # itself began (the regulation reading's ``since``). None for every other kind.
    episode_began_at: AwareDatetime | None = None
    # A strain arc's causes present at its newest row (the label keeps every cause seen in the
    # episode). [] while a strain only holds before clearing; None when not recorded (every other
    # kind, and arcs folded before this field existed).
    causes_now: list[str] | None = None
    # A binding arc's constraint at its newest row. None for every other kind.
    binding: ArcBindingV1 | None = None
    related_refs: list[str] = Field(default_factory=list)  # e.g. offered prior ids
    evidence_refs: list[str] = Field(default_factory=list)  # refs that SHARE subject_ref
    evidence_overflow: int = 0
    context_event_ids: list[str] = Field(default_factory=list)  # subject-less, bound by time/ref
    context_overflow: int = 0
    expectation_event_ids: list[str] = Field(default_factory=list)
    expectation_overflow: int = 0
    constraint_event_ids: list[str] = Field(default_factory=list)
    constraint_overflow: int = 0
    body: ArcBodySummaryV1 | None = None
    attention: ArcAttentionSummaryV1 | None = None
    percept_entities: list[str] = Field(default_factory=list)  # distinct, capped
    warnings: list[str] = Field(default_factory=list)
    reducer_version: str = TEMPORAL_SELF_REDUCER_VERSION

    @model_validator(mode="after")
    def _check(self) -> "TemporalSelfArcV1":
        if len(self.evidence_refs) > EVIDENCE_CAP:
            raise ValueError("evidence_refs over cap")
        if len(self.context_event_ids) > CONTEXT_CAP:
            raise ValueError("context_event_ids over cap")
        if len(self.segments) > SEGMENTS_CAP:
            raise ValueError("segments over cap")
        if self.status == "closed" and (self.closed_reason is None or self.ended_at is None):
            raise ValueError("a closed arc needs closed_reason and ended_at")
        if self.status != "closed" and self.closed_reason is not None:
            raise ValueError("only a closed arc carries closed_reason")
        if self.ended_at is not None and self.ended_at < self.began_at:
            raise ValueError("ended_at precedes began_at")
        return self


class ArcSummaryV1(_Forbid):
    arc_id: str
    kind: ArcKind
    subject_ref: str
    subject_label: str = ""
    began_at: AwareDatetime
    ended_at: AwareDatetime | None = None
    status: ArcStatus
    attention_returns: int = 0
    cumulative_dwell_sec: float = 0.0
    # Patch 4: the arc's newest evidence ("last turn 3 min ago"). Optional so frames and closed
    # days stored before it still validate; readers render the clause only when it is present.
    last_seen_at: AwareDatetime | None = None
    # Strain loop part 1: when a strain episode began, even if that was on an earlier day.
    episode_began_at: AwareDatetime | None = None
    # Strain loop: the causes present at the strain arc's newest row (see TemporalSelfArcV1).
    causes_now: list[str] | None = None
    # Felt state: a binding arc's constraint at its newest row (see TemporalSelfArcV1).
    binding: ArcBindingV1 | None = None


class OpenThreadV1(_Forbid):
    """A concern loop raised in conversation and not yet given a verdict."""

    # The concern arc this thread is (``TemporalSelfArcV1.arc_id``), so every reader can cite it
    # as ``[arc:<id>]`` even when the arc fell off ``arcs_today``'s cap. Optional: frames and
    # closed days stored before it still validate (readers fall back to a subject_ref lookup).
    # Consumer-first rollout: readers (orion-thought, orion-hub) deploy before the producer
    # (orion-durable-runs), since this model forbids unknown fields.
    arc_id: str | None = None
    subject_ref: str
    subject_label: str = ""
    first_seen_today: AwareDatetime
    last_returned: AwareDatetime
    returns_today: int = 0
    carried_from_previous_day: bool = False


class ExpectationRefV1(_Forbid):
    event_id: str
    source_kind: str
    committed_at: AwareDatetime
    resolved_at: AwareDatetime | None = None
    expires_at: AwareDatetime | None = None  # dream hypotheses expire unoffered after 72 h
    verdict: str | None = None  # the source's own word


class TemporalSelfFrameV1(_Forbid):
    schema_version: Literal["temporal_self.frame.v1"] = "temporal_self.frame.v1"
    frame_id: str
    day_id: str
    as_of: AwareDatetime
    day_phase: str  # TimeContextV1.day_phase vocabulary
    active_arc: ArcSummaryV1 | None = None
    previous_arc: ArcSummaryV1 | None = None
    active_by_kind: dict[str, ArcSummaryV1] = Field(default_factory=dict)
    arcs_today: list[ArcSummaryV1] = Field(default_factory=list)
    arcs_today_total: int = 0
    open_threads: list[OpenThreadV1] = Field(default_factory=list)
    expectations_pending: list[ExpectationRefV1] = Field(default_factory=list)
    expectations_resolved_today: list[ExpectationRefV1] = Field(default_factory=list)
    self_change_event_ids: list[str] = Field(default_factory=list)
    self_change_overflow: int = 0
    constraint_event_ids: list[str] = Field(default_factory=list)
    constraint_overflow: int = 0
    expectations_resolved_total: int = 0  # before the list cap
    sleep_arc_ids: list[str] = Field(default_factory=list)
    # Subject-less context (metacog observations, memory episodes, consolidation closes) that
    # fell inside no arc: rule 7's "or in the day when none is open". Sorted, capped.
    unbound_context_event_ids: list[str] = Field(default_factory=list)
    unbound_context_overflow: int = 0
    entered_day_with: list[str] = Field(default_factory=list)
    source_cursors: dict[str, str] = Field(default_factory=dict)
    # Items that sorted at or before the fold's watermark and were not folded (a driver
    # re-read, or a row committed late with an older timestamp). Visible, never silent.
    skipped_at_or_before_watermark: int = 0
    warnings: list[str] = Field(default_factory=list)
    reducer_version: str = TEMPORAL_SELF_REDUCER_VERSION

    @model_validator(mode="after")
    def _check(self) -> "TemporalSelfFrameV1":
        if len(self.arcs_today) > ARCS_IN_FRAME_CAP:
            raise ValueError("arcs_today over cap")
        return self


class TemporalSelfDayV1(_Forbid):
    schema_version: Literal["temporal_self.day.v1"] = "temporal_self.day.v1"
    day_id: str
    closed_at: AwareDatetime
    frame: TemporalSelfFrameV1  # the final frame of that day
    arcs: list[TemporalSelfArcV1] = Field(default_factory=list)  # full, self-contained


class TemporalSelfContextItemV1(_Forbid):
    """A buffered subject-less event, kept briefly so arcs that complete later can bind it."""

    event_id: str
    at: AwareDatetime
    source_kind: TemporalSourceKind
    correlation_id: str | None = None
    process: str | None = None  # attention_row lane
    reason: str | None = None  # attention_row reason word
    entities: list[str] = Field(default_factory=list)  # vision_percept
    constraint: bool = False
    bound_arc_ids: list[str] = Field(default_factory=list)  # dedupe: bound at most once per arc


class TemporalSelfStateV1(_Forbid):
    """Reducer working state. Fully serialisable so a mid-day checkpoint replays identically."""

    schema_version: Literal["temporal_self.state.v1"] = "temporal_self.state.v1"
    day_id: str | None = None
    watermark: AwareDatetime | None = None
    arcs: dict[str, TemporalSelfArcV1] = Field(default_factory=dict)  # today's (and carried) arcs
    active: dict[str, str] = Field(default_factory=dict)  # lane kind -> active arc_id
    # Attention-lane driver state (broadcast ticks are never stored as events).
    tick_prev_at: AwareDatetime | None = None
    tick_prev_ref: str | None = None
    tick_candidate_ref: str | None = None
    tick_candidate_is_none: bool = False
    tick_candidate_count: int = 0
    tick_candidate_first_at: AwareDatetime | None = None
    tick_candidate_log_ids: list[str] = Field(default_factory=list)
    tick_count_today: int = 0
    tick_winner_count_today: int = 0
    tick_source_gaps_today: int = 0
    tick_winner_refs_today: list[str] = Field(default_factory=list)  # distinct, capped
    # The newest broadcast tick intervals in seconds, oldest first, capped (arcs.TICK_INTERVALS_CAP).
    # The gap bar is 3 times their median (arcs.tick_gap_sec, #3400). Kept across midnight.
    tick_recent_intervals_sec: list[float] = Field(default_factory=list)
    # Cross-day continuation: subject -> (arc_id, last_seen) for arcs closed at midnight.
    carry: dict[str, dict[str, str]] = Field(default_factory=dict)
    entered_day_with: list[str] = Field(default_factory=list)
    # Reference bindings that are not arc fields: arc_id -> correlation ids (bounded).
    arc_correlations: dict[str, list[str]] = Field(default_factory=dict)
    context_buffer: list[TemporalSelfContextItemV1] = Field(default_factory=list)
    day_context_event_ids: list[str] = Field(default_factory=list)  # bound to no arc
    day_context_overflow: int = 0
    expectations: dict[str, ExpectationRefV1] = Field(default_factory=dict)
    # By-reference attachments that arrived before their process arc (a dream hypothesis is
    # written seconds before its cycle row's ended_at): f"{kind}|{subject_ref}" -> event ids.
    awaiting_arc: dict[str, list[str]] = Field(default_factory=dict)
    self_change_event_ids: list[str] = Field(default_factory=list)
    self_change_overflow: int = 0
    constraint_event_ids: list[str] = Field(default_factory=list)
    constraint_overflow: int = 0
    # Idempotence: items sorting at or before this key were already folded.
    last_key: list[str] = Field(default_factory=list)
    skipped_today: int = 0
    correlation_overflow: int = 0
    cursors: dict[str, str] = Field(default_factory=dict)
    pending_closed_days: list[TemporalSelfDayV1] = Field(default_factory=list)
    reducer_version: str = TEMPORAL_SELF_REDUCER_VERSION


# --- Patch 4: Orion uses its own day (readers + citation gate) --------------------------------
# Spec: docs/superpowers/specs/2026-10-11-temporal-self-patch4-orion-uses-its-day.md. Both
# renderers are deterministic templates over stored rows (no LLM); every clause carries the
# ``[arc:<id>]`` it came from, and whatever Orion writes back is checked against what it was shown.

CueSkipReason = Literal["disabled", "fetch_failed", "render_failed", "invalid_frame", "wrong_day", "stale", "clock_skew"]
DayCitationLabel = Literal["verified", "UNVERIFIED", "no_day_claims"]
STANCE_CUE_MAX_CHARS = 400
DAY_BLOCK_MAX_CHARS = 2400
UNCITED_SENTENCES_SHOWN = 5


class TemporalSelfStanceCueV1(_Forbid):
    """The "where am I in my day" line shown to stance_react. ``text`` is "" when skipped."""

    schema_version: Literal["temporal_self.stance_cue.v1"] = "temporal_self.stance_cue.v1"
    text: str = Field(default="", max_length=STANCE_CUE_MAX_CHARS)
    day_id: str | None = None
    frame_as_of: AwareDatetime | None = None
    rendered_at: AwareDatetime
    arc_ids: list[str] = Field(default_factory=list)  # every [arc:<id>] in ``text``, in order
    # Shown subject label -> the arc ids it names (the citation gate's match set, not a word list).
    labels: dict[str, list[str]] = Field(default_factory=dict)
    skip_reason: CueSkipReason | None = None
    clauses_dropped: int = 0  # dropped to fit STANCE_CUE_MAX_CHARS, or for a silent broadcast log


class TemporalSelfDayBlockV1(_Forbid):
    """A closed day, rendered for a reader of "yesterday" (Orion's Day letter).

    ``records`` maps every ref in ``text`` (``arc:<id>``, ``day:<day_id>``) to a compact copy of
    the stored row it names, so a citation in the letter resolves after the fact without the
    700 KB day record."""

    schema_version: Literal["temporal_self.day_block.v1"] = "temporal_self.day_block.v1"
    day_id: str
    closed_at: AwareDatetime
    text: str = Field(min_length=1, max_length=DAY_BLOCK_MAX_CHARS)
    records: dict[str, dict[str, Any]] = Field(default_factory=dict)
    labels: dict[str, list[str]] = Field(default_factory=dict)
    lines_dropped: int = 0


class DayCitationCheckV1(_Forbid):
    """What the citation gate found in text a reader of Orion's day wrote back.

    Unknown ``arc:`` ids are always removed and counted. A sentence that names something from the
    shown record (a subject label, a clock time) without citing an arc is not blocked or retried:
    it is counted and the whole check is labelled ``UNVERIFIED`` where Juniper reads it."""

    schema_version: Literal["temporal_self.day_citations.v1"] = "temporal_self.day_citations.v1"
    shown: int = 0
    cited_valid: list[str] = Field(default_factory=list)
    rejected_unknown: list[str] = Field(default_factory=list)
    uncited_day_sentences: int = 0
    uncited_examples: list[str] = Field(default_factory=list)  # first few, clipped
    label: DayCitationLabel = "no_day_claims"
    action: Literal["kept", "stripped"] = "kept"


# --- Orion's now (integration design Part A, patch 1) -----------------------------------------
# Spec: docs/superpowers/specs/2026-11-15-orion-integration-and-a-life-design.md, A2-A4. The now is
# the few most salient experiences (``temporal_self_event`` rows) of OTHER organs since a reader last
# looked. Every read is stored (``experience_shown``); a reader's cites are checked against that row
# and only valid ones are stored (``experience_use``). Built by ``orion/temporal_self/now.py`` (pure)
# and served by orion-durable-runs ``GET /temporal-self/now``. No bus channel: HTTP and Postgres only.

NOW_LABEL_MAX = 200
# Seats in one now (#4752, raised 24 -> 32 in issue #5637). At least one per emitting organ
# (config/integration/organs.yaml: 23 active + Feeling Patch 2 + Understanding Step 1b + headroom)
# plus the NOW_MAX_PINNED (3) rows a reader may pin, so a rare new organ never takes a busy organ's
# only seat. tests/test_now_seats_per_organ.py fails when an organ is added past this.
# NOW_MAX_ITEMS is the ceiling a reader built from this code accepts; NOW_DEFAULT_MAX_ITEMS is what is served
# (durable-runs TEMPORAL_SELF_NOW_MAX_ITEMS, and build_now's default, so offline replays match live). 32 since
# Feeling Patch 2; the "Who am I now?" sitting (issue #5679) no longer shows curiosity's now. A now longer than a reader's NOW_MAX_ITEMS does not blank: readers
# that parse through coerce_temporal_now (thought, curiosity, reminiscence, dream day, Hub) keep their first
# NOW_MAX_ITEMS items and count the cut in dropped_by_total_cap; Prime (raw dict, orion/prime/thought.py now_items) keeps
# its first NOW_MAX_ITEMS too. A Prime image built before PR #5640 does not count that cut in its "N more" line.
# Raising the served cap: readers deploy first, then NOW_DEFAULT_MAX_ITEMS and .env_example move together.
NOW_DEFAULT_MAX_ITEMS = 32
NOW_MAX_ITEMS = 32
NOW_MAX_PER_ORGAN = 2
NOW_MAX_CITES = 3
NOW_RELATED_REFS_CAP = 8
NOW_HELD_REFS_CAP = 4
NOW_MAX_HELD_REFS = 24  # refs a reader may pass as held= (Prime: 7 slots x event_ref, arc, concern id; with room)

# An experience_use row's ``citing_ref`` is the citing run's own output ref. A cite CODE wrote (not the reader's
# model) appends a mark and what it came through: "<run ref>|seed:<seed ref>" (reverie, #4090: a shown row the
# server matched by exact id to a ref the accepted question names). The one definition: the writer
# (services/orion-thought/app/reverie.py) and every reader (output_used, Prime hunger, coverage, dig organs, the
# sky trail, Inner Sky) use these, never the literal.
SEED_CITE_MARK = "|seed:"
# Stance arc-spread cites (integration patch 7d / PR #4097). Kept next to SEED so every reader shares one mark list.
ARC_CITE_MARK = "|arc:"
# Every mark of a code-expanded cite (one a reader's model did not name one by one). A new kind adds its mark HERE.
# Per-consumer refuse sets (#4120): headline rate + Prime hunger refuse all; output_used refuses seed only (arc counts).
CODE_CITE_MARKS: tuple[str, ...] = (SEED_CITE_MARK, ARC_CITE_MARK)


def seed_citing_ref(run_ref: str, seed_ref: str) -> str:
    """The citing_ref of a code-written seed cite."""
    return f"{run_ref}{SEED_CITE_MARK}{seed_ref}"


_CODE_CITE_KIND: dict[str, str] = {SEED_CITE_MARK: "seed", ARC_CITE_MARK: "arc"}


def split_citing_ref(citing_ref: str) -> tuple[str, str | None, str | None]:
    """(run_ref, mark_kind, via_ref). mark_kind is ``\"seed\"``, ``\"arc\"``, or None when the model named the cite.

    Walks ``CODE_CITE_MARKS`` in order so a new mark added there is labeled as code-written too."""
    raw = str(citing_ref or "")
    for mark in CODE_CITE_MARKS:
        run_ref, sep, via = raw.partition(mark)
        if sep:
            return run_ref, _CODE_CITE_KIND.get(mark, mark.strip("|").rstrip(":") or "code"), (via or None)
    return raw, None, None


def sql_refuse_code_marks(column: str, marks: tuple[str, ...] | list[str]) -> str:
    """SQL condition: ``column`` (a citing_ref) carries none of the given code-expanded marks."""
    if not marks:
        raise ValueError("sql_refuse_code_marks needs at least one mark")
    return " AND ".join(f"position('{m}' IN {column}) = 0" for m in marks)


def sql_not_seed_cite(column: str) -> str:
    """SQL condition: the experience_use row in ``column`` (its citing_ref) is not a code-written seed cite."""
    return sql_refuse_code_marks(column, (SEED_CITE_MARK,))


def sql_model_cite(column: str) -> str:
    """SQL condition: the citing_ref in ``column`` carries none of CODE_CITE_MARKS (no code-expanded cite)."""
    return sql_refuse_code_marks(column, CODE_CITE_MARKS)


class TemporalNowItemV1(_Forbid):
    """One experience in the now. ``label`` is code-written from the row (never model prose)."""

    event_id: str
    organ: str
    source_kind: TemporalSourceKind
    label: str = Field(default="", max_length=NOW_LABEL_MAX)
    occurred_at: AwareDatetime
    # Share of the same source kind's events in the 30 days before this one that were strictly
    # smaller (orion.physiology.event_wants.source_salience). None: under 20 past events, or the
    # kind declares no magnitude (config/integration/organs.yaml). Never 0 for "unknown".
    salience: float | None = Field(default=None, ge=0.0, le=1.0)
    surprise_nats: float | None = None  # only where a real prediction exists
    related_refs: list[str] = Field(default_factory=list, max_length=NOW_RELATED_REFS_CAP)
    # #3783: the refs the reader holds (``GET /temporal-self/now?held=...``; Prime: a concern's event_ref, ``arc:<id>``
    # or ``prime_concern:<id>``) that this row's own ids match exactly. Such a row ranks first. Left out of the body
    # while empty, so a read without ``held`` (reverie, curiosity, the thought service, dream day) is byte-for-byte
    # the old body and an image built before this field still validates it.
    held_refs: list[str] = Field(default_factory=list, max_length=NOW_HELD_REFS_CAP)
    # The way round, part 6b: what this row is about (``prior:``, ``want:``, ``understanding_claim:``, ``pursuit:`` and an id), when a
    # stored link gave it its seat. Only in the body of a reader that sent ``about=``; left out while empty, like held_refs.
    about_refs: list[str] = Field(default_factory=list, max_length=NOW_HELD_REFS_CAP)

    @classmethod
    def __get_pydantic_json_schema__(cls, core_schema: Any, handler: GetJsonSchemaHandler) -> Any:
        if handler.mode == "serialization":
            return handler({k: v for k, v in core_schema.items() if k != "serialization"})
        return handler(core_schema)

    @model_serializer(mode="wrap")
    def _omit_empty_held(self, handler: SerializerFunctionWrapHandler) -> Any:
        out = handler(self)
        if isinstance(out, dict):
            for name in ("held_refs", "about_refs"):
                if not out.get(name):
                    out.pop(name, None)
        return out


class TemporalNowV1(_Forbid):
    """What one reader was shown. ``shown_id`` is the ``experience_shown`` row a cite must match."""

    schema_version: Literal["temporal_self.now.v1"] = "temporal_self.now.v1"
    shown_id: str
    reader_organ: str
    reader_run_ref: str | None = None
    since: AwareDatetime
    as_of: AwareDatetime
    items: list[TemporalNowItemV1] = Field(default_factory=list, max_length=NOW_MAX_ITEMS)
    candidates: int = 0  # other organs' experiences recorded since ``since``
    dropped_by_organ_cap: int = 0
    dropped_by_total_cap: int = 0
    unregistered_kinds: list[str] = Field(default_factory=list)  # kinds no organ claims (never shown)
    # The total cap this now was cut to (PR #5640, Orion R3 Q1): the served cap, or a reader's own NOW_MAX_ITEMS when
    # coerce_temporal_now cut it shorter. Prime's footer prints it, so "N in all" stays true when the served cap moves.
    # None: a server built before this field (its cap was NOW_DEFAULT_MAX_ITEMS). No upper bound: a newer server's
    # larger cap must not blank this reader's now.
    max_items: int | None = Field(default=None, ge=1)
    # How many of the refs the reader sent (``held=``) this read ranked with, so a reader can tell "nothing it holds was in
    # the window" from "its refs never arrived" (Orion, PR #5769). Left out of the body when no ref arrived.
    held_used: int | None = Field(default=None, ge=1)


def coerce_temporal_now(raw: Any) -> Optional[TemporalNowV1]:
    """Parse a now. Drop an item this build cannot parse. Keep the rest.

    One unknown ``source_kind``, or one item that fails ``TemporalNowItemV1``,
    used to make ``model_validate`` throw and blank the whole now. Those items
    are dropped. A body that is still not a now returns None.

    A now longer than this build's NOW_MAX_ITEMS (a server built with more seats, #4752) keeps its first
    NOW_MAX_ITEMS items, the server's own order, instead of failing ``max_length`` and blanking the whole now.

    Lives here (schemas), not in ``orion.temporal_self.now``, so HTTP readers
    like orion-thought's held-now path stay clear of curiosity/physiology imports.
    """
    if isinstance(raw, TemporalNowV1):
        return raw
    if not isinstance(raw, Mapping):
        return None
    try:
        return TemporalNowV1.model_validate(raw)
    except ValidationError:
        pass
    body = {key: value for key, value in raw.items() if key in TemporalNowV1.model_fields}
    items = body.get("items")
    kept: list[TemporalNowItemV1] = []
    dropped = 0
    if isinstance(items, list):
        for item in items:
            try:
                kept.append(TemporalNowItemV1.model_validate(item))
            except ValidationError:
                dropped += 1
        if len(kept) > NOW_MAX_ITEMS:
            _logger.info("temporal_now_items_over_cap n=%s cap=%s", len(kept), NOW_MAX_ITEMS)
            # The cut items were recorded and not shown to this reader: count them, so "N more" lines stay true.
            body["dropped_by_total_cap"] = int(body.get("dropped_by_total_cap") or 0) + len(kept) - NOW_MAX_ITEMS
            body["max_items"] = NOW_MAX_ITEMS  # this reader's cut is the binding cap now
            kept = kept[:NOW_MAX_ITEMS]
        body["items"] = kept
    elif items is not None:
        return None
    if dropped:
        _logger.info("temporal_now_item_dropped n=%s kept=%s", dropped, len(kept))
    try:
        return TemporalNowV1.model_validate(body)
    except ValidationError:
        return None


# --- Prime's catch-up: the stretch in order (docs/superpowers/specs/2026-12-11-prime-wake-nod-design.md, patch 1) ---
# The finished episodes Prime has not been shown yet, oldest lived first, with the gaps between them. Built by
# orion/temporal_self/catchup.py (pure), served by orion-durable-runs GET /temporal-self/catch-up.

# The ``experience_shown.reader_organ`` value of a catch-up read. A reader KEY, not an organ: it keeps the catch-up's
# closes apart from Prime's glance cursor. Anything that reads the column as an organ goes through reader_key_organ.
CATCHUP_READER_KEY = "prime_catchup"
# A wonder sitting reads the now with its own reading place: its closes never move curiosity's cursor.
WONDER_READER_KEY = "wonder"
READER_KEY_ORGAN: dict[str, str] = {CATCHUP_READER_KEY: "prime", WONDER_READER_KEY: "curiosity"}
CATCHUP_FRAME_BEATS = 12  # episodes one thought is shown


def reader_key_organ(reader: str) -> str:
    """The organ behind an ``experience_shown.reader_organ`` value (a catch-up read is Prime's)."""
    return READER_KEY_ORGAN.get(reader, reader)


class _CatchupModel(BaseModel):
    # Unlike the now's models, unknown keys are dropped, not refused: a later field must not blank an older reader's
    # whole stretch (the forbid models need a consumer-first deploy for every new field).
    model_config = ConfigDict(extra="ignore")


class CatchupEpisodeV1(_CatchupModel):
    """One finished episode. ``text`` is code-written (orion.temporal_self.now.now_label), never model prose."""

    episode_id: str
    at: AwareDatetime  # when it was lived (occurred_at), not when it was stored
    source_kind: TemporalSourceKind
    source_ref: str = ""
    text: str = Field(default="", max_length=NOW_LABEL_MAX)
    late: bool = False  # stored after a beat that was lived later
    revised: bool = False  # the store rewrote the row since it was first written (embodied_action only)


class CatchupGapV1(_CatchupModel):
    """Time with no unread episode. ``sensing``: rows per sensing kind inside it. ``already_read``: episodes inside
    it that an earlier thought was shown (a late beat can land among them), so the gap never claims they did not happen."""

    from_at: AwareDatetime
    to_at: AwareDatetime
    seconds: int = Field(ge=1)
    sensing: dict[str, int] = Field(default_factory=dict)
    already_read: int = Field(default=0, ge=0)


class CatchupLatestV1(_CatchupModel):
    episode_id: str
    at: AwareDatetime
    source_kind: TemporalSourceKind


class TemporalCatchupV1(_CatchupModel):
    """``GET /temporal-self/catch-up``. ``shown_id``: the stored read a close names; None when the caller only looked
    (no run_ref) or nothing is unread."""

    schema_version: Literal["temporal_self.catchup.v1"] = "temporal_self.catchup.v1"
    shown_id: str | None = None
    since: AwareDatetime  # the floor: the enable stamp, or 30 days back when that is later
    as_of: AwareDatetime
    episodes: list[CatchupEpisodeV1] = Field(default_factory=list, max_length=CATCHUP_FRAME_BEATS)
    gaps: list[CatchupGapV1] = Field(default_factory=list)
    remaining: int = Field(default=0, ge=0)  # unread episodes past the ones listed
    latest: CatchupLatestV1 | None = None  # the latest-lived unread episode, listed or not


_ACT_ID_RE = re.compile(r"^act_[0-9a-f]{8,}$")


class ExperienceCitesV1(_Forbid):
    """A reader's cites at its run's close (``POST /temporal-self/now/use``). At most 3 count. ``cites`` may be
    empty: every post closes the shown read, and only a closed read moves the organ's cursor (#3498). A reader
    posts once its model call ran, never for a read the model never saw."""

    shown_id: str = Field(min_length=1)
    # The citing run's own output ref; a code-written cite adds SEED_CITE_MARK and the ref it came through.
    # Act-producing callers name their act in ``citing_act_id`` below and keep their run's ref here.
    citing_ref: str = Field(min_length=1, max_length=300)
    cites: list[str] = Field(default_factory=list, max_length=32)  # event ids, bare or "experience:<id>"
    # Optional grammar_acts.act_id for act-producing callers (issues #5567, #5591). Accepts ``act_<hex>`` or
    # ``act:act_<hex>``. Stored beside citing_ref, never over it; ignored on code-marked cites (``|`` in citing_ref).
    # DEPLOY ORDER: orion-durable-runs before any sender (orion-hub, orion-thought). An older durable-runs writes this
    # id over citing_ref, with no error, and the row cannot be repaired. Do not roll durable-runs back alone.
    citing_act_id: Optional[str] = Field(default=None, max_length=200)

    @field_validator("citing_act_id", mode="before")
    @classmethod
    def _validate_citing_act_id(cls, v: Any) -> Optional[str]:
        if v is None:
            return None
        raw = str(v).strip()
        if not raw:
            return None
        if raw.startswith("act:"):
            raw = raw[4:].strip()
        if not _ACT_ID_RE.fullmatch(raw):
            raise ValueError(f"citing_act_id must match act_<hex> (or act:act_<hex>), got {v!r}")
        return raw


class ExperienceUseRowV1(_Forbid):
    use_id: str
    event_id: str
    citing_organ: str
    citing_ref: str
    shown_id: str
    cited_at: AwareDatetime
    # The citing run's act (issue #5591). None: the caller named none, or code wrote the cite.
    citing_act_id: str | None = None


class ExperienceUseResultV1(_Forbid):
    """``record_use``'s verdict. Invalid cites are counted and dropped, never stored."""

    schema_version: Literal["temporal_self.experience_use.v1"] = "temporal_self.experience_use.v1"
    shown_id: str
    citing_organ: str
    uses: list[ExperienceUseRowV1] = Field(default_factory=list, max_length=NOW_MAX_CITES)
    rejected_not_shown: list[str] = Field(default_factory=list)
    rejected_over_cap: list[str] = Field(default_factory=list)


# --- Chat stance arc cites -> experience_use (integration patch 7d) ------------------------------
# Spec: docs/superpowers/specs/2026-11-25-chat-stance-cites-into-experience-use-design.md. The chat stance shows the
# model up to 7 arcs of Orion's day and keeps only the arc cites it showed (thought_decision.day_citations). orion-thought
# posts those to orion-durable-runs POST /temporal-self/arcs/use: one closed experience_shown row (the events behind
# the SHOWN arcs) and one experience_use row per event behind a CITED arc (at most ARC_USE_MAX_EVENTS, round robin
# across cited arcs, newest first). HTTP only, no bus channel.

ARC_USE_MAX_EVENTS = 12  # expansion cap per decision: lost nothing on the 2026-11-16 replay week (6 lost 6 acts)
ARC_USE_MAX_ARCS = 16  # the cue shows at most 7 arcs (60-day max); 16 is a safety bound, not a cap that bites
# The two markers readers branch on (pinned by orion/temporal_self/tests/test_arc_use.py against every SQL that uses
# them): an arc read's run ref starts with ARC_RUN_REF_PREFIX, and an arc use's citing_ref holds ARC_CITE_MARK
# (defined with SEED_CITE_MARK / CODE_CITE_MARKS above).
ARC_RUN_REF_PREFIX = "thought_decision:"


def _bare_arc_id(value: Any) -> str:
    s = str(value or "").strip()
    return s[4:] if s.startswith("arc:") else s


class ArcCitesV1(_Forbid):
    """One stance decision's arc read (``shown_arc_ids``) and its gated arc cites (``cited_arc_ids``, each one
    shown). Ids are bare or ``arc:<id>``. ``reader_run_ref`` is ``thought_decision:<correlation_id>``.

    The stance runs on every unified turn, not only Juniper's chat: a reading, a curiosity run, a PR field note, a
    reminiscence. ``turn_workflow`` is the turn's own label (Hub's ``turn_workflow_label``, the one written to
    harness_turn_trace.workflow); the server maps it to the citing organ (orion.temporal_self.now.stance_reader_organ)."""

    turn_workflow: str = Field(min_length=1, max_length=120)
    # The decision's ref. The prefix is how the coverage report tells an arc read from a now read (NOW_READS_SQL).
    reader_run_ref: str = Field(min_length=18, max_length=200, pattern=r"^thought_decision:\S+$")
    shown_arc_ids: list[str] = Field(min_length=1, max_length=ARC_USE_MAX_ARCS)
    cited_arc_ids: list[str] = Field(default_factory=list, max_length=ARC_USE_MAX_ARCS)

    @field_validator("shown_arc_ids", "cited_arc_ids", mode="before")
    @classmethod
    def _bare_ids(cls, v: Any) -> Any:
        if not isinstance(v, list):
            return v
        out: list[str] = []
        for x in v:
            a = _bare_arc_id(x)
            if a and a not in out:
                out.append(a)
        return out

    @model_validator(mode="after")
    def _cited_were_shown(self) -> "ArcCitesV1":
        unshown = [a for a in self.cited_arc_ids if a not in self.shown_arc_ids]
        if unshown:
            raise ValueError(f"cited arcs that were not shown: {unshown}")
        return self


class ArcUseResultV1(_Forbid):
    """What ``POST /temporal-self/arcs/use`` stored. Each use's ``citing_ref`` is ``<reader_run_ref>|arc:<id>``, the
    arc it came through. ``arcs_without_events``: cited arcs no ``temporal_self_event`` row stands behind (binding and
    attention arcs). ``rejected_over_cap``: events past ARC_USE_MAX_EVENTS, counted and dropped. ``stored`` false: the
    shown arcs held no experience, so nothing was written (no empty "read, cited nothing" row).

    What an arc use means, and what it does not: the stance named an arc it was shown (the citation gate checked the
    id), and the experiences behind that arc are credited. It is NOT evidence that the reply depended on each of
    those (up to ARC_USE_MAX_EVENTS) experiences. A reader that says "Orion used X" from an arc use overstates it: say "cited the
    arc X sits in". Per-consumer refuse sets (#4120): headline rate and Prime hunger ignore arc uses; output_used
    path (a) accepts arc and refuses seed only (live join still needs experience correlation_id; issue #4317)."""

    schema_version: Literal["temporal_self.arc_use.v1"] = "temporal_self.arc_use.v1"
    shown_id: str
    citing_organ: str
    stored: bool = True
    shown_events: int = 0
    uses: list[ExperienceUseRowV1] = Field(default_factory=list, max_length=ARC_USE_MAX_EVENTS)
    arcs_without_events: list[str] = Field(default_factory=list)
    rejected_not_shown: list[str] = Field(default_factory=list)
    rejected_over_cap: list[str] = Field(default_factory=list)


class OrganUseV1(_Forbid):
    organ: str
    experiences: int = 0
    used_by_other: int = 0  # distinct experiences at least one different organ cited, validly
    cites_made: int = 0  # valid cites this organ made of other organs' experiences in the window
    rate: float | None = None  # None when the organ recorded no experience


class ExperienceUseRateV1(_Forbid):
    """The integration metric: the share of experiences a different organ used within 24 h."""

    schema_version: Literal["temporal_self.experience_use_rate.v1"] = "temporal_self.experience_use_rate.v1"
    window_start: AwareDatetime
    window_end: AwareDatetime
    experiences: int = 0
    used_by_other: int = 0
    rate: float | None = None
    closed_organs: list[str] = Field(default_factory=list)
    registered_organs: int = 0
    organs: list[OrganUseV1] = Field(default_factory=list)
    unregistered_kinds: dict[str, int] = Field(default_factory=dict)


# --- Prime hunger inputs (integration design Part B, patch 5) ----------------------------------
# orion-durable-runs GET /temporal-self/hunger?organ=<id>: the two inputs of Prime's needs that live in
# Postgres (orion/prime/hunger.py computes the drives; this is only the read). Read-only: no
# experience_shown row is written, so polling it is never a "shown" now. HTTP only, no bus channel.

HUNGER_SURPRISES_CAP = 10
HUNGER_JUNIPER_TIMES_CAP = 2000
HUNGER_PROMPT_CAP = 240


class HungerSurpriseV1(_Forbid):
    """One experience of another organ that no organ has cited (``experience_use``), whose ``surprise_nats`` is an
    outcome surprisal (orion.prime.hunger.is_outcome_surprisal) of at least ln 10 (shared bet primitives B0)."""

    event_id: str
    organ: str
    source_kind: TemporalSourceKind
    label: str = Field(default="", max_length=NOW_LABEL_MAX)
    occurred_at: AwareDatetime
    surprise_nats: float = Field(ge=0.0)
    # Act-consequence Patch 3: present only while ACT_CONSEQUENCE_READERS_LIVE is on, so an older
    # orion-mind (extra=forbid) never sees it while the switch ships off.
    signal_id: str | None = None
    verdict: str | None = None

    @model_serializer(mode="wrap")
    def _omit_empty_signal(self, handler: SerializerFunctionWrapHandler) -> Any:
        out = handler(self)
        if isinstance(out, dict) and not out.get("signal_id"):
            out.pop("signal_id", None)
        if isinstance(out, dict) and not out.get("verdict"):
            out.pop("verdict", None)
        return out


class HungerJuniperV1(_Forbid):
    """Juniper's own messages to Orion in Hub (``chat_history_log`` source ``hub_orion``, prompt not blank),
    30 days, oldest first; and the last one, quoted, with its Temporal Self experience id when ingested."""

    message_times: list[AwareDatetime] = Field(default_factory=list, max_length=HUNGER_JUNIPER_TIMES_CAP)
    last_chat_id: str | None = None
    last_prompt: str = Field(default="", max_length=HUNGER_PROMPT_CAP)
    # temporal_self_event.event_id of the chat_turn row for the last message; None until the chronicle ingests it.
    last_event_id: str | None = None


class HungerUseDropWeekV1(_Forbid):
    """One week's graded output_used closes for a use-drop row."""

    n: int = 0
    used: int = 0
    by_reader: dict[str, int] = Field(default_factory=dict)
    used_acts: list[list[str]] | None = None


class HungerUseDropV1(_Forbid):
    """One actor's week-over-week used-rate row on GET /temporal-self/hunger."""

    actor: str
    this_week: HungerUseDropWeekV1
    last_week: HungerUseDropWeekV1
    citing: dict[str, int] = Field(default_factory=dict)


class TemporalHungerInputsV1(_Forbid):
    schema_version: Literal["temporal_self.hunger_inputs.v1"] = "temporal_self.hunger_inputs.v1"
    organ: str
    as_of: AwareDatetime
    surprises: list[HungerSurpriseV1] = Field(default_factory=list, max_length=HUNGER_SURPRISES_CAP)
    juniper: HungerJuniperV1 = Field(default_factory=HungerJuniperV1)
    # orion-durable-runs' SENTINEL_HUNGER_ROAD: did this read count the sentinels' changes? Sent only when it is true, because an
    # orion-mind from before this field refuses a body that carries it. Absent: false.
    sentinel_hunger_road: bool = False
    # Act-consequence Patch 3 week-over-week used-rate drops. Omitted while empty, so an older
    # orion-mind never sees the field while the switch ships off.
    use_drops: list[HungerUseDropV1] = Field(default_factory=list)

    @model_serializer(mode="wrap")
    def _omit_closed_road(self, handler: SerializerFunctionWrapHandler) -> Any:
        out = handler(self)
        if isinstance(out, dict) and not out.get("sentinel_hunger_road"):
            out.pop("sentinel_hunger_road", None)
        if isinstance(out, dict) and not out.get("use_drops"):
            out.pop("use_drops", None)
        return out
