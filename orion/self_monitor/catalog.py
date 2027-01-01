"""Faculties Orion has but cannot grade from their own bets yet, with the fix that would unlock each.

From the 2026-10-20 live audit (design spec, "Where Orion's bets live today"). A faculty here
appears in the state as ``ungradeable`` with its reason instead of silently missing. When a source
fix lands and an adapter grades it, its adapter's records replace the entry (``reduce_bets`` skips a
catalog entry whose faculty already has bets).
"""

from __future__ import annotations

from orion.self_monitor.record import Ungradeable

# Tables with a column named like a stated chance (p, predicted, stated_p, probability, coverage, confidence,
# probs, quantiles) that the organ does NOT read through an adapter in collect.SOURCES, each with the reason.
# Shared bet primitives rule (Primitive 1): a bet family counts as graded only when it has a SettledBetV1
# adapter; test_stated_p_tables_have_adapters.py finds every such table in the DDL and fails on one that is
# neither read nor listed here, and on an entry here that no DDL defines any more.
NOT_GRADED_STATED_P: dict[str, str] = {
    "curiosity_finding_bet": "the clause a curiosity run stated (Hub's record, swing A); its grade is the "
                             "prediction_turn_self_bet row of faculty curiosity.finding, which turn_self_bet adapts",
    "mind_expectation": "a guess Orion made from their standing picture, scored against the usual rate (orion/expecting). expectation_result "
                        "is its one event; a grade here would tell the same result twice",
    "worldview_last_words": "a copy of the confidence that a belief in Orion's own graph carries, kept to see changes of words; never a bet",
    "prediction_exceedance": "flat at p = 0 since 2026-11-15 (#3987): an adapter would hand out a near-perfect "
                             "Brier for nothing (shared bet primitives spec, Primitive 1)",
    "prediction_act_chain_forecast": "categorical (a distribution over next verbs), a model-selection grade in "
                                     "orion-prediction, not a yes/no or range bet",
    "prediction_joint_surprise": "p is a conformal tail probability of what was seen, computed after the reading, "
                                 "not a chance stated before it",
    "vision_handoff": "coverage is the share of the window the camera recorded, not a stated chance; the gap "
                      "band states no coverage level",
    "episode_distill_run": "coverage is the share of an episode the distiller read",
    "grammar_atoms": "extraction confidence of a grammar atom, never settled by an outcome",
    "grammar_compactions": "extraction confidence, never settled by an outcome",
    "grammar_edges": "extraction confidence, never settled by an outcome",
    "grammar_projections": "extraction confidence, never settled by an outcome",
    "grammar_temporal_hops": "extraction confidence, never settled by an outcome",
    "repair_pressure_appraisal_log": "appraisal confidence of a repair-pressure level, never settled by an outcome",
    "social_participant_continuity": "social-memory confidence in a continuity summary, never settled",
    "social_peer_style_hint": "social-memory confidence in a style hint, never settled",
    "social_room_ritual_summary": "social-memory confidence in a ritual summary, never settled",
    "substrate_attention_schema": "attention-schema confidence tier; #3936 would stamp it as an act's p on "
                                  "grammar_acts (graded there), not grade this table",
    "topic_foundry_edges": "topic-model edge confidence, never settled",
    "vision_events": "detector confidence of a camera event, never settled",
    "world_pulse_digest_item": "confidence attached to a news digest item, never settled",
    "memory_crystallizations": "confidence in a crystallized memory, never settled by an outcome",
    "memory_crystallization_links": "confidence in a memory link, never settled by an outcome",
    "memory_crystallization_claims": "confidence in a crystallized claim, never settled by an outcome",
    "memory_cards": "confidence in a memory card (text label), never settled by an outcome",
    "memory_concept_relation_decisions": "confidence in a concept-relation decision, never settled by an outcome",
}

UNGRADEABLE: tuple[Ungradeable, ...] = (
    # "reverie.expectation" (room-camera claims, never settled) left 2026-11-24: the expectations were
    # retired with the reverie narration chain (reveries that ask, Patch 1), so the faculty is gone.
    Ungradeable(
        "dream.hypothesis", "dream_hypothesis", "ungradeable:self_graded",
        "graded only by whether Orion later adopts it (dream vs random-control arm); no confidence stored",
    ),
    Ungradeable(
        "curiosity.hypothesis", "curiosity_run_outcomes", "ungradeable:self_graded",
        "priors are re-judged by Orion after investigating; no outside settlement",
    ),
    Ungradeable(
        # Corrected 2026-11-03: the 10-20 audit read these as attention asks with a salience bug. All
        # 63 `orion_is_asking` outcomes are memory-confirmation cards (orion/memory/episode/
        # confirmation.py); no salience or confidence exists before the ask, so there is nothing to
        # copy -- episode_memory.strength is a per-purpose constant the answer itself changes.
        "memory.confirmation", "attention_loop_outcome", "ungradeable:no_stated_confidence",
        "Orion makes no bet before asking Juniper to confirm a memory; add a confirm-chance bet "
        "(orion-prediction) when the card opens",
    ),
    # Corrected 2026-11-11: #3046 fixed the cosine copy (15/15 verdicts since 11-03 carry it), and
    # the grade reads the ask itself (``adapters.camera_ask``), so this shows the hit rate whenever
    # an answer lands in the window. What still blocks a status is that neither camera guess states a
    # confidence: face_cosine is a similarity (it barely ranks Juniper's "same" over "different",
    # AUC 0.59 on 37 answers), and the attribution score is rewritten every cycle. These entries
    # show only in a window with no answered ask.
    Ungradeable(
        "vision.same_person", "orion_ask", "ungradeable:no_stated_confidence",
        "face_cosine is a similarity, not a probability; record a P(same) bet when the ask opens "
        "(orion-prediction)",
    ),
    Ungradeable(
        "vision.person_confirm", "orion_ask", "ungradeable:no_stated_confidence",
        "the attribution score is a cosine the person model rewrites every cycle; record a P(yes) bet "
        "when the \"Is this <name>?\" ask opens (orion-prediction)",
    ),
    Ungradeable(
        "vision.person_confirm.camera_prior", "orion_ask", "ungradeable:no_stated_confidence",
        "the office camera's prior (config/person_model/camera_priors) chose the name, but the ask "
        "does not record it; store the prior p on the ask when it opens",
    ),
    Ungradeable(
        "body.gpu_power", "power_intent_settled", "ungradeable:source_bug",
        "expected_watts filled on 7/41 settled intents (10-20); record it at intent time",
    ),
    Ungradeable(
        "chat.reply_quality", "chat_response_feedback", "ungradeable:no_stated_confidence",
        "8 thumbs ever and no prediction; substrate_action_ratings.predicted_rating has 0 rows",
    ),
    # 2026-11-13: the daily bill bet exists (orion-prediction app/bill_forecast.py). These entries show
    # until a live bet's bill has settled inside the window. One bill a month, and the ~30 guesses at a
    # bill count as one answer (record.py), so a status needs 10 bills: about 10 months of live bets.
    Ungradeable(
        "forecast.energy.bill_kwh", "prediction_bill_forecast_kwh", "ungradeable:too_few",
        "one bill a month; status needs 10 settled bills with live bets (~10 months); the first live "
        "bill (period from 2026-10-19) should land ~11-19..11-22",
    ),
    Ungradeable(
        "forecast.energy.bill_usd", "prediction_bill_forecast_usd", "ungradeable:too_few",
        "one bill a month; status needs 10 settled bills with live bets (~10 months); a bill without "
        "a tax line cannot settle the pre-tax dollar range",
    ),
)
