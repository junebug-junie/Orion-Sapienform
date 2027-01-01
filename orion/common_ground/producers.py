"""Every producer that puts words into a turn, and the listeners it is for besides Juniper alone.

A slot is "<space>:<name>": one named place in a request, a prompt context or a prompt function. Each slot belongs to one
producer here, or to MECHANICS when it carries nothing about anybody. A slot in neither is dropped at run time, and
orion/common_ground/tests/test_producer_list.py fails the build, so a new producer cannot arrive unseen.

Spaces: hub (arguments of the unified turn), stance_request and run_request (the two bus requests), stance_inputs, stance (what the
stance prompt is rendered from), thought (ThoughtEventV1), prompt (build_harness_prompt), motor (the CLI process), governor
(what orion-harness-governor opens beside the motor), finalize (the 5b judge and response repair), quick (ack and mutter).
"""

from __future__ import annotations

from dataclasses import dataclass

NOBODY: frozenset[str] = frozenset()
KNOWN: frozenset[str] = frozenset({"someone", "several"})
THERE: frozenset[str] = frozenset({"someone", "several", "unknown"})
EVERYONE: frozenset[str] = frozenset({"someone", "several", "unknown", "public"})


@dataclass(frozen=True)
class Producer:
    name: str
    listeners: frozenset[str]    # besides Juniper alone, who gets everything
    slots: tuple[str, ...]
    what: str


def _p(name: str, listeners: frozenset[str], what: str, *slots: str) -> Producer:
    return Producer(name=name, listeners=listeners, slots=slots, what=what)


PRODUCERS: tuple[Producer, ...] = (
    # For somebody else too
    _p("time_and_cabinet", EVERYONE, "Date and time. Known people also get Orion's own cabinet readings (orion/situational/context.py).",
       "run_request:situation_prompt_fragment", "prompt:situation_prompt_fragment", "finalize:situation_notes"),
    _p("their_exchanges", KNOWN, "What this same person said to Orion before, and Orion's answers. Never another person's lines.",
       "run_request:recent_turns", "prompt:recent_turns", "stance_inputs:recent_conversation"),
    _p("first_reply", THERE, "What Orion already said to this same message, to these same people.",
       "run_request:first_reply", "prompt:first_reply", "finalize:first_reply"),
    _p("at_the_door", THERE, "What was said at the car about who is there, and whether they were told that nothing is hidden from Juniper.",
       "run_request:at_the_door", "prompt:at_the_door"),
    # Juniper alone: Hub
    _p("session_recent_lines", NOBODY, "The lines of this session, her other chats, and lines read back from storage.",
       "hub:continuity_messages", "quick:before"),
    _p("full_situation", NOBODY, "Home, weather, who is home, cameras, street, the car, how Juniper seems, the machines.",
       "hub:situation"),
    _p("words_juniper_brought", NOBODY, "Other people's words that she brought with a message (orion/schemas/carried.py). Said to her, not to Orion.",
       "stance_inputs:words_juniper_brought"),
    _p("outreach_provenance", NOBODY, "Why Orion last wrote to her unasked.", "hub:outreach_provenance"),
    _p("game_sitting", NOBODY, "The open game sitting.", "hub:game_sitting"),
    _p("held_wants", NOBODY, "Wants of Orion's that a stored link ties to this session (orion/way_round/lists.py).", "hub:held_wants"),
    _p("prime", NOBODY, "What Prime holds, asks and tends.",
       "hub:prime", "run_request:prime_block", "run_request:prime_block_dropped_lines", "run_request:prime_block_dropped_concerns",
       "run_request:prime_block_cut_concerns", "prompt:prime_block"),
    _p("pre_turn_appraisal", NOBODY, "The reading of her recent lines for strain, and the repair contract made from it.",
       "hub:pre_turn_appraisal", "stance_request:repair_bundle", "stance:repair_bundle", "run_request:repair_pressure_contract",
       "prompt:repair_overlay", "finalize:repair_overlay"),
    _p("association", NOBODY, "What Orion attends to: coalition nodes and open loops.",
       "stance_request:association", "stance:association", "stance:coalition_projection", "thought:strain_refs"),
    _p("surface_context", NOBODY, "What the page says about how and where the message was sent.",
       "stance_inputs:surface_context", "stance:surface_context"),
    _p("curiosity_run", NOBODY, "Orion's own run: its question, its focus, what it was told of its hires.",
       "hub:mind_appraisal_text", "hub:stance_view_message", "hub:role_teach", "stance_inputs:harness_user_message",
       "run_request:curiosity_focus"),
    _p("open_promises", NOBODY, "Promises and offers Orion made to Juniper.",
       "hub:promise_view", "stance:open_promises", "run_request:open_promises", "run_request:pending_offers",
       "finalize:open_promises", "finalize:pending_offers"),
    _p("earlier_lines", NOBODY, "Autopilot lines from before that no reply settled.",
       "hub:earlier_lines", "run_request:earlier_lines", "prompt:earlier_lines", "finalize:earlier_lines"),
    _p("attachments", NOBODY, "Pictures. They are opened with a file tool, and such a turn has none.",
       "run_request:attachments", "prompt:attachments"),
    # Juniper alone: quick reply
    _p("doing_now", NOBODY, "What Orion is doing right now, and the steps of the running turn.", "quick:doing", "quick:steps", "quick:said"),
    # Juniper alone: stance
    _p("mind_reading", NOBODY, "Mind's reading of the message and of Orion.",
       "stance:mind_coloring", "stance:self_readings_label_estimates", "thought:mind_work_shape"),
    _p("standing_picture", NOBODY, "The picture Orion holds before the message, with Prime's.", "stance:intent_head_start"),
    _p("my_day", NOBODY, "Orion's day so far, from stored arcs.", "stance:temporal_self_cue", "thought:day_citations"),
    _p("body_readings", NOBODY, "Unusual body signals.", "stance:self_readings"),
    _p("personality_cue", NOBODY, "What Orion keeps coming back to.", "stance:personality_cue"),
    _p("self_track_record", NOBODY, "What Orion is failing at, from settled bets.", "stance:self_track_record"),
    _p("shown_choice", NOBODY, "What Orion set for their own runs.", "stance:shown_choice"),
    _p("self_prediction", NOBODY, "Orion's private bet about the turn.", "stance:self_prediction_enabled", "thought:self_prediction"),
    _p("brain_context", NOBODY, "Everything cortex-exec builds for a turn: beliefs, relationship, reverie, lived answers, operational self.",
       "stance:chat_stance_inputs", "stance:chat_attention_frame", "stance:orion_identity_summary",
       "stance:juniper_relationship_summary", "stance:stance_prepare_requested", "stance:orion_operational_self"),
    _p("autonomy_state", NOBODY, "Drives, tensions and recent actions.", "stance:autonomy_slice", "thought:autonomy_slice"),
    _p("recall", NOBODY, "Memory search, at the stance and after it.",
       "hub:retrieval_query", "stance_request:retrieval_query", "stance:retrieval_query"),
    _p("grounding_capsule", NOBODY, "Memory digests, core pages, lived answers and notes, on the thought the motor and the judge read.",
       "stance:grounding_capsule", "thought:grounding_capsule"),
    # Juniper alone: motor
    _p("tools", NOBODY, "Shell, files, messages, web, cameras, reading and introspection servers, database credentials.",
       "hub:reading_context", "hub:reading_only", "hub:reading_parent_run_id", "hub:workspace", "run_request:reading_binding", "run_request:reading_only",
       "run_request:wonder_binding", "run_request:permissions", "run_request:workspace", "prompt:reading_binding", "prompt:reading_only",
       "prompt:wonder_binding", "prompt:workspace", "motor:reading_binding", "motor:reading_only", "motor:wonder_binding", "motor:workspace"),
    _p("resumed_session", NOBODY, "An earlier CLI session, with all it read.", "run_request:resume_key", "motor:resume_key"),
    _p("warm_session", NOBODY, "The CLI process kept warm for Juniper's chat.", "motor:chat_reply"),
    _p("task_anchor", NOBODY, "Her message or the run's focus, kept in the system prompt.", "motor:task_anchor"),
    _p("last_tool_fetch", NOBODY, "Which tools the session's last turn read with.", "prompt:prior_tool_fetch_names"),
    _p("working_notes", NOBODY, "Orion's notes from earlier turns of the session.", "prompt:working_notes_block"),
    _p("map_reminder", NOBODY, "Orion's map and ways, from what the last turn touched.", "prompt:map_reminder_block"),
    _p("serving_line", NOBODY, "Which machine and model serve the turn.", "prompt:serving_placement"),
    _p("feeling_offer", NOBODY, "A feeling of Orion's the turn may notice.", "governor:feeling_offer"),
    _p("interjections", NOBODY, "Messages of Juniper's sent while the turn runs.", "governor:interjections"),
    _p("turn_end_review", NOBODY, "The review of Orion's work before the turn ends.", "governor:turn_end_review"),
    # Juniper alone: finalize
    _p("substrate_appraisal", NOBODY, "What the draft did to open loops and strain.", "finalize:substrate_appraisal"),
    _p("finalize_tool_retry", NOBODY, "The camera look the judge can ask for.", "governor:finalize_tool_retry"),
)

# Slots that carry nothing about anybody but the message itself: ids, routes, budgets, flags, and the message.
MECHANICS: frozenset[str] = frozenset({
    *(f"hub:{n}" for n in (
        "bus", "correlation_id", "session_id", "user_message", "payload", "emit_observation_fn", "settings", "harness_rpc_bus",
        "harness_step_relay", "harness_step_queue", "cockpit_sink", "cockpit_run_holder", "utterance_origin", "client_meta", "urgent",
        "draft_preview", "turn_origin", "persist_correlation_id", "stored_user_message",
        "chat_retry_remains", "persist_attempt", "user_sent_at", "listener", "door", "stored_ids",
        "at_the_door", "said", "reply_gate", "again")),
    "hub:picture_origin_trusted",
    *(f"stance_request:{n}" for n in (
        "schema_version", "correlation_id", "session_id", "user_message", "stance_inputs", "llm_profile", "llm_route", "gpu_lease",
        "caller_handles_lane_fallback", "turn_workflow", "background_metacog", "listener", "asks_who_speaks", "keep_nothing")),
    *(f"stance_inputs:{n}" for n in ("user_message", "utterance_origin", "turn_origin")),
    *(f"stance:{n}" for n in (
        "session_id", "user_message", "stance_inputs", "metadata", "response_format", "chat_template_kwargs", "gpu_lease", "llm_route",
        "llm_lane", "listener", "listener_words", "asks_who_speaks", "keep_nothing")),
    # The stance's own words for this turn. They were written from a fenced stance.
    *(f"thought:{n}" for n in (
        "event_id", "correlation_id", "session_id", "created_at", "profile", "imperative", "tone", "evidence_refs",
        "repair_pressure_level", "trust_rupture_score", "disposition", "disposition_reasons", "boundary_register", "stance_failed",
        "stance_harness_slice", "llm_profile", "producer", "model_id", "spoken_name", "listener_applied")),
    *(f"run_request:{n}" for n in (
        "gpu_lease", "inference_timeout_sec", "reply_budget_sec", "schema_version", "correlation_id", "thought_event", "user_message",
        "answer_contract", "fcc_model_label", "mode", "utterance_origin", "workflow", "no_write", "chat_correlation_id",
        "heard_message", "draft_preview", "listener", "keep_nothing")),
    *(f"prompt:{n}" for n in ("thought", "user_message", "answer_contract", "listener")),
    *(f"motor:{n}" for n in (
        "prompt", "correlation_id", "fcc_model_label", "timeout_sec", "gpu_lease", "pool_state", "turn_workflow", "gh_read_only",
        "gh_no_merge", "max_output_tokens", "reply_cap", "no_tools", "no_transcript", "_")),
    # Receipts are of this turn's own steps, and such a turn runs no tool.
    *(f"finalize:{n}" for n in (
        "draft_text", "thought_event", "grammar_receipts", "tool_execution", "finalize_overlay", "user_message", "emergence_permitted",
        "promise_ledger", "llm_route", "llm_lane", "gpu_lease", "allow_chat_fallback", "messages", "raw_user_text",
        "structured_output_schema", "structured_output_schema_name", "structured_output_method", "structured_output_thinking_policy",
        "max_tokens", "chat_template_kwargs", "metadata", "reflection", "listener_words")),
    *(f"quick:{n}" for n in ("user_message", "listener_words")),
})

# Doors that keep Juniper's full context though somebody else reads the reply, by her decision, with a check on the reply in place of
# the fence. A caller names itself with ``door=`` on the unified turn. "callsyne": PR #6102.
FULL_CONTEXT_DOORS: frozenset[str] = frozenset({"callsyne"})

PRODUCER_OF_SLOT: dict[str, Producer] = {slot: p for p in PRODUCERS for slot in p.slots}
