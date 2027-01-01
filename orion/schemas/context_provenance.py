"""Provenance classification for chat-turn context (``ctx``) keys.

``executor.py`` assembles ~80 keys into a single ``ctx`` dict over the course
of a turn — some are live substrate/biometric projections computed this tick,
some are memory retrieved from a recall backend, some are static identity
config, some are the user's own message. Nothing previously distinguished
these at the point Orion has to talk about them, which is how a GitHub file
fetch got narrated as live substrate computation "this turn" (see
docs/superpowers/pr-reports for the incident). This module is the registry
that makes that distinction inspectable and enforceable.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict

ContextSourceKind = Literal[
    "live_runtime_projection",
    "derived_summary",
    "memory_recall",
    "static_identity_config",
    "user_input",
]
# Deliberately no "external_tool_fetch" kind yet: the literal incident this
# registry was built for (a GitHub MCP fetch narrated as live computation)
# happens at the harness/agent-session level, invisible to this repo's own
# ctx dict -- orion/harness/fcc_motor.py's tool-result formatting
# (_tool_result_body_text / _summarize_content_blocks) is where that content
# actually gets produced, and nothing here tags it. A kind with no producer
# and no consumer is exactly the "names the world without changing what
# Orion can perceive" pattern AGENTS.md bans -- add it back only alongside
# that wiring, not before.


class ContextKeyProvenance(BaseModel):
    model_config = ConfigDict(extra="forbid")

    key: str
    source_kind: ContextSourceKind
    description: str


def _entry(key: str, source_kind: ContextSourceKind, description: str) -> ContextKeyProvenance:
    return ContextKeyProvenance(key=key, source_kind=source_kind, description=description)


# Content-bearing ctx keys: anything Orion could plausibly narrate or draw a
# claim from. Every key here has a real producer somewhere in the substrate/
# cortex-exec pipeline (see docstrings on the source functions) — this
# registry only classifies, it does not compute.
CONTEXT_PROVENANCE_REGISTRY: dict[str, ContextKeyProvenance] = {
    entry.key: entry
    for entry in [
        # --- static identity / config: loaded once, stable across turns ---
        _entry(
            "orion_identity_summary",
            "static_identity_config",
            "Identity kernel summary lines. Since 2026-09-08 the FIRST line may be Orion's own "
            "self-definition (marker 'In my own words'), a live_runtime_projection carried on this "
            "key for template compatibility -- see orion_self_definition.",
        ),
        _entry(
            "orion_self_definition",
            "live_runtime_projection",
            "Latest self:definition row from self_concept_history (Orion's own words, written "
            "during a self-inquiry curiosity run); hydrated by the shared self reader.",
        ),
        _entry(
            "orion_operational_self",
            "live_runtime_projection",
            "How Orion is running right now, measured by code: failing faculties, recent changes, machines, "
            "models, car link. Redis orion:self:operational:latest, written by orion-durable-runs; never "
            "Orion's own words (orion/self_state/operational.py).",
        ),
        _entry(
            "orion_self_showing_chat",
            "live_runtime_projection",
            "Latest self:showing:chat row from self_concept_history (Orion's own note on how they "
            "show up in chat); hydrated by the shared self reader.",
        ),
        _entry(
            "orion_self_body",
            "live_runtime_projection",
            "Metadata pointer for the latest self:body row in self_concept_history (date, version, "
            "where to read the rest; one-line pointer only); hydrated by the shared self reader.",
        ),
        _entry(
            "orion_lived_gists",
            "live_runtime_projection",
            "Orion's own short versions of the pinned lived answers (self:lived_gist:<qid> rows in "
            "self_concept_history, paired to the current self:lived:<qid> answer by the felt-state "
            "reader); set by cortex-exec apply_lived_self_to_ctx, rendered in WHO YOU ARE.",
        ),
        _entry(
            "orion_lived_full",
            "live_runtime_projection",
            "The one full pinned lived answer a Juniper turn touches (relevance pick in cortex-exec); "
            "rendered in WHO YOU ARE under the gists.",
        ),
        _entry(
            "orion_positions",
            "live_runtime_projection",
            "The positions Orion took in wonder sittings and then lived by for weeks, in their own words "
            "(wonder_stand and wonder_meeting, orion/curiosity/wonder_mine.py); rendered in WHO YOU ARE. "
            "Absent while POSITIONS_OPEN is False.",
        ),
        _entry("juniper_relationship_summary", "static_identity_config", "Relationship summary lines."),
        _entry(
            "orion_core_page_juniper",
            "memory_recall",
            "Latest page:juniper row from self_concept_history: Orion's own page 'who Juniper is to "
            "me', folded nightly from cited person_fact / episode_memory records "
            "(orion/memory/pages/juniper.py); hydrated by the felt-state reader.",
        ),
        _entry(
            "orion_core_page_origin",
            "memory_recall",
            "Latest page:origin row from self_concept_history: Orion's own page 'how I came to be', "
            "folded nightly from cited stance / episode_memory / self:definition records "
            "(orion/memory/pages/origin.py); hydrated by the felt-state reader.",
        ),
        _entry(
            "orion_voice_note",
            "memory_recall",
            "Latest self:lived:lived.voice row from self_concept_history: Orion's own voice note "
            "(how I choose to sound), written in a self-inquiry run after a readout of their reply "
            "habits; hydrated by the felt-state reader (voice mirror).",
        ),
        _entry(
            "orion_core_page_lately",
            "memory_recall",
            "Latest page:lately row from self_concept_history: Orion's own page 'what has mattered "
            "lately', folded nightly from cited episode_memory rows of the last 14 days, open "
            "follow-ups and undistilled Hub chat (orion/memory/pages/lately.py); hydrated by the "
            "felt-state reader.",
        ),
        _entry(
            "orion_core_page_anchor",
            "static_identity_config",
            "Latest page:anchor row from self_concept_history: fixed lines Juniper wrote by hand "
            "(produced_by juniper_anchor), shown first in RELATIONSHIP; the nightly fold never "
            "writes it (orion/memory/pages/anchor.py); hydrated by the felt-state reader.",
        ),
        _entry(
            "orion_concept_page_titles",
            "memory_recall",
            "Active page:concept:* ids from self_concept_history, minus archived rows in "
            "memory_page_status. Titles only, never scratch wiki pages; hydrated by the "
            "felt-state reader for the chat prompt title index.",
        ),
        _entry("response_policy_summary", "static_identity_config", "Response policy summary lines."),
        _entry("identity_kernel_source", "static_identity_config", "Which identity kernel file was loaded."),
        _entry("personality_file", "static_identity_config", "Declared personality file for this turn."),
        # --- memory recall: retrieved from a persisted recall/PCR backend ---
        _entry("recall_bundle", "memory_recall", "Raw recall backend results."),
        _entry("recall_fragments", "memory_recall", "Selected recall fragments for the turn."),
        _entry("memory_used", "memory_recall", "Flag/summary of which memory was actually used."),
        _entry("memory_bundle", "memory_recall", "Bundled memory retrieval result."),
        _entry("pcr_memory", "memory_recall", "PCR (persistent chat recall) memory payload."),
        _entry("memory_digest", "memory_recall", "Compact digest of recalled memory."),
        _entry("continuity_digest", "memory_recall", "Digest of continuity-relevant recalled memory."),
        # --- derived summary: deterministic reduction of other context or of persisted past
        # records (recent_arcs, recent_attention), not itself live ---
        _entry("belief_digest", "derived_summary", "Reduction of the unified relational belief graph."),
        _entry("situation_brief", "derived_summary", "Situation summary derived from ctx."),
        _entry("presence_context", "derived_summary", "Presence/availability framing derived from ctx."),
        _entry("temporal_phase", "derived_summary", "Time-of-day/temporal phase label."),
        _entry("situation_affordances", "derived_summary", "Derived list of situational affordances."),
        _entry("situation_prompt_fragment", "derived_summary", "Rendered situation prompt fragment."),
        _entry("world_context_capsule_loaded", "derived_summary", "Whether a world-context capsule was loaded."),
        _entry("capsule_age_hours", "derived_summary", "Age of the loaded world-context capsule."),
        _entry("capsule_filtered_reason", "derived_summary", "Why the world-context capsule was filtered."),
        _entry("stance_world_context_items_used", "derived_summary", "Count of world-context items folded into stance."),
        _entry("politics_context_suppressed", "derived_summary", "Whether politics-sensitive context was suppressed."),
        _entry("trigger", "derived_summary", "What triggered this turn (raw label)."),
        _entry("trigger_kind", "derived_summary", "Classified kind of turn trigger."),
        _entry("context_summary", "derived_summary", "General context summary derived for the turn."),
        _entry("episode_summary", "derived_summary", "Summary of the current episode."),
        _entry(
            "metacog_event_evidence",
            "derived_summary",
            "Fixed-template rendering (no LLM) of the metacog trigger's own evidence mapping: "
            "severity, magnitude, evidence lines, touched nodes (executor.py "
            "_metacog_event_evidence_cue over orion/metacog map_metacog_trigger).",
        ),
        _entry(
            "trigger_upstream_json",
            "derived_summary",
            "JSON-rendered trigger.upstream: the per-trigger-kind evidence the metacog gate "
            "already built (fired conditions, recon loss, relational evidence). May be trimmed "
            "to '{}' when the draft prompt is over budget.",
        ),
        _entry(
            "recent_attention",
            "derived_summary",
            "Orion's last few narrated moments of attention: a fixed-template reduction (no LLM) of "
            "persisted substrate_attention_schema rows, age-labelled ('about 2 hours ago'); a record of "
            "recent past attention, not this tick (app/recent_attention_reader.py, "
            "orion/substrate/recent_attention_cue.py).",
        ),
        _entry("chat_stance_brief", "derived_summary", "Parsed task_mode/conversation_frame stance brief."),
        _entry("prior_chat_stance_brief", "derived_summary", "Previous turn's stance brief."),
        _entry("prior_stance", "derived_summary", "Previous turn's full stance."),
        _entry("collapse_entry", "derived_summary", "Collapse-mirror entry for this turn."),
        _entry("collapse_json", "derived_summary", "JSON-rendered collapse-mirror entry."),
        _entry("speech_contract", "derived_summary", "Rendered per-turn speech contract."),
        _entry("world_context_capsule", "derived_summary", "Loaded world-context capsule content."),
        _entry("journal_pageindex_context", "memory_recall", "Journal page-index retrieval context."),
        # --- live runtime projection: computed this tick by a substrate/biometrics/turn-effect engine ---
        _entry("biometrics", "live_runtime_projection", "Live biometrics substrate reading."),
        _entry("biometrics_json", "live_runtime_projection", "JSON-rendered biometrics reading."),
        _entry("spark_state_json", "live_runtime_projection", "JSON-rendered spark engine state."),
        _entry("turn_effect", "live_runtime_projection", "Live turn-effect engine output."),
        _entry("turn_effect_json", "live_runtime_projection", "JSON-rendered turn-effect output."),
        _entry("turn_effect_evidence", "live_runtime_projection", "Evidence backing the turn-effect output."),
        _entry("turn_effect_evidence_json", "live_runtime_projection", "JSON-rendered turn-effect evidence."),
        _entry("recent_turn_effect_alerts_json", "live_runtime_projection", "Recent turn-effect alerts."),
        _entry("system_alert_tags", "live_runtime_projection", "Live system alert tags."),
        _entry("turn_effect_policy", "live_runtime_projection", "Policy derived from live turn-effect state."),
        _entry("turn_effect_policy_json", "live_runtime_projection", "JSON-rendered turn-effect policy."),
        _entry("turn_effect_explanations", "live_runtime_projection", "Explanations for the live turn-effect output."),
        _entry("turn_effect_explanations_json", "live_runtime_projection", "JSON-rendered turn-effect explanations."),
        _entry("metacog_biometrics_cue", "live_runtime_projection", "Compact live biometrics cue for metacog prompts."),
        _entry("metacog_biometrics_cue_enrich", "live_runtime_projection", "Enriched live biometrics cue."),
        _entry("execution_trajectory_projection", "live_runtime_projection", "Live execution-trajectory projection."),
        _entry("transport_bus_projection", "live_runtime_projection", "Live transport-bus projection."),
        _entry("active_node_pressure_projection", "live_runtime_projection", "Live substrate pressure-field projection."),
        _entry("attention_broadcast", "live_runtime_projection", "Live substrate attention-broadcast projection."),
        _entry(
            "temporal_self_cue",
            "live_runtime_projection",
            "Where Orion is in its own day: one paragraph rendered by a fixed template (no LLM) from "
            "orion-durable-runs' current Temporal Self frame (GET /temporal-self/frame, at most "
            "TEMPORAL_SELF_CUE_MAX_AGE_SEC old), every clause citing [arc:<id>]. Set by orion-thought "
            "for the unified turn's stance_react only (app/temporal_self_cue.py).",
        ),
        _entry(
            "self_readings",
            "live_runtime_projection",
            "Body signals that are high or unusual for themselves right now: a fixed template (no "
            "LLM) over substrate_node_prediction_error_history, each line scored 0-10 against the "
            "signal's own 7 days and citing [pe:<node>@<observed_at>] ([alarm:...] for an alarm). Set by orion-thought for "
            "stance_react (app/self_readings_cue.py, orion/attention/self_readings.py).",
        ),
        _entry(
            "self_track_record",
            "derived_summary",
            "What Orion is failing at or misjudging right now: a fixed template (no LLM, "
            "orion/self_monitor/cue.py) over the self-monitor state orion-durable-runs publishes to "
            "Redis orion:self_monitor:latest -- held broken / unreliable / miscalibrated faculties "
            "only, numbers from each faculty's settled bets over 7 days, <= 300 chars; absent or "
            "stale state renders nothing. Set by orion-thought for stance_react "
            "(app/self_track_record_cue.py).",
        ),
        _entry(
            "orion_now",
            "derived_summary",
            "Orion's now for reverie (integration patch 3): the few most salient experiences OTHER "
            "organs recorded since reverie last looked, one line each from orion-durable-runs' GET "
            "/temporal-self/now (labels code-written from temporal_self_event rows, no LLM), each citing "
            "[experience:<id>]. Cites are checked against the shown row (POST /temporal-self/now/use). "
            "Set by orion-thought for reverie_question only (app/reverie.py build_reverie_now_cue).",
        ),
        _entry(
            "personality_cue",
            "derived_summary",
            "What Orion keeps coming back to: a fixed template (no LLM, orion/personality/cue.py) "
            "over orion-durable-runs' personality graph frame (GET /personality/frame), each line an "
            "excerpt of Orion's own words with the lanes and counts behind it. A record, not an "
            "instruction. Set by orion-thought for stance_react "
            "(app/personality_cue.py) and by Hub for curiosity kickoff and outreach.",
        ),
        _entry(
            "shown_choice",
            "derived_summary",
            "What Orion set for the start of their own curiosity and self-inquiry runs: one line, no "
            "LLM, out of the choices they made with `dig shown` (orion/curiosity/shown.py stance_line), with their reason. Set by "
            "orion-thought for stance_react on Juniper's turns (app/shown_choice_cue.py).",
        ),
        _entry(
            "admission",
            "live_runtime_projection",
            "Whether Orion's background LLM work was made to wait: windowed read of gpu_pool_events "
            "(n waits / of requests / longest wait over the last window), TTL-cached; key absent "
            "means unknown, not calm (app/admission_cue.py).",
        ),
        _entry(
            "recent_trend_signals",
            "live_runtime_projection",
            "Latest per-node prediction error and each node's most notable biometrics-induction "
            "channel, read from already-persisted signal tables (app/metacog_trend_reader.py, "
            "orion/substrate/metacog_trend_signals.py).",
        ),
        _entry("recent_trend_signals_json", "live_runtime_projection", "JSON-rendered recent_trend_signals."),
        _entry("curiosity_signals", "live_runtime_projection", "Live curiosity/drive signals."),
        _entry("metacog_substrate_cue", "live_runtime_projection", "Compact live substrate cue for metacog prompts."),
        _entry("substrate_eventfulness_score", "live_runtime_projection", "Live substrate eventfulness score."),
        _entry("substrate_eventfulness_reasons", "live_runtime_projection", "Reasons behind the live eventfulness score."),
        # --- user input: this turn's message and directly-derived transcript ---
        _entry("user_message", "user_input", "The user's message this turn."),
        _entry("message_history", "user_input", "Conversation transcript."),
    ]
}

# Pure request/routing plumbing: correlation ids, trace ids, flags, and other
# bookkeeping that carries no cognitive content and that Orion would never
# legitimately narrate as perceived/recalled/computed signal. Exempted from
# the registry-coverage requirement rather than force-classified into one of
# the six meaningful kinds above.
PLUMBING_KEYS: frozenset[str] = frozenset(
    {
        # Voice mirror: a marker ({age_days}) that Orion's newest voice note is older than 30
        # days and was not rendered; recorded as voice_note=stale on the turn. Not a memory.
        "orion_voice_note_stale",
        # Lived-lane trace: question ids, counts and a reason, never text (capsule provenance["lived"]).
        "orion_lived_trace",
        "metadata",
        "lane",
        "user_id",
        "trigger_source",
        "trace_id",
        "parent_event_id",
        "correlation_id",
        "plan_metadata",
        "trigger_correlation_id",
        "trigger_trace_id",
        "recall",
        "plan_recall_profile",
        "debug",
        "_cortex_exec_grammar_collector",
        "_cortex_exec_grammar_request_recorded",
        "options",
        "verb",
        "_run_scope_corr_id",
        "prior_step_results_by_corr",
        "prior_step_results",
        "prior_step_results_by_service",
        # debug/telemetry about the prompt-construction process itself, not content:
        "chat_stance_debug",
        "metacog_ctx_trim_applied",
        "metacog_draft_prompt_chars",
        "metacog_draft_section_sizes",
        "metacog_enrich_prompt_chars",
        "metacog_enrich_section_sizes",
        "metacog_entry_id",
        # template switch only: labels Mind's numbers as Orion's own estimates (stance_react.j2)
        "self_readings_label_estimates",
        # which inference node served the last LLM call (gateway meta.served_by), routing only:
        "llm_serving_node",
        # memoization for context_provenance_for_ctx itself, not turn content:
        "_context_provenance_cache",
    }
)


def classify(key: str) -> ContextSourceKind | None:
    """Look up a ctx key's provenance. None means unclassified (neither a
    registered content key nor a known plumbing key) — callers should treat
    that as "needs a registry entry," not as a silent default."""
    entry = CONTEXT_PROVENANCE_REGISTRY.get(key)
    return entry.source_kind if entry else None
