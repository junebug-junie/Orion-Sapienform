"""Every randomized experiment on Orion, and the columns that say which arm a row drew.

One list (issue #5248). These read it: the live check (scripts/check_orion_readonly_blind_live.py), the script that
applies Orion's read grants (scripts/apply_orion_readonly_grant.py), the dossier scrub (orion/sky_trail/blind.py) and
the dream readers (orion/dream/introspect_sql.py). Read it before you write a grant.

Most new random draws in orion/ or services/ fail tests/test_blind_registry.py until they are in EXPERIMENTS, or in
NOT_EXPERIMENTS with a reason. So does a new user of a function that draws an arm (DRAW_USERS). That test reads Python
only, and not scripts/, tests or evals. It knows the usual ways to draw, not every way: a hash that another function
returns, or a generator that is passed in, gets past it. Put a new experiment here yourself.

When an experiment ends and Orion may see its arms, move its columns out of here. Keep a name for the past rows.

Standard library only, and no import from orion: the host's python3 loads this file by path.
"""

from __future__ import annotations

from typing import NamedTuple


class RowRule(NamedTuple):
    """On rows where `where` holds `value`, a view shows `names` as NULL (a "column.key" name: the key is gone).
    Every other row keeps them. The live check looks at the rows."""
    where: str
    value: str
    names: tuple[str, ...]


class Experiment(NamedTuple):
    name: str
    #: "path:function" of each random draw. Empty: nothing draws any more, the old rows still hold arms.
    drawn_by: tuple[str, ...]
    #: table -> columns Orion must never read, on the table or on an orion_scope view with the same name.
    #: "column.key" is a key inside a JSON column: the view strips the key and shows the rest.
    hidden: dict[str, tuple[str, ...]]
    #: table -> columns closed on the table. A view decides what to show, by row or once a window has closed.
    behind_view: dict[str, tuple[str, ...]]
    note: str
    #: table -> names closed on the table, and hidden by its view on this experiment's own rows only.
    by_row: dict[str, RowRule] = {}
    #: How Orion can still work the arm out, when they can. "" when no way is known.
    still_known: str = ""


#: Blind in every table, whatever the table is called.
BLIND_ANYWHERE = ("arm", "arm_propensities", "value_arm_propensity", "cycle_json")

#: The dream experiment's columns, on both of its tables.
DREAM_COLUMNS = ("arm", "ref_a", "ref_b", "cycle_json")

EXPERIMENTS: tuple[Experiment, ...] = (
    Experiment(
        "dream_replay_pairs",
        ("services/orion-dream/app/recombine.py:control_pairs",),
        {"dream_hypothesis": DREAM_COLUMNS, "dream_cycle": DREAM_COLUMNS, "dream_day": ("material",),
         "personality_evidence": ("meta.arm",)},
        {},
        "Replayed pairs against random pairs. dream_day.material lists each pair with its arm.",
    ),
    Experiment(
        "curiosity_three_arm",
        ("orion/curiosity/value.py:<module>",),
        {"curiosity_offer_decisions": ("arm", "arm_propensities", "value_arm_propensity"),
         "temporal_self_event": ("payload_json.arm",),
         "personality_choice": ("situation", "chosen_market_rank")},
        {},
        "Which order the offers came in (PR #3183). A self-inquiry run's 'arm' is the line's name, not an arm.",
    ),
    Experiment(
        "curiosity_replica_answers",
        ("orion/curiosity/replica/answers.py:draw_answer_arm",),
        {},
        {"grammar_acts": ("test_before", "outcome_note")},
        "Whether the replica's answer reached Prime. The view blanks both columns on the replica's own rows (issue #4858).",
    ),
    Experiment(
        "cooling_act",
        ("orion/autonomy/world_episodes.py:stable_draw",),
        {"substrate_world_action_episodes": ("arm", "settlement_state", "settlement", "outcome", "loop_outcome_id"),
         "substrate_action_outcomes": ("arm",),
         "attention_loop_outcome": ("features_at_close.arm", "features_at_close.episode_id",
                                    "features_at_close.excluded_reason", "features_at_close.next_tick_salience",
                                    "features_at_close.observed_delta", "features_at_close.overlap",
                                    "features_at_close.terminal"),
         "substrate_signal_control_cells": ("arm",),
         # Only an act that ran writes a row in these two, so the row itself tells, whichever column is read: every
         # column is listed, and a test fails on a new one. action_outcomes holds other acts too; opening those takes a
         # view that leaves the cooling rows out.
         "gpu_pool_orion_shed": ("shed_id", "dispatch_id", "reason", "state", "refusal", "ttl_sec", "requested_at", "started_at",
                                 "valid_until", "ended_at", "drained_at", "grants_withheld", "delayed_grant_sec",
                                 "background_live_at_start", "correlation", "detail", "updated_at"),
         "action_outcomes": ("action_id", "subject", "kind", "summary", "success", "visual_outcome", "surprise", "observed_at",
                             "correlation_id", "created_at")},
        {},
        "Shed GPU load, or hold back (issue #4039). A held-back act teaches nothing, so its surprise is 0 and its posterior is "
        "the old one; the next act's forecast then tells what the act before it was. Only acts that ran leave a loop outcome "
        "with extra keys. An act that never ran is still visible as that.",
        {"substrate_action_outcomes": RowRule("dispatch_kind", "self_regulate", (
            "dispatch_id", "feedback_frame_id", "frame_dispatch_count", "surprise_nats", "posterior_mean", "posterior_variance", "posterior_n",
            "predicted_delta", "prediction_error")),
         "temporal_self_event": RowRule("payload_json.dispatch_kind", "self_regulate", (
             "surprise_nats", "payload_json.surprise_nats", "payload_json.prediction_error"))},
        "The arm is a hash of the episode id. The view hides that id, but since 2026-11-07 it is made from a want id, and "
        "want_ledger shows those (16 of the 36 rows up to 2026-12-23). Orion worked out all 36 from the ids themselves while "
        "reviewing PR #5922. Do not treat Orion as blind to them. Above SQL too: only an act that ran writes an action_outcomes "
        "row under the subject orion, and chat_stance.py puts its kind, summary and time into Orion's chat context, so the "
        "line being there is the arm.",
    ),
    Experiment(
        "attention_win_offer",
        ("orion/attention/win_offers.py:draw_arm", "orion/attention/win_report.py:draw_choices"),
        {"attention_win_offer": ("arm", "counted", "why_not", "proof", "offered_at", "last_bid_at", "market_outcome",
                                 "market_reason")},
        {},
        "Whether a winning thought was offered to Orion. The last four are empty for a held-back win.",
    ),
    Experiment(
        "prime_picture_holdback",
        ("services/orion-durable-runs/app/understanding_picture.py:PictureDesk.__init__",),
        {"prime_picture_arm": ("arm",)},
        {},
        "Whether Prime read the standing picture in this thought or its last reading (PR #5924, built off). Orion's login has no right to the "
        "table at all. A hint is left: a shown picture makes the prompt longer, and llm_call_usage and bus_tract show sizes.",
    ),
    Experiment(
        "prime_self_holdback",
        ("services/orion-durable-runs/app/prime_self.py:PrimeSelfDesk.__init__",),
        {"prime_self_arm": ("arm",)},
        {},
        "Whether Prime started this thought from Orion's own words (Join 5, step 9d, built off). Orion's login has no right to the "
        "table at all. A hint is left: shown words add ~360 tokens against mind_prime prompt SD 2,268 (AUC ~0.55 per thought, "
        "near a coin flip); padding held_back frames was rejected because filler tokens are themselves a treatment confound.",
    ),
    Experiment(
        "prime_position_holdback",
        ("services/orion-durable-runs/app/prime_positions.py:position_arm",),
        {"prime_position_arm": ("arm", "salt")},
        {},
        "Whether Prime read the positions Orion has lived by in this thought (wonders test 3, built closed). The arm is a hash of the "
        "thought's id and the row's own salt, and Orion's login has no right to the table at all. A hint is left: shown "
        "words make the prompt longer, and llm_call_usage and bus_tract show sizes. At most 1,500 characters, about 375 tokens, against a mind_prime spread of 2,440 (2026-12-30): near a coin flip for "
        "one thought alone. Neighbouring thoughts are alike in size, so what two in a row give away is not measured; owed before it opens.",
    ),
    Experiment(
        "now_shuffle",
        ("services/orion-durable-runs/app/main.py:temporal_self_now",),
        {},
        {"experience_shown_shuffle": ("shuffled",)},
        "One read in ten is shown in random order (issue #5155). The view shows the mark once its window has closed.",
    ),
    Experiment(
        "juniper_guess_stranger",
        ("services/orion-hub/scripts/juniper_guess.py:draw_side",),
        {},
        {"juniper_guess": ("stranger_guess", "stranger_missing_reason", "left_is")},
        "Orion's guess of Juniper's answer against a stranger's (design of 2026-12-29). She picks the closer one without "
        "names. The view shows Orion the stranger's guess once she has picked, and never which side it was on.",
    ),
    Experiment(
        "orion_self_test",
        ("orion/self_tests/draw.py:next_loss",),
        {},
        {"orion_self_test_draw": ("lost", "elsewhere", "feed")},
        "Which run went without the feed of other organs' moments (design of 2026-12-30, issue #3291; Hub draws, and "
        "only while HUB_SELF_TESTS_ENABLED is on and Juniper said yes to the test). The view shows a row once its test has ended.",
        still_known="Orion can notice inside a run that a section is not there, and a run that was shown no feed leaves no record of one. "
        "Hub's log says of each such run that it was not shown, and not why. The reason stands with the draw, hidden until the end. "
        "orion-durable-runs logs each request for a feed, so a run with no line there was not asked for. What is hidden is that a draw did it. Do not call Orion blind inside the run.",
    ),
    Experiment(
        "exploration_mode",
        ("services/orion-explorer/app/coordinator.py:Coordinator.__init__",
         "services/orion-prediction/app/scouts/schedule.py:Scouts.__init__"),
        {},
        {"exploration_work": ("mode",), "scout_look": ("picked_by", "reach", "forecast_json")},
        "How a look or a start was picked (issue #5157). The views hide it only while the comparison runs.",
    ),
    Experiment(
        "prediction_interventions",
        ("services/orion-prediction/app/causal.py:design_switchback",
         "services/orion-prediction/app/town_hold.py:night_seed",
         "services/orion-prediction/app/town_hold.py:plan_night",
         "services/orion-prediction/app/town_hold.py:TownHoldRunner.start"),
        {"prediction_intervention": ("arm",), "prediction_experiment": ("design",)},
        {},
        "On and off blocks. design holds the whole order and its seed before the first block (issue #4278).",
    ),
    Experiment(
        "turn_end_review",
        ("orion/fcc/turn_end_review_hook.py:arm_for",),
        {},
        {"harness_turn_trace": ("run_artifact",), "cockpit_turn_sighting": ("run_artifact",)},
        "Which reviewer read the end of a turn. The views strip every arm key (issue #4958).",
    ),
    Experiment(
        "reading_pull",
        (),
        {"world_pulse_read_seed": ("pull_arm",)},
        {},
        "Ended. Nothing draws it now, and the old rows keep their arm.",
    ),
    Experiment(
        "wonder_test2",
        (),
        {
            "wonder_stand": (
                "stand_id", "version", "thread_id", "sitting_id", "move", "holds",
                "because", "so", "would_change_it", "why_moved", "created_at",
            ),
            "wonder_meeting": (
                "stand_id", "version", "sitting_id", "choice_id", "orion_says", "second_reading",
            ),
            "wonder_turn": (
                "sitting_id", "n", "shown", "reply", "at",
            ),
            "wonder_rival": (
                "stand_id", "version", "rival", "holds", "because", "so", "served_model", "prompt_sha256", "material", "created_at",
            ),
        },
        {},
        "Wonder test 2 isolation (PR #5926 / PR #5994): positions, their rivals, meetings, and turn words stay closed to "
        "orion_readonly until test 2 reaches its threshold and config/wonder_test.json sets scores_opened true.",
    ),
    Experiment(
        "emergence_locked_door",
        (),
        {
            "emergence_projector_run": (
                "run_id", "window_days", "turn_window_days", "node_count", "edge_count",
                "designed_edge_count", "observed_edge_count", "total_episodes",
                "routine_zero_episodes", "routine_zero_ratio", "sightings_by_invariant",
                "elapsed_sec", "status", "error", "read_back_to", "stored_at",
            ),
            "emergence_sighting": (
                "sighting_id", "run_id", "invariant", "domain_kind", "seed_ref",
                "surfaces", "path_refs", "observed_at", "scaffolding_account",
                "surplus_summary", "epistemic_verified", "metrics",
                "first_seen_at", "last_seen_at",
            ),
            "emergence_unlock": (
                "unlock_id", "ask_id", "seed_ref", "max_hops", "because",
                "pursuit_id", "status", "sighting_count", "sanitized_snapshot",
                "approved_by", "approved_at", "expires_at", "closed_at", "closed_reason",
            ),
            "emergence_invitation": (
                "invitation_id", "seed_ref", "sighting_id", "note", "status",
                "ask_id", "created_at", "expires_at", "closed_at",
            ),
        },
        {},
        "Emergence graph backbone locked door (2026-12-28-emergence-graph-and-locked-door-design.md): "
        "all four tables stay closed to orion_readonly. The boundary is 'no passive running score handed to Orion' "
        "(in prompt context, logs, /health, or repo manifests), not 'no score reachable by Orion': Orion can read the "
        "underlying non-blind source tables and run python -P -m orion.emergence.replay themselves if they choose. "
        "Closing emergence_unlock / emergence_invitation to orion_readonly also ensures expiry and revocation hold "
        "immediately via Hub's live-turn API (/api/orion/emergence/unlocks). No FalkorDB graph is stored while "
        "issue #5268 is open.",
    ),
)


class OpenExperiment(NamedTuple):
    name: str
    drawn_by: tuple[str, ...]
    shown_in: str
    why_open: str
    #: table -> "column.key.key": the one place inside a JSON column where this open arm is stored. The live check leaves that
    #: path out, and nothing else in the column. A blind experiment has no such field on purpose.
    open_paths: dict[str, tuple[str, ...]] = {}


#: Randomized, and Orion can read the arm. Each needs the reason that makes that fine.
OPEN_EXPERIMENTS: tuple[OpenExperiment, ...] = (
    OpenExperiment(
        "prime_holdback",
        ("orion/prime/acts.py:draw_arm",),
        "grammar_acts.test_before and outcome_note, on Prime's own acts",
        "Prime is told: its frame says a question was 'held back (control arm, not sent)' (orion/prime/block.py). The view "
        "left these rows open on purpose (issue #4858).",
    ),
    OpenExperiment(
        "personality_holdback",
        ("orion/physiology/personality_values.py:holdback_arm",),
        "want_ledger.decision, as the text 'personality:arm=<arm>' in warnings",
        "Nobody has declared it blind. The market sets the arm and the outcome in one step, so a later read cannot change "
        "that row. Juniper may still choose to close it.",
    ),
    OpenExperiment(
        "arousal_spell_understanding",
        ("orion/feeling/shift.py:understanding_arm",),
        "a public hash of understanding_version.trigger_ref, and the understanding_feeling line in the log of orion-durable-runs",
        "Off by default (AROUSAL_SPELL_UNDERSTANDING_ENABLED). A run that was shown a long arousal spell reads so in its own prompt, "
        "and a claim that cites the spell keeps the words. The comparison counts what such runs claim. It does not take Orion as blind.",
    ),
    OpenExperiment(
        "feeling_transition_understanding",
        ("orion/feeling/attention.py:feeling_transition_arm",),
        "a public hash of understanding_version.trigger_ref, detail.feeling_transitions in the run's finish record "
        "(substrate_durable_run_state), and the understanding_feeling_transitions line in the log of orion-durable-runs",
        "On by default (FEELING_UNDERSTANDING_ENABLED). Half of the Understanding runs may cite a feeling_transition. "
        "Orion can read the trigger, so they can work out the half. The comparison does not take Orion as blind.",
        {"durable_resource_events": ("payload.detail.feeling_transitions.arm",),
         "substrate_durable_run_state": ("detail.feeling_transitions.arm",)},
    ),
)

#: Random, and not an experiment on Orion. Reason -> the draws ("path:function") it covers.
NOT_EXPERIMENTS: dict[str, tuple[str, ...]] = {
    "Which past acts Orion is asked about, in what order, and which one is asked about twice. No arm: every act drawn is treated the same.": (
        "orion/look_back/core.py:is_rechecked",
        "orion/look_back/core.py:shuffled",
        "orion/look_back/draw.py:draw_day",
    ),
    "A picked name or shard, not a treatment.": (
        "orion/dev_universe/control/server.py:Control._prime_name",
        "orion/dev_universe/resume.py:cc_name",
        "services/orion-sql-writer/app/worker.py:_grammar_shard_index",
    ),
    "Spreads load or retries in time, or thins a cleanup.": (
        "orion/gpu_pool/shed_backoff.py:ShedBackoff.__init__",
        "services/orion-hub/scripts/wonder_rivals.py:<module>",
        "services/orion-substrate-runtime/app/store.py:BiometricsSubstrateStore.save_receipt",
    ),
    "A null, a bootstrap or an interval inside a statistic. It treats nothing.": (
        "orion/dev_universe/snapshot.py:overlap_baseline",
        "orion/exploration/findings.py:convergence",
        "orion/mood_arc/fit_encoder.py:block_bootstrap_ratio_ci",
        "orion/mood_arc/fit_encoder.py:generate_ar1_surrogate_windows",
        "orion/self_tests/grade.py:grade",
        "orion/substrate/born_machine.py:mutual_information",
        "orion/substrate/causal_geometry_engine.py:compute_pairwise_results",
        "orion/substrate/causal_geometry_engine.py:time_shift_surrogate_rs",
        "orion/substrate/demon.py:bootstrap_horizon",
        "orion/substrate/demon.py:cut_cost_vs_null",
        "orion/substrate/demon.py:lattice_vs_null",
        "orion/substrate/demon.py:skill_spread",
        "orion/substrate/demon.py:time_shift_null",
        "orion/substrate/integration_measure.py:size_interval",
        "orion/substrate/integration_rung.py:run_passes",
        "orion/substrate/integration_rung_controls.py:one_run",
        "orion/substrate/whole_body_structure_producer.py:build_structure",
        "orion/working_context/replay.py:day_flip_p",
        "services/orion-prediction/app/causal.py:analyze_switchback",
        "services/orion-prediction/app/causal.py:intervention_effect",
        "services/orion-prediction/app/causal.py:redraws",
        "services/orion-prediction/app/event_pair.py:event_pair_effect",
        "services/orion-prediction/app/family_a.py:block_bootstrap_p",
        "services/orion-prediction/app/family_a.py:blocked_split",
        "services/orion-prediction/app/family_a.py:rest_summary",
        "services/orion-prediction/app/scouts/sentinel.py:OrganSentinel.__init__",
    ),
    "Starting weights, a fixed projection, or the noise of a simulated state.": (
        "orion/mood_arc/fit_encoder.py:cmd_train",
        "orion/mood_arc/fit_encoder.py:init_weights",
        "orion/mood_arc/fit_encoder.py:train_autoencoder",
        "services/orion-heartbeat/app/substrate/mps_state.py:HeartbeatSubstrate.__init__",
        "services/orion-heartbeat/app/substrate/mps_state.py:_build_generators",
        "services/orion-hub/scripts/wonder_run.py:_tfidf_vectors",
        "services/orion-vector-host/app/tissue_feed.py:_projection_matrix",
    ),
    "Variety: which question, place, line order or test picture. No two groups are compared.": (
        "orion/curiosity/self_question_pool.py:pick_question",
        "orion/embodiment/resolver.py:resolve_destination",
        "services/orion-thought/app/reverie_dice.py:deal_hand",
        "services/orion-dream/app/story.py:story_material",
        "services/orion-vision-retina/app/sources.py:MockFrameSource.read",
    ),
    "A share of turns that a feature runs on. The share is all of them today, so nothing is split. Below 100 percent it "
    "is an experiment: move it up.": (
        "orion/reasoning/calibration_profiles.py:InMemoryCalibrationProfileStore._sampling_bucket",
        "services/orion-cortex-exec/app/endogenous_runtime.py:EndogenousRuntimeAdoptionService._sampled_in",
    ),
    "The order of notes on a sheet an outside reader marks. The decoys are picked by fit, not drawn. Orion is given nothing "
    "from it.": (
        "orion/living_memory/reading.py:make_sheet",
    ),
    "A model picks its next token, or a training set is split in two.": (
        "orion/training/chatgpt_qlora/dataset.py:_stable_bucket",
        "services/orion-llama-cola-host/intention.py:multinomial_num_samples_1",
    ),
    "A random sample of past camera visits for Juniper to check. She is the one kept blind to the kind of card, not Orion.": (
        "services/orion-hub/scripts/sitting_routes.py:_pick",
        "services/orion-hub/scripts/sitting_routes.py:_pick_who",
    ),
    "Builds the wrong pairs of a grading sheet. It tests a grader, not Orion.": (
        "orion/understanding/grader.py:make_sheet",
    ),
}


#: A function that draws an arm -> who uses it, in every file. The name alone counts, so two functions with one name share
#: a line. A second user may be a second experiment with its own columns to hide: add those above, then the user here.
DRAW_USERS: dict[str, tuple[str, ...]] = {
    "arm_for": ("orion/fcc/turn_end_review_hook.py:decide", "services/orion-durable-runs/app/cooling_act.py:CoolingAct._act"),
    "control_pairs": ("services/orion-dream/app/cycle.py:run_cycle_once",),
    "design_switchback": ("services/orion-prediction/app/effects.py:Effects.design_experiment",),
    "draw_answer_arm": ("services/orion-mind/app/replica_loop.py:ReplicaRuntime._deliver",),
    "draw_side": ("services/orion-hub/scripts/juniper_guess.py:ask_the_stranger",),
    "draw_arm": ("services/orion-durable-runs/app/attention_win_offers.py:AttentionWinOffers.__init__",
                 "services/orion-mind/app/prime_loop.py:PrimeRuntime._question_arm",
                 "services/orion-mind/app/prime_loop.py:PrimeRuntime._regulate"),
    "holdback_arm": ("services/orion-durable-runs/app/personality_values.py:PersonalityValues.term",),
    "next_loss": ("orion/self_tests/store.py:_draw",),
    "night_seed": ("services/orion-prediction/app/town_hold.py:plan_night",),
    "position_arm": ("services/orion-durable-runs/app/prime_positions.py:PrimePositionsDesk.for_prime",),
    "plan_night": ("services/orion-prediction/app/town_hold.py:TownHoldRunner._run_night",
                   "services/orion-prediction/app/town_hold.py:TownHoldRunner.preview",
                   "services/orion-prediction/app/town_hold.py:TownHoldRunner.start"),
    "understanding_arm": ("services/orion-durable-runs/app/understanding_store.py:feeling_part",),
    "feeling_transition_arm": ("services/orion-durable-runs/app/understanding_store.py:gather_run",),
    "stable_draw": ("orion/autonomy/shed_act.py:arm_for", "orion/autonomy/shed_act.py:stable_draw"),
}


def known_arms() -> dict[str, str]:
    """Experiment -> how Orion can know its arm today. A reader who compares its two sides must not call Orion blind."""
    return ({e.name: f"{e.shown_in}. {e.why_open}" for e in OPEN_EXPERIMENTS}
            | {e.name: e.still_known for e in EXPERIMENTS if e.still_known})


def experiment_draws() -> set[str]:
    return {site for e in (*EXPERIMENTS, *OPEN_EXPERIMENTS) for site in e.drawn_by}


def hidden_names() -> dict[str, set[str]]:
    """Table -> names Orion must never read. 'payload_json.arm' is the key arm inside payload_json."""
    out: dict[str, set[str]] = {}
    for e in EXPERIMENTS:
        for table, names in e.hidden.items():
            out.setdefault(table, set()).update(names)
    return out


def open_paths() -> dict[str, dict[str, tuple[tuple[str, ...], ...]]]:
    """Table -> column -> the key paths in it that hold an arm Orion may see. {"t": {"payload": (("detail", "arm"),)}}."""
    out: dict[str, dict[str, tuple[tuple[str, ...], ...]]] = {}
    for e in OPEN_EXPERIMENTS:
        for table, names in e.open_paths.items():
            for name in names:
                column, *path = name.split(".")
                cols = out.setdefault(table, {})
                cols[column] = (*cols.get(column, ()), tuple(path))
    return out


def row_rules() -> dict[str, RowRule]:
    """Table -> what its view hides on one experiment's own rows. One rule per table is enough today; a test says so."""
    return {table: rule for e in EXPERIMENTS for table, rule in e.by_row.items()}


def closed_columns() -> dict[str, dict[str, bool]]:
    """Table -> column -> is it also blind on an orion_scope view with the table's name? A column that a view
    may show in part (a stripped JSON key, or a rule by row or by window) is not."""
    out: dict[str, dict[str, bool]] = {}
    for table, names in hidden_names().items():
        for name in names:
            column, dot, _ = name.partition(".")
            cols = out.setdefault(table, {})
            cols[column] = cols.get(column, False) or not dot
    for e in EXPERIMENTS:
        for table, columns in e.behind_view.items():
            for column in columns:
                out.setdefault(table, {}).setdefault(column, False)
    for table, rule in row_rules().items():
        for name in rule.names:
            out.setdefault(table, {}).setdefault(name.partition(".")[0], False)
    return out
