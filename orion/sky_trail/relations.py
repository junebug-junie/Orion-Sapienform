"""One relation per table for both callers.

Rule: use ``orion_scope.<table>`` whenever that view exists, else ``public.<table>``. That is what
orion_readonly's search_path (``orion_scope, public``) resolves an unqualified name to. Naming the schema means
the Hub (role postgres) reads the same object as ``dig sky`` (role orion_readonly), so a Hub dossier never
holds what the blind views hide from Orion. ``orion/sky_trail/tests/test_coverage_and_relations.py`` keeps
SCOPED_VIEWS equal to the views created in scripts/sql and greps the resolver SQL for unqualified names.
"""

from __future__ import annotations

import re
from pathlib import Path

SCOPED_VIEWS = frozenset({
    "temporal_self_event",
    "substrate_action_outcomes",
    "memory_crystallizations",
    "memory_concept_relation_decisions",
    "personality_evidence",
    "attention_loop_outcome",
    "dream_day",
    "thought_decision",  # issue #4318 narrow citations view
    "cockpit_turn_sighting",  # issue #4958 arm key stripped
    "harness_turn_trace",
    "grammar_acts",  # issue #4858 replica plans and the holdback arm hidden
    "scout_look",  # issue #5157: picked_by and reach hidden while the comparison of modes runs
    "exploration_work",  # issue #5157: mode hidden while the comparison of modes runs
    "experience_shown_shuffle",  # issue #5155: which reads of the now were shuffled, hidden until its window closes
    "personality_choice",  # Orion's own choices: situation and rank hidden, options sorted
    "mind_run_phase",  # issue #5281: how Orion's own Mind runs went (scripts/sql/2026-12-16_grant_orion_readonly_mind_run_phase.sql)
    "gpu_pool_leases",  # issue #4286: the GPU queue, through the view (scripts/sql/2026-12-17_grant_orion_readonly_gpu_pool_leases.sql)
    "vision_individual",  # issue #5360: camera ids and labels; embeddings and boxes stay out
    "vision_individual_pair_verdict",  # issue #5360: same or different; face_cosine is one number
    "vision_visit_belief",  # issue #5788: who a visit was; no name before its camera passed (scripts/sql/2026-12-24_grant_orion_readonly_visit_belief.sql)
    "vision_belief_check",  # issue #5788: a sitting's cards; name and time only once answered (same file)
    "vision_naming_answer",  # issue #5374: camera-naming answers (scripts/sql/2026-12-18_grant_orion_readonly_vision_naming.sql)
    "curiosity_question_ask",  # PR #5929: Orion's questions for Juniper and her answers (scripts/sql/2026-12-25_grant_orion_readonly_curiosity_question.sql)
    "juniper_guess",  # Orion's guesses of Juniper's answers; the stranger's guess hidden until her tap (scripts/sql/2026-12-29_grant_orion_readonly_juniper_guess.sql)
    "juniper_card_words",  # her answers and corrections, for the privacy filter; one empty row says there are marks of what she took back (same file)
    "orion_self_test",  # issue #3291: Orion's tests on their own mind, and the answers (scripts/sql/2026-12-30_orion_scope_self_test.sql)
    "orion_self_test_draw",  # which run went without what: hidden until its test has ended (same file)
    "orion_day_correction",  # issue #5519: letter corrections, named columns only (scripts/sql/2026-12-19_grant_orion_readonly_orion_day_correction.sql)
    "act_links",  # Layer A4: 90-day act-to-act links view for orion_readonly
    "model_call_budget_event",  # Step 7a: shared model-call counter events view for orion_readonly
    "model_call_budget_refusal",  # issue #5620: which model calls were refused, and why
    "reading_comparison",  # issue #5711: how readings were compared with beliefs; times and counts, no words
    "model_call_budget_status",  # Step 7a: shared model-call counter status view for orion_readonly
    "act_downstream_use",  # was an act used later: covered while Orion looks back at it (scripts/sql/2026-12-29_orion_scope_marks_covered_while_looking_back.sql)
    "curiosity_run_outcomes",  # a run's score: covered while Orion looks back at it (same file)
    "want_act_reach",  # consult f020d6796ee3: which want reached which act, and by which key (scripts/sql/2026-12-25_orion_scope_want_act_reach.sql)
    "cognition_trace_otel",  # Hub opens a finished chat in Grafana after its cache drops the turn (scripts/sql/2026-12-31_orion_scope_cognition_trace_otel.sql)
})
_IDENT_RE = re.compile(r"[a-z_][a-z0-9_]{0,62}")
_VIEW_RE = re.compile(r"CREATE\s+(?:OR\s+REPLACE\s+)?VIEW\s+orion_scope\.(\w+)", re.IGNORECASE)
_DROP_RE = re.compile(r"^\s*DROP\s+VIEW\s+(?:IF\s+EXISTS\s+)?orion_scope\.(\w+)", re.IGNORECASE | re.MULTILINE)


def is_ident(name: str) -> bool:
    return bool(_IDENT_RE.fullmatch(name or ""))


def rel(table: str) -> str:
    if not is_ident(table):
        raise ValueError(f"not a plain table name: {table!r}")
    return f"orion_scope.{table}" if table in SCOPED_VIEWS else f"public.{table}"


def scoped_views_in_sql(sql_dir: Path) -> set[str]:
    """Views ``scripts/sql`` creates in orion_scope and does not later drop (rollback comments are ignored)."""
    made: set[str] = set()
    for path in sorted(sql_dir.glob("*.sql")):
        body = "\n".join(line for line in path.read_text(encoding="utf-8").splitlines()
                         if not line.lstrip().startswith("--"))
        made |= set(_VIEW_RE.findall(body))
        made -= set(_DROP_RE.findall(body))
    return made
