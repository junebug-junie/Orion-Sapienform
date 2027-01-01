"""In-repo HTTP callers of the model gateway must send X-Orion-Caller (issue #4260).

Leased evals get the header from orion.evals.leased_llm. The files below post to the
OpenAI or Anthropic door themselves, so each one must name the header in source.
AI Town's live Convex client is outside this repo (issue #4616).
"""
from __future__ import annotations

from pathlib import Path

REPO = Path(__file__).resolve().parents[1]

# Files that post to the gateway door and are not leased through leased_llm.
DIRECT_GATEWAY_CALLERS = (
    "orion/evals/leased_llm.py",
    "orion/evals/model_replay/pool_hold.py",
    "orion/integration/evals/run_now_ablation_eval.py",
    "orion/thought/evals/stance_task_boundary.py",
    "scripts/analysis/answer_first_test.py",
    "scripts/analysis/eval_personality_naming_grounding.py",
    "scripts/core_page_dry_run.py",
    "scripts/memory_supersede_eval.py",
    "scripts/memory_supersede_pass.py",
    "services/orion-ai-town/scripts/smoke_llm_rail.sh",
    "services/orion-durable-runs/evals/run_dream_day_eval.py",
    "services/orion-fcc/evals/compaction_replay.py",
    "services/orion-graphiti-adapter/scripts/graphiti_trial_clients.py",
    "services/orion-hub/evals/run_reading_link_targets_replay.py",
    "services/orion-hub/evals/run_reading_message_rewrite_eval.py",
    "services/orion-hub/evals/run_reading_resonance_eval.py",
)


def test_direct_http_gateway_callers_send_x_orion_caller():
    missing = []
    for rel in DIRECT_GATEWAY_CALLERS:
        text = (REPO / rel).read_text(encoding="utf-8")
        if "X-Orion-Caller" not in text and "CALLER_HEADER" not in text:
            missing.append(rel)
    assert missing == [], f"these gateway callers omit X-Orion-Caller: {missing}"
