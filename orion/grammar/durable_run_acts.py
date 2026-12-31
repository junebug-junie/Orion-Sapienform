"""The act id of a durable run, for a caller outside orion-durable-runs (issue #5591).

A want-family durable run writes one act keyed on its run id (services/orion-durable-runs/app/run_acts.py FAMILIES).
A caller that only holds the run id (Hub, when a curiosity turn ends) names that act through this map. The actor and
verb here are pinned equal to FAMILIES by services/orion-durable-runs/tests/test_run_acts.py.

The id is computed, not looked up: a run that opened no act (urgent, never granted, run in-process) still gets an id
here. The act link writer drops a citing act that is not in grammar_acts (orion/grammar/act_links.py).
"""
from __future__ import annotations

from orion.grammar.acts import stable_act_id

DURABLE_RUN_ACTORS: dict[str, tuple[str, str]] = {
    "curiosity_investigate": ("durable.curiosity_investigate", "infer"),
    "self_inquiry": ("durable.self_inquiry", "ask"),
    "reminiscence": ("durable.reminiscence", "make"),
    "look_back": ("durable.look_back", "make"),
    "dream_day": ("dream.cycle", "make"),
    "pursuit": ("durable.pursuit", "make"),
}


def durable_run_act_id(family: str, run_id: str) -> str:
    actor, verb = DURABLE_RUN_ACTORS[family]
    return stable_act_id(actor, verb, str(run_id))
