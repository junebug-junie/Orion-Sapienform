"""Which domain a record belongs to, from its kind. One map for the explorers, who count what crossed two domains, and for orion-mind, which
has to name the domain of a look Prime asks for."""

from __future__ import annotations

from orion.refs import ref_kind

# Which domain a record belongs to: what "crossed two domains" is counted on. A named thing and a graph node are memory's.
DOMAIN_OF = {
    **dict.fromkeys(("memory_episode", "referent", "graph_node", "chat_turn", "day_letter", "dream_day", "dream_cycle"), "memory"),
    **dict.fromkeys(("embodied_action", "embodied_body_event", "embodied_roam", "energy_hour", "gpu_wait", "body_binding", "rest_transition",
                     "prediction_surprise", "visual_deferral"), "body"),
    **dict.fromkeys(("want", "orion_want", "pursuit", "pursuit_moment", "way_moment", "someone_moment", "project", "project_step", "reverie_question", "intention_close", "goal_episode"),
                    "intention"),
}


def domain_of(ref: str) -> str:
    return DOMAIN_OF.get(ref_kind(ref), "organ")


__all__ = ["DOMAIN_OF", "domain_of"]
