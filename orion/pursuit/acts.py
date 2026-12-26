"""The acts of a pursuit: open, pick up, each choice of what is next, and Prime's stop.

Each is one short act under ``orion.pursuit`` that closes at once. ``object_ref=pursuit:<id>`` joins them. No act stays open for the
life of a pursuit: the ledger closes an act past its horizon as a failure (orion/grammar/act_ledger.py), while the work may go on.

The outcome is 1 when the choice was stored. It is a receipt for the choice, and says nothing about whether the work came to anything:
what an ending left behind is in ``orion_pursuit.left_refs``. A stop by Juniper is her act and files none here.
"""

from __future__ import annotations

from datetime import datetime
from typing import Optional

from orion.grammar.acts import act_closed_event, act_opened_event, build_act, stable_act_id
from orion.grammar.output_used_families import act_signal_for
from orion.schemas.grammar import ActV1, GrammarEventV1
from orion.schemas.orion_pursuit import PURSUIT_ACTOR, OrionPursuitMomentV1, pursuit_ref

SOURCE_SERVICE = "orion-durable-runs"
SOURCE_COMPONENT = "pursuit.act"
ACT_VERB = "infer"      # each is a decision, as a thought of Prime is
HORIZON_SEC = 60.0
BASIS = ("artifact_produced = the choice was stored in orion_pursuit_moment, in the transaction that made it. Only a receipt for the "
         "choice: it says nothing about whether the pursuit came to anything")
# The moments that are a choice somebody made. A turn's end, a pause and a starving are facts, not choices.
CHOICES = frozenset({"opened", "picked_up", "waiting", "finished", "let_go", "stopped"})
CHOOSERS = frozenset({"orion", "prime"})


def files_an_act(verdict: str, said_by: str) -> bool:
    return verdict in CHOICES and said_by in CHOOSERS


def act_id_for(moment_id: str) -> str:
    return stable_act_id(PURSUIT_ACTOR, ACT_VERB, moment_id)


def build_pursuit_act(moment: OrionPursuitMomentV1, *, want_id: Optional[str] = None, parent_act_id: Optional[str] = None) -> ActV1:
    """Only the opening names the want: every later act would fill the want's own story with one pursuit."""
    opening = moment.verdict == "opened"
    return build_act(actor=PURSUIT_ACTOR, verb=ACT_VERB, key=moment.moment_id,
                     **act_signal_for(ACT_VERB, PURSUIT_ACTOR, horizon_sec=HORIZON_SEC, basis=BASIS), object_ref=pursuit_ref(moment.pursuit_id),
                     goal_ref=f"want:{want_id}" if opening and want_id else None, parent_act_id=parent_act_id if opening else None)


def act_events(moment: OrionPursuitMomentV1, *, want_id: Optional[str] = None, parent_act_id: Optional[str] = None,
               ) -> tuple[GrammarEventV1, GrammarEventV1]:
    act = build_pursuit_act(moment, want_id=want_id, parent_act_id=parent_act_id)
    at: datetime = moment.at
    # No correlation_id: the ledger charges every act that carries a turn's id with that turn's whole GPU time, and one turn can make
    # several choices. The turn is on the moment's row.
    about = {"source_service": SOURCE_SERVICE, "source_component": SOURCE_COMPONENT, "correlation_id": None, "at": at}
    # Orion's words stay in their own table. The note says which choice it was.
    said = moment.verdict if moment.verdict != "waiting" else f"next: {moment.next_kind}"
    who = "" if moment.said_by == "orion" else f" by {moment.said_by}"
    return act_opened_event(act, **about), act_closed_event(act, produced=True, note=f"stored: {said}{who} (turn {moment.turn_no})", **about)


__all__ = ["ACT_VERB", "BASIS", "CHOICES", "act_events", "act_id_for", "build_pursuit_act", "files_an_act"]
