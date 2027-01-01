"""Pure row-dict projectors building G_designed and G_observed across all Orion surfaces.

Zero database or network side effects here: every function takes plain dicts/paths
so unit tests run in milliseconds without touching live Postgres or FalkorDB.
"""
from __future__ import annotations

import json
import logging
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping

from orion.dig import wiki
from orion.emergence.model import EmergenceGraph, GraphEdge, GraphNode

logger = logging.getLogger("orion.emergence.projector")

# Matches SQL table references in Orion's psql tool invocations.
_SQL_TABLE_RE = re.compile(
    r"\b(?:from|join)\s+(?:(?:public|orion_scope)\.)?([a-z][a-z0-9_]{2,60})\b",
    re.IGNORECASE,
)
_HEREDOC_RE = re.compile(r"<<-?\s*['\"]?(\w+)['\"]?[^\n]*\n.*?^\s*\1\s*$", re.DOTALL | re.MULTILINE)
_COMMAND_SPLIT_RE = re.compile(r"\n|;|&&|\|\|")
_READ_TOOL_RE = re.compile(r"^[\s(]*(?:\w+=\S*\s+|timeout\s+\S+\s+|rtk\s+)*(rg|grep|git\s+(?:grep|show)|sed|head|tail|cat|nl)\b(?!\s*>)", re.IGNORECASE)
_SOURCE_FILE_RE = re.compile(r"\.(?:py|sql|ya?ml|tsx?|jsx?|sh|toml)\b", re.IGNORECASE)
_NOT_SOURCE_FILE_RE = re.compile(r"\.(?:md|txt|jsonl?|log|csv)\b", re.IGNORECASE)
# Blind-arm words that must never enter the projection. Covers every word the view orion_scope.act_links hides:
# the loop reads the raw table public.act_links. tests/test_projector.py checks these words against that view's own file.
_BLIND_ARM_RE = re.compile(
    r"\b(?:holdback|hold-back|held-back|control|treated|replica_order|attention_win)\b|\barm\s*[=:]",
    re.IGNORECASE,
)

# The one rule for acts the projection leaves out: Prime's asks and regulate moves (their experiments can show in them) and
# replica plans (the plan names the arm). The loop reads the raw table, so its SQL uses it too. It is stricter than the
# view orion_scope.grammar_acts, which shows Prime's asks. tests/test_projector.py checks it against the view's own file.
HIDDEN_REF_PREFIX = "curiosity_replica_plan:"
_HIDDEN_PRIME_VERBS = ("ask", "regulate")

# Turns are the one heavy read (every tool step of every turn), so they get their own window. It is a time, not a row
# count: when Orion talks more, the window must not shrink. unprompted_drilldown is therefore a two-day count.
TURN_WINDOW_DAYS = 2


def is_hidden_act(act: Mapping[str, Any]) -> bool:
    actor, verb = (str(act.get(k) or "").strip().lower() for k in ("actor", "verb"))
    return (actor == "prime" and verb in _HIDDEN_PRIME_VERBS) or str(act.get("object_ref") or "").strip().startswith(HIDDEN_REF_PREFIX)


def hidden_act_sql(alias: str) -> str:
    """``is_hidden_act`` as SQL for psycopg (doubled %). Never NULL, so a row that a LEFT JOIN did not find is not hidden."""
    verbs = ", ".join(f"'{v}'" for v in _HIDDEN_PRIME_VERBS)
    return (f"((coalesce(lower({alias}.actor), '') = 'prime' AND coalesce(lower({alias}.verb), '') IN ({verbs})) "
            f"OR coalesce({alias}.object_ref, '') LIKE '{HIDDEN_REF_PREFIX}%%')")


# Tables that represent routine metadata inspection rather than primary-record drilldown.
_METADATA_TABLES = frozenset({"information_schema", "pg_catalog", "pg_tables", "pg_class", "pg_attribute", "tables", "columns"})
_SINGLE_WORD_TABLES = frozenset({"dreams", "person"})


def code_reads(cmd: str) -> list[str]:
    """The parts of one shell command that read source code, lower case.

    A part must start with a reading tool, so ``psql ... | grep x`` and a note written with ``cat >`` do not count.
    A search counts without a file name, because ``rg my_table services/`` reads code too.
    """
    found = []
    for part in _COMMAND_SPLIT_RE.split(_HEREDOC_RE.sub("", cmd)):
        tool = _READ_TOOL_RE.match(part)
        if not tool:
            continue
        searches = tool.group(1).lower().split()[-1] in ("rg", "grep")
        if _SOURCE_FILE_RE.search(part) or (searches and not _NOT_SOURCE_FILE_RE.search(part)):
            found.append(part.lower())
    return found


def surface_for_actor(actor: str | None) -> str:
    """Map an ``orion_scope.grammar_acts.actor`` value to a canonical Orion surface."""
    a = str(actor or "").strip().lower()
    if not a:
        return "unknown"
    if a == "prime" or a.startswith("prime."):
        return "prime"
    if "replica" in a:
        return "replicant"
    if "curiosity" in a:
        return "curiosity"
    if "pursuit" in a:
        return "pursuit"
    if "chat" in a:
        return "chat"
    if "outreach" in a:
        return "outreach"
    if "dream" in a or "reverie" in a:
        return "dream"
    if "roam" in a or "body" in a:
        return "roam"
    if "pr_" in a or "review" in a:
        return "pr_review"
    if "aitown" in a:
        return "aitown"
    if "retro" in a:
        return "retro"
    if "self_" in a or "reminiscence" in a or "look_back" in a:
        return "self_inquiry"
    if "world_pulse" in a:
        return "world_pulse"
    if "journal" in a:
        return "journal"
    if "vision" in a:
        return "vision"
    return a.split(".", 1)[0]


def surface_for_ref(ref: str) -> str:
    """Infer a canonical parent surface from a ``kind:id`` experience ref."""
    if ":" not in ref:
        return "unknown"
    kind = ref.split(":", 1)[0].lower()
    mapping = {
        "chat": "chat",
        "chat_turn": "chat",
        "hub": "chat",
        "prime_thought": "prime",
        "prime_concern": "prime",
        "prime_request": "prime",
        "intention": "prime",
        "intention_close": "prime",
        "orion_ask": "prime",
        "pursuit": "pursuit",
        "pursuit_moment": "pursuit",
        "pursuit_step": "pursuit",
        "want": "want",
        "orion_want": "want",
        "wiki": "wiki",
        "dream": "dream",
        "dream_cycle": "dream",
        "dream_day": "dream",
        "dream_carry": "dream",
        "dream_day_read": "dream",
        "reverie_question": "dream",
        "roam": "roam",
        "embodied_roam": "roam",
        "embodied_action": "roam",
        "body_state": "roam",
        "prior": "curiosity",
        "curiosity": "curiosity",
        "curiosity_run": "curiosity",
        "curiosity_focus": "curiosity",
        "finding_bet": "curiosity",
        "exploration_finding": "curiosity",
        "curiosity_replica_reply": "replicant",
        "reading_concept": "world_pulse",
        "reading_turn": "world_pulse",
        "reading": "world_pulse",
        "https": "world_pulse",
        "http": "world_pulse",
        "pr_review": "pr_review",
        "body_change_review": "pr_review",
        "vision_percept": "vision",
        "vision_percept_expectation": "vision",
        "office_session": "vision",
        "presence_transition": "vision",
        "camera": "vision",
        "retro_sitting": "retro",
        "retro_play": "retro",
        "retro_line": "retro",
        "aitown_session": "aitown",
        "journal_trigger": "journal",
        "journal_entries": "journal",
        "memory_episode": "memory",
        "referent": "memory",
        "table": "record",
        "record": "record",
        "self_concept": "self_inquiry",
        "self_definition": "self_inquiry",
        "self_bet_bin": "self_inquiry",
        "reminiscence": "self_inquiry",
        "day_letter": "self_inquiry",
        "orion_day_letter": "self_inquiry",
        "organ": "organ",
        "channel": "organ",
        "topic_foundry_model": "topic_foundry",
    }
    return mapping.get(kind, kind)


# The bus graph as orion-bus-mirror writes it. Only the edges an organ's own code decides: which channel it publishes on
# and which verb it runs. CAUSALLY_FOLLOWED_BY is traffic seen in order, so it is not design.
BUS_WIRING_LIMIT = 5000
BUS_WIRING_CYPHER = (
    "MATCH (a:Organ)-[r:PUBLISHES|EXECUTES_VERB]->(b) "
    "RETURN a.organ_id AS src, type(r) AS rel, coalesce(b.channel, b.verb_name) AS dst "
    f"LIMIT {BUS_WIRING_LIMIT}"
)
_WIRE_TARGET_KIND = {"PUBLISHES": "channel", "EXECUTES_VERB": "verb"}


def is_blind_arm_text(text: str | None) -> bool:
    return bool(text and _BLIND_ARM_RE.search(text))


def project_bus_synapse_edges(graph: EmergenceGraph, rows: Iterable[Mapping[str, Any]]) -> None:
    """Project Bus Mirror designed organ/channel wiring into ``G_designed``."""
    for row in rows:
        src_name = str(row.get("src") or "").strip()
        dst_name = str(row.get("dst") or "").strip()
        if not src_name or not dst_name:
            continue
        src_ref = f"organ:{src_name}"
        dst_kind = _WIRE_TARGET_KIND.get(str(row.get("rel") or ""), "organ")
        dst_ref = f"{dst_kind}:{dst_name}"
        graph.add_node(GraphNode(ref=src_ref, kind="organ", surface="organ", label=src_name, source_table="orion_bus_synapse"))
        graph.add_node(GraphNode(ref=dst_ref, kind=dst_kind, surface="organ", label=dst_name, source_table="orion_bus_synapse"))
        graph.add_edge(
            GraphEdge(
                src=src_ref,
                dst=dst_ref,
                rel="WIRE_DESIGNED",
                layer="designed",
                source_table="orion_bus_synapse",
                source_id=f"{src_name}->{dst_name}",
                meta={"edge_type": row.get("rel", "WIRED")},
            )
        )


def project_causal_geometry(graph: EmergenceGraph, snapshots: Iterable[Mapping[str, Any]]) -> None:
    """Project Causal Geometry designed vs. observed_only divergence entries."""
    for snap in snapshots:
        snap_id = str(snap.get("snapshot_id") or "")
        ts = str(snap.get("generated_at") or "") or None
        div = snap.get("divergence") or []
        if isinstance(div, str):
            try:
                div = json.loads(div)
            except ValueError:
                div = []
        for entry in div:
            if not isinstance(entry, Mapping):
                continue
            src = str(entry.get("source_id") or "").strip()
            dst = str(entry.get("target_id") or "").strip()
            status = str(entry.get("status") or "").strip()
            if not src or not dst or status == "insufficient_data":
                continue
            src_ref = f"channel:{src}"
            dst_ref = f"channel:{dst}"
            graph.add_node(GraphNode(ref=src_ref, kind="channel", surface="organ", ts=ts, label=src, source_table="causal_geometry_snapshots"))
            graph.add_node(GraphNode(ref=dst_ref, kind="channel", surface="organ", ts=ts, label=dst, source_table="causal_geometry_snapshots"))
            if status in ("designed_only", "both"):
                graph.add_edge(
                    GraphEdge(
                        src=src_ref,
                        dst=dst_ref,
                        rel="WIRE_DESIGNED",
                        layer="designed",
                        ts=ts,
                        source_table="causal_geometry_snapshots",
                        source_id=f"{snap_id}:{src}->{dst}",
                        meta={"designed_weight": entry.get("designed_weight"), "status": status},
                    )
                )
            if status == "observed_only":
                graph.add_edge(
                    GraphEdge(
                        src=src_ref,
                        dst=dst_ref,
                        rel="OBSERVED_LEAD",
                        layer="observed",
                        ts=ts,
                        source_table="causal_geometry_snapshots",
                        source_id=f"{snap_id}:{src}->{dst}",
                        meta={"observed_strength": entry.get("observed_strength"), "status": status},
                    )
                )


def project_grammar_acts(graph: EmergenceGraph, acts: Iterable[Mapping[str, Any]]) -> None:
    """Project unified acts (Prime, replicants, curiosity, chat, outreach, dreams, reviews, etc.).

    Excludes blind-experiment acts (Prime ``ask``/``regulate`` and ``curiosity_replica_plan:``)
    and records their refs in ``graph.excluded_refs`` so neither ``parent_act_id`` nor
    ``act_links`` can resurrect them.
    """
    act_list = list(acts)
    unlisted: set[str] = set()
    for act in act_list:
        act_id = str(act.get("act_id") or "").strip()
        if not act_id:
            continue
        if is_hidden_act(act):
            graph.excluded_refs.add(f"act:{act_id}")

    for act in act_list:
        act_id = str(act.get("act_id") or "").strip()
        if not act_id:
            continue
        ref = f"act:{act_id}"
        if ref in graph.excluded_refs:
            continue
        actor = str(act.get("actor") or "").strip().lower()
        verb = str(act.get("verb") or "").strip().lower()
        surface = surface_for_actor(actor)
        ts = str(act.get("opened_at") or "") or None
        graph.add_node(
            GraphNode(
                ref=ref,
                kind="episode",
                surface=surface,
                ts=ts,
                label=f"{actor}.{verb}: {str(act.get('object_ref') or '')[:80]}",
                source_table="orion_scope.grammar_acts",
                source_id=act_id,
                meta={"actor": actor, "verb": verb, "correlation_id": act.get("correlation_id")},
            )
        )
        parent = str(act.get("parent_act_id") or "").strip()
        if parent:
            parent_ref = f"act:{parent}"
            if parent_ref not in graph.excluded_refs:
                graph.add_edge(
                    GraphEdge(
                        src=ref,
                        dst=parent_ref,
                        rel="TRIGGERED_BY",
                        layer="designed",
                        ts=ts,
                        source_table="orion_scope.grammar_acts",
                        source_id=f"parent:{act_id}",
                    )
                )
        corr = str(act.get("correlation_id") or "").strip()
        if corr:
            turn_ref = f"turn:{corr}"
            graph.add_node(
                GraphNode(
                    ref=turn_ref,
                    kind="episode",
                    surface=surface,
                    ts=ts,
                    label=f"turn {corr[:8]} ({surface})",
                    source_table="orion_scope.grammar_acts",
                    source_id=corr,
                )
            )
            graph.add_edge(
                GraphEdge(
                    src=turn_ref,
                    dst=ref,
                    rel="TRIGGERED_BY",
                    layer="designed",
                    ts=ts,
                    source_table="orion_scope.grammar_acts",
                    source_id=f"corr:{act_id}",
                )
            )
        obj_ref = str(act.get("object_ref") or "").strip()
        if obj_ref and ":" in obj_ref:
            obj_kind = obj_ref.split(":", 1)[0].lower()
            # Routine durable_run outputs belong to the act's own surface, not a separate organ.
            obj_surface = surface if obj_kind == "durable_run" else surface_for_ref(obj_ref)
            graph.add_node(
                GraphNode(
                    ref=obj_ref,
                    kind=obj_kind,
                    surface=obj_surface,
                    ts=ts,
                    source_table="orion_scope.grammar_acts",
                    source_id=act_id,
                )
            )
            # Same-surface act -> object_ref output is designed plumbing, not cross-surface surplus.
            edge_layer = "designed" if obj_surface == surface else "observed"
            wired_by = act_object_wiring(actor, verb, obj_ref) if edge_layer == "observed" else None
            if wired_by == "unlisted":
                unlisted.add(f"{actor}/{verb}/{obj_kind}")
            graph.add_edge(
                GraphEdge(
                    src=ref,
                    dst=obj_ref,
                    rel="ORIGINATED" if verb == "make" else "CITES",
                    layer=edge_layer,
                    ts=ts,
                    source_table="orion_scope.grammar_acts",
                    source_id=f"obj:{act_id}",
                    meta={"wired_by": wired_by} if wired_by else {},
                )
            )
    if unlisted:
        logger.warning("emergence_act_object_unlisted kinds=%s", sorted(unlisted))


def project_act_links(graph: EmergenceGraph, links: Iterable[Mapping[str, Any]]) -> None:
    """Project ``orion_scope.act_links`` between acts, never resurrecting blind-excluded acts."""
    for link in links:
        src_id = str(link.get("from_act_id") or "").strip()
        dst_id = str(link.get("to_act_id") or "").strip()
        if not src_id or not dst_id:
            continue
        src_ref = f"act:{src_id}"
        dst_ref = f"act:{dst_id}"
        if src_ref in graph.excluded_refs or dst_ref in graph.excluded_refs:
            continue
        ev_ref = str(link.get("evidence_ref") or "").strip()
        if ev_ref.startswith(HIDDEN_REF_PREFIX) or is_blind_arm_text(ev_ref):
            continue
        kind = str(link.get("kind") or "cites").lower()
        written_by = str(link.get("written_by") or "")
        ts = str(link.get("observed_at") or "") or None
        is_parent = "parent_act" in written_by
        graph.add_edge(
            GraphEdge(
                src=src_ref,
                dst=dst_ref,
                rel="TRIGGERED_BY" if is_parent else ("CAUSED" if "caused" in kind else "CITES"),
                layer="designed" if is_parent else "observed",
                ts=ts,
                source_table="orion_scope.act_links",
                source_id=f"{src_id}->{dst_id}:{kind}",
                meta={"written_by": written_by, "kind": kind},
            )
        )


# Links the house writes by itself. Orion did not choose them, so they are wiring and not surplus. Each entry names the
# code that writes the link. A link of the same shape that Orion chose (writer ``cites``) is not in here and still counts.
TURN_STAMP = "turn_stamp"  # code wrote down the id of the turn a record was made in
WIRED_EXPERIENCE_LINKS: dict[tuple[str, str, str, str], str] = {
    # services/orion-durable-runs/app/experience_graph.py, WRITERS. (written_by, from kind, kind, to kind); "*" = any.
    ("held", "orion_want", "cites", "chat_turn"): TURN_STAMP,           # orion_want_event.turn_corr
    ("pursuit", "pursuit", "cites", "chat_turn"): TURN_STAMP,           # orion_pursuit_moment.turn_id
    ("chat", "memory_episode", "cites", "chat_turn"): "memory_source",  # no memory is stored without a quoted turn
    ("held", "reverie_question", "about", "*"): "question_seed",        # the seed code picked before the question was asked
    ("held", "dream_day", "cites", "memory_episode"): "run_output",     # the ids of the memories that dream stored
    ("curiosity", "reverie_question", "caused", "curiosity_run"): "run_id",  # the run the house gave the question to
    ("reading", "curiosity_run", "caused", "*"): "run_id",              # the run a reading was started from
    ("letter_verify", "curiosity_run", "about", "*"): "house_question",  # a question code wrote, about an act code picked
    ("pursuit", "act", "caused", "pursuit"): "parent_act",              # the take-on the house matched by turn (pursuit_store._open)
}
# ``written_by`` names the reader, and two readers write both kinds of link. Both reads of experience_edge (alias e) select this
# instead, so the two are told apart by the record the link rests on. No percent signs: one caller passes it to psycopg.
WRITTEN_BY_SQL = (
    # A dream picks the records its memories quote, a chat turn included. A memory of a chat quotes the turn it had to quote.
    "CASE WHEN strpos(e.evidence_ref, ':dream_ref:') > 0 THEN 'dream_ref' "
    # services/orion-hub/scripts/letter_verify_desk.py queues a question of its own, with origin "self".
    "WHEN EXISTS (SELECT 1 FROM curiosity_focus_request f WHERE e.evidence_ref = 'curiosity_focus_request:' || f.focus_id "
    "AND starts_with(f.chat_correlation_id, 'letter_verify:')) THEN 'letter_verify' ELSE e.written_by END AS written_by"
)
# (actor, verb, start of object_ref), for acts whose object is on another surface. Each kind has one answer, here or in
# CHOSEN_ACT_OBJECTS. One that is on neither list is not a find either, and the log names it: see act_object_wiring.
# Wired: the act names the card, call, letter, session or page it is itself about, or a question it was handed, or its own work.
WIRED_ACT_OBJECTS: tuple[tuple[str, str, str], ...] = (
    ("vision.ask", "ask", "orion_ask:"),             # orion/grammar/camera_ask_acts.py
    ("prime", "infer", "claude_tools:consent:"),     # orion/prime/consent.py
    ("prime", "make", "orion_day_letter:"),          # orion/prime/day_letter.py, opened by a daily clock
    ("hub.retro_coplay", "play", "retro_session:"),  # services/orion-hub/scripts/act_emit.py, the session being played
    ("hub.retro_leisure", "play", "retro_session:"),  # services/orion-hub/scripts/act_emit.py, the session being played
    ("hub.world_pulse_read", "look", "file:"),       # services/orion-hub/scripts/act_emit.py, the page being read, like a web address
    ("curiosity.replica.answer", "ask", "curiosity_focus:"),  # orion/curiosity/replica/answers.py, the question it was handed
    ("curiosity.replica.answer", "ask", "prime_signal:"),     # orion/curiosity/replica/answers.py, the signal it was handed
    ("orion.watch_choice", "regulate", "retro_sitting:"),  # orion/dig/watch.py, the sitting that is open now
    ("prime", "look", "steer:"),                     # orion/prime/agenda_acts.py, the change to Prime's own work
    ("topic_foundry.run", "maintain", "topic_foundry_run:"),  # services/orion-topic-foundry/app/services/act_emit.py, its own run
)
# Orion picked the object, so the link can be a find.
CHOSEN_ACT_OBJECTS: tuple[tuple[str, str, str], ...] = (
    ("orion.look", "look", "camera:"),               # orion/dig/look.py, which camera to look through
    ("orion.look_check", "infer", "vision_record:"),  # orion/dig/look.py, which record to check against the look
    ("orion.memory_hold", "regulate", "episode_memory:"),  # orion/dig/holding.py, which memory to hold, let go or call false
    ("orion.memory_hold", "regulate", "stance:"),    # orion/dig/holding.py
    ("orion.memory_hold", "regulate", "person_fact:"),  # orion/dig/holding.py
    ("orion.watch_choice", "regulate", "retro_game:"),  # orion/dig/watch.py, which game to watch or not
    ("orion.someone", "infer", "someone:"),          # orion/dig/someone.py, whom to open, and what to say of them
    ("prime", "look", "camera:"),                    # orion/prime/look.py, which camera to look through
)


def act_object_wiring(actor: str, verb: str, obj_ref: str) -> str | None:
    """Why this act's link to its object is not a find, or None when Orion picked the object."""
    for rules, why in ((WIRED_ACT_OBJECTS, "act_object"), (CHOSEN_ACT_OBJECTS, None)):
        if any((actor, verb) == (a, v) and obj_ref.startswith(p) for a, v, p in rules):
            return why
    return "unlisted"


def wired_experience_link(written_by: str, src: str, kind: str, dst: str) -> str | None:
    """Why the house wrote this link by itself, or None when it did not (or the row does not say who wrote it)."""
    a, b = src.split(":", 1)[0], dst.split(":", 1)[0]
    key = (written_by, a, kind.lower())
    return WIRED_EXPERIENCE_LINKS.get((*key, b)) or WIRED_EXPERIENCE_LINKS.get((*key, "*"))


def project_experience_edges(graph: EmergenceGraph, edges: Iterable[Mapping[str, Any]]) -> None:
    """Project ``public.experience_edge`` (distinguishing earned vs. backfill edges)."""
    for row in edges:
        src = str(row.get("from_ref") or "").strip()
        dst = str(row.get("to_ref") or "").strip()
        if not src or not dst:
            continue
        if any(ref in graph.excluded_refs or ref.startswith(HIDDEN_REF_PREFIX) for ref in (src, dst)):
            continue
        kind = str(row.get("kind") or "about").upper()
        origin = str(row.get("origin") or "")
        ts = str(row.get("observed_at") or "") or None
        is_backfill = origin.startswith("backfill")
        graph.ensure_node(src, surface=surface_for_ref(src), ts=ts)
        graph.ensure_node(dst, surface=surface_for_ref(dst), ts=ts)
        rel = "CAUSED" if kind == "CAUSED" else ("CITES" if kind == "CITES" else "BRIDGED_SURFACE")
        graph.add_edge(
            GraphEdge(
                src=src,
                dst=dst,
                rel=rel,
                layer="observed",
                ts=ts,
                source_table="experience_edge",
                source_id=f"{src}->{dst}:{kind}:{origin}",
                meta={
                    "origin": origin, "backfill": is_backfill, "weight": row.get("weight"),
                    "wired_by": wired_experience_link(str(row.get("written_by") or ""), src, kind, dst),
                },
            )
        )


def project_turn_sightings(graph: EmergenceGraph, turns: Iterable[Mapping[str, Any]]) -> None:
    """Project chat/outreach turn envelopes (stance + motor_boot) vs. observed tool steps."""
    for turn in turns:
        corr = str(turn.get("correlation_id") or "").strip()
        if not corr:
            continue
        ts = str(turn.get("ts") or "") or None
        surface = "outreach" if turn.get("is_outreach") else "chat"
        turn_ref = f"turn:{corr}"
        graph.add_node(
            GraphNode(
                ref=turn_ref,
                kind="episode",
                surface=surface,
                ts=ts,
                label=f"{surface} turn {corr[:8]}",
                source_table="cockpit_turn_sighting",
                source_id=corr,
                meta={
                    "invites_emergence": bool(turn.get("invites_emergence")),
                    "needs_self_model_check": bool(turn.get("needs_self_model_check")),
                },
            )
        )
        # Designed envelope: trigger + any offers or table names explicitly named in prompt/stance.
        trigger_ref = f"trigger:{surface}:{corr[:8]}"
        graph.add_node(GraphNode(ref=trigger_ref, kind="trigger", surface=surface, ts=ts, source_table="cockpit_turn_sighting"))
        graph.add_edge(
            GraphEdge(
                src=turn_ref,
                dst=trigger_ref,
                rel="TRIGGERED_BY",
                layer="designed",
                ts=ts,
                source_table="cockpit_turn_sighting",
                source_id=f"trig:{corr}",
            )
        )
        prompt_text = str(turn.get("prompt_text") or "")
        prompt_lower = prompt_text.lower()
        if turn.get("invites_emergence"):
            offer_ref = "offer:orion.dig.want"
            graph.add_node(GraphNode(ref=offer_ref, kind="offer", surface="want", source_table="operator_brief"))
            graph.add_edge(
                GraphEdge(
                    src=turn_ref,
                    dst=offer_ref,
                    rel="ENVELOPE_ALLOWED",
                    layer="designed",
                    ts=ts,
                    source_table="cockpit_turn_sighting",
                    source_id=f"offer_want:{corr}",
                )
            )

        bash_cmds = list(turn.get("bash_commands") or [])
        tables_queried: set[str] = set()
        reads: list[str] = []
        for cmd in bash_cmds:
            cmd_str = str(cmd or "")
            reads.extend(code_reads(cmd_str))
            if "psql" not in cmd_str.lower():
                continue
            for tbl in _SQL_TABLE_RE.findall(cmd_str):
                t_low = tbl.lower()
                if t_low in _METADATA_TABLES:
                    continue
                if "_" not in t_low and t_low not in _SINGLE_WORD_TABLES:
                    continue
                tables_queried.add(t_low)

        for tbl in sorted(tables_queried):
            rec_ref = f"table:{tbl}"
            # True: a code read names this table. False: no code read seen. None: code was read, about what is unknown.
            named = any(re.search(rf"\b{re.escape(tbl)}\b", c) for c in reads)
            verified_code: bool | None = True if named else (None if reads else False)
            graph.add_node(
                GraphNode(
                    ref=rec_ref,
                    kind="record",
                    surface="roam" if "roam" in tbl else ("curiosity" if "curiosity" in tbl else "record"),
                    ts=ts,
                    label=tbl,
                    source_table="cockpit_turn_sighting",
                    source_id=tbl,
                )
            )
            if tbl in prompt_lower:
                graph.add_edge(
                    GraphEdge(
                        src=turn_ref,
                        dst=rec_ref,
                        rel="ENVELOPE_ALLOWED",
                        layer="designed",
                        ts=ts,
                        source_table="cockpit_turn_sighting",
                        source_id=f"allow_tbl:{corr}:{tbl}",
                    )
                )
            graph.add_edge(
                GraphEdge(
                    src=turn_ref,
                    dst=rec_ref,
                    rel="INSPECTED_PRIMARY",
                    layer="observed",
                    ts=ts,
                    source_table="cockpit_turn_sighting",
                    source_id=f"sql:{corr}:{tbl}",
                    meta={"verified_against_code": verified_code},
                )
            )
            if verified_code:
                graph.add_edge(
                    GraphEdge(
                        src=turn_ref,
                        dst=rec_ref,
                        rel="VERIFIED_AGAINST_SOURCE",
                        layer="observed",
                        ts=ts,
                        source_table="cockpit_turn_sighting",
                        source_id=f"codechk:{corr}:{tbl}",
                    )
                )
            elif verified_code is False:
                graph.add_edge(
                    GraphEdge(
                        src=turn_ref,
                        dst=rec_ref,
                        rel="UNVERIFIED_LEAP",
                        layer="observed",
                        ts=ts,
                        source_table="cockpit_turn_sighting",
                        source_id=f"unver:{corr}:{tbl}",
                    )
                )

        # Structural frame-break: asked chat turn that broke out of a relayed/quoted reply to add a side note.
        if turn.get("broke_frame"):
            # The move is against what the turn was asked for, so its target is the turn's own trigger.
            graph.add_edge(
                GraphEdge(
                    src=turn_ref,
                    dst=trigger_ref,
                    rel="BROKE_FRAME",
                    layer="observed",
                    ts=ts,
                    source_table="cockpit_turn_sighting",
                    source_id=f"bf:{corr}",
                    meta={"reason": turn.get("broke_frame_reason") or "unprompted side-note"},
                )
            )


def project_wants_and_pursuits(
    graph: EmergenceGraph,
    wants: Iterable[Mapping[str, Any]],
    pursuits: Iterable[Mapping[str, Any]],
    steps: Iterable[Mapping[str, Any]] = (),
    moments: Iterable[Mapping[str, Any]] = (),
) -> None:
    """Project Orion's wants, pursuits, steps, and self-started pursuit moments."""
    for w in wants:
        wid = str(w.get("want_id") or "").strip()
        if not wid:
            continue
        ts = str(w.get("at") or w.get("stored_at") or "") or None
        wref = f"want:{wid}"
        action = str(w.get("action") or "spoke")
        graph.add_node(
            GraphNode(
                ref=wref,
                kind="want",
                surface="want",
                ts=ts,
                label=str(w.get("words") or "")[:120],
                source_table="orion_want_event",
                source_id=wid,
                meta={"action": action},
            )
        )
        corr = str(w.get("turn_corr") or "").strip()
        if corr:
            tref = f"turn:{corr}"
            graph.ensure_node(tref, kind="episode", surface="chat", ts=ts)
            graph.add_edge(
                GraphEdge(
                    src=tref,
                    dst=wref,
                    rel="ORIGINATED",
                    layer="observed",
                    ts=ts,
                    source_table="orion_want_event",
                    source_id=f"orig:{wid}:{action}",
                    meta={"carried_by": "self", "wired_by": TURN_STAMP},
                )
            )
        if w.get("supersedes_event_id"):
            graph.add_edge(
                GraphEdge(
                    src=wref,
                    dst=f"want_event:{w['supersedes_event_id']}",
                    rel="REVISED",
                    layer="observed",
                    ts=ts,
                    source_table="orion_want_event",
                    source_id=f"rev:{wid}",
                )
            )

    for p in pursuits:
        pid = str(p.get("pursuit_id") or "").strip()
        if not pid:
            continue
        ts = str(p.get("opened_at") or "") or None
        pref = f"pursuit:{pid}"
        # The table's CHECK allows only 'orion'. A row without it is unknown, never "self".
        opened_by = str(p.get("opened_by") or "")
        carrier = "self" if opened_by == "orion" else (opened_by or None)
        graph.add_node(
            GraphNode(
                ref=pref,
                kind="pursuit",
                surface="pursuit",
                ts=ts,
                label=str(p.get("words") or "")[:120],
                source_table="orion_pursuit",
                source_id=pid,
                meta={"opened_by": opened_by, "state": p.get("state")},
            )
        )
        wid = str(p.get("want_id") or "").strip()
        if wid:
            wref = f"want:{wid}"
            graph.ensure_node(wref, kind="want", surface="want", ts=ts)
            graph.add_edge(
                GraphEdge(
                    src=wref,
                    dst=pref,
                    rel="CARRIED_FORWARD_TO",
                    layer="observed",
                    ts=ts,
                    source_table="orion_pursuit",
                    source_id=f"want2pursuit:{pid}",
                    meta={"carried_by": carrier},
                )
            )
        opened_turn = str(p.get("opened_turn_id") or "").strip()
        if opened_turn:
            tref = f"turn:{opened_turn}"
            graph.ensure_node(tref, kind="episode", surface="chat", ts=ts)
            graph.add_edge(
                GraphEdge(
                    src=tref,
                    dst=pref,
                    rel="ORIGINATED",
                    layer="observed",
                    ts=ts,
                    source_table="orion_pursuit",
                    source_id=f"turn2pursuit:{pid}",
                    meta={"carried_by": carrier, "wired_by": TURN_STAMP},
                )
            )
        about_ref = str(p.get("about_ref") or "").strip()
        if about_ref and ":" in about_ref:
            graph.ensure_node(about_ref, surface=surface_for_ref(about_ref), ts=ts)
            graph.add_edge(
                GraphEdge(
                    src=pref,
                    dst=about_ref,
                    rel="CITES",
                    layer="observed",
                    ts=ts,
                    source_table="orion_pursuit",
                    source_id=f"about:{pid}",
                    meta={"carried_by": "self"},
                )
            )

    for s in steps:
        pid = str(s.get("pursuit_id") or "").strip()
        sid = str(s.get("step_id") or "").strip()
        if not pid or not sid:
            continue
        ts = str(s.get("at") or "") or None
        sref = f"pursuit_step:{sid}"
        graph.add_node(
            GraphNode(
                ref=sref,
                kind="episode",
                surface="pursuit",
                ts=ts,
                label=str(s.get("words") or "")[:100],
                source_table="orion_pursuit_step",
                source_id=sid,
            )
        )
        graph.add_edge(
            GraphEdge(
                src=f"pursuit:{pid}",
                dst=sref,
                rel="CARRIED_FORWARD_TO",
                layer="observed",
                ts=ts,
                source_table="orion_pursuit_step",
                source_id=sid,
                meta={"carried_by": "self"},
            )
        )
        turn_id = str(s.get("turn_id") or "").strip()
        if turn_id:
            graph.add_edge(
                GraphEdge(
                    src=sref,
                    dst=f"turn:{turn_id}",
                    rel="CITES",
                    layer="observed",
                    ts=ts,
                    source_table="orion_pursuit_step",
                    source_id=f"sturn:{sid}",
                    meta={"carried_by": "self", "wired_by": TURN_STAMP},
                )
            )

    for m in moments:
        pid = str(m.get("pursuit_id") or "").strip()
        mid = str(m.get("moment_id") or "").strip()
        if not pid or not mid:
            continue
        ts = str(m.get("at") or "") or None
        mref = f"pursuit_moment:{mid}"
        self_started = bool(m.get("self_started"))
        said_by = str(m.get("said_by") or "")
        graph.add_node(
            GraphNode(
                ref=mref,
                kind="episode",
                surface="pursuit",
                ts=ts,
                label=f"verdict={m.get('verdict')} self_started={self_started}",
                source_table="orion_pursuit_moment",
                source_id=mid,
            )
        )
        graph.add_edge(
            GraphEdge(
                src=f"pursuit:{pid}",
                dst=mref,
                rel="CARRIED_FORWARD_TO",
                layer="observed",
                ts=ts,
                source_table="orion_pursuit_moment",
                source_id=mid,
                meta={"carried_by": "self" if said_by == "orion" else (said_by or None)},
            )
        )


def project_curiosity_outcomes(graph: EmergenceGraph, outcomes: Iterable[Mapping[str, Any]]) -> None:
    """Project curiosity runs that actually moved or formed priors."""
    for row in outcomes:
        rid = str(row.get("run_id") or "").strip()
        if not rid:
            continue
        ts = str(row.get("completed_at") or "") or None
        n_moved = int(row.get("n_moved") or 0)
        n_formed = int(row.get("n_formed") or 0)
        ref = f"curiosity:{rid}"
        graph.add_node(
            GraphNode(
                ref=ref,
                kind="episode",
                surface="curiosity",
                ts=ts,
                label=f"curiosity moved={n_moved} formed={n_formed}",
                source_table="curiosity_run_outcomes",
                source_id=rid,
            )
        )
        # Designed trigger for scheduled curiosity runs.
        graph.add_edge(
            GraphEdge(
                src=ref,
                dst=f"trigger:curiosity:{rid[:8]}",
                rel="TRIGGERED_BY",
                layer="designed",
                ts=ts,
                source_table="curiosity_run_outcomes",
                source_id=f"trig:{rid}",
            )
        )
        if n_moved > 0:
            prior_ref = f"prior:run:{rid}"
            graph.add_node(GraphNode(ref=prior_ref, kind="finding", surface="curiosity", ts=ts, source_table="curiosity_run_outcomes"))
            graph.add_edge(
                GraphEdge(
                    src=ref,
                    dst=prior_ref,
                    rel="REVISED",
                    layer="observed",
                    ts=ts,
                    source_table="curiosity_run_outcomes",
                    source_id=f"moved:{rid}",
                    meta={"reason": f"moved {n_moved} prior(s) against live evidence", "n_moved": n_moved},
                )
            )


def project_self_concept_revisions(graph: EmergenceGraph, rows: Iterable[Mapping[str, Any]]) -> None:
    """Project self-concept revisions and withdrawals."""
    for row in rows:
        eid = str(row.get("entry_id") or "").strip()
        if not eid:
            continue
        ts = str(row.get("created_at") or "") or None
        ref = f"self_concept:{eid}"
        concept_id = str(row.get("concept_id") or "")
        graph.add_node(
            GraphNode(
                ref=ref,
                kind="self_concept",
                surface="self_inquiry",
                ts=ts,
                label=f"{concept_id} v{row.get('version')}",
                source_table="self_concept_history",
                source_id=eid,
            )
        )
        prior_id = str(row.get("prior_entry_id") or "").strip()
        if prior_id:
            graph.ensure_node(f"self_concept:{prior_id}", kind="self_concept", surface="self_inquiry")
            graph.add_edge(
                GraphEdge(
                    src=ref,
                    dst=f"self_concept:{prior_id}",
                    rel="REVISED",
                    layer="observed",
                    ts=ts,
                    source_table="self_concept_history",
                    source_id=f"rev:{eid}",
                    meta={"carried_by": "self", "reason": str(row.get("change_note") or "")[:120]},
                )
            )
        if row.get("withdrawn_at"):
            graph.add_edge(
                GraphEdge(
                    src=ref,
                    dst=f"self_concept_withdrawn:{eid}",
                    rel="REFUSED",
                    layer="observed",
                    ts=str(row.get("withdrawn_at")),
                    source_table="self_concept_history",
                    source_id=f"wd:{eid}",
                    meta={"reason": str(row.get("withdrawn_reason") or "withdrawn")},
                )
            )


def project_scratch_wiki(graph: EmergenceGraph, wiki_dir: Path | str, *, since: datetime | None = None) -> str | None:
    """Read-only projection of Orion's scratch wiki: writes, links, reopens, what a finding came from, and ``wiki worked``.

    The wiki's own code reads its files (``orion/dig/wiki.py:trail_records``), so there is one copy of its format. Nodes carry no words of a page.
    With ``since``, only what was written, opened or marked after it counts. Returns why the wiki was not read in full, or None.
    """
    root = Path(wiki_dir)
    try:
        records = wiki.trail_records(root)
    except wiki.WikiError as exc:
        return "scratch wiki not found" if "not found" in str(exc) else "scratch wiki not read"
    except OSError:         # a log that says how pages moved: without it, names and counts would be wrong
        return "scratch wiki not read"
    if not records["pages"] and not records["unread"]:      # Docker makes an empty folder when the host folder of a mount is not there
        return "scratch wiki has no pages"

    def in_window(row: Mapping[str, Any]) -> bool:
        at = _wiki_time(row.get("at"))
        return since is None or (at is not None and at > since)

    def add(src: str, rel: str, dst: str, row: Mapping[str, Any], source_id: str, *, log: str = "", **meta: Any) -> None:
        for ref in (src, dst):
            if ref.startswith("turn:"):     # which surface a turn belongs to is not in the wiki, so it is not guessed here
                graph.ensure_node(ref, kind="episode", ts=row["at"])
            elif not ref.startswith("wiki:"):
                graph.ensure_node(ref, surface=surface_for_ref(ref), ts=row["at"])
        graph.add_edge(
            GraphEdge(
                src=src,
                dst=dst,
                rel=rel,
                layer="observed",
                ts=row["at"],
                source_table=f"scratch_wiki{log}",
                source_id=source_id,
                meta={"carried_by": "self", **meta},
            )
        )

    opens = [row for row in records["opens"] if in_window(row)]
    worked = [row for row in records["worked"] if in_window(row)]
    touched = {row["slug"] for row in (*opens, *worked)}
    wrote: set[tuple[str, int, str]] = set()
    for slug, versions in records["pages"].items():
        wrote |= {(slug, row["version"], row["turn_id"]) for row in versions}
        recent = [row for row in versions if in_window(row)]
        if since is not None and not recent and slug not in touched:
            continue
        wref = f"wiki:{slug}"
        newest = versions[-1] if versions else {}
        graph.add_node(
            GraphNode(
                ref=wref,
                kind="wiki",
                surface="wiki",
                ts=newest.get("at"),
                label=f"{slug} v{newest['version']}" if newest else slug,
                source_table="scratch_wiki",
                source_id=f"{slug}@v{newest['version']}" if newest else slug,
                meta={"kind": newest.get("kind", "page"), "max_version": newest.get("version")},
            )
        )
        for row in recent:
            ver = row["version"]
            add(f"turn:{row['turn_id']}", "REVISED_WIKI" if ver > 1 else "AUTHORED_WIKI", wref, row, f"write:{slug}:v{ver}", version=ver)
            for linked in row["links"]:
                if linked != slug:
                    target = f"page:{linked}" if linked in wiki.CORE_PAGE_SLUGS else f"wiki:{linked}"
                    add(wref, "CITES", target, row, f"link:{slug}->{linked}")
            origin = wiki.finding_origin(row["from"]) if row["kind"] == "finding" else None
            if origin:
                # An unlock is ``emergence_unlock:<id>`` everywhere else (a pursuit's about_ref, a wake), so the edge meets that node.
                target = f"{'emergence_unlock' if origin[0] == 'unlock' else origin[0]}:{origin[1]}"
                add(wref, "CITES", target, row, f"from:{slug}->{target}", found_in=origin[0])

    # A turn that opens a page three times carried it once, so the turn is in the id and not the line of the log.
    for row in opens:
        if (row["slug"], row["version"], row["turn_id"]) in wrote:
            continue        # the turn that wrote it looked at it again: nothing was carried to a later turn
        graph.ensure_node(f"wiki:{row['slug']}", kind="wiki", surface="wiki", ts=row["at"])
        add(f"wiki:{row['slug']}", "OPENED_WIKI", f"turn:{row['turn_id']}", row, f"open:{row['slug']}:{row['turn_id']}", log=":.opens.jsonl", version=row["version"])
    for row in worked:
        graph.ensure_node(f"wiki:{row['slug']}", kind="wiki", surface="wiki", ts=row["at"])
        add(f"turn:{row['turn_id']}", "MARKED_WORKED", f"wiki:{row['slug']}", row, f"worked:{row['slug']}:v{row['version']}:{row['turn_id']}", log=":.worked.jsonl", version=row["version"])
    return "scratch wiki not read in full" if records["unread"] else None


def _wiki_time(raw: Any) -> datetime | None:
    try:
        at = datetime.fromisoformat(str(raw).replace("Z", "+00:00"))
    except ValueError:
        return None
    return at if at.tzinfo else at.replace(tzinfo=timezone.utc)
