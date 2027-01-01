"""Links the house writes by itself are wiring, not surplus. Each rule is tied to the code that writes the link."""
from __future__ import annotations

import ast
import re
from pathlib import Path

import pytest

from orion.emergence.invariants import find_cross_surface_bridges, find_self_modeling_cycles, find_topology_divergences
from orion.emergence.model import EmergenceGraph, GraphEdge, GraphNode
from orion.emergence.projector import (
    CHOSEN_ACT_OBJECTS,
    WIRED_ACT_OBJECTS,
    WIRED_EXPERIENCE_LINKS,
    WRITTEN_BY_SQL,
    project_experience_edges,
    project_grammar_acts,
    project_wants_and_pursuits,
    wired_experience_link,
)

ROOT = Path(__file__).resolve().parents[3]


def _edge(writer: str, src: str, kind: str, dst: str) -> dict[str, str]:
    return {"written_by": writer, "from_ref": src, "kind": kind, "to_ref": dst, "origin": "earned", "observed_at": "2026-12-01T00:00:00Z"}


def _seen(rows: list[dict[str, str]]) -> set[tuple[str, ...]]:
    g = EmergenceGraph()
    project_experience_edges(g, rows)
    return {s.path_refs for s in find_topology_divergences(g)}


def test_a_want_naming_the_turn_it_was_said_in_is_not_a_find_but_a_chosen_cite_is() -> None:
    assert _seen([_edge("held", "orion_want:e1", "cites", "chat_turn:c1")]) == set()
    # The same two kinds of record, named by Orion: still a find. So is a row that does not say who wrote it.
    assert _seen([_edge("cites", "orion_want:e1", "cites", "chat_turn:c1")]) == {("orion_want:e1", "chat_turn:c1")}
    assert _seen([_edge("", "orion_want:e1", "cites", "chat_turn:c1")]) == {("orion_want:e1", "chat_turn:c1")}


def test_every_wired_link_is_left_out_and_its_neighbours_are_not() -> None:
    for (writer, a, kind, b), why in WIRED_EXPERIENCE_LINKS.items():
        dst = "memory_episode" if b == "*" else b
        assert wired_experience_link(writer, f"{a}:1", kind, f"{dst}:2") == why
        assert wired_experience_link("cites", f"{a}:1", kind, f"{dst}:2") is None
    # What a pursuit left behind, and what a thought named, are Orion's to choose.
    assert wired_experience_link("pursuit", "pursuit:1", "caused", "page:x") is None
    assert wired_experience_link("cites", "prime_thought:1", "cites", "chat_turn:2") is None
    assert wired_experience_link("chat", "memory_episode:1", "cites", "orion_want:2") is None


# Names WRITTEN_BY_SQL gives, and the writer whose SQL makes the link.
RELABELLED = {"letter_verify": "curiosity"}


def _writers() -> dict[str, str]:
    """name -> SQL of every LinkWriter call in the real WRITERS tuple, however it is spelled. The SQL must be written in the call."""
    tree = ast.parse((ROOT / "services/orion-durable-runs/app/experience_graph.py").read_text(encoding="utf-8"))
    out: dict[str, str] = {}
    for call in ast.walk(tree):
        if not (isinstance(call, ast.Call) and getattr(call.func, "id", getattr(call.func, "attr", "")) == "LinkWriter"):
            continue
        given = {**dict(zip(("name", "sql"), call.args)), **{k.arg: k.value for k in call.keywords}}
        name, sql = given["name"], given["sql"]
        assert isinstance(name, ast.Constant) and name.value not in out, ast.dump(name)
        assert isinstance(sql, (ast.Constant, ast.JoinedStr)), name.value
        out[name.value] = sql.value if isinstance(sql, ast.Constant) else "".join(v.value if isinstance(v, ast.Constant) else "{}" for v in sql.values)
    assert len(out) >= 9
    return out


def _arms(sql: str) -> list[str]:
    return re.split(r"\bUNION\b(?:\s+ALL)?", sql)


def test_each_rule_names_a_link_its_writer_really_writes() -> None:
    """Proof from the writer, not from the names: the SQL of that writer selects this pair and this kind."""
    blocks = _writers()
    for writer, a, kind, b in WIRED_EXPERIENCE_LINKS:
        parts = [p for p in _arms(blocks[RELABELLED.get(writer, writer)]) if f"'{a}:'" in p and f"'{kind}'" in p]
        assert parts, (writer, a, kind, b)
        assert b == "*" or any(f"'{b}:'" in p for p in parts), (writer, a, kind, b)
    held = blocks["held"]
    assert "'chat_turn:' || w.turn_corr" in held and "unnest(q.seed_refs)" in held and "unnest(d.memory_ids)" in held
    act_emit, answers = "services/orion-hub/scripts/act_emit.py", "orion/curiosity/replica/answers.py"
    # The file that builds the act, then the file with the name it takes from elsewhere.
    where = {"vision.ask": "orion/grammar/camera_ask_acts.py", "claude_tools:consent:": "orion/prime/consent.py", "steer:": "orion/prime/agenda_acts.py",
             "orion_day_letter:": "orion/prime/day_letter.py orion/prime/acts.py", "camera:": "orion/prime/look.py",
             "hub.retro_coplay": act_emit, "hub.retro_leisure": act_emit, "hub.world_pulse_read": act_emit,
             "curiosity.replica.answer": f"{answers} orion/schemas/curiosity_replica.py",
             "orion.look": "orion/dig/look.py", "orion.look_check": "orion/dig/look.py", "orion.watch_choice": "orion/dig/watch.py orion/retro/watch.py",
             "orion.memory_hold": "orion/dig/holding.py orion/schemas/living_memory.py",
             "orion.someone": "orion/dig/someone.py orion/schemas/orion_someone.py",
             "topic_foundry.run": "services/orion-topic-foundry/app/services/act_emit.py"}
    for actor, verb, prefix in (*WIRED_ACT_OBJECTS, *CHOSEN_ACT_OBJECTS):
        path = where.get(actor) or where[prefix]
        src = "".join((ROOT / p).read_text(encoding="utf-8") for p in path.split())
        assert f'"{actor}"' in src and f'"{verb}"' in src, (path, actor, verb)
        assert prefix == "file:" or prefix.split(":")[0] in src, (path, prefix)


# Every link ``experience_edge`` gets that is not in WIRED_EXPERIENCE_LINKS, and why it may count as a find.
# (writer, a piece of that arm's SQL): the reason. A new arm fails the test below until somebody decides which it is.
COUNTS_ON_PURPOSE: dict[tuple[str, str], str] = {
    ("memory", "'referent:' || r.node_id"): "a memory and the thing it is about: what the memory is about was read from its words",
    ("reading", "'reading_concept:' || left("): "same part of the house: a reading and its own concept",
    ("curiosity", "'prior:' ||"): "same part of the house: a run and the belief it tested",
    ("curiosity", "(x->>'kind') || ':' ||"): "Orion's question chose the records it names. A question code wrote is ``letter_verify``, and wired",
    ("cites", "FROM experience_use u"): "Orion named the record as something they used. Code-picked cites are left out in the SQL",
    ("sight", "'office_session:' || s.session_id AS to_ref"): "same part of the house: the camera and its visit",
    ("sight", "'office_session:' || s.session_id, t.event_id"): "same part of the house: a visit and its own evidence",
    ("want", "'orion_want:' || n.event_id AS to_ref"): "same part of the house: a want and its later events",
    ("want", "unnest(w.about)"): "Orion chose what they hold a want about",
    ("pursuit", "'orion_pursuit_moment:' || m.moment_id AS evidence_ref"): "same part of the house: a pursuit and its moments",
    ("pursuit", "w.want_id = p.want_id"): "Orion named the want when they opened the pursuit",
    ("pursuit", "jsonb_array_elements(m.left_refs)"): "Orion named what the pursuit left behind",
}
# The ``chat`` arm has two answers. A memory of a chat quotes the turn it had to quote: wired. A memory of a dream quotes a record
# that the dream picked, sometimes a chat turn too: WRITTEN_BY_SQL calls that writer ``dream_ref``, and it counts.


def test_every_link_writer_is_wiring_or_counts_on_purpose() -> None:
    """The list is complete, not only right: each SELECT of each writer has exactly one answer."""
    blocks = _writers()
    said = set()
    for writer, sql in blocks.items():
        for arm in _arms(sql):
            wired = [r for r in WIRED_EXPERIENCE_LINKS if r[0] == writer and f"'{r[1]}:'" in arm and f"'{r[2]}'" in arm
                     and (r[3] == "*" or f"'{r[3]}:'" in arm)]
            counts = [c for c in COUNTS_ON_PURPOSE if c[0] == writer and c[1] in arm]
            said |= {*wired, *counts}
            assert (len(wired), len(counts)) in ((1, 0), (0, 1)), (writer, wired, counts, arm.strip()[:200])
    assert said == {*(r for r in WIRED_EXPERIENCE_LINKS if r[0] not in RELABELLED), *COUNTS_ON_PURPOSE}  # and no rule is left over from a writer that is gone


def test_only_an_act_whose_object_orion_picked_is_a_find_and_a_kind_nobody_judged_is_named_in_the_log(caplog) -> None:
    """The act lists can not be silently short: a kind that is on neither is never credited to Orion."""
    g = EmergenceGraph()
    project_grammar_acts(g, [
        {"act_id": "a1", "actor": "prime", "verb": "infer", "object_ref": "claude_tools:consent:x"},
        {"act_id": "a2", "actor": "orion.look", "verb": "look", "object_ref": "camera:office"},
    ])
    assert {s.path_refs for s in find_topology_divergences(g)} == {("act:a2", "camera:office")} and not caplog.records
    project_grammar_acts(g, [
        {"act_id": "a3", "actor": "new.organ", "verb": "look", "object_ref": "camera:private-id"},
        {"act_id": "a4", "actor": "dream.cycle", "verb": "make", "object_ref": "dream_cycle:d"},  # same part of the house: never a find, so not asked about
    ])
    assert {s.path_refs for s in find_topology_divergences(g)} == {("act:a2", "camera:office")}
    assert [r.getMessage() for r in caplog.records] == ["emergence_act_object_unlisted kinds=['new.organ/look/camera']"]
    assert not {r[:3] for r in WIRED_ACT_OBJECTS} & {r[:3] for r in CHOSEN_ACT_OBJECTS}


@pytest.mark.parametrize("actor, verb, obj, orions", [
    ("vision.ask", "ask", "orion_ask:1", False), ("prime", "infer", "claude_tools:consent:1", False), ("prime", "make", "orion_day_letter:1", False),
    ("hub.retro_coplay", "play", "retro_session:1", False), ("hub.retro_leisure", "play", "retro_session:1", False),
    ("hub.world_pulse_read", "look", "file:///a", False), ("curiosity.replica.answer", "ask", "curiosity_focus:1", False),
    ("curiosity.replica.answer", "ask", "prime_signal:1", False), ("orion.watch_choice", "regulate", "retro_sitting:1", False),
    ("prime", "look", "steer:stop:1", False), ("topic_foundry.run", "maintain", "topic_foundry_run:1", False),
    ("orion.look", "look", "camera:office", True), ("orion.look_check", "infer", "vision_record:1", True),
    ("orion.memory_hold", "regulate", "episode_memory:1", True), ("orion.memory_hold", "regulate", "stance:1", True),
    ("orion.memory_hold", "regulate", "person_fact:1", True), ("orion.watch_choice", "regulate", "retro_game:1", True),
    ("orion.someone", "infer", "someone:person-1", True),
    ("prime", "look", "camera:office", True),
])
def test_each_act_that_names_a_thing_on_another_surface_has_the_answer_we_gave_it(caplog, actor: str, verb: str, obj: str, orions: bool) -> None:
    g = EmergenceGraph()
    project_grammar_acts(g, [{"act_id": "a", "actor": actor, "verb": verb, "object_ref": obj}])
    assert bool(find_topology_divergences(g)) is orions and not caplog.records
    assert sum((actor, verb) == (a, v) and obj.startswith(p) for a, v, p in (*WIRED_ACT_OBJECTS, *CHOSEN_ACT_OBJECTS)) == 1


def test_leaving_wiring_out_does_not_change_how_rare_the_other_pairs_are() -> None:
    def graph(writer: str) -> EmergenceGraph:
        g = EmergenceGraph()
        project_experience_edges(g, [
            *(_edge(writer, f"orion_want:e{i}", "cites", f"chat_turn:c{i}") for i in range(30)),
            _edge("cites", "prime_thought:t", "cites", "dream_day:d"),
        ])
        return g

    def rare(g: EmergenceGraph) -> dict[tuple[str, ...], str]:
        return {s.path_refs: s.surplus_summary for s in find_cross_surface_bridges(g)}

    pair = ("prime_thought:t", "dream_day:d")
    assert rare(graph("held"))[pair] == rare(graph("cites"))[pair]


def test_a_rare_pair_the_house_wrote_is_not_a_rare_find() -> None:
    def pairs(writer: str) -> set[tuple[str, ...]]:
        g = EmergenceGraph()
        project_experience_edges(g, [
            *(_edge("cites", f"prime_thought:{i}", "cites", f"dream_day:{i}") for i in range(40)),
            _edge(writer, "orion_want:e", "cites", "chat_turn:c"),
        ])
        return {s.path_refs for s in find_cross_surface_bridges(g)}

    assert pairs("cites") == {("orion_want:e", "chat_turn:c")}
    assert pairs("held") == set()


def _pursuit_graph(want_turn: str) -> EmergenceGraph:
    g = EmergenceGraph()
    project_wants_and_pursuits(
        g, wants=[{"want_id": "w1", "action": "spoke", "turn_corr": want_turn}],
        pursuits=[{"pursuit_id": "p1", "want_id": "w1", "opened_by": "orion", "opened_turn_id": "t1"}],
        steps=[{"step_id": "s1", "pursuit_id": "p1", "turn_id": "t1"}],
    )
    return g


def test_a_loop_made_only_of_turn_stamps_is_not_a_loop() -> None:
    assert find_self_modeling_cycles(_pursuit_graph("t1")) == []
    # Orion links the turn back to the pursuit by a record of their own: that closes it.
    g = _pursuit_graph("t0")
    assert find_self_modeling_cycles(g) == []
    g.add_node(GraphNode(ref="wiki:p", kind="wiki", surface="wiki"))
    g.add_edge(GraphEdge(src="turn:t1", dst="wiki:p", rel="AUTHORED_WIKI", layer="observed", source_id="w"))
    g.add_edge(GraphEdge(src="wiki:p", dst="pursuit:p1", rel="CITES", layer="observed", source_id="c"))
    assert [set(s.path_refs) for s in find_self_modeling_cycles(g)] == [{"pursuit:p1", "pursuit_step:s1", "turn:t1", "wiki:p"}]


def test_one_turn_that_saves_and_opens_one_page_is_not_a_loop() -> None:
    def graph(*more: tuple[str, str, str]) -> EmergenceGraph:
        g = EmergenceGraph()
        g.add_node(GraphNode(ref="turn:t", kind="episode", surface="chat"))
        g.add_node(GraphNode(ref="wiki:a", kind="wiki", surface="wiki"))
        for src, dst, rel in (("turn:t", "wiki:a", "AUTHORED_WIKI"), ("wiki:a", "turn:t", "OPENED_WIKI"), *more):
            g.add_edge(GraphEdge(src=src, dst=dst, rel=rel, layer="observed", source_id=rel))
        return g

    assert find_self_modeling_cycles(graph()) == []
    assert len(find_self_modeling_cycles(graph(("wiki:a", "turn:t", "CITES")))) == 1  # the page names the turn in its own text


def test_a_finding_that_points_back_to_where_it_was_found_does_not_close_a_loop() -> None:
    def graph(*back: dict[str, str]) -> EmergenceGraph:
        g = EmergenceGraph()
        g.add_node(GraphNode(ref="pursuit:p", kind="pursuit", surface="pursuit"))
        g.add_node(GraphNode(ref="wiki:f", kind="wiki", surface="wiki"))
        g.add_edge(GraphEdge(src="pursuit:p", dst="wiki:f", rel="CAUSED", layer="observed", source_id="left"))
        for i, meta in enumerate(back):
            g.add_edge(GraphEdge(src="wiki:f", dst="pursuit:p", rel="CITES", layer="observed", source_id=f"b{i}", meta=meta))
        return g

    assert find_self_modeling_cycles(graph({"found_in": "pursuit"})) == []
    # The page names the pursuit in its own text too: that link still counts.
    assert len(find_self_modeling_cycles(graph({"found_in": "pursuit"}, {"carried_by": "self"}))) == 1


def test_both_readers_of_experience_edge_ask_who_wrote_the_link() -> None:
    for path in ("services/orion-durable-runs/app/emergence_projector_loop.py", "orion/emergence/replay.py"):
        text = (ROOT / path).read_text(encoding="utf-8")
        read = text[: text.index("origin = 'earned'")]
        assert "{WRITTEN_BY_SQL}" in read[read.rindex("from_ref, "):], path


def test_a_question_the_house_wrote_is_wiring_and_a_dreams_own_pick_is_not() -> None:
    from orion.curiosity.focus import LETTER_VERIFY_CORRELATION_PREFIX

    assert f"'{LETTER_VERIFY_CORRELATION_PREFIX}'" in WRITTEN_BY_SQL and "%" not in WRITTEN_BY_SQL
    assert _seen([_edge("letter_verify", "curiosity_run:r", "about", "act:a")]) == set()
    assert _seen([_edge("curiosity", "curiosity_run:r", "about", "act:a")]) == {("curiosity_run:r", "act:a")}
    assert _seen([_edge("chat", "memory_episode:m", "cites", "chat_turn:c")]) == set()
    assert _seen([_edge("dream_ref", "memory_episode:m", "cites", "chat_turn:c")]) == {("memory_episode:m", "chat_turn:c")}


def test_a_loop_the_house_wrote_whole_is_not_a_loop_and_one_chosen_link_makes_it_one() -> None:
    def graph(back: str) -> EmergenceGraph:
        g = EmergenceGraph()
        g.add_node(GraphNode(ref="curiosity_run:r", kind="curiosity_run", surface="curiosity"))
        g.add_node(GraphNode(ref="reverie_question:q", kind="reverie_question", surface="reverie"))
        # The run the house gave the question to, and a question code wrote (or the run's own naming of the question).
        project_experience_edges(g, [_edge("curiosity", "reverie_question:q", "caused", "curiosity_run:r"),
                                     _edge(back, "curiosity_run:r", "about", "reverie_question:q")])
        return g

    assert find_self_modeling_cycles(graph("letter_verify")) == []
    assert len(find_self_modeling_cycles(graph("cites"))) == 1
