"""No new code may ask FalkorDB for a plain reply: a list in one can crash the server (issue #5896).

Checks calls in Python that name ``GRAPH.QUERY`` or ``GRAPH.RO_QUERY`` as an argument. It does not see a command
kept in a variable, a shell script, or the queries Orion types by hand.
"""
import ast
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
COMMANDS = {"GRAPH.QUERY", "GRAPH.RO_QUERY"}

# file: (plain calls, why no list can come back). Move to orion.graph.compact_reply.read_rows instead of adding a line.
ALLOWED = {
    "orion/body_atlas/sources.py": (1, "one count"),
    "orion/curiosity/acl.py": (1, "RETURN 1"),
    "orion/curiosity/write_stamp.py": (2, "node ids and one count"),
    "orion/evals/model_replay/graph_scratch.py": (1, "a throwaway copy of the graphs, never the live server"),
    "services/orion-graphiti-adapter/app/falkordb.py": (1, "a write that returns nothing"),
    "services/orion-mesh-guardian/app/service.py": (3, "counts and edge type names"),
    "scripts/analysis/check_resonance_current_answers.py": (1, "one string built in the query, no list in it"),
    "scripts/analysis/eval_curiosity_register_judge.py": (1, "ids and text"),
    "scripts/analysis/reflection_register_sources.py": (1, "ids and text"),
    "scripts/analysis/score_curiosity_findings.py": (1, "ids and text"),
    "scripts/archive_self_atlas_graph.py": (2, "two counts"),
    "scripts/worldview_prior_unique_rule.py": (12, "ids, text and counts; its one short list is the two names of a rule"),
}


def plain_calls(source: str) -> int:
    found = 0
    for call in (n for n in ast.walk(ast.parse(source)) if isinstance(n, ast.Call)):
        args = [a for arg in call.args for a in (arg.elts if isinstance(arg, (ast.List, ast.Tuple)) else [arg])]
        words = {a.value.lower() for a in args if isinstance(a, ast.Constant) and isinstance(a.value, str)}
        found += bool(words & {c.lower() for c in COMMANDS}) and "--compact" not in words
    return found


def test_no_plain_graph_read_outside_the_known_ones():
    found = Counter()
    for top in ("orion", "services", "scripts"):
        for path in (ROOT / top).rglob("*.py"):
            parts = path.relative_to(ROOT).parts
            if "tests" in parts or "node_modules" in parts or path.name.startswith("test_"):
                continue
            text = path.read_text(encoding="utf-8", errors="replace")
            if any(c in text.upper() for c in COMMANDS):
                count = plain_calls(text)
                if count:
                    found["/".join(parts)] = count
    assert dict(found) == {path: count for path, (count, _why) in ALLOWED.items()}


def test_the_check_sees_a_plain_call_and_passes_a_compact_one():
    assert plain_calls('r.execute_command("GRAPH.RO_QUERY", g, "MATCH (a) RETURN a.evidence")') == 1
    assert plain_calls('run(["redis-cli", "graph.query", g, q])') == 1
    assert plain_calls('r.execute_command("GRAPH.RO_QUERY", g, q, "--compact")') == 0
