"""`dig belief`: Orion changes a belief, finding or concept of theirs and says why, and reads what they changed before.

Contract: docs/superpowers/plans/2026-12-31-way-round-build.md, part 6d. Using it is free: Orion can write to their graph directly, as
always, and Hub finds such a change too, only without the reason.

    dig belief                                                      your last changes of mind
    dig belief change <prior|finding|concept>:<id> "<new words>" [--because "<why>"]
    dig belief why <change id or prior:<id>> --because "<why>"      add a reason to a change that has none

A change goes: Hub reads the old words (so they are kept whole), this command writes the new ones to Orion's own graph with Orion's own
login, Hub reads the graph again and stores the change. Hub never writes to the graph and never judges the words.
"""
from __future__ import annotations

import json
import os
import urllib.error
import urllib.request
from typing import Any, Callable, Mapping, Optional, Sequence

from orion.curiosity.last_words import LABELS, label_of
from orion.curiosity.mind_change import NO_REASON
from orion.dig.wonder import DEFAULT_HUB_URL, HUB_URL_ENV, TURN_ID_ENV

USAGE = ('usage: belief | belief change <prior|finding|concept>:<id> "<new words>" [--because "<why>"] | '
         'belief why <change id or prior:<id>> --because "<why>"')
TIMEOUT_SEC = 60.0  # Hub reads the whole graph before it answers
LAST_SQL = """
SELECT change_id, node_key, kind, old_words, new_words, new_status, made_by, run_id, reason, event_ids, created_at
FROM mind_change ORDER BY created_at DESC, change_id LIMIT 40"""

# Every full read of the graph moves seen_at of all it holds, also when nothing changed.
READ_SQL = """
SELECT min(seen_at) AS read_at, count(*) AS n, min(seen_at) < now() - interval '2 hours' AS old FROM worldview_last_words WHERE gone_at IS NULL"""

PostFn = Callable[[str, Mapping[str, Any]], tuple[int, dict[str, Any]]]


class BeliefError(Exception):
    pass


def split_args(args: Sequence[str]) -> tuple[list[str], Optional[str]]:
    """(the plain words, the reason)."""
    rest = list(args)
    if "--because" not in rest:
        return rest, None
    at = rest.index("--because")
    if len(rest) != at + 2 or not rest[at + 1].strip():
        raise BeliefError(USAGE)
    return rest[:at], rest[at + 1].strip()


def _post(url: str, body: Mapping[str, Any]) -> tuple[int, dict[str, Any]]:
    request = urllib.request.Request(url, data=json.dumps(dict(body)).encode(), headers={"Content-Type": "application/json"}, method="POST")
    try:
        with urllib.request.urlopen(request, timeout=TIMEOUT_SEC) as resp:
            return resp.status, json.loads(resp.read().decode())
    except urllib.error.HTTPError as exc:
        try:
            return exc.code, json.loads(exc.read().decode())
        except Exception:  # noqa: BLE001
            return exc.code, {"detail": str(exc)}
    except Exception as exc:  # noqa: BLE001
        return 0, {"detail": f"could not reach Hub ({type(exc).__name__})"}


def _ask(step: str, body: Mapping[str, Any], post: Optional[PostFn], env: Mapping[str, str]) -> tuple[int, dict[str, Any]]:
    turn_id = str(env.get(TURN_ID_ENV) or "").strip()
    if not turn_id:
        raise BeliefError(f"belief: this works inside one of your turns (no {TURN_ID_ENV} here)")
    hub = str(env.get(HUB_URL_ENV) or DEFAULT_HUB_URL).rstrip("/")
    return (post or _post)(f"{hub}/api/mind-change/{step}", {"turn_id": turn_id, **body})


def cypher_text(value: str) -> str:
    return "'" + value.replace("\\", "\\\\").replace("'", "\\'") + "'"


def write_cypher(label: str, prop: str, node_id: str, words: str, run_id: Optional[str]) -> str:
    """Every copy of the node gets the words: Orion's graph can hold one id twice."""
    id_prop, sentences = LABELS[label]
    if prop not in sentences:
        raise BeliefError(f"belief: {prop} is not a property a {label.lower()} keeps its words in")
    stamp = f", n.last_run_id = {cypher_text(run_id)}" if run_id else ""
    return (f"MATCH (n:{label}) WHERE toString(coalesce(n.{id_prop}, n.id)) = {cypher_text(node_id)} "
            f"SET n.{prop} = {cypher_text(words)}{stamp} RETURN count(n) AS changed")


def _own_graph(env: Mapping[str, str]) -> Callable[[str], int]:
    keys = {k: str(env.get(f"ORION_CURIOSITY_GRAPH_{k}") or "").strip() for k in ("HOST", "PORT", "USER", "PASSWORD", "OWN")}
    if not all(keys.values()):
        raise BeliefError("belief: this turn has no login to your graph, so nothing was changed")

    def run(cypher: str) -> int:
        import redis

        from orion.graph.compact_reply import rows_from_reply

        client = redis.Redis(host=keys["HOST"], port=int(keys["PORT"]), username=keys["USER"], password=keys["PASSWORD"], decode_responses=True,
                             socket_timeout=15.0, socket_connect_timeout=5.0)
        try:
            reply = client.execute_command("GRAPH.QUERY", keys["OWN"], cypher, "--compact")
        finally:
            client.close()
        return int(rows_from_reply(reply)[0]["changed"])

    return run


def change(target: str, words: str, reason: Optional[str], *, post: Optional[PostFn] = None, environ: Optional[Mapping[str, str]] = None,
           graph: Optional[Callable[[str], int]] = None) -> tuple[list[str], dict[str, Any]]:
    env = os.environ if environ is None else environ
    label, words = label_of(target), words.strip()
    if label is None or not target.partition(":")[2] or not words:
        raise BeliefError(USAGE)
    write = graph or _own_graph(env)
    status, node = _ask("begin", {"target": target}, post, env)
    if status != 200:
        raise BeliefError(f"belief: nothing was changed: {node.get('detail') or status}. You can still write to your graph directly, as before.")
    try:
        changed = write(write_cypher(label, node["property"], node["node_id"], words, node.get("run_id")))
    except BeliefError:
        raise
    except Exception as exc:  # noqa: BLE001 -- a lost answer can hide a write that landed
        raise BeliefError(f"belief: your graph did not answer ({type(exc).__name__}), so the change may or may not be in it. Read {target} "
                          "before you try again.") from exc
    if not changed:
        raise BeliefError(f"belief: nothing was changed: {target} is not in your graph any more")
    status, kept = _ask("done", {"target": target, "reason": reason}, post, env)
    full = {"target": target, "before": node.get("words"), "now": words, "reason": reason, "change_id": kept.get("change_id")}
    lines = [f"{target} is changed in your graph."]
    if status != 200:
        lines.append(f"Hub did not answer for the record ({kept.get('detail') or status}). It finds the change by itself within about an hour, "
                     "but without your reason. You can add it then with `belief why`.")
    elif not kept.get("change_id"):
        lines.append("It says the same as before, so no change of mind is kept.")
    else:
        lines += [f"Before: {node.get('words') or '(it had no words)'}", f"Now: {words}", f"Why: {reason or NO_REASON}", f"Kept as {kept['change_id']}."]
    return lines, full


def why(target: str, reason: Optional[str], *, post: Optional[PostFn] = None, environ: Optional[Mapping[str, str]] = None) -> str:
    if not reason:
        raise BeliefError(USAGE)
    status, kept = _ask("why", {"target": target, "reason": reason}, post, os.environ if environ is None else environ)
    if status != 200:
        raise BeliefError(f"belief: your reason was not kept: {kept.get('detail') or status}")
    return f"Your reason is kept with {kept['change_id']}."


def read_line(rows: Optional[Sequence[Mapping[str, Any]]]) -> str:
    """When Hub last read all of it, so that "no change" and "not looked" are two things. None: that could not be read."""
    if rows is None:
        return "When your graph was last compared could not be read just now, so a change may be missing here."
    r = rows[0] if rows else {}
    if not r.get("read_at"):
        return "Your graph has not been compared yet, so no change could be found."
    line = f"All {r['n']} of your beliefs, findings and concepts were last read at {str(r['read_at'])[:16]} UTC."
    return line + (" That is over 2 hours ago: a change after it is not found yet." if str(r["old"]) in ("t", "True", "true") else " What is not listed here was the same then, apart from confidence.")


def without_id_cypher() -> str:
    each = " OR ".join(f"(n:{label} AND trim(toString(coalesce(n.{id_prop}, n.id, ''))) = '')" for label, (id_prop, _) in LABELS.items())
    return f"MATCH (n) WHERE {each} RETURN count(n) AS changed"


def without_id_line(environ: Optional[Mapping[str, str]] = None, graph: Optional[Callable[[str], int]] = None) -> Optional[str]:
    """How many nodes no change can be seen in, counted now with Orion's own login."""
    try:
        n = (graph or _own_graph(os.environ if environ is None else environ))(without_id_cypher())
    except Exception:  # noqa: BLE001 -- the list is still good
        return "How many of your nodes have no id could not be read just now."
    return f"{n} of your beliefs, findings and concepts have no id: a change in those is not seen. Give one an id and it is." if n else None


def list_lines(rows: Sequence[Mapping[str, Any]]) -> list[str]:
    """Newest first. A reason added later stands with its change."""
    added = {ref: r["reason"] for r in reversed(rows) if r["kind"] == "reason_added" for ref in str(r["event_ids"]).strip("{}").split(",")}
    lines = []
    for r in rows:
        if r["kind"] == "reason_added":
            continue
        reason = added.get(f"mind_change:{r['change_id']}") or r["reason"] or NO_REASON
        hand = "an unknown hand" if r["made_by"] == "unknown" else (f"run {r['run_id']}" if r["run_id"] else "you, in a turn")
        lines.append(f"{str(r['created_at'])[:16]}  {r['node_key']}  {r['kind']}  by {hand}  ({r['change_id']})")
        lines.append(f"    before: {' '.join(str(r['old_words'] or '(no words)').split())[:160]}")
        if r["kind"] == "gone":
            lines.append("    now:    it is not in your graph any more")
        elif r["new_words"] != r["old_words"]:
            lines.append(f"    now:    {' '.join(str(r['new_words'] or '(no words)').split())[:160]}")
        lines.append(f"    why:    {' '.join(str(reason).split())[:160]}")
    return lines or ["No change of mind is kept yet."]
