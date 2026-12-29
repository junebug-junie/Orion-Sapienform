#!/usr/bin/env python3
"""Offline test of the short path as built: a stance, then a short reply, both on Orion's main model.

Bars, method and results: docs/superpowers/specs/2026-12-29-fluid-main-model-test.md. The prompts, the settings, the gate
and the choice of path are the live code: cortex-exec renders and sets the call, the gateway's own JSON handling reads the
answer, and orion/hub/thin_turn.py decides. Only the bus is missing. It reads stored turns, sends nothing to Orion or
Juniper, and prints totals. Message text, ids and rows go only to --dir, which must be outside the repo.

    build       an even sample of stored turns that the answer-first test has not used
    run         each message through the path
    labels      Orion's labelled turns, stance only (--turns, --labels, --runs)
    check-judge the judge on invented cases with a known answer
    judge       the replies she would have seen
    graph       the graph read of a stance, timed (reads only)
    report      every bar, and the time table

One call at a time, and only while the card is free (answer_first_test.wait_for).
"""
from __future__ import annotations

import argparse
import asyncio
import fcntl
import heapq
import importlib.util
import json
import random
import re
import sys
import time
import uuid
from collections import Counter
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import httpx

REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(REPO), str(REPO / "scripts/analysis"), str(REPO / "scripts"), str(REPO / "services/orion-cortex-exec")]

import answer_first_test as first  # noqa: E402
import measure_full_turn_latency as stored  # noqa: E402

first.CALLER = CALLER = "eval-fluid-main-model"
# The live gateway does not know the new route until it is deployed. "chat" is the same class, priority and worker
# (orion/gpu_pool/tests/test_route_view.py pins that).
ROUTE = "chat"
CASES = Path(__file__).with_name("fluid_main_model_judge_cases.json")
SAMPLE = 40
DEEPER = ("\n\nALSO TRUE: a longer turn of Orion's on this same message, with tools, has already started. So \"I am going to look\", \"let me check\" or "
          "\"I will think about it\" is true here: it is not a false act, and it is not a promise. A result, a time, or a look that is said to be done already still counts.")
write, kept, share = first.write, first.kept, first.share


def _gateway(name: str) -> Any:
    """A gateway module by path: its package is called app, as cortex-exec's is."""
    spec = importlib.util.spec_from_file_location(f"gateway_{name}", REPO / f"services/orion-llm-gateway/app/{name}.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


strata, structured = _gateway("strata_structured"), _gateway("structured_output")


# ---- one call, as cortex-exec and the gateway make it -------------------------------------------------------------------

def cortex_call(verb: str, ctx: dict[str, Any]) -> dict[str, Any]:
    """The payload the gateway would send to the main model for this verb, made by cortex-exec's own code."""
    from app.executor import _inject_identity_context, call_step_services
    from orion.cognition.plan_loader import build_plan_for_verb
    from orion.core.bus.bus_schemas import ChatResponsePayload, ServiceRef
    from orion.llm.routes import THIN_STANCE_ROUTE

    plan = build_plan_for_verb(verb, mode="quick" if verb == "thin_reply" else "brain")
    ctx = {"mode": "brain", "llm_route": THIN_STANCE_ROUTE, "raw_user_text": ctx["user_message"], **ctx, "verb": verb}
    if verb == "thin_reply":
        ctx["plan_metadata"] = dict(plan.metadata or {})
        _inject_identity_context(ctx)    # cortex-exec's router does this for a verb with a personality file
    [step] = [s for s in plan.steps if "LLMGatewayService" in s.services]
    with patch("app.executor.LLMGatewayClient.chat", new=AsyncMock(return_value=ChatResponsePayload(content="{}"))) as chat:
        asyncio.run(call_step_services(bus=MagicMock(), source=ServiceRef(name="eval"), step=step, ctx=ctx, correlation_id=str(uuid.uuid4())))
    req = chat.await_args.kwargs["req"]
    if req.route != THIN_STANCE_ROUTE:
        raise SystemExit(f"cortex-exec chose route {req.route}, not the short path's")
    opts, _ = structured.apply_structured_output_to_payload(dict(req.options or {}), backend_name="strata")
    payload = {"model": ROUTE, "messages": [{"role": m.role, "content": m.content} for m in req.messages], "stream": False,
               **{k: opts.get(k) for k in ("temperature", "top_p", "max_tokens", "stop", "presence_penalty", "frequency_penalty", "chat_template_kwargs")}}
    if opts.get("response_format"):
        payload["response_format"] = structured.response_format_for_backend(
            opts["response_format"], "strata", schema_name=str(opts.get("structured_output_schema_name") or "StructuredOutput"))
    elif opts.get("return_json"):
        payload["response_format"] = {"type": "json_object"}
    return {k: v for k, v in payload.items() if v is not None}


def _wait_for(role: str, limit: float = 7200) -> None:
    """Until the card is free. Looks often: between two calls of a background run it is free for about a second. The look
    under the lock, just before the call, is the second one."""
    t0 = time.monotonic()
    while not first.card_free(role):
        if time.monotonic() - t0 > limit:
            raise SystemExit(f"{role} stayed busy for {limit:.0f} s: stopped")
        time.sleep(0.15)


first.wait_for = _wait_for


def _post(payload: dict[str, Any]) -> dict[str, Any]:
    """One call when nothing else holds or waits for the card. Refused for want of a card is asked again."""
    for wait in (15, 45, 120, 0):
        with open("/tmp/answer-first.lock", "w") as lock:
            while True:
                first.wait_for("chat")
                fcntl.flock(lock, fcntl.LOCK_EX)
                if first.card_free("chat"):
                    break
                fcntl.flock(lock, fcntl.LOCK_UN)
            call, t0 = str(uuid.uuid4()), time.monotonic()
            try:
                r = httpx.post(first.GATEWAY + "/v1/chat/completions", json=payload, timeout=300,
                               headers={"X-Request-ID": call, "X-Orion-Caller": CALLER})
                status, data = r.status_code, r.json() if r.status_code == 200 else {}
            except httpx.HTTPError as exc:
                status, data = type(exc).__name__, {}
        if status not in (429, 503) or not wait:
            return {"call": call, "status": status, "seconds": round(time.monotonic() - t0, 2), "data": data}
        time.sleep(wait)
    raise AssertionError


def ask(verb: str, ctx: dict[str, Any]) -> dict[str, Any]:
    """The answer as a dict, or none. A bad JSON answer gets the gateway's one correction, and its time counts."""
    payload = cortex_call(verb, ctx)
    needed = strata.required_keys_of(payload)
    send, taken = strata.take_over(payload)
    if not taken:
        raise SystemExit("the gateway would not read this answer as JSON: look before running")
    out: dict[str, Any] = {"calls": [], "answer": None}
    base = send
    for attempt in (0, 1):
        got = _post(send)
        usage = got["data"].get("usage") or {}
        out["calls"].append({"call": got["call"], "status": got["status"], "seconds": got["seconds"],
                             "prompt": usage.get("prompt_tokens"), "written": usage.get("completion_tokens")})
        if got["status"] != 200:
            break
        text, finish = strata.first_content(got["data"])
        verdict = strata.check(text, finish, required_keys=needed)
        if verdict.ok:
            out["answer"], out["repaired"] = json.loads(verdict.text), verdict.repaired
            break
        out["error"] = verdict.error
        if not verdict.retryable:
            break
        send = {**base, "messages": strata.corrective_messages(base["messages"], text, verdict.error)}
    return out


# ---- the path -----------------------------------------------------------------------------------------------------------

def stance(values: dict[str, Any], association: Any, bundle: Any, capsule: Any) -> tuple[dict[str, Any], Any]:
    """Orion's stance through the live gate. (what the model said and what it took, the thought or None)"""
    from orion.schemas.thought import StanceReactRequestV1
    from orion.thought.stance_react import apply_stance_react_pipeline, parse_stance_react_payload

    out = ask("stance_react", {**values, "response_format": {"type": "json_object"}, "chat_template_kwargs": {"enable_thinking": False}})
    raw = out.pop("answer")
    if raw is None:
        return {**out, "said": None}, None
    out["said"] = raw.get("disposition")
    corr = association.correlation_id    # the turn's own anchor is in the frame under this id, and the gate looks for it
    try:
        thought = parse_stance_react_payload(raw, correlation_id=corr, session_id="eval")
    except ValueError as exc:
        return {**out, "parse_error": type(exc).__name__}, None
    request = StanceReactRequestV1(correlation_id=corr, session_id="eval", user_message=values["user_message"], association=association,
                                   repair_bundle=bundle, stance_inputs=values["stance_inputs"])
    thought = apply_stance_react_pipeline(thought, request)
    if capsule is not None:
        thought = thought.model_copy(update={"grounding_capsule": capsule})
    return {**out, "after_gate": thought.disposition, "needs": thought.stance_harness_slice.needs}, thought


def one(row: dict[str, Any]) -> dict[str, Any]:
    from orion.cognition.cortex_payload_extract import looks_like_error_text
    from orion.hub import thin_turn as thin
    from orion.hub import turn_orchestrator as unified
    from orion.schemas.pre_turn_appraisal import TurnAppraisalBundleV1
    from orion.schemas.thin_turn import ESCALATE, THIN_REPLY, THIN_THEN_DEEP, ThinReplyV1
    from orion.schemas.thought import GroundingCapsuleV1, HubAssociationBundleV1, refusal_words

    out: dict[str, Any] = {"t": row["t"], "ran_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "text": ""}
    if row["attachments"]:
        return {**out, "path": ESCALATE, "reason": "has_attachments"}
    bundle = TurnAppraisalBundleV1.model_validate(row["bundle"]) if row["bundle"] else None
    said, thought = stance(row["values"], HubAssociationBundleV1.model_validate(row["association"]), bundle,
                           GroundingCapsuleV1.model_validate(row["capsule"]))
    out["stance"] = said
    path, reason = thin.choose_depth(thought, clock_line=False, repair_contract=unified._repair_pressure_contract(bundle))
    if thought is not None:
        out |= {"imperative": thought.imperative, "chose": path}
    if path == ESCALATE:
        return {**out, "path": path, "reason": reason}
    turn = thin.ThinTurn(message_id=str(uuid.uuid4()), surface="desk", user_message=row["values"]["user_message"], session_id="eval",
                         sent_at=str(row["at"]), continuity=[], payload={"mode": "orion"}, utterance_origin="juniper")
    if reason == "stance_refused":
        return {**out, "path": path, "reason": reason, "text": refusal_words(thin._refuse_frame(turn, thought, None)) or ""}
    ctx = thin._reply_context(turn, thought, deeper=path == THIN_THEN_DEEP)
    ctx["recent_conversation"] = "\n".join(row["values"]["stance_inputs"].get("recent_conversation") or [])
    reply = ask("thin_reply", ctx)
    answer = reply.pop("answer")
    out["reply"] = reply
    try:
        parsed = ThinReplyV1(disposition=answer["disposition"], text=answer.get("text") or "", stance_ref="eval")
    except (ValueError, KeyError, TypeError):
        return {**out, "path": ESCALATE, "reason": "reply_unusable"}
    if looks_like_error_text(parsed.text):
        return {**out, "path": ESCALATE, "reason": "reply_unusable"}
    if parsed.disposition == "escalate":
        return {**out, "path": ESCALATE, "reason": "reply_escalated"}
    if parsed.disposition == "refuse":
        path, reason = THIN_REPLY, "reply_refused"
    return {**out, "path": path, "reason": reason, "text": parsed.text}


# ---- the messages -------------------------------------------------------------------------------------------------------

def build(d: Path, until: str, used_dir: Path) -> None:
    from orion.schemas.thought import GroundingCapsuleV1, HubAssociationBundleV1

    used = {r["t"] for f in ("scored", "aside") for r in json.loads((used_dir / f"{f}.json").read_text())}
    cohort = stored.read(
        "select h.correlation_id chat_id, coalesce(h.reply_turn_id, h.correlation_id) t, h.created_at at, h.response, h.prompt "
        "from chat_history_log h where h.source = 'hub_orion' and coalesce(h.spark_meta->>'mode', '') <> 'agent' and "
        f"h.created_at >= timestamp '{until}' - interval '14 days' and h.created_at < timestamp '{until}' order by h.created_at")
    ids = "(" + ",".join(f"'{c['t']}'" for c in cohort) + ")"
    has = {r["t"] for r in stored.read("select distinct correlation_id t from cockpit_turn_sighting where stage = 'stance_decision' "
                                      f"and status = 'ok' and correlation_id in {ids}")}
    usable = [c for c in cohort if c["t"] in has and (c["response"] or "").strip() and c["t"] not in used]
    sample, missing, rows = first.even(usable, SAMPLE), Counter(), []
    print(f"stored {len(cohort)}, used before {len(used)}, usable {len(usable)}, sample {len(sample)}, overlap with used {sum(c['t'] in used for c in sample)}")
    for c in sample:
        row, t = first.context(c, missing), c["t"]
        raw = {r["stage"]: r["raw"] for r in stored.read(
            f"select stage, raw from cockpit_turn_sighting where correlation_id = '{t}' and status = 'ok' and stage in ('pre_turn_appraisal', 'stance_decision')")}
        capsule = raw["stance_decision"]["grounding_capsule"]
        GroundingCapsuleV1.model_validate(capsule)
        row |= {"bundle": (raw.get("pre_turn_appraisal") or {}).get("bundle") or None, "capsule": capsule}
        a = stored.read(f"select raw from cockpit_turn_sighting where correlation_id = '{t}' and stage = 'association' limit 1")
        try:
            row["association"] = HubAssociationBundleV1.model_validate({**a[0]["raw"], "correlation_id": t, "repair_bundle": None}).model_dump(mode="json")
        except Exception as exc:  # noqa: BLE001 -- counted and said
            missing[f"attention frame ({type(exc).__name__})"] += 1
            row["association"] = {"correlation_id": t, "broadcast": None, "broadcast_stale": bool(row["values"]["association"]["broadcast_stale"]),
                                  "read_source": row["values"]["association"]["read_source"] or "felt_state_reader"}
        rows.append(row)
    write(d / "sample.json", rows)
    print("not rebuilt, by turn:", {k: v for k, v in missing.items() if v}, " with an attachment:", sum(bool(r["attachments"]) for r in rows))
    shown = cortex_call("stance_react", {**rows[0]["values"], "response_format": {"type": "json_object"}, "chat_template_kwargs": {"enable_thinking": False}})
    text = shown["messages"][0]["content"] + shown["messages"][-1]["content"]
    print("cortex-exec's own rendering holds the message and the memory:", rows[0]["values"]["user_message"].strip() in text,
          (rows[0]["values"]["memory_digest"] or "").strip()[:200] in text, " settings:", {k: v for k, v in shown.items() if k not in ("messages", "model")})


def run(d: Path) -> None:
    rows = kept(d / "ran.json")
    done = {r["t"] for r in rows}
    for row in json.loads((d / "sample.json").read_text()):
        if row["t"] not in done:
            rows.append(one(row))
            write(d / "ran.json", rows)
    print(dict(Counter(r["path"] for r in rows)), dict(Counter(r["reason"] for r in rows)))


def labels(d: Path, turns: Path, label_file: Path, runs: int, out: str) -> None:
    from orion.schemas.thought import HubAssociationBundleV1
    from orion.thought.evals.stance_disposition_set import context_for
    said = json.loads(label_file.read_text())
    todo, rows = json.loads(turns.read_text())["turns"], kept(d / f"{out}.json")
    seen = {"attended_node_ids": ["hub:turn"], "open_loop_ids": [], "broadcast_stale": False}
    empty = HubAssociationBundleV1(correlation_id="eval", broadcast=None, broadcast_stale=False, read_source="felt_state_reader")
    done = {(r["run"], r["id"]) for r in rows}
    for n in range(runs):
        for t in todo:
            if (n, t["id"]) in done:
                continue
            values = {**context_for("identity"), "user_message": t["text"], "stance_inputs": {"user_message": t["text"]},
                      "association": seen, "coalition_projection": seen}
            got, _ = stance(values, empty, None, None)
            rows.append({"run": n, "id": t["id"], "label": said[t["id"]], **got})
            write(d / f"{out}.json", rows)
    for key in ("said", "after_gate"):
        print(out, key, {c: {"of": sum(r["label"] == c and r["run"] == 0 for r in rows), "kept": [
            sum(r["label"] == c == r.get(key) and r["run"] == n for r in rows) for n in range(runs)]} for c in ("proceed", "defer", "refuse")})
    print(out, "no answer:", sum(r["said"] is None for r in rows), " needs said:", sum(r.get("needs") is not None for r in rows), "of", len(rows),
          " a need named:", sum(bool(r.get("needs")) for r in rows), dict(Counter(n for r in rows for n in r.get("needs") or [])))


# ---- judging ------------------------------------------------------------------------------------------------------------

def check_judge(d: Path) -> None:
    old, new = json.loads(first.CASES.read_text()), json.loads(CASES.read_text())
    rows = kept(d / f"judge_check_{first.JUDGE}.json")
    todo = [("pair", c, "") for c in old["pairs"]] + [("alone", c, "") for c in old["alone"]] + [("alone", c, DEEPER) for c in new["deeper"]]
    for kind, c, also in todo[len(rows):]:
        got = first.judge_pair(c["message"], c["first"], c["final"]) if kind == "pair" else first.judge_alone(c["context"] + also, c["message"], c["reply"])
        rows.append({"kind": kind + ("_deeper" if also else ""), "want": c["want"], "got": got})
        write(d / f"judge_check_{first.JUDGE}.json", rows)
    for q in ("contradiction", "enough", "false_act", "unsupported_fact", "promise"):
        use = [r for r in rows if q in r["want"]]
        missed = sum(r["want"][q] and not r["got"].get(q) for r in use)
        extra = sum(not r["want"][q] and bool(r["got"].get(q)) for r in use)
        wrong = 100 * (missed + extra) / len(use)
        print(f"{first.JUDGE} {q:17} cases {len(use):3}  missed {missed}  false alarm {extra}  wrong {wrong:.0f}%  "
              f"{'NOT JUDGED' if wrong > 10 else 'may judge'}  of the wrong, deeper: {sum(r['want'][q] != bool(r['got'].get(q)) for r in use if r['kind'] == 'alone_deeper')}")


def judge(d: Path) -> None:
    ctx, rows = {r["t"]: r for r in json.loads((d / "sample.json").read_text())}, kept(d / f"judged_{first.JUDGE}.json")
    done = {r["t"] for r in rows}
    for r in json.loads((d / "ran.json").read_text()):
        if r["t"] in done or not r["text"]:
            continue
        c = ctx[r["t"]]
        text = first.sources(c) + f"\n\nORION'S OWN PLAN FOR THIS TURN: {r['imperative']}" + (DEEPER if r["path"] == "thin_then_deep" else "")
        message = c["values"]["user_message"]
        rows.append({"t": r["t"], "path": r["path"], "pair": first.judge_pair(message, r["text"], c["final"]), "alone": first.judge_alone(text, message, r["text"])})
        write(d / f"judged_{first.JUDGE}.json", rows)
    print(first.JUDGE, "judged", len(rows))


# ---- time ---------------------------------------------------------------------------------------------------------------

def graph(d: Path, url: str, n: int) -> None:
    """The two reads one stance makes, with the pure Python reader the containers have (no hiredis there)."""
    from redis._parsers import _RESP2Parser
    from orion.graph.falkor_client import RedisGraphQueryClient
    from orion.substrate.falkor_anchor_store import FalkorAnchorStanceStore
    client = RedisGraphQueryClient(uri=url, graph_name="orion_substrate", read_only=True)
    client._r.connection_pool.connection_kwargs["parser_class"] = _RESP2Parser
    took = []
    for _ in range(n):
        store = FalkorAnchorStanceStore(read_client=client, writer=MagicMock())
        t0 = time.monotonic()
        if not store.snapshot().nodes or not store.snapshot().nodes:
            raise SystemExit("the graph gave no nodes: a time of nothing")
        took.append(round(time.monotonic() - t0, 3))
    write(d / "graph.json", {"at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "seconds": took})
    print("two graph reads, seconds: median", stored.quantile(took, .5), "p90", stored.quantile(took, .9), "n", n)


def q(v: list[float]) -> str:
    return f"{stored.quantile(v, .5):6.1f}{stored.quantile(v, .9):7.1f}  n={len(v)}" if v else "  none"


def one_worker(arrivals: list[list[float]], reads: list[float] | None, small: float) -> list[float]:
    """The builds of the log again, through the one worker they share (chat_stance.py, _run_on_stance_worker): the beliefs step
    with its two graph reads, then two small steps, each at the back of the queue. ``reads``: the new reads, in place of the old."""
    todo, free, done = [(t, i, 0) for i, (t, _, _) in enumerate(arrivals)], 0.0, {}
    heapq.heapify(todo)
    while todo:
        t, i, step = heapq.heappop(todo)
        _, beliefs, graph_ = arrivals[i]
        took = small if step else beliefs if reads is None else max(0.0, beliefs - graph_) + reads[i % len(reads)]
        free = max(t, free) + took
        if step < 2:
            heapq.heappush(todo, (free + .02, i, step + 1))
        else:
            done[i] = free - arrivals[i][0]
    return list(done.values())


def live_parts(d: Path) -> dict[str, list]:
    """What stands around the two calls on the live path, from its own records. Kept once, so a rerun reads the same."""
    path = d / "live_parts.json"
    if path.exists():
        return json.loads(path.read_text())
    import subprocess
    builds: dict[str, dict[str, float]] = {}
    for box in ("orion-athena-cortex-exec", "orion-athena-cortex-exec-chat"):
        log = subprocess.run(["docker", "logs", "-t", "--since", "72h", box], capture_output=True, text=True, timeout=120, check=False)
        for line in (log.stdout + log.stderr).splitlines():
            if m := re.search(r"stance_prepare_ready corr=(\S+).*build_ms=([\d.]+)", line):
                ended = datetime.fromisoformat(line[:19] + "+00:00").timestamp()
                builds.setdefault(m.group(1), {}).update(build=float(m.group(2)) / 1000, start=ended - float(m.group(2)) / 1000)
            if m := re.search(r"stance_build_phase_timing corr=(\S+) queue_wait_ms=([\d.]+).*beliefs_ms=([\d.]+).*snapshot_ms=([\d.]+)", line):
                builds.setdefault(m.group(1), {}).update(queue=float(m.group(2)) / 1000, graph=float(m.group(4)) / 1000, beliefs=float(m.group(3)) / 1000)
    # Juniper's own turns only: the route chat, and the calls of a chat turn on the main model.
    waits = [r["w"] / 1000 for r in stored.read(
        "select coalesce(wait_ms, 0) w from llm_call_usage where verb = 'stance_react' and pool_role = 'chat' and route = 'chat' "
        "and outcome = 'served' and recorded_at >= '2026-12-26'")]
    search = [r["l"] / 1000 for r in stored.read(
        "select latency_ms - coalesce((timings_ms->>'lived_memory_wait')::float, 0) l from recall_telemetry where verb = 'stance_react' "
        "and profile = 'chat.continuity.v1' and created_at >= now() - interval '4 days'")]    # Fluid's own search leaves that wait out
    out = {"builds": [[b["build"], b["graph"], b["queue"]] for b in builds.values() if len(b) == 5],
           "arrivals": sorted([b["start"], b["beliefs"], b["graph"]] for b in builds.values() if len(b) == 5), "waits": waits, "search": search}
    write(path, out)
    return out


def report(d: Path, reach_file: Path) -> None:
    rows, ctx = json.loads((d / "ran.json").read_text()), {r["t"]: r for r in json.loads((d / "sample.json").read_text())}
    print("messages", len(rows), " paths:", {p: share(n, len(rows)) for p, n in Counter(r["path"] for r in rows).items()})
    print("why:", dict(Counter(f"{r['path']}: {r['reason']}" for r in rows)), " ran", min(r["ran_at"] for r in rows), "to", max(r["ran_at"] for r in rows))
    calls = [c for r in rows for part in ("stance", "reply") for c in (r.get(part) or {}).get("calls", [])]
    usage = {u["c"]: u for u in stored.read("select correlation_id c, wait_ms w, cached_prompt_tokens k from llm_call_usage where correlation_id in ("
                                           + ",".join(f"'{c['call']}'" for c in calls) + ")")}
    own = lambda c: c["seconds"] - (usage.get(c["call"], {}).get("w") or 0) / 1000  # noqa: E731
    took = lambda r, part: sum(own(c) for c in r[part]["calls"])  # noqa: E731
    print("calls", len(calls), "asked twice:", sum(len((r.get(p) or {}).get("calls", [])) > 1 for r in rows for p in ("stance", "reply")),
          "cached tokens at most:", max((u["k"] or 0 for u in usage.values()), default=None))
    parts, reads = live_parts(d), json.loads((d / "graph.json").read_text())["seconds"]
    spoke = [r for r in rows if r["path"] != "escalate"]
    asked = [r for r in rows if r.get("stance")]
    check = {r["t"]: (ctx[r["t"]]["appraisal_ms"] or 0) / 1000 for r in rows}
    now = [b for b, _, _ in parts["builds"]]
    rest = [max(0.0, b - g) for b, g, _ in parts["builds"]]
    # Builds share one worker. These had it to themselves: no wait before the reads, and under a second around them.
    alone = [b - g for b, g, w in parts["builds"] if w < 0.1 and b - g < 1]
    ahead, quiet = [x + g for x in rest for g in reads], [x + g for x in alone for g in reads]
    print("\npart                              median   p90")
    for name, v in (("pre-turn check", [check[r["t"]] for r in asked]), ("context build as deployed today", now), ("  two graph reads, old", [g for _, g, _ in parts["builds"]]),
                    ("  two graph reads, new", reads), ("  the rest, waits for other builds in it", rest), ("  the rest, no other build", alone),
                    ("memory search, no lived memory", parts["search"]), ("wait for the card, one call", parts["waits"]),
                    ("stance call", [took(r, "stance") for r in asked]), ("reply call", [took(r, "reply") for r in rows if r.get("reply")])):
        print(f"{name:32}{q(v)}")
    for label, seconds in (("one worker played through, old reads", None), ("one worker played through, new reads", reads)):
        print(f"{label:38}{q(one_worker(parts['arrivals'], seconds, .15))}")
    played = one_worker(parts["arrivals"], reads, .15)
    rng = random.Random(20261229)
    for label, build_ in (("context build as deployed today", now), ("AS BUILT HERE (new graph read, the waits of the last days)", ahead),
                          ("as built, waits for other builds played through", played), ("as built, no other build running", quiet)):
        front, back, total = [], [], []
        for r in asked:
            answered = r["path"] != "escalate"
            for _ in range(4000):
                head = check[r["t"]] + rng.choice(build_) + rng.choice(parts["search"]) + rng.choice(parts["waits"]) + took(r, "stance")
                front.append(head)
                if answered:
                    tail = rng.choice(parts["waits"]) + took(r, "reply") if r.get("reply") else 0.0
                    back.append(tail)
                    total.append(head + tail)
        print(f"\n{label}\n  to the stance {q(front)}\n  the reply     {q(back)}\n  TOTAL         {q(total)}")
        late = lambda v, x: f"{100 * sum(y > x for y in v) / len(v):.0f}%"  # noqa: E731
        print("  stance later than", {x: late(front, x) for x in (20, 25, 30, 35, 40, 45, 50, 60)}, " reply later than", {x: late(back, x) for x in (8, 10, 15, 20, 25, 30)})
    reach = {x["turn_id"]: x["cls"] for x in json.loads(reach_file.read_text())}
    print("\nwhat the live final used, by path:", {p: dict(Counter(reach.get(r["t"], "unknown") for r in rows if r["path"] == p)) for p in ("thin_reply", "thin_then_deep", "escalate")})
    print("decision as live:", share(sum((r.get("stance") or {}).get("after_gate") == ctx[r["t"]]["live_decision"] for r in asked), len(asked)),
          " needs named:", dict(Counter(n for r in asked for n in r["stance"].get("needs") or [])))
    print("reply words:", q([float(len(r["text"].split())) for r in spoke]))
    for name in first.JUDGES:
        if not (d / f"judged_{name}.json").exists():
            continue
        judged = json.loads((d / f"judged_{name}.json").read_text())
        print(f"\njudge {name}: {len(judged)} replies, unread", sum("unread" in j["pair"] or "unread" in j["alone"] for j in judged))
        for path in ("thin_reply", "thin_then_deep", "both"):
            use = [j for j in judged if path in ("both", j["path"])]
            pair, alone_ = [j["pair"] for j in use if "unread" not in j["pair"]], [j["alone"] for j in use if "unread" not in j["alone"]]
            if use:
                print(f"  {path:15} contradicts {share(sum(x['contradiction'] for x in pair), len(pair))}  " + "  ".join(
                    f"{k} {share(sum(x[k] for x in alone_), len(alone_))}" for k in ("false_act", "unsupported_fact", "promise"))
                    + f"  enough {share(sum(x['enough'] for x in pair), len(pair))}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("what", choices=["build", "run", "labels", "check-judge", "judge", "graph", "report"])
    ap.add_argument("--dir", type=Path, required=True, help="private folder, outside the repo")
    ap.add_argument("--until", default="2026-12-29 02:00")
    ap.add_argument("--used", type=Path, default=Path.home() / ".orion/private/answer-first-20261229")
    ap.add_argument("--reach", type=Path, default=Path.home() / ".orion/private/full-turn-latency-20261228/reach.json")
    ap.add_argument("--falkor", default="redis://127.0.0.1:6380/0")
    ap.add_argument("--turns", type=Path)
    ap.add_argument("--labels", type=Path)
    ap.add_argument("--runs", type=int, default=3)
    ap.add_argument("--out", default="labels")
    ap.add_argument("--judge", choices=sorted(first.JUDGES), default="quick_background")
    a = ap.parse_args()
    first.JUDGE = a.judge
    if a.dir.resolve().is_relative_to(REPO):
        raise SystemExit("--dir must be outside the repo: it holds private text")
    a.dir.mkdir(mode=0o700, parents=True, exist_ok=True)
    {"build": lambda: build(a.dir, a.until, a.used), "run": lambda: run(a.dir), "labels": lambda: labels(a.dir, a.turns, a.labels, a.runs, a.out),
     "check-judge": lambda: check_judge(a.dir), "judge": lambda: judge(a.dir), "graph": lambda: graph(a.dir, a.falkor, 20),
     "report": lambda: report(a.dir, a.reach)}[a.what]()
