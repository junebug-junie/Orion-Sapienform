"""Will Claude Code's requests work when Lapilli serves agent-deep? Runs the real Claude Code binary, through the
harness's own run_fcc_turn and the gateway's own /v1/messages door, against Lapilli's own HTTP server with a scripted
engine. No GPU, no live service, no network; every prompt and answer here is made up.

    claude -p  ->  gateway app (pool lease faked: agent-deep, backend lapilli)  ->  Lapilli server (MockEngine)

What it shows: which requests each kind of run sends, that both doors accept them, that Claude Code and the harness
read Lapilli's stream, stop reasons, usage and errors, and what happens when the prompt is too long. What it cannot
show: what the model writes, its speed, its real tokenizer and the chat template inside the model file.

Run it inside a throwaway container of the harness image, with no network:

    docker run --rm --init --network none -v <repo>:/repo:ro -v <lapilli source>:/lapilli:ro -v <deps>:/pip:ro \
      -v <claude binary>:/usr/local/bin/claude:ro -v <out dir>:/out --entrypoint python3 <harness image> \
      /repo/services/orion-lapilli-host/evals/claude_requests.py

Without more, the npx servers (Firecrawl) and the context-mode plugin do not start. To have them, copy an npm cache to
/root/.npm (npm_config_offline=true) and the harness's plugins, hooks and settings.json to /root/.claude inside the
container first. The bus is a stub, so MCP servers list their tools but cannot answer a call.

/pip holds Lapilli's Python requirements and loguru. /out gets every request body, the grammar the engine was sent
(grammar-*.json, for a C++ check of tool_call_gbnf) and results.json.
"""
from __future__ import annotations

import argparse
import asyncio
import contextlib
import json
import logging
import os
from pathlib import Path
import re
import socket
import subprocess
import sys
import threading
import time
import urllib.request

REPO = Path(__file__).resolve().parents[3]
PROFILE = "tinfield-1-q4kxl-lapilli-2xv100-hecate"
WINDOW = 262_144
LEASE = {"lease_id": "eval-hold", "generation": 1, "role": "agent-deep", "holder": "claude-requests-eval"}
PNG = ("iVBORw0KGgoAAAANSUhEUgAAAAgAAAAICAIAAABLbSncAAAAEklEQVR4nGP4z8CAFWEXHbQSACj/P8Fu7N9hAAAAAElFTkSuQmCC")

# The kinds of run that can land on agent-deep, as run_fcc_turn arguments. "workflows": the harness_turn_trace names.
KINDS: dict[str, dict] = {
    "held_run": {"workflows": "curiosity_*, pr_field_note, intention_carry, reminiscence_*, dream_day, outreach",
                 "args": {"resume_key": "eval:held", "task_anchor": "Focus: the synthetic task."}, "plan": "tools"},
    "round_up": {"workflows": "session_roundup", "args": {"gh_read_only": True, "resume_key": "eval:roundup"}, "plan": "short"},
    "reading": {"workflows": "world_pulse_read, world_pulse_read_stage2, reading", "args": {"reading_only": True}, "plan": "json"},
    "day_letter": {"workflows": "orion_day_letter", "args": {"max_output_tokens": 32_768}, "plan": "short"},
    "deep_chat": {"workflows": "chat, Hub Agent, Deep Thinker", "plan": "short",
                  "args": {"chat_reply": True}, "model": "llamacpp/deep.thinker.v1"},
    "subagent": {"workflows": "any run that starts a sub-agent", "args": {}, "plan": "agent"},
    "web": {"workflows": "any run that uses WebFetch or WebSearch", "args": {}, "plan": "web"},
    "picture": {"workflows": "any run that Reads an image", "args": {}, "plan": "picture"},
    "tool_search": {"workflows": "any run with MCP tools", "args": {}, "plan": "search", "window": 1_000_000},
    "text_call": {"workflows": "any run: a call left as text", "args": {}, "plan": "text_call"},
    "cut_reply": {"workflows": "any run whose reply hits its cap", "args": {}, "plan": "cut"},
    "too_long": {"workflows": "any run that outgrows the window", "args": {}, "plan": "grow"},
}


def call(name: str, **params) -> str:
    body = "".join(f"<parameter={k}>\n{v if isinstance(v, str) else json.dumps(v)}\n</parameter>\n" for k, v in params.items())
    return f"<tool_call>\n<function={name}>\n{body}</function>\n</tool_call>"


# PLANS[name][n]: what the "model" says after n of its own turns in this conversation. The last one repeats.
PLANS = {
    "short": ["All checks done."],
    "tools": ["Reading.\n\n" + call("Read", file_path="/work/repo/notes.txt"),
              call("Bash", command="echo one") + "\n" + call("Bash", command="echo two"), "Both notes say hello."],
    "json": [call("WebFetch", url="https://example.com/", prompt="What does it say?"), '{"summary": "a synthetic page", "n": 1}'],
    "web": [call("ToolSearch", query="select:WebFetch,WebSearch", max_results=5),
            call("WebFetch", url="https://example.com/", prompt="What does it say?"), call("WebSearch", query="synthetic"), "Read the page."],
    "agent": [call("Agent", description="look", prompt="PLAN:sub: look at the notes", subagent_type="orion-repo-agent"), "The helper is done."],
    "sub": ["The notes say hello."],
    "picture": [call("Read", file_path="/work/repo/dot.png"), "The picture could not be seen."],
    "search": [call("ToolSearch", query=f"select:EVERY_TOOL_{half}", max_results=200) for half in (0, 1)] + ["Tools are loaded."],
    "text_call": [call("NoSuchTool", x="1"), "Done without it."],
    "cut": ["CUT", "the second half of the answer."],
    "grow": [call("Read", file_path=f"/work/repo/big{i}.txt") for i in range(8)] + ["Everything is read."],
    "after": ["Everything is read, after a summary."],
}


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


# ------------------------------------------------------------------ Lapilli's own server, with a scripted engine


def serve_lapilli(port: int, context: int, out: Path) -> None:
    sys.path[:0] = ["/lapilli", "/pip"]
    from serve.engine.mock import MockEngine
    from serve.frontend import ChatTemplate
    from serve.handler import serve
    from serve.prompt import PromptText
    from serve.service import Service
    from serve.util.text import IM_END, ByteTokenizer

    tok = ByteTokenizer()

    class Scripted(MockEngine):
        def _run(self, ids, max_new, sampling, cancel, embeddings=None):
            ids = ids.ids() if isinstance(ids, PromptText) else ids
            prompt = tok.decode(list(ids))
            thinking = prompt.rstrip().endswith("<think>")
            turns = prompt.split("<|im_start|>")
            last_user = next((t for t in reversed(turns) if t.startswith("user")), "")
            plan = re.search(r"PLAN:(\w+)", "".join(t for t in turns if t.startswith("user")))
            if "Your task is to create a detailed summary of" in last_user:
                text, name = "<analysis>short</analysis>\n<summary>PLAN:after: the notes were read.</summary>", "compaction"
            elif not sampling.get("_grammar") or plan is None:
                text, name = "A short synthetic answer.", "helper"      # WebFetch's reader, titles and the like
            else:
                name = plan.group(1)
                said = sum(t.startswith("assistant") for t in turns) - 1
                text = PLANS[name][min(said, len(PLANS[name]) - 1)]
            listed = re.search(r"deferred tools are now available.*?:\n((?:[\w-]+\n)+)", prompt, re.S)
            names = listed[1].split() if listed else ["WebFetch"]
            for half in (0, 1):                 # one search answers with at most about 60 tools
                text = text.replace(f"EVERY_TOOL_{half}", ",".join(names[half::2]))
            n = len(list(out.glob("grammar-*.json")))
            if sampling.get("_grammar"):
                (out / f"grammar-{n:03d}.json").write_text(json.dumps(sampling["_grammar"]))
            with (out / "engine.jsonl").open("a") as f:
                f.write(json.dumps({"plan": name, "prompt_tokens": len(ids), "max_new": max_new, "thinking": thinking,
                                    "prompt_tail": prompt[-400:],
                                    "sampling": {k: v for k, v in sampling.items() if isinstance(v, (int, float, str))}}) + "\n")
            (out / f"prompt-{name}.txt").write_text(prompt)
            text = ("a thought\n</think>\n\n" if thinking else "") + text
            if name == "cut" and "Output token limit hit" not in last_user:
                text = text.replace("CUT", "The first half of the answer goes on. " * 4000)[: max_new + 100]
            for t in (tok.encode(text) + tok.encode(IM_END, parse_special=True))[:max_new]:
                if cancel.is_set():
                    return
                yield t

    engine = Scripted(tok, "unused", max_context=context)
    service = Service(engine, tok, ChatTemplate.from_file(Path("/lapilli/serve/chat_template.jinja")), grammar=True)
    serve(service, port=port)
    print("lapilli stub up", flush=True)
    threading.Event().wait()


# ------------------------------------------------------------------ our gateway's own door, with a faked pool lease


def serve_gateway(port: int, lapilli: int, out: Path) -> None:
    sys.path[:0] = [str(REPO / "services/orion-llm-gateway"), str(REPO)]
    sys.path.append("/pip")
    os.environ.update(GPU_POOL_CONFIG_PATH=str(REPO / "config/gpu_pool.yaml"), ORION_BUS_ENABLED="false",
                      LLM_PROFILES_CONFIG_PATH=str(REPO / "config/llm_profiles.yaml"), LLM_GATEWAY_GRAMMAR_ENABLED="false")
    import uvicorn
    from fastapi import FastAPI, Request
    from fastapi.responses import JSONResponse

    from app import anthropic_passthrough, pool_placement
    from app.settings import settings
    from orion.gpu_pool.client import Lease
    from orion.gpu_pool.discovery import profile_model_file
    from orion.schemas.gpu_pool import GpuLeaseGrantV1

    settings.llm_gateway_anthropic_passthrough_enabled = True
    model_file = profile_model_file(pool_placement.model_profiles()[PROFILE])

    @contextlib.asynccontextmanager
    async def fake_lease(_bus, **kw):
        grant = GpuLeaseGrantV1(lease_id="eval", generation=1, role="agent-deep", cards=["hecate-gpu0", "hecate-gpu1"],
                                url=f"http://127.0.0.1:{lapilli}", profile_name=PROFILE, model_file=model_file,
                                ctx_per_slot=WINDOW, served_by="hecate-lapilli", backend="lapilli")
        yield Lease(grant.lease_id, grant)

    pool_placement.gpu_lease = fake_lease
    pool_placement._bus = object()

    app = FastAPI()
    n = {"i": 0}

    @app.middleware("http")
    async def record(request: Request, call_next):
        body, i = await request.body(), n["i"]
        if request.method == "POST":
            n["i"] += 1
            (out / f"request-{i:03d}.json").write_bytes(body)
        response = await call_next(request)
        text = b""
        if request.method == "POST" and response.status_code >= 400:
            text = b"".join([c async for c in response.body_iterator])
            response = JSONResponse(json.loads(text or b"null"), status_code=response.status_code)
        with (out / "gateway.jsonl").open("a") as f:
            f.write(json.dumps({"i": i, "method": request.method, "path": request.url.path, "query": request.url.query,
                                "status": response.status_code, "beta": request.headers.get("anthropic-beta"),
                                "lease": "x-orion-gpu-lease" in request.headers, "error": text.decode()[:600]}) + "\n")
        return response

    app.include_router(anthropic_passthrough.register_anthropic_passthrough_routes())

    @app.get("/health")
    async def health() -> dict:
        return {"ok": True}

    uvicorn.run(app, host="127.0.0.1", port=port, log_level="warning")


# ------------------------------------------------------------------ the runs


def wait_up(port: int, what: str, proc: subprocess.Popen) -> None:
    for _ in range(300):
        with contextlib.suppress(OSError), urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2):
            return
        if proc.poll() is not None:
            break
        time.sleep(0.2)
    raise SystemExit(f"{what} did not start")


def prepare_workspace() -> None:
    import base64

    repo = Path("/work/repo")
    repo.mkdir(parents=True, exist_ok=True)
    (repo / "notes.txt").write_text("hello from a synthetic note\n")
    (repo / "dot.png").write_bytes(base64.b64decode(PNG))
    for i in range(8):
        (repo / f"big{i}.txt").write_text("".join(f"line {i} {n} of a made-up file\n" for n in range(700)))
    for cmd in (["init", "-q"], ["-c", "user.email=a@b.invalid", "-c", "user.name=eval", "commit", "-q", "--allow-empty", "-m", "x"]):
        subprocess.run(["git", *cmd], cwd=repo, check=False)
    os.environ.update(
        IS_SANDBOX="1", HARNESS_FCC_ENV_PATH="/work/fcc.env", HARNESS_FCC_WORKSPACE=str(repo), HARNESS_FCC_MCP_ENABLED="true",
        FIRECRAWL_API_KEY="synthetic", HARNESS_FCC_GITNEXUS_ENABLED="true", HARNESS_FCC_CONTEXT_MODE_ENABLED="true",
        HARNESS_FCC_CONTEXT_MODE_HOOKS_ENABLED="true", HARNESS_FCC_CONTEXT_MODE_DIR="/work/context-mode",
        HARNESS_FCC_INTROSPECT_ENABLED="true", HARNESS_FCC_SKIP_PERMISSIONS="true", HARNESS_FCC_DISABLE_SKILLS="true",
        HARNESS_FCC_SETTING_SOURCES="user,local", HARNESS_FCC_MAX_CONTEXT_TOKENS=str(WINDOW),
        HARNESS_FCC_MAX_OUTPUT_TOKENS="16384", HARNESS_FCC_AUTOCOMPACT_PCT_OVERRIDE="90", HARNESS_FCC_FILE_READ_MAX_TOKENS="8192",
        HARNESS_FCC_CONTEXT_PRESSURE_PCT="70", HARNESS_FCC_READING_REFETCH_LIMIT="1", HARNESS_FCC_READING_TOOL_WINDOW_FRACTION="0.5",
        ORION_BUS_URL="redis://127.0.0.1:6399/0", PYTHONPATH=str(REPO), CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC="1")
    Path("/work/fcc.env").write_text("MODEL=llamacpp/agent\nFIRECRAWL_API_KEY=synthetic\n")


def serve_bus(port: int) -> None:
    """Just enough of a Redis for the MCP servers to start: every command is OK. Nothing listens behind it."""
    import socketserver

    class Bus(socketserver.StreamRequestHandler):
        def handle(self):
            while line := self.rfile.readline():
                words = []
                for _ in range(int(line[1:])):
                    size = int(self.rfile.readline()[1:])
                    words.append(self.rfile.read(size + 2)[:-2].upper())
                self.wfile.write({b"PING": b"+PONG\r\n", b"HELLO": b"%1\r\n$5\r\nproto\r\n:3\r\n"}.get(words[0], b"+OK\r\n"))

    server = socketserver.ThreadingTCPServer(("127.0.0.1", port), Bus)
    server.daemon_threads = True
    threading.Thread(target=server.serve_forever, daemon=True).start()


def serve_pages() -> None:
    """https://example.com and the CLI's own domain check, answered here: the container has no network."""
    import http.server
    import ssl

    names = ("example.com", "api.anthropic.com", "claude.ai")
    with open("/etc/hosts", "a") as f:
        f.write("127.0.0.1 " + " ".join(names) + "\n")
    subprocess.run(["openssl", "req", "-x509", "-newkey", "rsa:2048", "-nodes", "-keyout", "/work/k.pem", "-out", "/work/c.pem", "-days", "2",
                    "-subj", "/CN=example.com", "-addext", "subjectAltName=" + ",".join(f"DNS:{n}" for n in names)],
                   check=True, stderr=subprocess.DEVNULL)

    class Page(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            check = "domain_info" in self.path
            body = b'{"can_fetch": true}' if check else b"<html><body><h1>A synthetic page</h1><p>" + b"Hello. " * 40000 + b"</p></body></html>"
            self.send_response(200)
            self.send_header("Content-Type", "application/json" if check else "text/html")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *_a):
            pass

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 443), Page)
    tls = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    tls.load_cert_chain("/work/c.pem", "/work/k.pem")
    server.socket = tls.wrap_socket(server.socket, server_side=True)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    os.environ["NODE_EXTRA_CA_CERTS"] = "/work/c.pem"


async def run_kind(name: str, kind: dict, port: int, out: Path) -> dict:
    from orion.harness.fcc_motor import run_fcc_turn
    from orion.schemas.reading import ReadingToolBindingV1

    # The turn context that attaches Orion's reading and introspect MCP servers (their bus is empty here: they only list tools).
    binding = None if kind["args"].get("reading_only") else ReadingToolBindingV1(
        invocation_context="curiosity", parent_run_id=f"eval-{name}", parent_trace_id=f"eval-{name}")
    os.environ["HARNESS_LLM_GATEWAY_URL"] = f"http://127.0.0.1:{port}"
    os.environ["HARNESS_FCC_MAX_CONTEXT_TOKENS"] = str(kind.get("window", WINDOW))   # bigger where one token is one byte
    frames, final = [], None
    async for frame in run_fcc_turn(
        prompt=f"PLAN:{kind['plan']}: do the synthetic task.", correlation_id=f"eval-{name}",
        fcc_model_label=kind.get("model", "llamacpp/agent"), workspace="/work/repo", fcc_server_url=f"http://127.0.0.1:{port}",
        auth_token="synthetic", claude_bin="claude", timeout_sec=240, gpu_lease=dict(LEASE), reading_binding=binding, **kind["args"],
    ):
        frames.append(frame)
        if frame.get("type") in ("final", "error"):
            final = frame
    (out / "frames.json").write_text(json.dumps(frames, indent=1, default=str))
    final = final or {}
    meta = final.get("metadata") or {}
    raws = [(f.get("step") or {}).get("raw") or {} for f in frames]
    result = next((r for r in reversed(raws) if r.get("type") == "result"), {})
    requests = [json.loads(x) for x in (out / "gateway.jsonl").read_text().splitlines()] if (out / "gateway.jsonl").exists() else []
    return {
        "kind": name, "end": final.get("type"), "error_code": final.get("error_code"),
        "text": str(final.get("llm_response") or final.get("error"))[:300],
        "requests": [r["status"] for r in requests if r["method"] == "POST"],
        "refused": [r for r in requests if r["status"] >= 400],
        "tool_errors": [str(b.get("content"))[:200] for r in raws if isinstance(r.get("message"), dict)
                        for b in (r["message"].get("content") or []) if isinstance(b, dict) and b.get("type") == "tool_result" and b.get("is_error")],
        "result": {k: result.get(k) for k in ("subtype", "is_error", "stop_reason", "num_turns", "usage", "modelUsage")},
        "compactions": [r.get("compact_metadata") for r in raws if r.get("subtype") == "compact_boundary"],
        "served_model": meta.get("fcc_served_model"),
        "resumes": sorted(k for k in meta if "resume" in k),
        "mcp": [m for r in raws if r.get("subtype") == "init" for m in r.get("mcp_servers") or []],
    }


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--serve", choices=("lapilli", "gateway"))
    p.add_argument("--port", type=int)
    p.add_argument("--lapilli-port", type=int)
    p.add_argument("--context", type=int, default=8_000_000, help="in bytes: the stub's tokenizer has one token per byte")
    p.add_argument("--too-long-context", type=int, default=200_000, help="too_long: smaller than Claude Code is told")
    p.add_argument("--kinds", default=",".join(KINDS))
    p.add_argument("--out", type=Path, default=Path("/out"))
    a = p.parse_args()
    if a.serve == "lapilli":
        return serve_lapilli(a.port, a.context, a.out)
    if a.serve == "gateway":
        return serve_gateway(a.port, a.lapilli_port, a.out)
    logging.basicConfig(level=logging.WARNING)
    prepare_workspace()
    serve_pages()
    serve_bus(6399)
    sys.path.insert(0, str(REPO))
    results = []
    for name in a.kinds.split(","):
        kind, out = KINDS[name], a.out / name
        out.mkdir(parents=True, exist_ok=True)
        for old in out.iterdir():
            old.unlink()
        lap, gw = free_port(), free_port()
        me = [sys.executable, __file__, "--out", str(out)]
        context = a.too_long_context if name == "too_long" else a.context
        log = (out / "servers.log").open("w")
        procs = [subprocess.Popen([*me, "--serve", "lapilli", "--port", str(lap), "--context", str(context)], stdout=log, stderr=log)]
        procs.append(subprocess.Popen([*me, "--serve", "gateway", "--port", str(gw), "--lapilli-port", str(lap)], stdout=log, stderr=log))
        try:
            wait_up(lap, "lapilli", procs[0])
            wait_up(gw, "gateway", procs[1])
            row = asyncio.run(run_kind(name, kind, gw, out))
        finally:
            for proc in procs:
                proc.kill()
        results.append(row)
        print(f"{name:12} end={row['end']} requests={row['requests']} text={row['text'][:90]!r}", flush=True)
        (a.out / "results.json").write_text(json.dumps(results, indent=1))


if __name__ == "__main__":
    main()
