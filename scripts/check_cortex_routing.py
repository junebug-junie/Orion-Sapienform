#!/usr/bin/env python3
"""Cortex routing gate: code that asks a model to generate text goes through cortex, or says why not.

Why (2026-12-01): cortex-orch and cortex-exec are the rail that puts a model call on Orion's bus as a
traced verb (verb request/result, cortex result, grammar and reasoning events, rpc_health hops). Over
time many services started calling orion-llm-gateway or a model server directly. Some of those were
decisions (unified chat through the harness governor and FCC). Most were never reviewed, and nobody
could say who still used cortex. This check makes the answer a file you can read and a CI failure
when a new direct call appears without a reviewed reason.

What counts as a direct model call (a "bypass"). One file can hold more than one kind:

  bus_gateway  the file builds an orion-llm-gateway bus request itself: an envelope kind
               "llm.chat.request" or "chat.request.v1", or an f-string reply channel that starts
               "orion:exec:result:LLMGatewayService".
  http_model   the file names a model inference path (/chat/completions, /v1/completions,
               /v1/messages, Kev's /v1/systemone; llama.cpp /completion or /infill as a bare path or a URL
               tail) or builds an OpenAI/Anthropic client.
  claude       the file starts a process (subprocess, any alias, or asyncio create_subprocess_*) and
               holds an argv whose command word is claude ("claude", a claude_bin name, "claude -p ...",
               or a call like build_claude_argv(...)), or imports the anthropic SDK.

Only Python string constants and names are read (AST). Docstrings and comments never count. Not seen:
a path or kind assembled from pieces; a new file that reuses a listed client module (only the file that
builds the request is listed); non-Python code (AI Town); top-level scripts/ (scripts/check_leased_lane_callers.py
covers them). The gateway's llm_call_usage.holder column names the calling service for bus calls
(source.name). On the HTTP doors, a client that sends X-Orion-Caller: <name> is recorded as
"<door>/<name>" (http:openai/ai-town). A call with no valid header keeps the door label (http:openai,
http:anthropic), so a client that omits the header is still one row per door. Decision #4260
(2026-12-07): a header, not one API key per caller. Operator evals still override with
X-Orion-Operator-Holder on operator work classes only. This is a review gate, not a runtime fence.
A file in scope that does not parse fails the gate.

What counts as using cortex (reported by --report only; the gate never needs it): the file names
orion:cortex:request, orion:cortex:exec:request*, orion:cortex:gateway:request or orion:verb:request,
the envelope kind cortex.orch.request, or a cortex contract class (CortexClientRequest,
CortexExecRequestPayload, CortexChatRequest, VerbRequestV1), or imports a cortex client module.

The registry is config/integration/cortex_routing.yaml:

  zones     path prefixes that ARE the model rail or serve it (cortex-exec, the gateway, the model
            servers, the bus transport). Not scanned. Each has a reason.
  bypass    one entry per file that calls a model directly: its rails, a status and a reason.
            status: decided    a reviewed choice to stay off cortex (reason says why, ref says where it
                               was decided, decided_by says who, decided_on says when);
            status: unreviewed found by the 2026-12-01 audit, nobody has decided. Migrate it to
                               cortex, or have Juniper mark it decided.

Rules (each one fails the gate):

  1. a scanned file with a direct model call has no bypass entry;
  2. an entry's rails do not match what the file does now (a new rail is a new decision: an existing
     entry that gains a rail must be "decided", and is printed for the reviewer);
  3. an entry is stale: the file is gone, or it no longer calls a model directly (delete the entry:
     that is the ratchet moving the right way);
  4. an entry is missing a status or a reason, or names a path inside a zone; a zone that is NEW since
     the merge base (a new or wider prefix) has no ref, written as {reason, ref, decided_by, decided_on}: a zone takes every
     model call under it out of this gate, so it is a decision too, and is printed for review; a "decided" entry has no
     ref: "#N" (the issue or PR where the decision was made) or a repo path that exists and names the entry's
     file as a whole path (a zone's ref names its prefix), so a generic page such as README.md does not
     pass, and the registry or the audit (which list every entry) do not count; or it has no decided_by
     (who decided) or no decided_on (YYYY-MM-DD, not in the future). A new zone needs the same three;
  5. an entry is NEW since the merge base with origin/main and its status is not "decided". New code
     cannot be "unreviewed": route it through cortex, or write the decision. New decided entries, and
     entries that turned "decided", are printed so a reviewer reads each one. A decided entry cannot go
     back to "unreviewed". Renaming a listed file makes a new entry, so it must be "decided".

Run from the repo root:

    python3 scripts/check_cortex_routing.py                 # gate
    python3 scripts/check_cortex_routing.py --require-base  # CI: no merge base is a failure
    python3 scripts/check_cortex_routing.py --report        # the audit, as Markdown
    python3 scripts/check_cortex_routing.py --json
"""
from __future__ import annotations

import argparse
import ast
import json
import os
import re
import subprocess
import sys
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path, PurePosixPath
from typing import Any, Iterable, Mapping, Optional

import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
REGISTRY = "config/integration/cortex_routing.yaml"
RAILS = ("bus_gateway", "http_model", "claude")
STATUSES = ("decided", "unreviewed")
FIX = (
    "Fix: send the call through cortex (a CortexClientRequest on orion:cortex:request, or a "
    "CortexExecRequestPayload on orion:cortex:exec:request*), or add a 'decided' entry with a reason and a ref to "
    + REGISTRY
    + "."
)

# Scanned: runtime code. Tests and evals are out (evals have scripts/check_leased_lane_callers.py).
_EXCLUDED_DIRS = frozenset({
    "tests", "evals", "docs", "graphify-out", "venv", ".venv", "node_modules", "__pycache__",
    "site-packages", "bench", "experiments",
})

# --- detectors -------------------------------------------------------------------------------

# llm.chat.request is what the gateway serves (orion-llm-gateway app/main.py handle_chat); chat.request.v1 is
# refused there but is still an attempt to call it (the kind graph-compression sent before issue #4139). The gateway also accepts
# legacy.message, but that is the bus's generic kind (a dozen listeners compare against it), so it is not a
# marker; such a call is still seen by its f-string reply channel.
GATEWAY_KINDS = frozenset({"llm.chat.request", "chat.request.v1"})
GATEWAY_REPLY_PREFIX = "orion:exec:result:LLMGatewayService"
# /v1/systemone is Kev's decision-model path (services/orion-kev; TypeSafe System One wire shape). Added
# 2026-12-09 with the turn-end review client (PR #4781 spec), the first Kev caller that sends chat text.
MODEL_PATH_RE = re.compile(
    r"/chat/completions(?![\w-])|/v1/completions(?![\w-])|/v1/messages(?![\w/-])|/v1/systemone(?![\w/-])"
)
# llama.cpp's native endpoints have generic names, so they count only as the bare path or the tail of a URL
# (f"{base}/completion" yields the constant "/completion"); "/goals/completion" is not a model call.
_LLAMA_NATIVE = ("/completion", "/infill")


def _is_model_path(s: str) -> bool:
    if any(ch.isspace() for ch in s):
        return False  # prose that mentions a path (a Field description, an error message) is not a call
    if MODEL_PATH_RE.search(s):
        return True
    return any(s == p or ("://" in s and s.endswith(p)) for p in _LLAMA_NATIVE)
MODEL_CLIENT_NAMES = frozenset({"OpenAI", "AsyncOpenAI", "Anthropic", "AsyncAnthropic"})
SUBPROCESS_FUNCS = frozenset({"Popen", "run", "check_output", "check_call", "call"})
ASYNC_SPAWN_FUNCS = frozenset({"create_subprocess_exec", "create_subprocess_shell"})
# The command word: "claude", "/usr/bin/claude", or "claude -p ..." (a shell string).
CLAUDE_CMD_RE = re.compile(r"^(?:\S*/)?claude(?:\s|$)")

CORTEX_CHANNELS = ("orion:cortex:request", "orion:cortex:exec:request", "orion:cortex:gateway:request",
                   "orion:verb:request", "orion:cortex:exec:stance_prepare")
CORTEX_KINDS = frozenset({"cortex.orch.request"})
CORTEX_CLASSES = frozenset({"CortexClientRequest", "CortexExecRequestPayload", "CortexChatRequest",
                            "VerbRequestV1"})
CORTEX_CLIENT_MODULE_RE = re.compile(r"(?:^|\.)cortex_client$")


def _docstring_ids(nodes: list[ast.AST]) -> set[int]:
    ids: set[int] = set()
    for node in nodes:
        body = getattr(node, "body", None)
        if isinstance(body, list):
            for stmt in body:
                if isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Constant) and isinstance(stmt.value.value, str):
                    ids.add(id(stmt.value))
    return ids


def _strings(nodes: list[ast.AST]) -> Iterable[tuple[str, int, bool]]:
    """(text, line, is_fstring_head) for every non-docstring string constant."""
    skip = _docstring_ids(nodes)
    fstring_parts: set[int] = set()
    for node in nodes:
        if isinstance(node, ast.JoinedStr):
            head = ""
            for part in node.values:
                if isinstance(part, ast.Constant) and isinstance(part.value, str):
                    fstring_parts.add(id(part))
                    head += part.value
                else:
                    break
            yield head, node.lineno, True
            for part in node.values:
                if isinstance(part, ast.Constant) and isinstance(part.value, str):
                    yield part.value, node.lineno, False
    for node in nodes:
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            if id(node) in skip or id(node) in fstring_parts:
                continue
            yield node.value, node.lineno, False


def _call_name(func: ast.AST) -> str:
    if isinstance(func, ast.Name):
        return func.id
    if isinstance(func, ast.Attribute):
        return func.attr
    return ""


@dataclass
class FileScan:
    path: str
    rails: dict[str, list[str]] = field(default_factory=dict)   # rail -> evidence ("L12 'llm.chat.request'")
    cortex: list[str] = field(default_factory=list)              # evidence of cortex use
    parse_error: bool = False                                    # the gate could not read this file

    def add(self, rail: str, evidence: str) -> None:
        bucket = self.rails.setdefault(rail, [])
        if evidence not in bucket and len(bucket) < 3:
            bucket.append(evidence)


# A file with none of these substrings cannot match any detector; skip parsing it (most files).
_PREFILTER_RE = re.compile(
    r"chat\.request|LLMGatewayService|completion|/v1/messages|/infill|systemone|OpenAI|Anthropic|anthropic|claude"
    r"|cortex|Cortex|VerbRequestV1|orion:verb:request"
)


def scan_source(path: str, text: str) -> FileScan:
    scan = FileScan(path=path)
    if not _PREFILTER_RE.search(text):
        return scan
    try:
        tree = ast.parse(text)
    except SyntaxError:
        scan.parse_error = True
        return scan
    nodes = list(ast.walk(tree))
    for s, line, is_head in _strings(nodes):
        if s in GATEWAY_KINDS:
            scan.add("bus_gateway", f"L{line} kind {s!r}")
        elif is_head and s.startswith(GATEWAY_REPLY_PREFIX):
            # Only an f-string with a per-call tail (the correlation id) is a call site; a bare channel
            # name in a catalog or a settings default is not.
            scan.add("bus_gateway", f"L{line} reply {s!r}")
        if _is_model_path(s):
            scan.add("http_model", f"L{line} path {s!r}"[:120])
        if s in CORTEX_KINDS or any(s.startswith(c) for c in CORTEX_CHANNELS):
            if len(scan.cortex) < 3:
                scan.cortex.append(f"L{line} {s!r}")
    # Names that start a process: subprocess.* (any alias), names imported from subprocess, and
    # asyncio's create_subprocess_* (as an attribute or imported).
    sp_modules = {"subprocess"}
    spawn_names = set(ASYNC_SPAWN_FUNCS)
    for node in nodes:
        if isinstance(node, ast.Import):
            for a in node.names:
                if a.name == "subprocess":
                    sp_modules.add(a.asname or a.name)
        elif isinstance(node, ast.ImportFrom) and node.module in ("subprocess", "asyncio"):
            for a in node.names:
                if a.name in SUBPROCESS_FUNCS or a.name in ASYNC_SPAWN_FUNCS:
                    spawn_names.add(a.asname or a.name)
    spawns = False
    claude_cmd: Optional[int] = None
    for node in nodes:
        if isinstance(node, ast.Call):
            name = _call_name(node.func)
            if name in MODEL_CLIENT_NAMES:
                scan.add("http_model", f"L{node.lineno} {name}(...)")
            func = node.func
            # An argv built by a claude helper: m.build_claude_argv(...) (orion/harness/fcc_warm_pool.py).
            if re.search(r"claude\w*_(?:argv|cmd|command)$", name.lower()):
                claude_cmd = node.lineno
            if (isinstance(func, ast.Name) and func.id in spawn_names) or (
                isinstance(func, ast.Attribute) and (
                    func.attr in ASYNC_SPAWN_FUNCS
                    or (func.attr in SUBPROCESS_FUNCS and isinstance(func.value, ast.Name)
                        and func.value.id in sp_modules)
                )
            ):
                spawns = True
                first = node.args[0] if node.args else None
                if isinstance(first, ast.Constant) and isinstance(first.value, str) and CLAUDE_CMD_RE.match(first.value):
                    claude_cmd = node.lineno
        elif isinstance(node, (ast.List, ast.Tuple)) and node.elts:
            # An argv whose command word is claude: ["claude", "-p"], [self.claude_bin, ...], [claude_path, ...]
            head = node.elts[0]
            if isinstance(head, ast.Constant) and isinstance(head.value, str) and CLAUDE_CMD_RE.match(head.value):
                claude_cmd = node.lineno
            elif isinstance(head, (ast.Name, ast.Attribute)):
                ident = head.id if isinstance(head, ast.Name) else head.attr
                if "claude" in ident.lower():
                    claude_cmd = node.lineno
        elif isinstance(node, (ast.Import, ast.ImportFrom)):
            mods = [a.name for a in node.names] if isinstance(node, ast.Import) else [node.module or ""]
            for m in mods:
                if m == "anthropic" or m.startswith("anthropic."):
                    scan.add("claude", f"L{node.lineno} import {m}")
                if m == "claude_agent_sdk" or m.startswith("claude_agent_sdk."):
                    scan.add("claude", f"L{node.lineno} import {m}")
                if CORTEX_CLIENT_MODULE_RE.search(m) and len(scan.cortex) < 3:
                    scan.cortex.append(f"L{node.lineno} import {m}")
            if isinstance(node, ast.ImportFrom):
                for a in node.names:
                    if a.name in CORTEX_CLASSES and len(scan.cortex) < 3:
                        scan.cortex.append(f"L{node.lineno} import {a.name}")
                    if CORTEX_CLIENT_MODULE_RE.search(a.name) and len(scan.cortex) < 3:
                        scan.cortex.append(f"L{node.lineno} import {a.name}")
    if spawns and claude_cmd is not None:
        scan.add("claude", f"L{claude_cmd} starts a process whose command is claude")
    return scan


# --- repo walk -------------------------------------------------------------------------------

def _in_scope(rel: PurePosixPath) -> bool:
    if rel.suffix != ".py" or rel.name.startswith("test_") or rel.name == "conftest.py":
        return False
    if any(p in _EXCLUDED_DIRS or p.startswith(".") for p in rel.parts[:-1]):
        return False
    parts = rel.parts
    if parts[0] == "orion":
        return True
    if parts[0] == "services" and len(parts) >= 3:
        return True
    return False


def iter_scope(root: Path) -> Iterable[str]:
    for base in ("orion", "services"):
        top = root / base
        if not top.is_dir():
            continue
        for dirpath, dirnames, filenames in os.walk(top):
            dirnames[:] = [d for d in dirnames if d not in _EXCLUDED_DIRS and not d.startswith(".")]
            for fn in filenames:
                rel = PurePosixPath(Path(dirpath, fn).relative_to(root).as_posix())
                if _in_scope(rel):
                    yield rel.as_posix()


def zone_for(path: str, zones: Mapping[str, Any]) -> Optional[str]:
    for prefix in zones:
        if path == prefix or path.startswith(prefix.rstrip("/") + "/"):
            return prefix
    return None


def scan_repo(root: Path, zones: Mapping[str, Any]) -> dict[str, FileScan]:
    out: dict[str, FileScan] = {}
    for rel in sorted(iter_scope(root)):
        try:
            text = (root / rel).read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        scan = scan_source(rel, text)
        if scan.rails or scan.cortex or scan.parse_error:
            out[rel] = scan
    return out


# --- registry + base -------------------------------------------------------------------------

def load_registry_text(text: str) -> dict[str, Any]:
    data = yaml.safe_load(text) or {}
    data.setdefault("zones", {})
    data.setdefault("bypass", {})
    return data


def _git(root: Path, *args: str) -> Optional[str]:
    try:
        return subprocess.run(["git", "-C", str(root), *args], check=True, capture_output=True,
                              text=True).stdout
    except (OSError, subprocess.CalledProcessError):
        return None


SEEDING = "seeding"


def load_base_registry(root: Path, base_ref: str) -> tuple[Optional[Any], str]:
    """(registry at the merge base, note). None: no merge base. SEEDING: the file is new in this branch."""
    merge_base = (_git(root, "merge-base", "HEAD", base_ref) or "").strip()
    if not merge_base:
        return None, f"no merge base with {base_ref}"
    if _git(root, "cat-file", "-e", f"{merge_base}:{REGISTRY}") is None:
        if _git(root, "cat-file", "-e", f"{merge_base}^{{commit}}") is None:
            return None, f"cannot read merge base {merge_base[:10]}"
        # The branch that creates the registry: every entry is new by definition, so rule 5 has
        # nothing to compare against. Every later branch has a base registry.
        return SEEDING, f"{REGISTRY} is new on this branch (seeding); new-entry rule skipped"
    text = _git(root, "show", f"{merge_base}:{REGISTRY}")
    if text is None:
        return None, f"cannot read {REGISTRY} at merge base {merge_base[:10]}"
    return load_registry_text(text), f"merge base {merge_base[:10]}"


# --- the gate --------------------------------------------------------------------------------

@dataclass
class Result:
    failures: list[str] = field(default_factory=list)
    new_decided: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)


_ISSUE_REF_RE = re.compile(r"^#\d+$")
_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")


def zone_reason(value: Any) -> str:
    """A zone is "prefix: reason" or "prefix: {reason, ref, decided_by, decided_on}" (a new zone needs the mapping)."""
    if isinstance(value, Mapping):
        value = value.get("reason")
    return str(value or "").strip()


# Files that name every entry, so they would "record" any decision: the registry and the audit that seeded it.
AUDIT = "docs/reports/2026-12-01-cortex-routing-audit.md"
_LISTING_FILES = frozenset({REGISTRY, AUDIT})


def ref_problem(ref: Any, root: Path, subject: str) -> Optional[str]:
    """None when a ref points at where a decision was made: "#N", or a repo file (not the registry, the audit,
    or the subject itself) whose text names ``subject`` (the entry's file, or a zone's prefix) as a whole path.
    Naming the subject keeps a generic page from passing. A "#N" is checked by shape only: the gate runs offline."""
    ref = str(ref or "").strip()
    if not ref:
        return "a decided entry needs a ref: '#N' (issue or PR) or a repo path that records the decision"
    if _ISSUE_REF_RE.match(ref):
        return None
    rel = ref.split("#", 1)[0]
    base = root.resolve()
    target = (base / rel).resolve()
    if not target.is_relative_to(base) or not target.is_file():
        return f"ref {ref!r} is neither '#N' nor a file that exists in the repo"
    rel_posix = target.relative_to(base).as_posix()
    if rel_posix in _LISTING_FILES or rel_posix == subject:
        return f"ref {ref!r} lists every entry (or is the file itself), so it records no decision"
    # A whole-path mention: "services/orion-hu" must not match inside "services/orion-hub/...".
    pattern = r"(?<![\w./-])" + re.escape(subject.rstrip("/")) + r"(?![\w.-])"
    if not re.search(pattern, target.read_text(encoding="utf-8", errors="replace")):
        return f"ref {ref!r} does not name {subject}, so it does not record this decision"
    return None


def decided_problems(entry: Mapping[str, Any], today: Optional[date] = None) -> list[str]:
    """Who decided and when, for a decided entry."""
    out = []
    if not str(entry.get("decided_by") or "").strip():
        out.append("a decided entry needs decided_by (who decided)")
    raw = str(entry.get("decided_on") or "").strip()
    try:
        when = date.fromisoformat(raw) if _DATE_RE.match(raw) else None
    except ValueError:
        when = None
    if when is None:
        out.append(f"decided_on must be a date YYYY-MM-DD, got {raw!r}")
    elif when > (today or date.today()):
        out.append(f"decided_on {raw} is in the future")
    return out


def _who_when(entry: Mapping[str, Any]) -> str:
    return f"by {entry.get('decided_by')} on {entry.get('decided_on')}"


def evaluate(registry: Mapping[str, Any], scans: Mapping[str, FileScan], *,
             base_registry: Any, root: Path) -> Result:
    res = Result()
    zones = registry.get("zones") or {}
    bypass = registry.get("bypass") or {}

    for prefix, value in zones.items():
        if not zone_reason(value):
            res.failures.append(f"zone {prefix}: no reason")
        if not (root / prefix).exists():
            res.failures.append(f"zone {prefix}: path does not exist (stale zone)")

    for path, scan in sorted(scans.items()):
        if scan.parse_error and zone_for(path, zones) is None:
            res.failures.append(f"{path}: cannot be parsed, so the gate cannot see its model calls. Fix the syntax error.")

    detected = {p: s for p, s in scans.items() if s.rails and zone_for(p, zones) is None}

    for path, scan in sorted(detected.items()):
        entry = bypass.get(path)
        found = sorted(scan.rails)
        evidence = "; ".join(e for r in found for e in scan.rails[r][:1])
        if entry is None:
            res.failures.append(f"{path}: calls a model directly ({', '.join(found)}: {evidence}) and has no "
                                f"bypass entry. {FIX}")
            continue
        declared = sorted(entry.get("rails") or [])
        if declared != found:
            res.failures.append(f"{path}: entry says rails {declared}, the file does {found} ({evidence}). "
                                f"Update the entry; a new rail is a new decision.")

    for path, entry in sorted(bypass.items()):
        entry = entry or {}
        if zone_for(path, zones) is not None:
            res.failures.append(f"{path}: entry is inside zone {zone_for(path, zones)}; delete the entry")
            continue
        status = entry.get("status")
        if status not in STATUSES:
            res.failures.append(f"{path}: status must be one of {list(STATUSES)}, got {status!r}")
        if not str(entry.get("reason") or "").strip():
            res.failures.append(f"{path}: no reason")
        if status == "decided":
            problem = ref_problem(entry.get("ref"), root, path)
            if problem:
                res.failures.append(f"{path}: {problem}")
            for problem in decided_problems(entry):
                res.failures.append(f"{path}: {problem}")
        bad = [r for r in entry.get("rails") or [] if r not in RAILS]
        if bad or not entry.get("rails"):
            res.failures.append(f"{path}: rails must be a non-empty subset of {list(RAILS)}, got {entry.get('rails')!r}")
        if path not in detected:
            why = "file is gone" if not (root / path).exists() else "file no longer calls a model directly"
            res.failures.append(f"{path}: stale entry ({why}). Delete it from {REGISTRY}.")

    if isinstance(base_registry, Mapping):
        # A zone takes every model call under its prefix out of the gate, so a new (or widened: a new
        # prefix) zone is a decision like a new bypass entry: it needs a ref and is printed for review.
        base_zones = base_registry.get("zones") or {}
        for prefix, value in sorted(zones.items()):
            if prefix in base_zones:
                continue
            mapping = value if isinstance(value, Mapping) else {}
            problems = [p for p in [ref_problem(mapping.get("ref"), root, prefix)] if p]
            problems += decided_problems(mapping)
            if problems:
                res.failures.append(f"zone {prefix}: NEW zone. It removes every model call under {prefix}/ from "
                                    f"this gate, so it is a decision: write it as {{reason, ref, decided_by, "
                                    f"decided_on}}. {'; '.join(problems)}")
            else:
                res.new_decided.append(f"zone {prefix} [new zone, ref {mapping.get('ref')}, {_who_when(mapping)}]: "
                                       f"{zone_reason(value)}")
        base_bypass = base_registry.get("bypass") or {}
        for path, entry in sorted(bypass.items()):
            entry = entry or {}
            if path in base_bypass:
                old = base_bypass[path] or {}
                added = sorted(set(entry.get("rails") or []) - set(old.get("rails") or []))
                if old.get("status") == "decided" and entry.get("status") == "unreviewed":
                    res.failures.append(f"{path}: was 'decided' at the merge base; it cannot go back to 'unreviewed'")
                elif added and entry.get("status") != "decided":
                    res.failures.append(f"{path}: adds rail(s) {added} to an existing entry. A new rail is a new "
                                        f"decision: status must be 'decided', with a reason. {FIX}")
                elif added:
                    res.new_decided.append(f"{path} [new rail {', '.join(added)}]: {entry.get('reason')}")
                elif old.get("status") != "decided" and entry.get("status") == "decided":
                    res.new_decided.append(f"{path} [now decided, ref {entry.get('ref')}, {_who_when(entry)}]: "
                                           f"{entry.get('reason')}")
                continue
            if entry.get("status") != "decided":
                res.failures.append(f"{path}: NEW bypass entry with status {entry.get('status')!r}. New code cannot "
                                    f"be 'unreviewed'. {FIX}")
            else:
                res.new_decided.append(f"{path} [{', '.join(entry.get('rails') or [])}, ref {entry.get('ref')}, "
                                       f"{_who_when(entry)}]: {entry.get('reason')}")
    return res


# --- report ----------------------------------------------------------------------------------

def _service_of(path: str) -> str:
    parts = path.split("/")
    if parts[0] == "services" and len(parts) > 1:
        return parts[1]
    return "orion/" + parts[1] if len(parts) > 2 else "orion"


# Contract and catalog code names cortex channels and classes without calling cortex.
REPORT_CORTEX_SKIP = ("orion/schemas/", "orion/core/", "orion/signals/")


def build_report(registry: Mapping[str, Any], scans: Mapping[str, FileScan]) -> dict[str, Any]:
    zones = registry.get("zones") or {}
    bypass = registry.get("bypass") or {}
    services: dict[str, dict[str, list]] = {}
    for path, scan in sorted(scans.items()):
        svc = _service_of(path)
        bucket = services.setdefault(svc, {"cortex": [], "bypass": [], "zone": []})
        z = zone_for(path, zones)
        if z is not None and scan.rails:
            bucket["zone"].append(path)
        elif scan.rails:
            entry = bypass.get(path) or {}
            bucket["bypass"].append({"path": path, "rails": sorted(scan.rails),
                                     "status": entry.get("status", "UNREGISTERED"),
                                     "reason": entry.get("reason", "")})
        if scan.cortex and not path.startswith(REPORT_CORTEX_SKIP):
            bucket["cortex"].append(path)
    return services


def render_markdown(services: Mapping[str, Any]) -> str:
    def verdict(b: Mapping[str, list]) -> str:
        if b["zone"] and not b["bypass"]:
            return "the rail itself"
        if b["cortex"] and not b["bypass"]:
            return "cortex only"
        if b["cortex"] and b["bypass"]:
            return "mixed"
        if b["bypass"]:
            return "bypass only"
        return "cortex only"

    lines = ["| Where | Verdict | Uses cortex (files) | Direct model calls (files) |", "|---|---|---|---|"]
    for svc, b in sorted(services.items()):
        if not (b["cortex"] or b["bypass"] or b["zone"]):
            continue
        lines.append(f"| {svc} | {verdict(b)} | {len(b['cortex'])} | {len(b['bypass'])} |")
    lines += ["", "Direct model calls, by file:", "",
              "| File | Rails | Status | Reason |", "|---|---|---|---|"]
    for svc, b in sorted(services.items()):
        for e in b["bypass"]:
            reason = str(e["reason"]).replace("|", "/").replace("\n", " ").strip()
            lines.append(f"| {e['path']} | {', '.join(e['rails'])} | {e['status']} | {reason} |")
    return "\n".join(lines) + "\n"


def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--root", type=Path, default=REPO_ROOT)
    ap.add_argument("--base", default="origin/main")
    ap.add_argument("--require-base", action="store_true")
    ap.add_argument("--report", action="store_true", help="print the audit as Markdown and exit 0")
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args(argv)
    root = args.root.resolve()

    reg_path = root / REGISTRY
    if not reg_path.is_file():
        print(f"check_cortex_routing: FAIL {REGISTRY} missing", file=sys.stderr)
        return 1
    registry = load_registry_text(reg_path.read_text(encoding="utf-8"))
    scans = scan_repo(root, registry["zones"])

    if args.report:
        services = build_report(registry, scans)
        if args.json:
            print(json.dumps(services, indent=2, sort_keys=True))
        else:
            print(render_markdown(services), end="")
        return 0

    base_registry, base_note = load_base_registry(root, args.base)
    res = evaluate(registry, scans, base_registry=base_registry, root=root)
    if base_registry == SEEDING:
        res.notes.append(base_note)
    elif base_registry is None:
        msg = f"cannot check new entries: {base_note}"
        (res.failures if args.require_base else res.notes).append(msg)

    if args.json:
        print(json.dumps({"failures": res.failures, "new_decided": res.new_decided, "notes": res.notes,
                          "base": base_note}, indent=2))
    else:
        for n in res.notes:
            print(f"note: {n}")
        if res.new_decided:
            print("New 'decided' bypass entries (a reviewer reads each one):")
            for d in res.new_decided:
                print(f"  - {d}")
        if res.failures:
            print(f"check_cortex_routing: FAIL ({len(res.failures)})")
            for f in res.failures:
                print(f"  - {f}")
        else:
            n = sum(1 for s in scans.values() if s.rails and zone_for(s.path, registry['zones']) is None)
            print(f"check_cortex_routing: ok ({n} direct model callers, all registered; {base_note})")
    return 1 if res.failures else 0


if __name__ == "__main__":
    sys.exit(main())
