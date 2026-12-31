#!/usr/bin/env python3
"""Gate: no non-Hub-chat code path may default or fall back onto the `chat` LLM route.

Why this exists (live evidence, 2026-09-22):

The gateway route `chat` is Juniper's reserved interactive Hub-chat lane:
circe-worker-1, `n_parallel: 1`, unthrottled. Every background classifier,
annotator, digest, or fallback that quietly hands `route="chat"` to the
gateway is queueing behind -- or in front of -- Juniper's own turn on a
single-slot worker. A prior audit found a dozen such "poachers"; 24h of
gateway logs showed direct un-leased calls on a leased backend waiting and
then dying with `capacity_wait_budget_exhausted`.

The rule: a non-Hub-chat caller goes to `quick` / `quick_background` (small
classifiers), `metacog` (needs a 16k window), or through durable admission
(`agent` + burst lanes). It never lands on `chat` by default.

This is the deterministic version of that rule (CLAUDE.md section 4). It is a
line-based regex scan, deliberately not an AST framework. Every hit must be
named in ALLOW below with a real reason; an ALLOW entry that matches nothing
is reported as stale and also fails, so the list cannot rot.

What it scans (never a `.env`):

    orion/**/*.py
    services/*/app/**/*.py
    services/*/scripts/**/*.py
    services/*/settings.py
    services/*/.env_example
    services/*/docker-compose*.yml

excluding tests/, evals/, docs/, graphify-out/, venv/, .venv/, node_modules/.

Shapes it detects (one line at a time; comment-only lines are skipped):

    route="chat" / llm_route="chat" / llm_route_override="chat"
    lane="chat"                       (only when `route` is also on the line)
    or "chat"                         (only when route|lane|profile is on the line)
    getattr(..., "chat")              (the literal "chat" as the default)
    Field("chat" / = "chat"           (LHS identifier contains route|profile)
    return "chat"                     (inside a def whose name has route|lane)
    route in ("chat", ...)            (a hard-coded route fallback order)
    "route": "chat" / "llm_route": "chat"   (dict literal, either quote style)
    .get("...route|profile...", "chat")     (a dict lookup defaulting to chat)
    KEY=chat in .env_example          (KEY contains ROUTE or PROFILE; quoted
                                       values and trailing # comments tolerated)
    ${KEY:-chat} in docker-compose    (KEY contains ROUTE or PROFILE -- a set env
                                       var beats the pydantic default, so a host
                                       missing the key still dispatched on chat)

Deliberately NOT matched: `llm_lane="chat"` / `LLM_LANE_DEFAULT` / `EXEC_LANE`.
That is the lane-class axis (chat-class vs background-class traffic), not the
gateway route id, so it says nothing about which worker a call lands on.

Allow-list keys are `<repo-relative path>:<enclosing def or env KEY>`; the
def part is `<module>` for module-level lines. `fnmatch` wildcards are
accepted (`*` crosses `/`), so `services/x/**:*` covers a whole service.

Usage:
    python3 scripts/check_chat_route_poachers.py            # gate (exit 1 on fail)
    python3 scripts/check_chat_route_poachers.py --json     # machine-readable
    python3 scripts/check_chat_route_poachers.py --root DIR # scan another tree
"""
from __future__ import annotations

import argparse
import fnmatch
import json
import pathlib
import re
import sys
from dataclasses import asdict, dataclass

REPO = pathlib.Path(__file__).resolve().parents[1]

RULE = (
    "chat is Juniper's reserved Hub lane; route this call to quick/quick_background/metacog, "
    "or through durable admission (agent + burst lanes), or add an allow-list entry with a real reason"
)

# key -> reason. Keys are "path:def-or-KEY"; fnmatch wildcards allowed.
ALLOW: dict[str, str] = {
    # ---- the legitimate Hub chat path -------------------------------------
    "services/orion-cortex-exec/app/executor.py:_default_llm_route_for_step": (
        "Hub-turn adjacent: stance_react / chat_general final-response defaults ARE the Hub "
        "chat path; changing them needs proposal mode"
    ),
    "orion/harness/finalize.py:resolve_finalize_llm_lane": (
        "owner rule: the harness finalize route is owned by the Hub turn"
    ),
    "orion/hub/durable_chat_submit.py:chat_turn_preferred_lane": (
        "Juniper's own Hub chat turn, run as a durable run (chat.orion_turn): the chat lane is "
        "hers, and the run takes it through GPU admission at interactive priority "
        "(docs/superpowers/specs/2026-11-25-durable-chat-turns-design.md)"
    ),
    "services/orion-hub/scripts/callsyne_turn.py:_answer": (
        "the last step of an Orion chat turn that Juniper put on this lane (2026-12-31, the CallSyne spec "
        "docs/superpowers/specs/2026-12-31-callsyne-threads-design.md): the lane that wrote the reply looks at it before it is "
        "posted. Two short calls at most, right after the turn. A turn on the deep lane is looked at there, and here only when that "
        "card gave no answer: the reply is written by then, and is lost if nobody looks"
    ),
    "services/orion-cortex-exec/.env_example:CURRENT_TURN_SIGNAL_PROBE_ROUTE": (
        "Hub-turn step, approved by Juniper 2026-09-28 (PR #2380): the same-turn read runs "
        "serially inside Juniper's own turn before stance; quick/metacog 8B failed "
        "evals/run_current_turn_disclosure_live_eval.py (4-5/9 work commands read as news, "
        "direct-answer accuracy ~0.4) while chat 35B passed; a busy lane times out after 3 s "
        "and fails closed (no ask)"
    ),
    # ---- lane-class axis (chat vs background), not the gateway route --------
    "services/orion-cortex-orch/app/conversation_front.py:handle_chat_turn": (
        "payload.lane is the lane-class axis for recall injection inside the Hub chat turn, "
        "not a gateway route"
    ),
    "services/orion-cortex-exec/app/main.py:<module>": (
        "EXEC_LANE picks which listener this exec process runs (chat vs background); "
        "lane-class axis, not a gateway route"
    ),
    # ---- long-context callers: only fixable through durable admission --------
    "orion/curiosity/supervisor.py:<module>": (
        "long-context batch (6000 tokens, 180 s); needs durable admission (follow-up)"
    ),
    # ---- multimodal: only the chat worker serves vision --------------------
    "services/orion-juniper-affective-state/**:*": (
        "AFFECT_VISION_LLM_ROUTE=chat: multimodal worker requirement (vision lives on circe-worker-1)"
    ),
    "services/orion-vision-council/**:*": (
        "FOVEAL_LLM_ROUTE=chat: multimodal worker requirement (vision lives on circe-worker-1)"
    ),
    # ---- catalog lookups and constants, not a dispatch -----------------------
    "orion/situational/context.py:settings_from_runtime": (
        "ORION_SITUATION_RUNTIME_ROUTE names which route's status to read from the catalog, "
        "not where to send a request"
    ),
    "orion/situational/context.py:hub_settings_to_runtime_namespace": (
        "ORION_SITUATION_RUNTIME_ROUTE names which route's status to read from the catalog, "
        "not where to send a request"
    ),
    "services/orion-cortex-exec/app/settings.py:<module>": (
        "ORION_SITUATION_RUNTIME_ROUTE code default: catalog lookup, not a dispatch; and "
        "current_turn_signal_probe_route: Hub-turn step approved by Juniper (PR #2380), see the "
        ".env_example:CURRENT_TURN_SIGNAL_PROBE_ROUTE entry"
    ),
    "services/orion-cortex-exec/.env_example:ORION_SITUATION_RUNTIME_ROUTE": (
        "catalog lookup, not a dispatch"
    ),
    "services/orion-cortex-exec/docker-compose.yml:ORION_SITUATION_RUNTIME_ROUTE": (
        "catalog lookup, not a dispatch"
    ),
    "orion/schemas/situation.py:<module>": (
        "LLM situation snapshot records which route was probed (catalog lookup), not a dispatch"
    ),
    # ---- gateway last resorts, gated off live ------------------------------
    "services/orion-llm-gateway/app/lane_routes.py:_norm_lane": (
        "lane-class normalizer: `default` is the caller's LLM_LANE_DEFAULT (chat-class vs "
        "background-class), not a gateway route"
    ),
    "services/orion-llm-gateway/app/lane_routes.py:_missing": (
        "chat-lane branch of resolve_llm_lane_route (attributed to the nested `_missing` def "
        "above it): `or 'chat'` last resort behind LLM_ROUTE_DEFAULT, which is quick live; it "
        "prefers quick and only falls to chat when quick is absent from gpu_pool.yaml routes"
    ),
    "services/orion-llm-gateway/app/llm_backend.py:_resolve_route": (
        "`or 'chat'` last resort behind LLM_ROUTE_DEFAULT, which is quick live"
    ),
    "services/orion-llm-gateway/app/llm_backend.py:plan_llm_chat": (
        "`or 'chat'` last resort behind LLM_ROUTE_DEFAULT / LLM_LANE_DEFAULT, which are quick live"
    ),
    "services/orion-llm-gateway/app/anthropic_passthrough.py:resolve_anthropic_route": (
        "`or 'chat'` last resort behind LLM_ROUTE_DEFAULT, which is quick live"
    ),
    "services/orion-llm-gateway/app/openai_passthrough.py:resolve_openai_route": (
        "`or 'chat'` last resort behind LLM_ROUTE_DEFAULT, which is quick live"
    ),
}

_EXCLUDED_PARTS = {"tests", "evals", "docs", "graphify-out", "venv", ".venv", "node_modules", "__pycache__"}

_DEF_RE = re.compile(r"^\s*(?:async\s+)?def\s+([A-Za-z_]\w*)\s*\(")
_ROUTE_KWARG_RE = re.compile(r"""\b(?:llm_route_override|llm_route|route)\s*=\s*["']chat["']""")
_LANE_KWARG_RE = re.compile(r"""\blane\s*=\s*["']chat["']""")
_OR_CHAT_RE = re.compile(r"""\bor\s+["']chat["']""")
_GETATTR_RE = re.compile(r"""getattr\([^()]*?,\s*["']chat["']\s*\)""")
_FIELD_RE = re.compile(r"""Field\(\s*["']chat["']""")
_ASSIGN_RE = re.compile(r"""^\s*([A-Za-z_][\w.]*)\s*(?::[^=]*)?=\s*["']chat["']""")
_LHS_RE = re.compile(r"""^\s*([A-Za-z_][\w.]*)\s*(?::[^=]*)?=""")
_RETURN_RE = re.compile(r"""^\s*return\s+["']chat["']\s*(?:#.*)?$""")
_ROUTE_TUPLE_RE = re.compile(r"""\broute\w*\b[^=]*\bin\s*\(\s*["']chat["']\s*,""")
_ENV_RE = re.compile(r"""^([A-Z0-9_]*(?:ROUTE|PROFILE)[A-Z0-9_]*)=["']?chat["']?\s*(?:#.*)?$""")
_COMPOSE_RE = re.compile(r"\$\{([A-Z0-9_]*(?:ROUTE|PROFILE)[A-Z0-9_]*):-chat\}")
_DICT_LITERAL_RE = re.compile(r"""["'](?:llm_route|route)["']\s*:\s*["']chat["']""")
_GET_DEFAULT_RE = re.compile(r"""\.get\(\s*["'][^"']*(?:route|profile)[^"']*["']\s*,\s*["']chat["']\s*\)""", re.IGNORECASE)
_NAME_HINT_RE = re.compile(r"route|profile", re.IGNORECASE)
_OR_HINT_RE = re.compile(r"route|lane|profile", re.IGNORECASE)
_DEF_HINT_RE = re.compile(r"route|lane", re.IGNORECASE)


@dataclass(frozen=True)
class Hit:
    path: str
    lineno: int
    scope: str
    shape: str
    line: str

    @property
    def key(self) -> str:
        return f"{self.path}:{self.scope}"


def _excluded(rel: pathlib.PurePath) -> bool:
    return any(part in _EXCLUDED_PARTS for part in rel.parts)


def iter_scan_files(root: pathlib.Path) -> list[pathlib.Path]:
    globs = (
        "orion/**/*.py",
        "services/*/app/**/*.py",
        "services/*/scripts/**/*.py",
        "services/*/settings.py",
        "services/*/.env_example",
        "services/*/docker-compose*.yml",
    )
    seen: set[pathlib.Path] = set()
    for pattern in globs:
        for path in root.glob(pattern):
            if not path.is_file():
                continue
            rel = path.relative_to(root)
            if _excluded(rel):
                continue
            seen.add(path)
    return sorted(seen)


def scan_python_text(text: str, rel: str) -> list[Hit]:
    hits: list[Hit] = []
    scope = "<module>"
    for lineno, raw in enumerate(text.splitlines(), 1):
        stripped = raw.strip()
        m_def = _DEF_RE.match(raw)
        if m_def:
            scope = m_def.group(1)
        elif stripped and (raw[0].isalpha() or raw[0] == "_"):
            # Column 0 and starts a statement: module-level code again. A bare
            # `) -> T:` closing a multi-line def header must NOT reset scope.
            scope = "<module>"
        if not stripped or stripped.startswith("#"):
            continue
        # Drop a trailing comment so a comment mentioning `or "chat"` does not trip the scan.
        code = _strip_trailing_comment(raw)
        shape: str | None = None
        if _ROUTE_KWARG_RE.search(code):
            shape = "route_kwarg"
        elif _LANE_KWARG_RE.search(code) and "route" in code:
            shape = "lane_kwarg"
        elif _OR_CHAT_RE.search(code) and _OR_HINT_RE.search(code):
            # `x or "chat"` alone is too loose: `source or "chat"` in
            # orion/hub/runtime_activity.py is a turn-source label, not a route.
            shape = "or_chat"
        elif _GETATTR_RE.search(code):
            shape = "getattr_default"
        elif _FIELD_RE.search(code):
            m_lhs = _LHS_RE.match(code)
            if m_lhs and _NAME_HINT_RE.search(m_lhs.group(1)):
                shape = "field_default"
        elif _ASSIGN_RE.match(code):
            if _NAME_HINT_RE.search(_ASSIGN_RE.match(code).group(1)):
                shape = "assign_default"
        elif _RETURN_RE.match(code):
            if _DEF_HINT_RE.search(scope):
                shape = "return_chat"
        elif _ROUTE_TUPLE_RE.search(code):
            shape = "route_tuple"
        elif _DICT_LITERAL_RE.search(code):
            shape = "dict_literal"
        elif _GET_DEFAULT_RE.search(code):
            shape = "get_default"
        if shape:
            hits.append(Hit(path=rel, lineno=lineno, scope=scope, shape=shape, line=stripped))
    return hits


def scan_env_text(text: str, rel: str) -> list[Hit]:
    hits: list[Hit] = []
    for lineno, raw in enumerate(text.splitlines(), 1):
        line = raw.rstrip()
        m = _ENV_RE.match(line)
        if m:
            hits.append(Hit(path=rel, lineno=lineno, scope=m.group(1), shape="env_default", line=line))
    return hits


def scan_compose_text(text: str, rel: str) -> list[Hit]:
    hits: list[Hit] = []
    for lineno, raw in enumerate(text.splitlines(), 1):
        stripped = raw.strip()
        if not stripped or stripped.startswith("#"):
            continue
        m = _COMPOSE_RE.search(stripped)
        if m:
            hits.append(Hit(path=rel, lineno=lineno, scope=m.group(1), shape="compose_default", line=stripped))
    return hits


def _strip_trailing_comment(line: str) -> str:
    # Good enough for this scan: cut at the first `#` that is not inside quotes.
    out = []
    quote: str | None = None
    for ch in line:
        if quote:
            if ch == quote:
                quote = None
        elif ch in ("'", '"'):
            quote = ch
        elif ch == "#":
            break
        out.append(ch)
    return "".join(out)


def scan_tree(root: pathlib.Path) -> list[Hit]:
    hits: list[Hit] = []
    for path in iter_scan_files(root):
        rel = path.relative_to(root).as_posix()
        try:
            text = path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            continue
        if path.name == ".env_example":
            hits.extend(scan_env_text(text, rel))
        elif path.suffix == ".yml":
            hits.extend(scan_compose_text(text, rel))
        else:
            hits.extend(scan_python_text(text, rel))
    return hits


def classify(hits: list[Hit], allow: dict[str, str]) -> tuple[list[Hit], list[tuple[Hit, str]], list[str]]:
    """Split hits into (unallowed, allowed-with-reason, stale-allow-keys)."""
    unallowed: list[Hit] = []
    allowed: list[tuple[Hit, str]] = []
    used: set[str] = set()
    for hit in hits:
        reason = None
        for pattern, why in allow.items():
            if hit.key == pattern or fnmatch.fnmatchcase(hit.key, pattern):
                reason = why
                used.add(pattern)
                break
        if reason is None:
            unallowed.append(hit)
        else:
            allowed.append((hit, reason))
    stale = [k for k in allow if k not in used]
    return unallowed, allowed, stale


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--root", type=pathlib.Path, default=REPO, help="tree to scan (default: repo root)")
    parser.add_argument("--json", action="store_true", help="emit machine-readable JSON")
    args = parser.parse_args(argv)

    root = args.root.resolve()
    hits = scan_tree(root)
    unallowed, allowed, stale = classify(hits, ALLOW)
    ok = not unallowed and not stale

    if args.json:
        print(
            json.dumps(
                {
                    "ok": ok,
                    "unallowed": [asdict(h) for h in unallowed],
                    "allowed": [{**asdict(h), "reason": r} for h, r in allowed],
                    "stale_allow": stale,
                },
                indent=2,
            )
        )
        return 0 if ok else 1

    if unallowed:
        print("chat route poacher gate: FAIL")
        print("")
        print(f"  {RULE}")
        print("")
        for hit in unallowed:
            print(f"    {hit.path}:{hit.lineno} [{hit.scope}] ({hit.shape})")
            print(f"        {hit.line}")
    if stale:
        print("chat route poacher gate: STALE allow-list entries (match nothing; remove them):")
        for key in stale:
            print(f"    {key}")
    if not ok:
        return 1
    print(
        f"chat route poacher gate: PASS ({len(hits)} chat-route defaults found, all allow-listed; "
        f"{len(ALLOW)} allow entries in use)"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
