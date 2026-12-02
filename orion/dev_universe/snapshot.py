"""Read-only snapshot of every recent Claude Code session, for the Claude universe sketch.

One pass over the local transcripts (``~/.claude/projects/*Orion-Sapienform*/*.jsonl``),
plus one GitHub read for PR and issue titles. Writes nothing except its own cache
and snapshot under ``~/.orion/dev-universe/`` (host-local, never committed).

What one session yields (all from records the harness already writes):

- title: the first prompt Juniper typed (same human-turn filter as
  ``orion.dev_economics.claude_code_ingest``), cut to 200 characters.
- workstream: the worktree the session actually edited or ran commands in
  (edited files count 3, other path mentions count 1). A session started in
  the main checkout that worked in ``../Orion-Sapienform-foo`` belongs to foo.
- prs: ``pr-link`` records. issues_filed: issue URLs in the result of a tool call
  whose input ran ``gh issue create``. specs: edited files under
  ``docs/superpowers/specs/``. derived_from: ``derived-from`` records
  (compaction, fork). peers_in: cross-session messages received.

The transcript format is Claude Code's internal format, not a contract. Every
field is read defensively; a line that does not parse is counted, never fatal.
Design: docs/superpowers/specs/2026-12-02-claude-prime-universe-design.md
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import time
from collections import Counter
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

from orion.dev_economics.claude_code_ingest import _is_real_typed_human_turn, _strip_wrapper_tags

SCHEMA = "orion.dev_universe.snapshot.v0"
PARSER_VERSION = 3
DEFAULT_PROJECTS_ROOT = Path.home() / ".claude" / "projects"
DEFAULT_PROJECT_GLOB = "*Orion-Sapienform*"
DEFAULT_STATE_DIR = Path.home() / ".orion" / "dev-universe"
REPO_PARENT = "/mnt/scripts"
REPO_NAME = "Orion-Sapienform"
GH_REPO_URL = "https://github.com/junebug-junie/Orion-Sapienform"

# A worktree path: the primary checkout, a sibling ../Orion-Sapienform-<name>,
# or a nested .claude/worktrees/<name> or .worktrees/<name>.
_WT_RE = re.compile(
    r"/mnt/scripts/Orion-Sapienform(?P<sib>-[A-Za-z0-9_.-]+)?"
    r"(?:/(?:\.claude/worktrees|\.worktrees)/(?P<nested>[A-Za-z0-9_.-]+))?"
    r"(?P<rest>/[^\s'\"`)\]},;:]*)?"
)
_ISSUE_URL_RE = re.compile(r"github\.com/junebug-junie/Orion-Sapienform/issues/(\d+)")
_FROM_NAME_RE = re.compile(r'from-name="([^"]+)"')
_EDIT_TOOLS = {"Write", "Edit", "MultiEdit", "NotebookEdit"}
TITLE_CHARS = 200
MAX_FILES_PER_SESSION = 60


@dataclass
class SessionRecord:
    id: str
    transcript_path: str
    title: str | None = None
    last_prompt: str | None = None
    first_at: str | None = None
    last_at: str | None = None
    human_turns: int = 0
    assistant_turns: int = 0
    entrypoint: str | None = None
    cwd: str | None = None
    branch: str | None = None
    model: str | None = None
    cost_usd: float | None = None
    workstream: str = "main"
    workstream_evidence: dict[str, int] = field(default_factory=dict)
    files: list[str] = field(default_factory=list)
    prs: list[int] = field(default_factory=list)
    issues_filed: list[int] = field(default_factory=list)
    specs: list[str] = field(default_factory=list)
    derived_from: list[dict[str, str]] = field(default_factory=list)
    peers_in: dict[str, int] = field(default_factory=dict)
    bad_lines: int = 0


def worktree_of(path: str) -> tuple[str, str] | None:
    """(workstream name, repo-relative path) for an absolute repo path, else None.
    The primary checkout is "main"; a sibling ../Orion-Sapienform-foo is "foo"."""
    m = _WT_RE.search(path)
    if not m:
        return None
    if m.group("nested"):
        name = m.group("nested")
    elif m.group("sib"):
        name = m.group("sib")[1:]
    else:
        name = "main"
    rest = (m.group("rest") or "").lstrip("/")
    return name, rest


def _resolve(path: str, cwd: str | None) -> str:
    if os.path.isabs(path) or not cwd:
        return path
    return os.path.normpath(os.path.join(cwd, path))


def _clip(text: str, n: int = TITLE_CHARS) -> str:
    text = " ".join(text.split())
    return text if len(text) <= n else text[: n - 1] + "…"


def _tool_input_text(item: dict) -> str:
    inp = item.get("input")
    if isinstance(inp, dict):
        return " ".join(str(v) for v in inp.values() if isinstance(v, (str, int, float)))
    return str(inp or "")


def _result_text(item: dict) -> str:
    content = item.get("content")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return " ".join(str(c.get("text", "")) for c in content if isinstance(c, dict))
    return ""


def parse_session_file(path: Path) -> SessionRecord:
    """One pass over one transcript. Never raises on content; counts bad lines."""
    rec = SessionRecord(id=path.stem, transcript_path=str(path))
    evidence: Counter[str] = Counter()
    files: dict[str, None] = {}
    pending_issue_calls: set[str] = set()
    prs: dict[int, None] = {}
    issues: dict[int, None] = {}
    with path.open("r", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            # The two big blob records carry no facts this snapshot uses.
            if line.startswith('{"type":"api-request') or line.startswith('{"type": "api-request'):
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                rec.bad_lines += 1
                continue
            if not isinstance(obj, dict):
                rec.bad_lines += 1
                continue
            kind = obj.get("type")
            ts = obj.get("timestamp")
            if isinstance(ts, str):
                rec.first_at = ts if rec.first_at is None or ts < rec.first_at else rec.first_at
                rec.last_at = ts if rec.last_at is None or ts > rec.last_at else rec.last_at
            if obj.get("sessionId") and rec.id == path.stem:
                rec.id = str(obj["sessionId"])
            if isinstance(obj.get("cwd"), str):
                rec.cwd = obj["cwd"]
            if isinstance(obj.get("gitBranch"), str):
                rec.branch = obj["gitBranch"]
            if rec.entrypoint is None and isinstance(obj.get("entrypoint"), str):
                rec.entrypoint = obj["entrypoint"]

            if kind == "pr-link":
                repo = obj.get("prRepository")
                if repo and repo != "junebug-junie/Orion-Sapienform":
                    continue
                try:
                    prs[int(obj.get("prNumber"))] = None
                except (TypeError, ValueError):
                    pass
            elif kind == "cost-state":
                try:
                    rec.cost_usd = round(float(obj.get("totalCostUSD")), 4)
                except (TypeError, ValueError):
                    pass
            elif kind == "derived-from":
                for s in obj.get("sessions") or []:
                    if isinstance(s, dict) and s.get("id") and s.get("id") != rec.id:
                        rec.derived_from.append({"id": str(s["id"]), "via": str(s.get("via") or "")})
            elif kind == "file-history-delta":
                tp = obj.get("trackingPath")
                if isinstance(tp, str):
                    wt = worktree_of(_resolve(tp, rec.cwd))
                    if wt:
                        evidence[wt[0]] += 3
                        files[wt[1]] = None
            elif kind == "user":
                msg = obj.get("message") if isinstance(obj.get("message"), dict) else {}
                content = msg.get("content")
                origin = obj.get("origin") if isinstance(obj.get("origin"), dict) else {}
                if origin.get("kind") == "peer" and isinstance(content, str):
                    m = _FROM_NAME_RE.search(content)
                    name = m.group(1) if m else "unknown"
                    rec.peers_in[name] = rec.peers_in.get(name, 0) + 1
                if _is_real_typed_human_turn(obj):
                    text = _strip_wrapper_tags(content)
                    if text:
                        rec.human_turns += 1
                        if rec.title is None:
                            rec.title = _clip(text)
                        rec.last_prompt = _clip(text)
                elif isinstance(content, list):
                    for item in content:
                        if isinstance(item, dict) and item.get("type") == "tool_result":
                            if item.get("tool_use_id") in pending_issue_calls:
                                for n in _ISSUE_URL_RE.findall(_result_text(item)):
                                    issues[int(n)] = None
                                pending_issue_calls.discard(item.get("tool_use_id"))
            elif kind == "assistant":
                msg = obj.get("message") if isinstance(obj.get("message"), dict) else {}
                if isinstance(msg.get("model"), str) and not msg["model"].startswith("<"):
                    rec.model = msg["model"]
                content = msg.get("content")
                if not isinstance(content, list):
                    continue
                if any(isinstance(i, dict) and i.get("type") == "text" for i in content):
                    rec.assistant_turns += 1
                for item in content:
                    if not isinstance(item, dict) or item.get("type") != "tool_use":
                        continue
                    text = _tool_input_text(item)
                    if "gh issue create" in text and item.get("id"):
                        pending_issue_calls.add(item["id"])
                    if item.get("name") in _EDIT_TOOLS:
                        fp = (item.get("input") or {}).get("file_path") or (item.get("input") or {}).get("notebook_path")
                        if isinstance(fp, str):
                            wt = worktree_of(_resolve(fp, rec.cwd))
                            if wt:
                                evidence[wt[0]] += 3
                                files[wt[1]] = None
                        continue
                    for m in _WT_RE.finditer(text):
                        wt = worktree_of(m.group(0))
                        if wt:
                            evidence[wt[0]] += 1
    rec.prs = sorted(prs)
    rec.issues_filed = sorted(issues)
    rec.files = [f for f in files if f][:MAX_FILES_PER_SESSION]
    rec.specs = [f for f in files if f.startswith("docs/superpowers/specs/")]
    rec.workstream_evidence = dict(evidence.most_common(8))
    rec.workstream = pick_workstream(evidence, rec.cwd)
    return rec


def pick_workstream(evidence: Counter[str] | dict[str, int], cwd: str | None) -> str:
    """The non-main worktree with the most evidence wins; main only when nothing else
    has any. Ties break by name so the answer is stable between runs."""
    others = {k: v for k, v in evidence.items() if k != "main" and v > 0}
    if others:
        return sorted(others.items(), key=lambda kv: (-kv[1], kv[0]))[0][0]
    if cwd:
        wt = worktree_of(cwd)
        if wt:
            return wt[0]
    return "main"


def iter_session_files(root: Path, project_glob: str, since_epoch: float) -> Iterable[Path]:
    for proj in sorted(root.glob(project_glob)):
        if not proj.is_dir():
            continue
        for f in sorted(proj.glob("*.jsonl")):
            try:
                if f.stat().st_mtime >= since_epoch:
                    yield f
            except OSError:
                continue


def load_cache(path: Path) -> dict[str, Any]:
    try:
        data = json.loads(path.read_text())
        if data.get("parser_version") == PARSER_VERSION:
            return data
    except (OSError, ValueError):
        pass
    return {"parser_version": PARSER_VERSION, "files": {}}


def parse_all(files: Iterable[Path], cache: dict[str, Any]) -> tuple[list[SessionRecord], dict[str, int]]:
    stats = {"files": 0, "parsed": 0, "from_cache": 0, "unreadable": 0, "bad_lines": 0}
    out: list[SessionRecord] = []
    seen: dict[str, Any] = {}
    for f in files:
        stats["files"] += 1
        try:
            st = f.stat()
        except OSError:
            stats["unreadable"] += 1
            continue
        key = str(f)
        stamp = [st.st_mtime_ns, st.st_size]
        hit = cache["files"].get(key)
        if hit and hit.get("stamp") == stamp:
            rec = SessionRecord(**hit["rec"])
            stats["from_cache"] += 1
        else:
            try:
                rec = parse_session_file(f)
            except OSError:
                stats["unreadable"] += 1
                continue
            stats["parsed"] += 1
        seen[key] = {"stamp": stamp, "rec": asdict(rec)}
        stats["bad_lines"] += rec.bad_lines
        out.append(rec)
    cache["files"] = seen
    return out, stats


def _gh_json(args: list[str], timeout: int = 60) -> Any:
    proc = subprocess.run(["gh", *args], capture_output=True, text=True, timeout=timeout)
    if proc.returncode != 0:
        raise RuntimeError(proc.stderr.strip()[:300] or f"gh exit {proc.returncode}")
    return json.loads(proc.stdout or "null")


def fetch_github() -> dict[str, Any]:
    """PR and issue titles/states. Failure is reported, never papered over."""
    out: dict[str, Any] = {"status": "ok", "error": None, "prs": {}, "issues": {}}
    try:
        for p in _gh_json(["pr", "list", "--state", "all", "--limit", "1500", "--json",
                           "number,title,state,isDraft,headRefName,url,updatedAt"]):
            out["prs"][int(p["number"])] = p
        for i in _gh_json(["issue", "list", "--state", "all", "--limit", "2000", "--json",
                           "number,title,state,labels,url"]):
            i["labels"] = [lab.get("name") for lab in i.get("labels") or [] if isinstance(lab, dict)]
            out["issues"][int(i["number"])] = i
    except (OSError, RuntimeError, ValueError, subprocess.TimeoutExpired) as exc:
        out["status"] = "unavailable"
        out["error"] = str(exc)[:300]
    return out


def worktree_branch(name: str) -> str | None:
    path = Path(REPO_PARENT) / (REPO_NAME if name == "main" else f"{REPO_NAME}-{name}")
    if not path.is_dir():
        return None
    try:
        proc = subprocess.run(["git", "-C", str(path), "branch", "--show-current"],
                              capture_output=True, text=True, timeout=10)
    except (OSError, subprocess.TimeoutExpired):
        return None
    return proc.stdout.strip() or None if proc.returncode == 0 else None


def overlaps(sessions: list[SessionRecord], min_shared: int = 1) -> list[dict[str, Any]]:
    """Pairs of sessions in different workstreams that edited the same files."""
    out = []
    sets = [(s, set(s.files)) for s in sessions if s.files]
    for i in range(len(sets)):
        a, fa = sets[i]
        for j in range(i + 1, len(sets)):
            b, fb = sets[j]
            if a.workstream == b.workstream:
                continue
            shared = fa & fb
            if len(shared) < min_shared:
                continue
            out.append({
                "a": a.id, "b": b.id,
                "shared_files": sorted(shared)[:20],
                "shared_count": len(shared),
                "score": round(len(shared) / len(fa | fb), 3),
            })
    out.sort(key=lambda o: (-o["score"], o["a"], o["b"]))
    return out


WORKTREE_BODY_MIN_EVIDENCE = 5


def lineage_galaxies(sessions: list[SessionRecord]) -> list[dict[str, Any]]:
    """One galaxy per lineage: a session and every session it was derived from
    (compaction, fork) or that derives from it. Sessions outside the window are
    simply absent; their successors still form a galaxy of their own."""
    ids = {s.id for s in sessions}
    parent = {i: i for i in ids}

    def find(x: str) -> str:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for s in sessions:
        for d in s.derived_from:
            if d["id"] in ids:
                a, b = find(s.id), find(d["id"])
                if a != b:
                    parent[max(a, b)] = min(a, b)
    groups: dict[str, list[SessionRecord]] = {}
    for s in sessions:
        groups.setdefault(find(s.id), []).append(s)
    out = []
    for members in groups.values():
        members.sort(key=lambda s: s.first_at or "")
        newest = max(members, key=lambda s: s.last_at or "")
        label = newest.workstream if newest.workstream != "main" else (newest.title or newest.id[:8])
        out.append({
            "id": f"galaxy:{members[0].id}",
            "label": _clip(label, 60),
            "workstream": newest.workstream,
            "sessions": [m.id for m in members],
            "last_at": newest.last_at,
        })
    out.sort(key=lambda g: g["last_at"] or "", reverse=True)
    return out


def build_snapshot(sessions: list[SessionRecord], gh: dict[str, Any], *, stats: dict[str, int],
                   window_days: float, branch_of=worktree_branch, now: datetime | None = None) -> dict[str, Any]:
    now = now or datetime.now(timezone.utc)
    _branches: dict[str, str | None] = {}

    def branch_of_cached(name: str) -> str | None:
        if name not in _branches:
            _branches[name] = branch_of(name)
        return _branches[name]

    galaxies = lineage_galaxies(sessions)

    bodies: dict[str, dict[str, Any]] = {}

    def body(bid: str, **kw: Any) -> dict[str, Any]:
        b = bodies.setdefault(bid, {"id": bid, "sessions": [], **kw})
        return b

    for s in sessions:
        for name, weight in s.workstream_evidence.items():
            if name == "main" or weight < WORKTREE_BODY_MIN_EVIDENCE:
                continue
            b = body(f"worktree:{name}", kind="worktree", name=name, title=name, branch=branch_of_cached(name))
            b["sessions"].append(s.id)
        for n in s.prs:
            meta = gh["prs"].get(n) or {}
            b = body(f"pr:{n}", kind="pr", number=n, title=meta.get("title"),
                     state=("DRAFT" if meta.get("isDraft") and meta.get("state") == "OPEN" else meta.get("state")),
                     branch=meta.get("headRefName"), url=meta.get("url") or f"{GH_REPO_URL}/pull/{n}")
            b["sessions"].append(s.id)
        for n in s.issues_filed:
            meta = gh["issues"].get(n) or {}
            b = body(f"issue:{n}", kind="issue", number=n, title=meta.get("title"), state=meta.get("state"),
                     labels=meta.get("labels") or [], url=meta.get("url") or f"{GH_REPO_URL}/issues/{n}")
            b["sessions"].append(s.id)
        for p in s.specs:
            b = body(f"spec:{p}", kind="spec", path=p, title=Path(p).stem)
            b["sessions"].append(s.id)

    open_issues = [i for i in gh["issues"].values() if i.get("state") == "OPEN"]
    prime = {
        "id": "prime",
        "status": "not_running",
        "note": "Claude Prime does not exist yet. This node holds the repo-wide counts it will own.",
        "open_issues": len(open_issues) if gh["status"] == "ok" else None,
        "needs_juniper": sum(1 for i in open_issues if "needs-juniper" in (i.get("labels") or [])) if gh["status"] == "ok" else None,
        "open_prs": sum(1 for p in gh["prs"].values() if p.get("state") == "OPEN") if gh["status"] == "ok" else None,
    }
    return {
        "schema": SCHEMA,
        "built_at": now.isoformat(),
        "window_days": window_days,
        "sources": {"transcripts": stats, "github": {"status": gh["status"], "error": gh["error"]}},
        "prime": prime,
        "galaxies": galaxies,
        "sessions": [asdict(s) for s in sorted(sessions, key=lambda s: s.last_at or "", reverse=True)],
        "bodies": sorted(bodies.values(), key=lambda b: b["id"]),
        "overlaps": overlaps(sessions),
    }


def run(*, root: Path = DEFAULT_PROJECTS_ROOT, project_glob: str = DEFAULT_PROJECT_GLOB,
        state_dir: Path = DEFAULT_STATE_DIR, window_days: float = 14.0, github: bool = True) -> dict[str, Any]:
    state_dir.mkdir(parents=True, exist_ok=True)
    cache_path = state_dir / "parse-cache.json"
    cache = load_cache(cache_path)
    since = time.time() - window_days * 86400
    sessions, stats = parse_all(iter_session_files(root, project_glob, since), cache)
    # Sessions with no typed prompt and no work are harness noise (e.g. a hook-only run).
    sessions = [s for s in sessions if s.human_turns or s.files or s.prs]
    tmp = cache_path.with_suffix(".tmp")
    tmp.write_text(json.dumps(cache))
    tmp.replace(cache_path)
    gh = fetch_github() if github else {"status": "skipped", "error": None, "prs": {}, "issues": {}}
    snap = build_snapshot(sessions, gh, stats=stats, window_days=window_days)
    out = state_dir / "snapshot.json"
    tmp = out.with_suffix(".tmp")
    tmp.write_text(json.dumps(snap))
    tmp.replace(out)
    return snap


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--days", type=float, default=14.0)
    ap.add_argument("--no-github", action="store_true")
    ap.add_argument("--state-dir", type=Path, default=DEFAULT_STATE_DIR)
    args = ap.parse_args(argv)
    t0 = time.time()
    snap = run(window_days=args.days, github=not args.no_github, state_dir=args.state_dir)
    print(json.dumps({
        "sessions": len(snap["sessions"]), "galaxies": len(snap["galaxies"]),
        "bodies": Counter(b["kind"] for b in snap["bodies"]), "overlaps": len(snap["overlaps"]),
        "sources": snap["sources"], "seconds": round(time.time() - t0, 1),
        "snapshot": str(args.state_dir / "snapshot.json"),
    }, default=dict, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
