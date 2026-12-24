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

One more read, of the control plane's coordination log (``~/.orion/dev-universe/log.jsonl``,
the same folder as the snapshot): a handoff successor joins its predecessor's galaxy
(``handoff_from``), a refused handoff puts its reason on the predecessor
(``handoff_refused``) until a later handoff succeeds or the successor is stopped, and every
open tangent becomes a body of kind "tangent". A missing log is fine; a line that does not
parse is counted in ``sources.coordination_log``.

The transcript format is Claude Code's internal format, not a contract. Every
field is read defensively; a line that does not parse is counted, never fatal.
Design: docs/superpowers/specs/2026-12-02-claude-prime-universe-design.md
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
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

SCHEMA = "orion.dev_universe.snapshot.v1"  # v1: repo counts moved out of prime into repo; cost_usd renamed cost_estimate_usd
# Still v1 after Patch 2 + 3: the keys it added are additive only (session handoff_from,
# bodies of kind "tangent", sources.coordination_log, and session handoff_refused when a
# refusal is still current). A v1 reader that ignores them still works.
# Bump when parsing changes, including the shared human-turn filter in
# orion/dev_economics/claude_code_ingest.py (5: it now rejects isMeta harness turns),
# and when a SessionRecord field is renamed, because the cache stores records by field
# name (6: cost_usd became cost_estimate_usd).
# 7: custom-title and ai-title records are read; Cursor transcripts join the cache.
# 8: pr_touched and last_work_at.
PARSER_VERSION = 8
DEFAULT_PROJECTS_ROOT = Path.home() / ".claude" / "projects"
DEFAULT_PROJECT_GLOB = "*Orion-Sapienform*"
DEFAULT_STATE_DIR = Path.home() / ".orion" / "dev-universe"
DEFAULT_CURSOR_ROOT = Path.home() / ".cursor" / "projects"
DEFAULT_CURSOR_CHATS = Path.home() / ".cursor" / "chats"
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
_DISPATCHED_RE = re.compile(r"^\(dispatched #(\d+)\)")
_REPL_EVENT_RE = re.compile(r'<event\b[^>]*\bkind="repl-eval"[^>]*\beval="(\d+)"[^>]*>(.*?)</event>', re.DOTALL)
# Main wins a session with no edits unless another worktree has at least a third of its mentions.
MAIN_DOMINANCE = 3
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
    # Claude Code's own list-price estimate for the session's tokens (its cost-state
    # record's totalCostUSD). Not an invoice, not reconciled with billing (#4192 Q5).
    cost_estimate_usd: float | None = None
    workstream: str = "main"
    workstream_evidence: dict[str, int] = field(default_factory=dict)
    edit_evidence: dict[str, int] = field(default_factory=dict)
    worktree_roots: dict[str, str] = field(default_factory=dict)
    files: list[str] = field(default_factory=list)
    prs: list[int] = field(default_factory=list)
    # PR number (as text, for JSON) -> when this session last linked it, Claude Code's own rewrites left out.
    pr_touched: dict[str, str] = field(default_factory=dict)
    # Hour ("2026-12-24T03") -> [link rows counted as a touch, link rows skipped as Claude Code's own copy].
    # Copies are about nine in ten; if a new Claude Code version writes them elsewhere, the first number jumps
    # in the newest hours (control/server.py links_ok).
    pr_link_hours: dict[str, list[int]] = field(default_factory=dict)
    # The last assistant message a model wrote. Idle compaction, about 55 minutes after real work, does not move
    # this: its rows are of type system and user. It does move last_at, which counts every row.
    last_work_at: str | None = None
    issues_filed: list[int] = field(default_factory=list)
    specs: list[str] = field(default_factory=list)
    derived_from: list[dict[str, str]] = field(default_factory=list)
    peers_in: dict[str, int] = field(default_factory=dict)
    bad_lines: int = 0
    # True for a live session with no transcript yet (Claude writes it at the first message).
    transcript_missing: bool = False
    # Which tool wrote the transcript: "claude" (Claude Code) or "cursor" (Cursor agent).
    source: str = "claude"
    # /rename (custom-title record) and Claude Code's own generated title (ai-title record).
    custom_title: str | None = None
    ai_title: str | None = None
    # The title people see, and where it came from: rename, cursor_name, claude_title,
    # first_prompt or id. Set by apply_titles after parsing, never cached.
    display_title: str | None = None
    title_source: str | None = None
    # Cursor only: True when cursor-agent has this chat in ~/.cursor/chats and can resume it.
    cli_resumable: bool | None = None
    # The first prompt of a scripted run (claude -p, entrypoint sdk-cli), which has no typed
    # prompt. Used only as a title of last resort, marked as headless.
    scripted_prompt: str | None = None
    # A scripted run: see is_headless. Set by apply_titles, read by the sessions table.
    headless: bool = False
    # The session this one took over from in a handoff (control plane log: handoff +
    # session_bound). Set by build_snapshot from the coordination log, never cached.
    handoff_from: str | None = None


def worktree_of(path: str) -> tuple[str, str, str] | None:
    """(workstream name, repo-relative path, worktree root) for an absolute repo path, else None.
    The primary checkout is "main"; a sibling ../Orion-Sapienform-foo is "foo"; a nested
    .claude/worktrees/foo keeps its real root so nobody is sent to a sibling that does not exist."""
    m = _WT_RE.search(path)
    if not m:
        return None
    root = f"{REPO_PARENT}/{REPO_NAME}{m.group('sib') or ''}"
    if m.group("nested"):
        name = m.group("nested")
        nested_dir = ".claude/worktrees" if "/.claude/worktrees/" in m.group(0) else ".worktrees"
        root = f"{root}/{nested_dir}/{name}"
    elif m.group("sib"):
        name = m.group("sib")[1:]
    else:
        name = "main"
    rest = (m.group("rest") or "").lstrip("/")
    return name, rest, root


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


class WorkEvidence:
    """Where a session worked: edits count 3, other path mentions count 1.
    Shared by the Claude and Cursor parsers so both pick workstreams the same way."""

    def __init__(self) -> None:
        self.evidence: Counter[str] = Counter()
        self.edits: Counter[str] = Counter()
        self.roots: dict[str, str] = {}
        self.files: dict[str, None] = {}

    def edit(self, path: str, cwd: str | None) -> None:
        wt = worktree_of(_resolve(path, cwd))
        if wt:
            self.evidence[wt[0]] += 3
            self.edits[wt[0]] += 1
            self.roots.setdefault(wt[0], wt[2])
            self.files[wt[1]] = None

    def mention(self, text: str) -> None:
        for m in _WT_RE.finditer(text):
            wt = worktree_of(m.group(0))
            if wt:
                self.evidence[wt[0]] += 1
                self.roots.setdefault(wt[0], wt[2])

    def finish(self, rec: SessionRecord) -> None:
        rec.files = [f for f in self.files if f]
        rec.specs = [f for f in self.files if f.startswith("docs/superpowers/specs/")]
        rec.workstream_evidence = dict(self.evidence.most_common(8))
        rec.edit_evidence = dict(self.edits.most_common(8))
        rec.workstream = pick_workstream(self.evidence, rec.cwd, edits=self.edits)
        rec.worktree_roots = {k: self.roots[k] for k in rec.workstream_evidence if k in self.roots}
        if rec.cwd and rec.workstream not in rec.worktree_roots:
            wt = worktree_of(rec.cwd)
            if wt and wt[0] == rec.workstream:
                rec.worktree_roots[rec.workstream] = wt[2]


# Claude Code writes a session's current PR link again with its other facts, at almost every turn and at
# compaction. That copy comes right after one of these rows. A link anywhere else is a real touch.
_LINK_REWRITE_AFTER = frozenset({"atis-latch", "derived-from"})


def parse_session_file(path: Path) -> SessionRecord:
    """One pass over one transcript. Never raises on content; counts bad lines."""
    rec = SessionRecord(id=path.stem, transcript_path=str(path))
    work = WorkEvidence()
    pending_issue_calls: set[str] = set()
    # A REPL script run in the background answers "(dispatched #N)"; its output, with the
    # issue URL, arrives later inside a Poll result as <event kind="repl-eval" eval="N">.
    pending_issue_evals: set[str] = set()

    prs: dict[int, None] = {}
    kind = ""
    issues: dict[int, None] = {}
    with path.open("r", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            # The two big blob records carry no facts this snapshot uses.
            if line.startswith('{"type":"api-request') or line.startswith('{"type": "api-request'):
                kind = "api-request"
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                rec.bad_lines += 1
                continue
            if not isinstance(obj, dict):
                rec.bad_lines += 1
                continue
            before, kind = kind, obj.get("type")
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
                    if not isinstance(ts, str):
                        continue
                    copy = before in _LINK_REWRITE_AFTER
                    rec.pr_link_hours.setdefault(ts[:13], [0, 0])[copy] += 1
                    if not copy:
                        n = str(int(obj["prNumber"]))
                        rec.pr_touched[n] = max(rec.pr_touched.get(n, ""), ts)
                except (TypeError, ValueError):
                    pass
            elif kind == "custom-title":
                if isinstance(obj.get("customTitle"), str) and obj["customTitle"].strip():
                    rec.custom_title = _clip(obj["customTitle"], 120)
            elif kind == "ai-title":
                if isinstance(obj.get("aiTitle"), str) and obj["aiTitle"].strip():
                    rec.ai_title = _clip(obj["aiTitle"], 120)
            elif kind == "cost-state":
                try:
                    rec.cost_estimate_usd = round(float(obj.get("totalCostUSD")), 4)
                except (TypeError, ValueError):
                    pass
            elif kind == "derived-from":
                for s in obj.get("sessions") or []:
                    if isinstance(s, dict) and s.get("id") and s.get("id") != rec.id:
                        rec.derived_from.append({"id": str(s["id"]), "via": str(s.get("via") or "")})
            elif kind == "file-history-delta":
                tp = obj.get("trackingPath")
                if isinstance(tp, str):
                    work.edit(tp, rec.cwd)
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
                elif isinstance(content, str):
                    if rec.scripted_prompt is None and origin.get("kind") != "peer" and not obj.get("isMeta"):
                        text = _strip_wrapper_tags(content)
                        if text:
                            rec.scripted_prompt = _clip(text)
                elif isinstance(content, list):
                    for item in content:
                        if not (isinstance(item, dict) and item.get("type") == "tool_result"):
                            continue
                        text = _result_text(item)
                        if item.get("tool_use_id") in pending_issue_calls:
                            pending_issue_calls.discard(item.get("tool_use_id"))
                            d = _DISPATCHED_RE.match(text.strip())
                            if d:
                                pending_issue_evals.add(d.group(1))
                            for n in _ISSUE_URL_RE.findall(text):
                                issues[int(n)] = None
                        if pending_issue_evals and "repl-eval" in text:
                            for ev, body_text in _REPL_EVENT_RE.findall(text):
                                if ev in pending_issue_evals:
                                    pending_issue_evals.discard(ev)
                                    for n in _ISSUE_URL_RE.findall(body_text):
                                        issues[int(n)] = None
            elif kind == "assistant":
                msg = obj.get("message") if isinstance(obj.get("message"), dict) else {}
                if isinstance(ts, str) and msg.get("model") != "<synthetic>":  # a usage-limit notice is not work
                    rec.last_work_at = max(rec.last_work_at or "", ts)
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
                    if item.get("name") in _EDIT_TOOLS:
                        fp = (item.get("input") or {}).get("file_path") or (item.get("input") or {}).get("notebook_path")
                        if isinstance(fp, str):
                            work.edit(fp, rec.cwd)
                        continue
                    text = _tool_input_text(item)
                    if "gh issue create" in text and item.get("id"):
                        pending_issue_calls.add(item["id"])
                    work.mention(text)
    rec.prs = sorted(prs)
    rec.issues_filed = sorted(issues)
    work.finish(rec)
    return rec


def apply_titles(sessions: list[SessionRecord], *, claude_root: Path | None = None,
                 cursor_names: dict[str, str] | None = None, cursor_cli_ids: set[str] | None = None,
                 rename_lookup=None) -> None:
    """Give every session one display title, in this order:

    Claude: its /rename (custom-title record, else custom-title.json through
    session_brief.load_rename), then Claude Code's own generated title (ai-title),
    then the first prompt. Cursor: the chat name cursor-agent saved (skipping the
    default "New Agent"), then the first prompt. Last resort: the short id."""
    cursor_names = cursor_names or {}
    if rename_lookup is None and claude_root is not None:
        from orion.dev_universe.session_brief import load_rename

        def rename_lookup(sid: str, cwd: str | None) -> str | None:
            try:
                return load_rename(sid, claude_projects_root=claude_root, cwd=cwd)
            except Exception:  # noqa: BLE001 - a broken rename file must not drop the session
                return None
    for s in sessions:
        options: list[tuple[str, str | None]]
        if s.source == "cursor":
            s.cli_resumable = s.id in (cursor_cli_ids or set())
            options = [("cursor_name", cursor_names.get(s.id)), ("first_prompt", s.title)]
        else:
            s.headless = is_headless(s.entrypoint, s.scripted_prompt, s.title)
            rename = s.custom_title or (rename_lookup(s.id, s.cwd) if rename_lookup else None)
            options = [("rename", rename), ("claude_title", s.ai_title), ("first_prompt", s.title),
                       ("headless_prompt", f"headless: {s.scripted_prompt}" if s.headless and s.scripted_prompt else None)]
        for src, value in options:
            if value and value.strip():
                s.display_title, s.title_source = _clip(value, TITLE_CHARS), src
                break
        else:
            s.display_title, s.title_source = f"session {s.id[:8]}", "id"


def is_headless(entrypoint: str | None, scripted_prompt: str | None, typed_prompt: str | None,
                source: str = "claude") -> bool:
    """A scripted run (claude -p), such as Orion's PR keep-up. One predicate for the
    "headless:" title and for the sessions table's flag, badge, prompt clipping and Resume
    refusal, so the two can never disagree. Either signal is enough: Claude Code's
    entrypoint "sdk-cli", or a session whose only prompt is a scripted one (no typed prompt)."""
    if source == "cursor":
        return False
    return entrypoint == "sdk-cli" or bool(scripted_prompt and not typed_prompt)


def _top(counts: dict[str, int]) -> str | None:
    items = [(k, v) for k, v in counts.items() if v > 0]
    return sorted(items, key=lambda kv: (-kv[1], kv[0]))[0][0] if items else None


def pick_workstream(evidence: Counter[str] | dict[str, int], cwd: str | None, *,
                    edits: Counter[str] | dict[str, int] | None = None) -> str:
    """Where the session did its work. Edits decide when there are any. Without edits,
    the most-mentioned other worktree wins unless main has MAIN_DOMINANCE times its
    mentions (a session working on main that glanced at a worktree stays on main).
    Ties break by name so the answer is stable between runs."""
    edited = _top(dict(edits or {}))
    if edited:
        return edited
    other = _top({k: v for k, v in evidence.items() if k != "main"})
    if other and evidence.get("main", 0) < MAIN_DOMINANCE * evidence[other]:
        return other
    if not other and cwd:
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


def _parser_for(path: Path):
    from orion.dev_universe import cursor_sessions

    return cursor_sessions.parse_cursor_file if cursor_sessions.is_cursor_transcript(path) else parse_session_file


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
                rec = _parser_for(f)(f)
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
    out: dict[str, Any] = {"status": "ok", "error": None, "prs": {}, "issues": {}, "open_pr_count": None}
    try:
        for p in _gh_json(["pr", "list", "--state", "all", "--limit", "1500", "--json",
                           "number,title,state,isDraft,headRefName,url,updatedAt"]):
            out["prs"][int(p["number"])] = p
        # The full list is capped; open PRs get their own query so none are missed in Prime's count.
        out["open_pr_count"] = len(_gh_json(["pr", "list", "--state", "open", "--limit", "1000", "--json", "number"]))
        for i in _gh_json(["issue", "list", "--state", "all", "--limit", "2000", "--json",
                           "number,title,state,labels,url"]):
            i["labels"] = [lab.get("name") for lab in i.get("labels") or [] if isinstance(lab, dict)]
            out["issues"][int(i["number"])] = i
    except (OSError, RuntimeError, ValueError, subprocess.TimeoutExpired) as exc:
        out["status"] = "unavailable"
        out["error"] = str(exc)[:300]
    return out


def _worktree_branch_uncached(root: str) -> str | None:
    """Current branch of the worktree at root, or None when it is gone or unreadable."""
    path = Path(root)
    if not path.is_dir():
        return None
    try:
        proc = subprocess.run(["git", "-C", str(path), "branch", "--show-current"],
                              capture_output=True, text=True, timeout=10)
    except (OSError, subprocess.TimeoutExpired):
        return None
    if proc.returncode != 0:
        return None
    return proc.stdout.strip() or None


_BRANCH_CACHE: dict[str, tuple[float, str | None]] = {}
BRANCH_CACHE_SECONDS = 60.0


def worktree_branch(root: str) -> str | None:
    """Current branch of the worktree at root, cached for a minute. A rebuild poked by a
    new session runs one git call per worktree otherwise (about 2.5 s on athena)."""
    hit = _BRANCH_CACHE.get(root)
    if hit and time.time() - hit[0] < BRANCH_CACHE_SECONDS:
        return hit[1]
    value = _worktree_branch_uncached(root)
    _BRANCH_CACHE[root] = (time.time(), value)
    return value


def overlaps(sessions: list[SessionRecord], galaxy_of: dict[str, str], min_shared: int = 1) -> list[dict[str, Any]]:
    """Pairs of sessions in different galaxies that edited the same files. Two sessions in
    one lineage are one worker over time, so they never count as overlapping."""
    out = []
    sets = [(s, set(s.files)) for s in sessions if s.files]
    for i in range(len(sets)):
        a, fa = sets[i]
        for j in range(i + 1, len(sets)):
            b, fb = sets[j]
            if galaxy_of.get(a.id) == galaxy_of.get(b.id):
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


OVERLAP_BASELINE_TRIALS = 200
OVERLAP_DEAL_RETRIES = 50


def _hypergeom_tail(n_files: int, ka: int, kb: int) -> tuple[float, float]:
    """P(shared >= 1) and P(shared >= 2) when two sessions with ka and kb distinct files
    each pick their files uniformly from n_files distinct files (hypergeometric)."""
    if ka <= 0 or kb <= 0 or n_files <= 0:
        return 0.0, 0.0
    total = math.comb(n_files, kb)
    p0 = math.comb(n_files - ka, kb) / total
    p1 = ka * math.comb(n_files - ka, kb - 1) / total
    return max(0.0, 1.0 - p0), max(0.0, 1.0 - p0 - p1)


def overlap_baseline(sessions: list[SessionRecord], galaxy_of: dict[str, str],
                     trials: int = OVERLAP_BASELINE_TRIALS, seed: int = 0) -> dict[str, Any]:
    """Red-thread counts for THIS snapshot against a shuffled baseline, so the page can
    say whether one shared file, or two, is more common than chance today.

    Every session keeps how many files it edited, but the files are dealt out again at
    random from the same pool. If the real count is no higher than the shuffled one,
    threads at that level are chance, not shared work. Uses each session's full file
    list (the snapshot trims files to MAX_FILES_PER_SESSION; this does not). Fixed seed,
    so the same sessions give the same numbers. Reported, not gated.

    How a trial deals (issue #4675): sessions take their turn, biggest first. Each
    session draws its k files one at a time from what is left of the pool. If a draw
    gives a file this session already has, only that draw is retried, so no other
    session is dealt again. A real session edits a file once, so a doubled file would
    shrink the shuffled count. If a session cannot get k distinct files at all (the pool
    left over holds only files it already has), that trial is drawn per pair instead: each cross-galaxy pair gets a shared count from the
    hypergeometric chance of two sessions picking from the same distinct files.
    That fallback ignores how popular a file is, so it reads chance overlap as lower.
    "method" and "trials_hypergeometric" say how many trials used it."""
    sets = [(s.id, list(dict.fromkeys(s.files))) for s in sessions if s.files]
    levels = (1, 2)
    cross = [(i, j) for i in range(len(sets)) for j in range(i + 1, len(sets))
             if galaxy_of.get(sets[i][0]) != galaxy_of.get(sets[j][0])]

    def count_dealt(dealt: list[set]) -> dict[int, int]:
        counts = {m: 0 for m in levels}
        for i, j in cross:
            n = len(dealt[i] & dealt[j])
            for m in levels:
                if n >= m:
                    counts[m] += 1
        return counts

    seen = count_dealt([set(fs) for _, fs in sets])
    full_pool = [f for _, fs in sets for f in fs]
    n_files = len(set(full_pool))
    tails: dict[tuple[int, int], tuple[float, float]] = {}
    rng = random.Random(seed)

    def deal() -> list[set] | None:
        pool = list(full_pool)
        dealt: list[set] = [set() for _ in sets]
        # Biggest sessions first, ties in random order. Then the last turns go to small
        # sessions, and a one-file session can always take whatever file is left.
        order = sorted(range(len(sets)), key=lambda i: (-len(sets[i][1]), rng.random()))
        for idx in order:
            got: set = set()
            for _ in range(len(sets[idx][1])):
                pick = -1
                for _try in range(OVERLAP_DEAL_RETRIES):
                    p = rng.randrange(len(pool))
                    if pool[p] not in got:
                        pick = p
                        break
                if pick < 0:  # the pool left is mostly files this session already has
                    left = [p for p, f in enumerate(pool) if f not in got]
                    if not left:
                        return None
                    pick = left[rng.randrange(len(left))]
                got.add(pool[pick])
                pool[pick] = pool[-1]  # swap-remove: O(1), not O(pool)
                pool.pop()
            dealt[idx] = got
        return dealt

    def per_pair() -> dict[int, int]:
        counts = {m: 0 for m in levels}
        for i, j in cross:
            key = (len(sets[i][1]), len(sets[j][1]))
            if key not in tails:
                tails[key] = _hypergeom_tail(n_files, *key)
            ge1, ge2 = tails[key]
            u = rng.random()
            if u < ge1:
                counts[1] += 1
            if u < ge2:
                counts[2] += 1
        return counts

    null: dict[int, list[int]] = {m: [] for m in levels}
    fallback = 0
    for _ in range(trials):
        dealt = deal()
        if dealt is None:
            fallback += 1
            counts = per_pair()
        else:
            counts = count_dealt(dealt)
        for m, v in counts.items():
            null[m].append(v)
    method = "deal" if fallback == 0 else ("hypergeometric" if fallback == trials else "deal+hypergeometric")
    out: dict[str, Any] = {"status": "ok", "trials": trials, "seed": seed,
                           "method": method, "trials_hypergeometric": fallback}
    for m in levels:
        out[f"shared_ge_{m}"] = {"seen": seen[m], "shuffled_mean": round(sum(null[m]) / trials, 2),
                                 "p_shuffled_ge_seen": round(sum(v >= seen[m] for v in null[m]) / trials, 3)}
    return out


WORKTREE_BODY_MIN_EVIDENCE = 5


def _session_out(s: SessionRecord) -> dict[str, Any]:
    out = asdict(s)
    out["files_total"] = len(s.files)
    out["files"] = s.files[:MAX_FILES_PER_SESSION]
    return out


def _lineage_parents(s: SessionRecord) -> list[str]:
    """The sessions this one continues: derived-from records (compaction, fork) and the
    predecessor of a handoff."""
    out = [d["id"] for d in s.derived_from if d.get("id")]
    if s.handoff_from and s.handoff_from != s.id and s.handoff_from not in out:
        out.append(s.handoff_from)
    return out


def lineage_galaxies(sessions: list[SessionRecord]) -> list[dict[str, Any]]:
    """One galaxy per lineage: a session and every session it was derived from
    (compaction, fork) or took over from in a handoff, or that derives from it. Sessions
    outside the window are simply absent; their successors still form a galaxy of their own."""
    ids = {s.id for s in sessions}
    # Ancestors outside the window still anchor the lineage, so a galaxy keeps its id
    # (and its place on the map) when its oldest session ages out.
    has_parent = {s.id for s in sessions if _lineage_parents(s)}
    parent = {i: i for i in ids}
    for s in sessions:
        for d in _lineage_parents(s):
            parent.setdefault(d, d)

    def find(x: str) -> str:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for s in sessions:
        for d in _lineage_parents(s):
            a, b = find(s.id), find(d)
            if a != b:
                parent[max(a, b)] = min(a, b)
    groups: dict[str, list[SessionRecord]] = {}
    roots_of: dict[str, set[str]] = {}
    for node in parent:
        r = find(node)
        if node not in has_parent:
            roots_of.setdefault(r, set()).add(node)
    for s in sessions:
        groups.setdefault(find(s.id), []).append(s)
    out = []
    for key, members in groups.items():
        anchor = min(roots_of.get(key) or {m.id for m in members})
        members.sort(key=lambda s: s.first_at or "")
        newest = max(members, key=lambda s: s.last_at or "")
        named = newest.display_title if newest.title_source not in (None, "id") else None
        label = newest.workstream if newest.workstream != "main" else (
            named or newest.title or f"new session {newest.id[:8]}")
        out.append({
            "id": f"galaxy:{anchor}",
            "label": _clip(label, 60),
            "source": newest.source,
            "workstream": newest.workstream,
            "sessions": [m.id for m in members],
            "last_at": newest.last_at,
        })
    out.sort(key=lambda g: g["last_at"] or "", reverse=True)
    return out


COORDINATION_LOG = "log.jsonl"
# Only events whose line holds one of these shape the map. Every line is parsed, so a
# garbled line is always counted.
# "handoff" does not match "handoff_refused": the next character is "_", not a quote.
_COORD_NEEDLES = (b'"handoff"', b'"handoff_refused"', b'"successor_stopped"', b'"session_bound"', b'"tangent_')
TANGENT_RESOLVE_HELP = 'scripts/universe tangent resolve {id} --built <PR> | --filed <issue> | --killed "<reason>"'


def read_coordination(state_dir: Path) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Handoff, session_bound and tangent events from the control plane's coordination log
    in state_dir, and what the read found. A missing log is status "missing", not an error.
    A line that is not one JSON object is counted in bad_lines and skipped. A last line with
    no newline is a write still in progress: it is left for the next build (partial_tail)."""
    path = state_dir / COORDINATION_LOG
    stats: dict[str, Any] = {"status": "ok", "path": str(path), "lines": 0, "events": 0, "bad_lines": 0,
                             "partial_tail": 0}
    try:
        data = path.read_bytes()
    except FileNotFoundError:
        stats["status"] = "missing"
        return [], stats
    except OSError as exc:
        stats["status"] = "unreadable"
        stats["error"] = str(exc)[:300]
        return [], stats
    end = data.rfind(b"\n")
    if end + 1 < len(data) and data[end + 1:].strip():
        stats["partial_tail"] = 1
    events: list[dict[str, Any]] = []
    for raw in data[: end + 1].splitlines():
        raw = raw.strip()
        if not raw:
            continue
        stats["lines"] += 1
        try:
            obj = json.loads(raw)
        except ValueError:
            stats["bad_lines"] += 1
            continue
        if not isinstance(obj, dict):
            stats["bad_lines"] += 1
            continue
        if any(n in raw for n in _COORD_NEEDLES):
            events.append(obj)
    stats["events"] = len(events)
    return events, stats


def handoff_edges(events: list[dict[str, Any]]) -> dict[str, str]:
    """successor session id -> predecessor session id. A handoff event names its spawn id;
    the successor's SessionStart hook logs session_bound {spawn_id, session_id}."""
    from orion.dev_universe.control.handoff import spawn_bindings

    bound = spawn_bindings(events)
    out: dict[str, str] = {}
    for e in events:
        if e.get("kind") != "handoff":
            continue
        succ, pred = bound.get(e.get("spawn_id")), e.get("from_session")
        if isinstance(succ, str) and isinstance(pred, str) and pred and succ != pred:
            out.setdefault(succ, pred)
    return out


def latest_refusals(events: list[dict[str, Any]]) -> dict[str, str]:
    """predecessor session id -> reason of the latest handoff_refused nothing later cleared.
    A later successful handoff, or a later successor_stopped, drops it. A session with no
    current refusal is absent, so the key is not written onto unrelated sessions."""
    out: dict[str, str] = {}
    for e in events:
        sid = e.get("from_session")
        if not isinstance(sid, str) or not sid:
            continue
        kind = e.get("kind")
        if kind == "handoff_refused":
            reason = e.get("reason")
            if isinstance(reason, str) and reason:
                out[sid] = reason
        elif kind in ("handoff", "successor_stopped"):
            out.pop(sid, None)
    return out


def _galaxy_for(sid: str, galaxy_of: dict[str, str], successors: dict[str, str], galaxy_ids: set[str],
                depth: int = 0) -> str | None:
    """The galaxy a session belongs to. A session outside the window has none of its own,
    but its lineage may still be on the map: through a handoff successor that is in the
    window, or as the anchor of a galaxy (galaxy:<id>)."""
    if sid in galaxy_of:
        return galaxy_of[sid]
    if depth < 20:
        for succ, pred in successors.items():
            if pred == sid:
                g = _galaxy_for(succ, galaxy_of, successors, galaxy_ids, depth + 1)
                if g:
                    return g
    return f"galaxy:{sid}" if f"galaxy:{sid}" in galaxy_ids else None


def tangent_bodies(events: list[dict[str, Any]], galaxy_of: dict[str, str] | None = None,
                   successors: dict[str, str] | None = None, galaxy_ids: set[str] | None = None) -> list[dict[str, Any]]:
    """One body per open tangent (control/tangents.py's reducer). A resolved tangent is
    absent: it left the map. sessions = parked_by. galaxies: the galaxy of each session that
    parked it (also for a parker outside the window whose lineage is still on the map), so
    the page threads the body to every one of them. parent and children are body ids of
    open sub-ideas."""
    galaxy_of, successors, galaxy_ids = galaxy_of or {}, successors or {}, galaxy_ids or set()
    from orion.dev_universe.control import tangents as tangents_mod

    state = tangents_mod.reduce(events)
    open_t = tangents_mod.open_tangents(state)
    children: dict[str, list[str]] = {}
    for t in open_t:
        if t.get("parent"):
            children.setdefault(t["parent"], []).append(f"tangent:{t['id']}")
    out = []
    for t in open_t:
        out.append({
            "id": f"tangent:{t['id']}", "kind": "tangent", "tangent_id": t["id"], "title": t["title"],
            "parked_by": list(t["parked_by"]), "sessions": list(t["parked_by"]),
            "galaxies": list(dict.fromkeys(g for g in (_galaxy_for(s, galaxy_of, successors, galaxy_ids)
                                                       for s in t["parked_by"]) if g)),
            "parent": f"tangent:{t['parent']}" if t.get("parent") else None,
            "children": children.get(t["id"], []), "sources": list(t["sources"]),
            "lineages": list(t["lineages"]), "parked_at": t.get("parked_at"),
            "resolve": TANGENT_RESOLVE_HELP.format(id=t["id"]),
        })
    return out


def build_snapshot(sessions: list[SessionRecord], gh: dict[str, Any], *, stats: dict[str, int],
                   window_days: float, branch_of=None, now: datetime | None = None,
                   coordination: tuple[list[dict[str, Any]], dict[str, Any]] | None = None) -> dict[str, Any]:
    """coordination: (events, stats) from read_coordination, or None when not read."""
    branch_of = branch_of or worktree_branch
    coord_events, coord_stats = coordination or ([], {"status": "not_read"})
    successors = handoff_edges(coord_events)
    for s in sessions:
        s.handoff_from = successors.get(s.id)
    now = now or datetime.now(timezone.utc)
    _branches: dict[str, str | None] = {}

    def branch_of_cached(root: str) -> str | None:
        if root not in _branches:
            _branches[root] = branch_of(root)
        return _branches[root]

    # A headless run (a PR keep-up run, say) opens with the same boilerplate every time; the
    # PR it worked on says more. Needs GitHub titles, so it happens here, not in apply_titles.
    for s in sessions:
        if s.title_source == "headless_prompt" and s.prs:
            n = s.prs[0]
            pr_title = (gh["prs"].get(n) or {}).get("title")
            s.display_title = _clip(f"headless: PR #{n} {pr_title or ''}".strip(), TITLE_CHARS)
            s.title_source = "headless_pr"
    galaxies = lineage_galaxies(sessions)
    galaxy_of = {sid: g["id"] for g in galaxies for sid in g["sessions"]}

    bodies: dict[str, dict[str, Any]] = {}

    def body(bid: str, **kw: Any) -> dict[str, Any]:
        b = bodies.setdefault(bid, {"id": bid, "sessions": [], **kw})
        return b

    for s in sessions:
        for name, weight in s.workstream_evidence.items():
            if name == "main" or weight < WORKTREE_BODY_MIN_EVIDENCE:
                continue
            root = s.worktree_roots.get(name) or f"{REPO_PARENT}/{REPO_NAME}-{name}"
            b = body(f"worktree:{name}", kind="worktree", name=name, title=name, path=root,
                     branch=branch_of_cached(root))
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
    for t in tangent_bodies(coord_events, galaxy_of, successors, {g["id"] for g in galaxies}):
        bodies[t["id"]] = t

    open_issues = [i for i in gh["issues"].values() if i.get("state") == "OPEN"]
    # Repo state this builder fetched from GitHub. It is nobody's work: not Prime's, not any
    # session's. It lives apart from `prime` so a reader can drop Prime-attributed content
    # while Prime is not running without also dropping these real counts.
    repo = {
        "source": "github",
        "status": gh["status"],
        "fetched_at": now.isoformat(),
        "open_issues": len(open_issues) if gh["status"] == "ok" else None,
        "needs_juniper": sum(1 for i in open_issues if "needs-juniper" in (i.get("labels") or [])) if gh["status"] == "ok" else None,
        "open_prs": gh.get("open_pr_count") if gh["status"] == "ok" else None,
    }
    prime = {
        "id": "prime",
        "status": "not_running",
        "note": "Claude Prime does not exist yet. Nothing on this node is Prime's own work.",
    }
    refusals = latest_refusals(coord_events)
    session_rows = []
    for s in sorted(sessions, key=lambda s: s.last_at or "", reverse=True):
        row = _session_out(s)
        reason = refusals.get(s.id)
        # On the output dict only. SessionRecord is what the parse cache stores, and a new
        # field there breaks an older reader that builds SessionRecord(**rec).
        if reason:
            row["handoff_refused"] = reason
        session_rows.append(row)
    return {
        "schema": SCHEMA,
        "built_at": now.isoformat(),
        "window_days": window_days,
        "sources": {"transcripts": stats, "github": {"status": gh["status"], "error": gh["error"]},
                    "coordination_log": coord_stats},
        "prime": prime,
        "repo": repo,
        "galaxies": galaxies,
        "sessions": session_rows,
        "bodies": sorted(bodies.values(), key=lambda b: b["id"]),
        "overlaps": overlaps(sessions, galaxy_of),
        "overlap_baseline": overlap_baseline(sessions, galaxy_of),
    }


def _live_now() -> dict[str, dict[str, Any]]:
    """Interactive sessions running right now, by id. A session that just started has no
    prompt (and maybe no transcript) yet but still belongs on the map."""
    try:
        from orion.dev_universe.live import live_sessions
        return {s["session_id"]: s for s in live_sessions()["sessions"] if s.get("kind") == "interactive"}
    except Exception:  # noqa: BLE001 - live state is optional here; the map still builds
        return {}


def live_placeholder(live: dict[str, Any], now: datetime) -> SessionRecord:
    started = live.get("started_at")
    first = (datetime.fromtimestamp(started / 1000, timezone.utc).isoformat()
             if isinstance(started, (int, float)) else now.isoformat())
    rec = SessionRecord(id=live["session_id"], transcript_path="", cwd=live.get("cwd"),
                        first_at=first, last_at=now.isoformat(), transcript_missing=True)
    rec.workstream = pick_workstream({}, rec.cwd)
    rec.display_title, rec.title_source = (live.get("name") or f"new session {rec.id[:8]}"), "live_name" if live.get("name") else "id"
    return rec


def cached_github(state_dir: Path, max_age: float, fetch=None) -> dict[str, Any]:
    """GitHub titles and states, reused from state_dir/github.json while younger than
    max_age seconds. A rebuild poked by a new session must not wait on three gh calls.
    Only a successful fetch is reused; a failure is fetched again next time."""
    fetch = fetch or fetch_github
    path = state_dir / "github.json"
    if max_age > 0:
        try:
            if time.time() - path.stat().st_mtime < max_age:
                data = json.loads(path.read_text())
                if data.get("status") == "ok":
                    data["prs"] = {int(k): v for k, v in (data.get("prs") or {}).items()}
                    data["issues"] = {int(k): v for k, v in (data.get("issues") or {}).items()}
                    return data
        except (OSError, ValueError, AttributeError):
            pass
    gh = fetch()
    if gh.get("status") == "ok":
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(gh))
        tmp.replace(path)
    return gh


def run(*, root: Path = DEFAULT_PROJECTS_ROOT, project_glob: str = DEFAULT_PROJECT_GLOB,
        state_dir: Path = DEFAULT_STATE_DIR, window_days: float = 14.0, github: bool = True,
        live: dict[str, dict[str, Any]] | None = None, cursor_root: Path | None = DEFAULT_CURSOR_ROOT,
        cursor_chats: Path | None = DEFAULT_CURSOR_CHATS, github_max_age: float = 0.0) -> dict[str, Any]:
    from orion.dev_universe import cursor_sessions

    state_dir.mkdir(parents=True, exist_ok=True)
    cache_path = state_dir / "parse-cache.json"
    cache = load_cache(cache_path)
    since = time.time() - window_days * 86400
    files = list(iter_session_files(root, project_glob, since))
    if cursor_root is not None:
        files += list(cursor_sessions.iter_cursor_files(cursor_root, project_glob, since))
    sessions, stats = parse_all(files, cache)
    stats["cursor_files"] = sum(1 for f in files if cursor_sessions.is_cursor_transcript(f))
    chats = cursor_sessions.load_cursor_chats(cursor_chats) if cursor_chats is not None else {}
    apply_titles(sessions, claude_root=root, cursor_names={k: v for k, v in chats.items() if v},
                 cursor_cli_ids=set(chats))
    # Sessions with no typed prompt and no work are harness noise (e.g. a hook-only run),
    # unless they are running right now.
    live = _live_now() if live is None else live
    sessions = [s for s in sessions if s.human_turns or s.files or s.prs or s.id in live]
    have = {s.id for s in sessions}
    now = datetime.now(timezone.utc)
    sessions += [live_placeholder(v, now) for k, v in live.items() if k not in have]
    tmp = cache_path.with_suffix(".tmp")
    tmp.write_text(json.dumps(cache))
    tmp.replace(cache_path)
    gh = (cached_github(state_dir, github_max_age) if github
          else {"status": "skipped", "error": None, "prs": {}, "issues": {}})
    snap = build_snapshot(sessions, gh, stats=stats, window_days=window_days,
                          coordination=read_coordination(state_dir))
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
