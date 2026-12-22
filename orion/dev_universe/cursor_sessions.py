"""Cursor agent sessions, parsed into the same SessionRecord shape as Claude sessions.

Cursor writes one transcript per chat on this host:

    ~/.cursor/projects/<slug>/agent-transcripts/<chat id>/<chat id>.jsonl

The slug is the workspace folder with "/" turned into "-" (mnt-scripts-Orion-Sapienform is
/mnt/scripts/Orion-Sapienform). The chat folder may also hold compaction/ and subagents/;
those are not separate sessions and are not read.

Lines look like:

    {"role": "user", "message": {"content": [{"type": "text", "text": "<timestamp>...</timestamp>\n<user_query>...</user_query>"}]}}
    {"role": "assistant", "message": {"content": [{"type": "text", ...}, {"type": "tool_use", "name": "StrReplace", "input": {...}}]}}
    {"type": "turn_ended", ...}

Only the text inside <user_query> counts as Juniper's prompt. Text Cursor injects after a
background task ("Briefly inform the user about the task result ...") is not a prompt.
There are no tool results, timestamps per line, or model names in these files: the start
time is the first <timestamp> (local time with its UTC offset), the last activity is the
file's mtime, and the model stays unknown.

Chat names live in ~/.cursor/chats/<hash>/<chat id>/store.db, table meta, as hex-encoded
JSON ({"agentId", "name", ...}). Only chats cursor-agent (the CLI) made have one, so only
those can be resumed with `cursor-agent --resume <id>`. Chats made in the Cursor app have
a transcript but no store.db here.

Like the Claude format, this is Cursor's internal format, not a contract: every field is
read defensively and a line that does not parse is counted, never fatal.
"""

from __future__ import annotations

import json
import os
import re
import sqlite3
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Iterable

from orion.dev_universe.snapshot import SessionRecord, WorkEvidence, _clip

_USER_QUERY_RE = re.compile(r"<user_query>\s*(.*?)\s*</user_query>", re.DOTALL)
_TIMESTAMP_RE = re.compile(r"<timestamp>\s*(.*?)\s*</timestamp>", re.DOTALL)
# "Monday, Dec 7, 2026, 6:59 PM (UTC-7)"
_CURSOR_TIME_RE = re.compile(
    r"^\w+, (?P<mon>[A-Za-z]{3})[a-z]*\.? (?P<day>\d{1,2}), (?P<year>\d{4}), (?P<h>\d{1,2}):(?P<m>\d{2}) "
    r"(?P<ampm>AM|PM) \(UTC(?:(?P<sign>[+-])(?P<oh>\d{1,2})(?::?(?P<om>\d{2}))?)?\)$"
)
_MONTHS = {m: i for i, m in enumerate(("Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"), 1)}
# Prompts Cursor writes itself when a background task ends. They are not Juniper's words.
INJECTED_PREFIXES = (
    "Briefly inform the user about the task result",
    "Perform any necessary follow-up actions in response",
)
_EDIT_TOOLS = {"Write", "StrReplace", "Edit", "MultiEdit", "ApplyPatch", "EditNotebook", "Delete"}
_PATH_KEYS = ("path", "file_path", "target_file", "target_notebook")
_PR_URL_RE = re.compile(r"github\.com/junebug-junie/Orion-Sapienform/pull/(\d+)")
_ISSUE_URL_RE = re.compile(r"github\.com/junebug-junie/Orion-Sapienform/issues/(\d+)")
_GH_PR_CMD_RE = re.compile(r"\bgh pr (?:create|view|ready|edit|comment|checks|merge|diff|close|reopen) (\d+)\b")
_PR_FLAG_RE = re.compile(r"--pr[ =](\d+)\b")
DEFAULT_CHAT_NAME = "New Agent"


def is_cursor_transcript(path: Path) -> bool:
    return path.parent.parent.name == "agent-transcripts" and path.stem == path.parent.name


def _existing_path(tokens: list[str], base: str = "/", isdir=os.path.isdir) -> str | None:
    """The first existing folder whose path, with "/" and "-" both turned into "-", is the slug.
    Cursor's slug cannot be undone by string rules alone (a folder name may hold "-")."""
    if not tokens:
        return base
    for k in range(1, len(tokens) + 1):
        candidate = os.path.join(base, "-".join(tokens[:k]))
        if isdir(candidate):
            found = _existing_path(tokens[k:], candidate, isdir)
            if found:
                return found
    return None


def slug_to_cwd(slug: str, isdir=os.path.isdir) -> str | None:
    """The workspace folder for a project slug. An existing folder that matches wins. When
    none exists (a removed worktree), /mnt/scripts/<rest> is kept for mnt-scripts-* slugs, so
    Resume can say the folder is gone; any other shape is None rather than a guess."""
    found = _existing_path(slug.split("-"), "/", isdir) if slug else None
    if found and found != "/":
        return found
    if slug.startswith("mnt-scripts-"):
        return "/mnt/scripts/" + slug[len("mnt-scripts-"):]
    return None


def iter_cursor_files(root: Path, project_glob: str, since_epoch: float) -> Iterable[Path]:
    for proj in sorted(root.glob(project_glob)):
        tdir = proj / "agent-transcripts"
        if not tdir.is_dir():
            continue
        for chat in sorted(tdir.iterdir()):
            f = chat / f"{chat.name}.jsonl"
            try:
                if f.is_file() and f.stat().st_mtime >= since_epoch:
                    yield f
            except OSError:
                continue


def parse_cursor_time(text: str) -> str | None:
    """ISO UTC time for Cursor's "<weekday>, <Mon> <d>, <yyyy>, <h>:<mm> <AM|PM> (UTC<offset>)"."""
    m = _CURSOR_TIME_RE.match(text.strip())
    if not m or m.group("mon")[:3].title() not in _MONTHS:
        return None
    hour = int(m.group("h")) % 12 + (12 if m.group("ampm") == "PM" else 0)
    offset = timedelta(hours=int(m.group("oh") or 0), minutes=int(m.group("om") or 0))
    if m.group("sign") == "-":
        offset = -offset
    try:
        local = datetime(int(m.group("year")), _MONTHS[m.group("mon")[:3].title()], int(m.group("day")),
                         hour, int(m.group("m")), tzinfo=timezone(offset))
    except ValueError:
        return None
    return local.astimezone(timezone.utc).isoformat()


def _text_of(content) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "\n".join(str(c.get("text", "")) for c in content if isinstance(c, dict) and c.get("type") == "text")
    return ""


def typed_prompt(content) -> str | None:
    """Juniper's prompt in one user line, or None for injected or empty text."""
    m = _USER_QUERY_RE.search(_text_of(content))
    if not m:
        return None
    text = m.group(1).strip()
    if not text or text.startswith(INJECTED_PREFIXES):
        return None
    return text


def parse_cursor_file(path: Path) -> SessionRecord:
    """One pass over one Cursor transcript. Never raises on content; counts bad lines."""
    slug = path.parent.parent.parent.name
    rec = SessionRecord(id=path.stem, transcript_path=str(path), source="cursor", cwd=slug_to_cwd(slug))
    work = WorkEvidence()
    prs: dict[int, None] = {}
    issues: dict[int, None] = {}
    issue_create_seen = False
    with path.open("r", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                rec.bad_lines += 1
                continue
            if not isinstance(obj, dict):
                rec.bad_lines += 1
                continue
            role = obj.get("role")
            msg = obj.get("message") if isinstance(obj.get("message"), dict) else {}
            content = msg.get("content")
            if role == "user":
                text = _text_of(content)
                if rec.first_at is None:
                    t = _TIMESTAMP_RE.search(text)
                    if t:
                        rec.first_at = parse_cursor_time(t.group(1))
                prompt = typed_prompt(content)
                if prompt:
                    rec.human_turns += 1
                    if rec.title is None:
                        rec.title = _clip(prompt)
                    rec.last_prompt = _clip(prompt)
            elif role == "assistant" and isinstance(content, list):
                if any(isinstance(i, dict) and i.get("type") == "text" for i in content):
                    rec.assistant_turns += 1
                for item in content:
                    if not isinstance(item, dict):
                        continue
                    if item.get("type") == "text":
                        said = str(item.get("text") or "")
                        for n in _PR_URL_RE.findall(said):
                            prs[int(n)] = None
                        if issue_create_seen:
                            for n in _ISSUE_URL_RE.findall(said):
                                issues[int(n)] = None
                        continue
                    if item.get("type") != "tool_use":
                        continue
                    inp = item.get("input") if isinstance(item.get("input"), dict) else {}
                    if item.get("name") in _EDIT_TOOLS:
                        for k in _PATH_KEYS:
                            if isinstance(inp.get(k), str):
                                work.edit(inp[k], rec.cwd)
                                break
                        continue
                    flat = " ".join(str(v) for v in inp.values() if isinstance(v, (str, int, float)))
                    work.mention(flat)
                    for rx in (_GH_PR_CMD_RE, _PR_FLAG_RE, _PR_URL_RE):
                        for n in rx.findall(flat):
                            prs[int(n)] = None
                    if "gh issue create" in flat:
                        issue_create_seen = True
    try:
        rec.last_at = datetime.fromtimestamp(path.stat().st_mtime, timezone.utc).isoformat()
    except OSError:
        pass
    if rec.first_at is None or (rec.last_at and rec.first_at > rec.last_at):
        rec.first_at = rec.first_at or rec.last_at
    rec.prs = sorted(prs)
    rec.issues_filed = sorted(issues)
    work.finish(rec)
    return rec


def _decode_meta(value) -> dict | None:
    try:
        raw = value if isinstance(value, (bytes, bytearray)) else bytes.fromhex(str(value))
        if not raw.lstrip().startswith(b"{"):
            raw = bytes.fromhex(raw.decode())
        data = json.loads(raw)
    except (ValueError, UnicodeDecodeError):
        return None
    return data if isinstance(data, dict) else None


def load_cursor_chats(chats_root: Path) -> dict[str, str | None]:
    """chat id -> chat name (None for the default "New Agent") for every chat cursor-agent
    saved. A chat in this map can be resumed with cursor-agent; others cannot."""
    out: dict[str, str | None] = {}
    for db in sorted(chats_root.glob("*/*/store.db")) if chats_root.is_dir() else []:
        rows = None
        # A WAL-mode database with no -shm file beside it cannot open read-only (SQLite
        # would have to create the -shm file). immutable=1 reads it without that file.
        for mode in ("mode=ro", "immutable=1"):
            try:
                con = sqlite3.connect(f"file:{db}?{mode}", uri=True, timeout=1)
                try:
                    rows = con.execute("SELECT value FROM meta").fetchall()
                finally:
                    con.close()
                break
            except sqlite3.Error:
                continue
        if rows is None:
            continue
        for (value,) in rows:
            data = _decode_meta(value)
            if not data or not data.get("agentId"):
                continue
            name = str(data.get("name") or "").strip()
            out[str(data["agentId"])] = None if not name or name == DEFAULT_CHAT_NAME else name
    return out
