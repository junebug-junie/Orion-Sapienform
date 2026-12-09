"""Handoff pages: the short page a session writes before a fresh session takes over.

A page has frontmatter (lineage, from_session, to_session, written_at, worktree, prs) and
five sections. "Suggested but not done" holds the tangents, one per line:

    - new: <title>                 parks a new tangent
    - t-3f9a1c: <title>            seconds an open tangent (by id only)
      - sub: <title>               a sub-idea of the line above (indented)

Any line may end with " — transcript:<session>#<uuid>", a pointer into the transcript.
After a handoff the control plane writes each new idea's id into the page: '- new:' becomes
'- t-<id>:' and '  - sub:' becomes '  - t-<id>:'. An indented t-<id> line seconds that id.
HTML comments are ignored, so the template lists the lineage's open tangents in one.
A page that misses a section, or has a tangent line that does not parse, is refused
with the reason. No word matching anywhere.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

SECTIONS = ("Doing", "Done (with evidence: commit, test, PR)", "Open", "Suggested but not done", "Read first")
TANGENT_SECTION = "Suggested but not done"
# A sanity cap on the page file. The successor is not sent the page text: its first prompt
# names the page path, so the page size is not bound by tmux's command limit.
MAX_PAGE_BYTES = 64 * 1024
LINEAGE_RE = re.compile(r"^[A-Za-z0-9_.-]{1,80}$")
FRONTMATTER_KEYS = ("lineage", "from_session", "to_session", "written_at", "worktree", "prs")

_SUFFIX = r"(?:\s+(?:—|--)\s+transcript:(?P<sess>[0-9A-Za-z_-]+)#(?P<uuid>[0-9A-Za-z_-]+))?\s*$"
_NEW_RE = re.compile(r"^- new:\s+(?P<title>\S.*?)" + _SUFFIX)
_SECOND_RE = re.compile(r"^- (?P<id>t-[0-9a-f]{6}):(?:\s+(?P<title>.*?))?" + _SUFFIX)
_SUB_RE = re.compile(r"^ {2,}- sub:\s+(?P<title>\S.*?)" + _SUFFIX)
_SUB_SECOND_RE = re.compile(r"^ {2,}- (?P<id>t-[0-9a-f]{6}):(?:\s+(?P<title>.*?))?" + _SUFFIX)
_COMMENT_RE = re.compile(r"<!--.*?-->", re.DOTALL)


class HandoffError(ValueError):
    pass


def split_frontmatter(text: str) -> tuple[dict[str, Any], str]:
    lines = text.split("\n")
    if not lines or lines[0].strip() != "---":
        raise HandoffError("the page must start with a --- frontmatter block")
    for i in range(1, len(lines)):
        if lines[i].strip() == "---":
            break
    else:
        raise HandoffError("the frontmatter block has no closing ---")
    meta: dict[str, Any] = {}
    for raw in lines[1:i]:
        if not raw.strip():
            continue
        key, sep, value = raw.partition(":")
        if not sep:
            raise HandoffError(f"frontmatter line does not parse: {raw.strip()!r}")
        key, value = key.strip(), value.strip()
        if key == "prs":
            inner = value.strip("[]").strip()
            try:
                meta["prs"] = [int(x.strip().lstrip("#")) for x in inner.split(",") if x.strip()]
            except ValueError:
                raise HandoffError(f"prs must be a list of numbers, got {value!r}") from None
        else:
            meta[key] = value
    return meta, "\n".join(lines[i + 1:])


def split_sections(body: str) -> dict[str, list[str]]:
    out: dict[str, list[str]] = {}
    current: str | None = None
    for line in body.split("\n"):
        if line.startswith("## "):
            current = line[3:].strip()
            if current in out:
                raise HandoffError(f"section appears twice: ## {current}")
            out[current] = []
        elif current is not None:
            out[current].append(line)
    return out


def _source(m: re.Match) -> str | None:
    return f"{m.group('sess')}#{m.group('uuid')}" if m.group("sess") else None


def parse_tangent_lines(lines: list[str]) -> list[dict[str, Any]]:
    """[{op: new|second, id?, title, source, subs: [{title, source}]}]. Raises HandoffError."""
    items: list[dict[str, Any]] = []
    for n, line in enumerate(lines, 1):
        if not line.strip():
            continue
        m = _SUB_RE.match(line)
        if m:
            if not items:
                raise HandoffError(f"tangent line {n}: a sub: line needs a new: or t-<id>: line above it")
            items[-1]["subs"].append({"title": m.group("title").strip(), "source": _source(m)})
            continue
        m = _NEW_RE.match(line)
        if m:
            items.append({"op": "new", "title": m.group("title").strip(), "source": _source(m), "subs": []})
            continue
        m = _SECOND_RE.match(line) or _SUB_SECOND_RE.match(line)
        if m:
            items.append({"op": "second", "id": m.group("id"), "title": (m.group("title") or "").strip(),
                          "source": _source(m), "subs": []})
            continue
        raise HandoffError(f"tangent line {n} does not parse: {line.strip()!r}. "
                           "Use '- new: <idea>', '- t-<id>: <idea>' or an indented '  - sub: <idea>'.")
    return items


def validate(text: str, *, open_ids: set[str] | None = None) -> dict[str, Any]:
    """{meta, sections, tangents} for a good page; HandoffError with the reason otherwise.
    open_ids: tangents a t-<id> line may second (unknown or resolved ids are refused)."""
    if not isinstance(text, str) or not text.strip():
        raise HandoffError("the page is empty")
    size = len(text.encode())
    if size > MAX_PAGE_BYTES:
        raise HandoffError(f"the page is {size} bytes; the limit is {MAX_PAGE_BYTES}")
    meta, body = split_frontmatter(text)
    for key in ("lineage", "from_session"):
        if not meta.get(key):
            raise HandoffError(f"frontmatter needs {key}")
    if not LINEAGE_RE.match(str(meta["lineage"])):
        raise HandoffError(f"lineage {meta['lineage']!r} must be letters, digits, '.', '_' or '-'")
    sections = split_sections(strip_comments(body))
    missing = [s for s in SECTIONS if s not in sections]
    if missing:
        raise HandoffError("missing section: " + ", ".join(f"## {s}" for s in missing))
    tangents = parse_tangent_lines(sections[TANGENT_SECTION])
    if open_ids is not None:
        for t in tangents:
            if t["op"] == "second" and t["id"] not in open_ids:
                raise HandoffError(f"{t['id']} is not an open tangent; use '- new:' for a new idea")
    return {"meta": meta, "sections": sections, "tangents": tangents}


HANDOFF_INSTRUCTION = (
    "Finish the step you are on, then hand off to a fresh session: run "
    "`scripts/universe handoff new` from your worktree's root, fill every section of the page it "
    "prints, list each idea you did not build under '## Suggested but not done', then run "
    "`scripts/universe handoff submit <page path>`."
)


def strip_comments(text: str) -> str:
    """HTML comments removed, keeping their newlines, so line n of the result is line n of the input."""
    return _COMMENT_RE.sub(lambda m: "\n" * m.group(0).count("\n"), text)


def assign_ids(text: str, ids: list[str]) -> str:
    """Write ids into the page's '- new:' and '  - sub:' lines, in page order, so the successor
    sees 't-<id>:' lines it can second. It reads the page the way validate does: a line or a
    '## ' heading inside an HTML comment does not count."""
    try:
        _, body = split_frontmatter(text)
    except HandoffError:
        return text
    lines = text.split("\n")
    start = len(lines) - len(body.split("\n"))
    seen = strip_comments(body).split("\n")
    k, in_section = 0, False
    for n, line in enumerate(seen):
        if line.startswith("## "):
            in_section = line[3:].strip() == TANGENT_SECTION
            continue
        if not in_section or k >= len(ids):
            continue
        real = lines[start + n]
        # Each parsed new: or sub: line takes the next id, even when an inline comment
        # stops the rewrite, so the ids stay in step with the parse.
        if _NEW_RE.match(line):
            if real.startswith("- new:"):
                lines[start + n] = f"- {ids[k]}:" + real[len("- new:"):]
            k += 1
        elif _SUB_RE.match(line):
            indent = real[: len(real) - len(real.lstrip(" "))]
            if real[len(indent):].startswith("- sub:"):
                lines[start + n] = f"{indent}- {ids[k]}:" + real[len(indent) + len("- sub:"):]
            k += 1
    return "\n".join(lines)


def spawn_bindings(events: list[dict]) -> dict[str, str]:
    """spawn id -> session id, from session_bound events (first wins)."""
    out: dict[str, str] = {}
    for e in events:
        if e.get("kind") == "session_bound" and e.get("spawn_id") and e.get("session_id"):
            out.setdefault(e["spawn_id"], e["session_id"])
    return out


def lineage_of(events: list[dict], session_id: str) -> str:
    """The lineage a session belongs to: its handoff's lineage when it was spawned by one,
    else a new lineage named by the session id."""
    bound = spawn_bindings(events)
    for e in events:
        if e.get("kind") == "handoff" and e.get("lineage") and bound.get(e.get("spawn_id")) == session_id:
            return str(e["lineage"])
    return session_id


def render_template(*, lineage: str, from_session: str, written_at: str, worktree: str, prs: list[int],
                    open_tangents: list[dict[str, Any]]) -> str:
    listed = "\n".join(f"  - {t['id']}: {t['title']}" + (f" (sub of {t['parent']})" if t.get("parent") else "")
                       for t in open_tangents) or "  (none)"
    return f"""---
lineage: {lineage}
from_session: {from_session}
to_session: pending
written_at: {written_at}
worktree: {worktree}
prs: [{", ".join(str(p) for p in prs)}]
---
## Doing

## Done (with evidence: commit, test, PR)

## Open

## Suggested but not done
<!--
One idea per line. Ideas you had but did not build. Do not drop them.
  - new: <idea> — transcript:<session>#<message uuid>
  - t-<id>: <idea>        (this idea is already open: say you agree)
    - sub: <smaller idea> (indented under either line)
Open tangents in this lineage:
{listed}
-->

## Read first
"""


def next_page_path(state: Path, lineage: str) -> Path:
    if not LINEAGE_RE.match(lineage):
        raise HandoffError(f"bad lineage {lineage!r}")
    folder = state / "handoff" / lineage
    nums = [int(p.stem) for p in folder.glob("*.md") if p.stem.isdigit()] if folder.is_dir() else []
    return folder / f"{max(nums, default=0) + 1}.md"
