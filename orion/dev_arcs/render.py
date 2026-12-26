"""Plain lines for the daily work-in-play page."""
from __future__ import annotations

from typing import Any


def _filename(spec: Any) -> str:
    text = str(spec or "")
    return text.rsplit("/", 1)[-1] if text else ""


def _source_unread(sources: dict[str, Any], name: str) -> tuple[bool, str]:
    src = sources.get(name) or {}
    if str(src.get("status") or "") == "UNREAD":
        return True, str(src.get("reason") or "")
    return False, ""


def _pr_line(pr: dict[str, Any]) -> str:
    number = pr.get("number")
    title = pr.get("title") or ""
    state = pr.get("state") or ""
    bits = [f"PR #{number}", str(title), str(state)]
    merged_at = pr.get("merged_at")
    if merged_at:
        bits.append(str(merged_at)[:10])
    return "  ".join(bit for bit in bits if bit)


def _session_line(sess: dict[str, Any]) -> str:
    title = sess.get("title") or sess.get("id") or ""
    source = sess.get("source") or ""
    running = "running" if sess.get("running") else "ended"
    bits = [str(title), str(source), running]
    if sess.get("headless"):
        bits.append("headless")
    if sess.get("branch"):
        bits.append(str(sess["branch"]))
    if sess.get("worktree"):
        bits.append(str(sess["worktree"]))
    prs = sess.get("prs") or []
    if prs:
        bits.append(" ".join(f"PR #{n}" for n in prs))
    return "  ".join(bit for bit in bits if bit)


def _main_arc_line(arc: dict[str, Any]) -> str:
    filename = _filename(arc.get("spec"))
    status = str(arc.get("status") or "")
    left = ", ".join(str(item) for item in (arc.get("left") or []))
    parts = [filename, status]
    if arc.get("session_running"):
        parts.append("session running")
    if left:
        parts.append(left)
    return "  ".join(parts)


def render_lines(
    payload: dict,
    *,
    written_at: str | None,
    stale: bool,
    write_enabled: bool,
) -> list[str]:
    if not payload or not payload.get("day"):
        if not write_enabled:
            return ["daily write is off"]
        return ["no work-in-play page yet"]

    lines: list[str] = []
    if not write_enabled:
        lines.append("daily write is off")

    first = f"Work in play {payload['day']}"
    if written_at:
        first += f" written {written_at}"
    if stale:
        first += " STALE"
    lines.append(first)

    sources = payload.get("sources") or {}
    github_unread, github_reason = _source_unread(sources, "github")
    universe_unread, universe_reason = _source_unread(sources, "universe")
    if github_unread:
        lines.append(f"github UNREAD {github_reason}".rstrip())
    if universe_unread:
        lines.append(f"universe UNREAD {universe_reason}".rstrip())

    lines.append("Main arcs:")
    for arc in payload.get("main_arcs") or []:
        lines.append(_main_arc_line(arc))

    for arc in payload.get("arcs") or []:
        filename = _filename(arc.get("spec"))
        status = str(arc.get("status") or "")
        head = f"{filename}  {status}"
        if arc.get("session_running"):
            head += "  session running"
        lines.append(head)
        shared = arc.get("shared_with") or []
        if shared:
            names = ", ".join(_filename(path) for path in shared)
            lines.append(f"  shared with {names}")
        if github_unread:
            lines.append("  PRs UNREAD")
        else:
            for pr in arc.get("prs") or []:
                lines.append(f"  {_pr_line(pr)}")
        if universe_unread:
            lines.append("  sessions UNREAD")
        else:
            for sess in arc.get("sessions") or []:
                lines.append(f"  {_session_line(sess)}")
        done = arc.get("done") or []
        if done and not github_unread:
            lines.append("  done: " + ", ".join(f"PR #{n}" for n in done))
        left = arc.get("left") or []
        if left:
            lines.append("  left: " + ", ".join(str(item) for item in left))

    no_spec = payload.get("no_spec") or {}
    lines.append("no spec")
    if github_unread:
        lines.append("  PRs UNREAD")
    else:
        for pr in no_spec.get("prs") or []:
            lines.append(f"  {_pr_line(pr)}")
    if universe_unread:
        lines.append("  sessions UNREAD")
    else:
        for sess in no_spec.get("sessions") or []:
            lines.append(f"  {_session_line(sess)}")

    lines.append("sessions with no arc")
    if universe_unread:
        lines.append("  sessions UNREAD")
    else:
        for sess in payload.get("unmatched_sessions") or []:
            lines.append(f"  {_session_line(sess)}")

    for cut in payload.get("cuts") or []:
        name = cut.get("list") or ""
        left_out = cut.get("left_out")
        lines.append(f"cut: {name} left out {left_out}")

    return lines
