"""Plain lines for the daily work-in-play page."""
from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

WRITE_UNSEEN_NO_PAGE = (
    "this does not mean nothing is in play: the daily write is new, off or failing, "
    "and this read cannot see which. Hub's Work in play card says when it is off."
)
WRITE_UNSEEN_STALE = (
    "this page is not today's: today's write has not run yet, is off or is failing, "
    "and this read cannot see which. Hub's Work in play card says when it is off."
)

def _filename(spec: Any) -> str:
    text = str(spec or "")
    return text.rsplit("/", 1)[-1] if text else ""


def _parse_time(value: Any) -> datetime | None:
    if not value:
        return None
    if isinstance(value, datetime):
        if value.tzinfo is None:
            return value.replace(tzinfo=timezone.utc)
        return value
    try:
        return datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    except ValueError:
        return None


def _snapshot_age_now(built_at: Any, stored_age: Any, now: datetime) -> int | None:
    parsed = _parse_time(built_at)
    if parsed is not None:
        return max(0, int((now - parsed).total_seconds()))
    if stored_age is None:
        return None
    try:
        return int(stored_age)
    except (TypeError, ValueError):
        return None


def _source_unread(sources: dict[str, Any] | None, name: str) -> tuple[bool, str]:
    if not sources or name not in sources:
        return True, ""
    src = sources.get(name) or {}
    status = str(src.get("status") or "")
    if status == "ok":
        return False, ""
    return True, str(src.get("reason") or "")


def _pr_derived_left(item: Any) -> bool:
    text = str(item)
    return (
        text == "no PR yet"
        or text.startswith("open PR #")
        or text.startswith("draft PR #")
    )


def _visible_left(items: list[Any], *, github_unread: bool) -> list[str]:
    out: list[str] = []
    for item in items:
        if github_unread and _pr_derived_left(item):
            continue
        out.append(str(item))
    return out


def _pr_line(pr: dict[str, Any]) -> str:
    number = pr.get("number")
    title = pr.get("title") or ""
    state = pr.get("state") or ""
    bits = [f"PR #{number}", str(title), str(state)]
    merged_at = pr.get("merged_at")
    if merged_at:
        bits.append(str(merged_at)[:10])
    if pr.get("files_cut"):
        bits.append("file list cut, a spec may be missing")
    if pr.get("files_unread"):
        bits.append("file list unread, a spec may be missing")
    return "  ".join(bit for bit in bits if bit)


def _session_line(sess: dict[str, Any]) -> str:
    title = sess.get("title") or sess.get("id") or ""
    source = sess.get("source") or ""
    if sess.get("running_unknown"):
        running = "unknown"
    elif sess.get("running"):
        running = "running"
    else:
        running = "ended"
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


def _main_arc_line(
    arc: dict[str, Any],
    *,
    github_unread: bool,
    universe_unread: bool,
) -> str:
    filename = _filename(arc.get("spec"))
    parts = [filename]
    if github_unread:
        parts.append("PRs UNREAD")
    else:
        status = str(arc.get("status") or "")
        if status:
            parts.append(status)
    if arc.get("session_running"):
        parts.append("session running")
    if universe_unread:
        parts.append("sessions UNREAD")
    left = ", ".join(_visible_left(list(arc.get("left") or []), github_unread=github_unread))
    if left:
        parts.append(left)
    return "  ".join(parts)


def render_lines(
    payload: dict,
    *,
    written_at: str | None,
    stale: bool,
    write_enabled: bool | None,
    past_day: bool = False,
    now: datetime | None = None,
) -> list[str]:
    """write_enabled None means this reader cannot see Hub's switch. It never reads as on or off."""
    if not payload or not payload.get("day"):
        if write_enabled is False:
            return ["daily write is off"]
        if write_enabled is None:
            return ["no work-in-play page yet", WRITE_UNSEEN_NO_PAGE]
        return ["no work-in-play page yet"]

    lines: list[str] = []
    if write_enabled is False:
        lines.append("daily write is off")

    first = f"Work in play {payload['day']}"
    if written_at:
        first += f" written {written_at}"
    if stale:
        first += " STALE"
    elif past_day:
        first += " (a past day)"
    lines.append(first)
    if stale and write_enabled is None:
        lines.append(WRITE_UNSEEN_STALE)

    sources = payload.get("sources")
    github_unread, github_reason = _source_unread(sources, "github")
    universe_unread, universe_reason = _source_unread(sources, "universe")
    if github_unread:
        lines.append(f"github UNREAD {github_reason}".rstrip())
    if universe_unread:
        lines.append(f"universe UNREAD {universe_reason}".rstrip())
    else:
        universe = (sources or {}).get("universe") or {}
        built = universe.get("snapshot_built_at")
        age = _snapshot_age_now(built, universe.get("snapshot_age_seconds"), now or datetime.now(timezone.utc))
        if built:
            age_bit = f" {age} s old" if age is not None else ""
            lines.append(f"universe snapshot {built}{age_bit}")

    files_unread = payload.get("files_unread") or []
    if files_unread and not github_unread:
        lines.append(f"{len(files_unread)} PR file list(s) UNREAD, an arc may be missing a PR")

    lines.append("Main arcs:")
    for arc in payload.get("main_arcs") or []:
        lines.append(_main_arc_line(
            arc, github_unread=github_unread, universe_unread=universe_unread,
        ))

    for arc in payload.get("arcs") or []:
        filename = _filename(arc.get("spec"))
        head_parts = [filename]
        if not github_unread:
            status = str(arc.get("status") or "")
            if status:
                head_parts.append(status)
        if arc.get("session_running"):
            head_parts.append("session running")
        if universe_unread:
            head_parts.append("sessions UNREAD")
        lines.append("  ".join(head_parts))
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
        left = _visible_left(list(arc.get("left") or []), github_unread=github_unread)
        if left:
            lines.append("  left: " + ", ".join(left))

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
