"""One daydream painting, as a percept ref an outreach turn can stage.

The tick decides when a re-post is allowed. This module only resolves: a live
frame in the percept store, one re-post of the permanent reverie file, or no
picture. It never raises. Bytes stay in the stores; the ref is a pointer.

``origin``, ``frames_expire_at`` and ``painted_at`` ride as sibling keys on the
dict, the same way a game frame carries ``frames_expire_at``. They are not
fields of ``AttachmentRefV1`` (that model forbids extras).
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Callable, Optional

from orion.core.bus.bus_schemas import AttachmentRefV1

# The percept store keeps a frame one hour after its last post (retro_watch).
RETENTION_SEC = 3600.0
ORIGIN = "daydream"
BY = "endogenous_outreach"

# Appended to the compose prompt only when a ref is on that generate.
# Tells Orion what the picture is. Not a detector on anyone's words.
SEEING_NOTE = (
    "A picture is attached to this turn. It is a picture your own painting organ made. "
    "Any caption you were given was written by a vision host, not by you. "
    "Look at the picture before you speak about the daydream. "
    "If you cannot see it, say you could not see it and do not describe it. "
    "If you are choosing among topics and you do not pick the daydream, do not describe the picture."
)
# The second generate, after the pick is already the daydream.
ALREADY_CHOSEN_NOTE = (
    "You already chose the daydream. Write the message about that picture. "
    "Do not pick a different topic."
)

_SHA = re.compile(r"^[0-9a-f]{64}$")

_REPOSTED_SQL = """
SELECT 1
FROM endogenous_outreach_decisions
WHERE result_json->'attach'->>'state' = 'reposted'
  AND result_json->'attach'->>'sha256' = :sha
LIMIT 1
"""


@dataclass(frozen=True)
class FrameResolve:
    """What the tick can do with one sha.

    ``state`` is ``off`` (flag), ``live``, ``reposted``, ``repost_refused``,
    ``missing``, or ``faded``. ``faded`` means the file is still on disk and
    this call was told not to re-post; it is not written on a decision row.
    """

    state: str
    sha256: str = ""
    ref: Optional[dict] = None
    reposted_at: Optional[str] = None

    def decision(self, correlation_id: str) -> Optional[dict]:
        """The decision-row ``attach`` object, or None when nothing was resolved."""
        if self.state not in {"live", "reposted", "repost_refused", "missing"} or not self.sha256:
            return None
        row = {
            "sha256": self.sha256,
            "state": self.state,
            "by": BY,
            "correlation_id": str(correlation_id or ""),
        }
        if self.reposted_at:
            row["reposted_at"] = self.reposted_at
        return row

    def message(self) -> Optional[dict]:
        """``client_meta.attach``: sha and state only. No caption."""
        if self.state not in {"live", "reposted", "repost_refused", "missing"} or not self.sha256:
            return None
        return {"sha256": self.sha256, "state": self.state}


def sniff_mime(data: bytes) -> str:
    """Image type from magic bytes. Unknown bytes default to PNG (the painter's output)."""
    if data.startswith(b"\x89PNG\r\n\x1a\n"):
        return "image/png"
    if data.startswith(b"\xff\xd8\xff"):
        return "image/jpeg"
    if len(data) >= 12 and data.startswith(b"RIFF") and data[8:12] == b"WEBP":
        return "image/webp"
    if data.startswith(b"GIF87a") or data.startswith(b"GIF89a"):
        return "image/gif"
    return "image/png"


def _utc(now: datetime) -> datetime:
    if now.tzinfo is None:
        return now.replace(tzinfo=timezone.utc)
    return now.astimezone(timezone.utc)


def _ref(sha: str, data: bytes, age_sec: float, now: datetime, retention_sec: float,
         base: str, *, refreshed: bool) -> dict:
    age = max(0.0, float(age_sec))
    moment = _utc(now)
    painted = moment - timedelta(seconds=age)
    if refreshed or age >= retention_sec:
        expires = moment + timedelta(seconds=retention_sec)
    else:
        expires = painted + timedelta(seconds=retention_sec)
        if expires <= moment:
            expires = moment + timedelta(seconds=retention_sec)
    body = AttachmentRefV1(
        kind="percept",
        sha256=sha,
        mime=sniff_mime(data),
        bytes=len(data),
        source_url=f"{base}/{sha}",
    ).model_dump(mode="json")
    body["origin"] = ORIGIN
    body["frames_expire_at"] = expires.isoformat()
    body["painted_at"] = painted.isoformat()
    return body


def resolve_daydream_frame(
    *,
    sha256: str,
    age_sec: float,
    enabled: bool,
    now: datetime,
    percept_get: Callable[[str], Optional[bytes]],
    load_bytes: Callable[[str], Optional[bytes]],
    already_reposted: Callable[[str], bool],
    repost: Optional[Callable[[bytes], str]],
    base_url: str,
    retention_sec: float = RETENTION_SEC,
) -> FrameResolve:
    """One sha to one answer. Store errors become ``missing`` and do not re-post.

    ``repost`` None: a faded file is reported as ``faded`` and left where it is.
    A live GET never re-posts. An empty ``base_url`` fails closed: no ref, no post.
    """
    sha = str(sha256 or "").strip().lower()
    if not enabled:
        return FrameResolve(state="off", sha256=sha if _SHA.match(sha) else "")
    if not _SHA.match(sha):
        return FrameResolve(state="missing", sha256="")
    base = str(base_url or "").strip().rstrip("/")
    if not base:
        return FrameResolve(state="missing", sha256=sha)
    try:
        got = percept_get(sha)
    except Exception:  # noqa: BLE001 -- a store miss must not block the message
        return FrameResolve(state="missing", sha256=sha)
    if isinstance(got, (bytes, bytearray)) and len(got) > 0:
        return FrameResolve(
            state="live", sha256=sha,
            ref=_ref(sha, bytes(got), age_sec, now, retention_sec, base, refreshed=False),
        )
    try:
        if already_reposted(sha):
            return FrameResolve(state="repost_refused", sha256=sha)
    except Exception:  # noqa: BLE001 -- unknown cap: do not post
        return FrameResolve(state="missing", sha256=sha)
    try:
        blob = load_bytes(sha)
    except FileNotFoundError:
        blob = None
    except Exception:  # noqa: BLE001
        return FrameResolve(state="missing", sha256=sha)
    if not isinstance(blob, (bytes, bytearray)) or len(blob) == 0:
        return FrameResolve(state="missing", sha256=sha)
    data = bytes(blob)
    if repost is None:
        return FrameResolve(state="faded", sha256=sha)
    try:
        posted = str(repost(data) or "").strip().lower()
    except Exception:  # noqa: BLE001 -- the post failed; the cap stays unspent
        return FrameResolve(state="missing", sha256=sha)
    if posted != sha:
        return FrameResolve(state="missing", sha256=sha)
    when = _utc(now).isoformat()
    return FrameResolve(
        state="reposted", sha256=sha, reposted_at=when,
        ref=_ref(sha, data, age_sec, now, retention_sec, base, refreshed=True),
    )


def daydream_was_reposted(sha: str) -> bool:
    """True when a decision row already records a re-post of this sha.

    Raises when the log cannot be read. The resolver treats that as "do not
    post", so a dark database cannot start a second re-post loop.
    """
    from scripts.pg_engine import get_engine
    from sqlalchemy import text

    engine = get_engine()
    if engine is None:
        raise RuntimeError("outreach decision log unavailable")
    with engine.connect() as conn:
        row = conn.execute(text(_REPOSTED_SQL), {"sha": str(sha or "").strip().lower()}).first()
    return row is not None


@dataclass(frozen=True)
class FrameIO:
    percept_get: Callable[[str], Optional[bytes]]
    load_bytes: Callable[[str], Optional[bytes]]
    already_reposted: Callable[[str], bool]
    repost: Callable[[bytes], str]
    base_url: str


def live_frame_io() -> FrameIO:
    """The Hub's real stores. Called from the outreach tick, not from tests."""
    from orion.harness.attachment_staging import fetch_percept
    from orion.reverie.visual_storage import load_visual_artifact
    from scripts.retro_watch import post_percept
    from scripts.settings import settings

    base = str(getattr(settings, "PERCEPT_STORE_BASE_URL", "") or "")
    timeout = float(getattr(settings, "PERCEPT_STORE_TIMEOUT_SEC", 10.0) or 10.0)
    token = str(getattr(settings, "PERCEPT_STORE_TOKEN", "") or "")
    store = str(getattr(settings, "REVERIE_VISUAL_STORAGE_DIR", "") or "")

    def percept_get(sha: str) -> Optional[bytes]:
        return fetch_percept(sha, base_url=base, timeout_sec=timeout)

    def load_bytes(sha: str) -> Optional[bytes]:
        if not store:
            return None
        try:
            return load_visual_artifact(sha, base_dir=store)
        except FileNotFoundError:
            return None

    def repost(data: bytes) -> str:
        return post_percept(data, base_url=base, token=token, timeout_sec=timeout)

    return FrameIO(percept_get, load_bytes, daydream_was_reposted, repost, base)
