"""Stage chat attachments into the FCC sandbox so Orion's own model can look at them.

Why a copy rather than a path into the attachment store:

The ``claude`` process for a unified turn runs in the **harness-governor**
container, and that container does not mount ``/mnt/orion-chat-attachments`` --
verified live 2026-08-15, it is not there at all. Only the Hub mounts both the
attachment store and the sandbox. So the Hub is the one process that can move
bytes from one to the other, and handing the governor a store path would produce
a file-not-found on the side that actually needs to read it.

Hub's mount of ``/mnt/orion-fcc`` stays read-only (issue #4358: Orion can write
``.git/config`` from the governor, so Hub must not run git there or write that
tree). The attachments directory is the same host folder, mounted in Hub at a
path that is not under ``/mnt/orion-fcc`` (``HUB_ATTACHMENT_STAGING_DIR``, the
shelf pattern). The path handed to the governor stays
``/mnt/orion-fcc/attachments/<correlation_id>/``. A production write is counted
only when that path is the same file Hub just wrote. A mount of a different
disk writes the bytes and reports nothing.

Why outside the repo checkout:

``orion/fcc/sandbox_sync.py`` manages ``<sandbox>/repo`` with git and will rescue
a dirty worktree onto a branch. Dropping turn images inside that checkout would
make every image-bearing turn look like uncommitted work and trip the rescue
path. Staging lands in ``<sandbox>/attachments/<correlation_id>/`` instead --
a sibling of ``repo`` that sync never touches.

Two kinds of attachment are staged. ``kind: "image"`` (the default) is a file a person chose to upload, read
from Hub's chat attachment store. ``kind: "percept"`` is a frame read over HTTP from orion-percept-store,
which keeps a frame one hour after its LAST post. A percept ref carries ``frames_expire_at``: past it the
frame is gone by design and staging answers "expired" from the ref without asking the store; before it a
missing frame is a fault and is logged as lost. A percept with no ``origin`` is a still of a game screen
(game company patch 3, ``source = "game_screen"``). ``origin: "daydream"`` is a picture Orion's painting
organ made (``source = "daydream"``). The prompt has its own sentence for each, and only a missing source
reads as something Juniper attached.

Reading from there works: claude-code resolves absolute paths outside the
project directory under the harness's permission mode, and its Read tool sniffs
image content rather than trusting the extension (both verified live
2026-08-15 -- a ``.bin`` file outside the workspace was read correctly as an
image by the chat lane).
"""

from __future__ import annotations

import hashlib
import logging
import os
import re
import shutil
import threading
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Iterable, Optional, Sequence

logger = logging.getLogger("orion.harness.attachment-staging")

_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")

# Mirrors the Hub attachment store's accepted set.
_MIME_SUFFIX = {
    "image/png": ".png",
    "image/jpeg": ".jpg",
    "image/webp": ".webp",
    "image/gif": ".gif",
}

GAME_SCREEN = "game_screen"          # StagedAttachment.source of a percept with no origin (a game still)
DAYDREAM = "daydream"                # StagedAttachment.source of a picture the painting organ made
# origin written on a ref whose own origin key the default-deny gate stripped. No
# sentence names it, so the prompt gives such a picture the neutral line: an unvouched
# claim of a painting is never relabelled a game screen (Orion's third review, question 2).
UNVOUCHED = "unvouched"
# Older than this, the prompt omits the number instead of quoting a huge age a ref could carry.
_MAX_PAINTED_MINUTES = 1_000_000
PERCEPT_FETCH_TIMEOUT_SEC = 10.0

DEFAULT_SANDBOX_ROOT = "/mnt/orion-fcc"
DEFAULT_STORE_DIR = "/mnt/orion-chat-attachments"
STAGING_DIRNAME = "attachments"
# Container path of Hub's writable attachments mount. Not under /mnt/orion-fcc.
HUB_STAGING_MOUNT = "/var/lib/orion/sandbox-attachments"
STAGING_DIR_ENV = "HUB_ATTACHMENT_STAGING_DIR"


@dataclass(frozen=True)
class StagedAttachment:
    path: str
    mime: str
    sha256: str
    filename: str | None = None
    source: str | None = None          # None: a person's upload; GAME_SCREEN: a game still; DAYDREAM: own painting
    painted_minutes_ago: int | None = None  # daydream only: minutes from painted_at to staging


def harness_attachment_fields(item: StagedAttachment) -> dict[str, Any]:
    """Fields Hub copies onto ``HarnessAttachmentV1``.

    One dict so a new field on a staged image cannot be dropped on the way to
    the governor, which is the process that tells Orion what the image is.
    """
    return {
        "path": item.path,
        "mime": item.mime,
        "sha256": item.sha256,
        "filename": item.filename,
        "source": item.source,
        "painted_minutes_ago": item.painted_minutes_ago,
    }


def _default_max_items() -> int:
    try:
        return int(os.environ.get("HUB_CHAT_ATTACHMENT_MAX_PER_TURN", "4") or 4)
    except (TypeError, ValueError):
        return 4


def sandbox_root() -> Path:
    return Path(os.environ.get("HARNESS_ATTACHMENT_SANDBOX_ROOT", DEFAULT_SANDBOX_ROOT))


def store_dir() -> Path:
    return Path(os.environ.get("HUB_CHAT_ATTACHMENT_DIR", DEFAULT_STORE_DIR))


def staging_dir_for(correlation_id: str, *, root: Path | None = None) -> Path:
    # correlation_id reaches us from a request payload, so it is sanitised before
    # it becomes a directory name -- it is the only caller-influenced path
    # component here.
    safe = re.sub(r"[^A-Za-z0-9_.-]", "_", str(correlation_id or "unknown"))[:64]
    # The substitution keeps "." and "-", so a correlation_id of exactly "." or
    # ".." survives it intact -- and ".." would make this return the sandbox
    # ROOT, which prune_staging() then rmtree's, taking the git-managed repo
    # checkout with it. Both call sites pass a uuid4 today; this is the guard
    # that keeps that an implementation detail rather than a load-bearing
    # assumption.
    if not safe or safe.strip(".") == "":
        safe = "unknown"
    return (root or sandbox_root()) / STAGING_DIRNAME / safe


def _write_root_reaches_sandbox(write_root: Path) -> bool:
    """True when a writable mount would let Hub write the sandbox tree.

    Issue #4358: the sandbox tree stays read-only in Hub. A staging dir inside
    it, or a parent of it, is not a place Hub may write.
    """
    try:
        sandbox = sandbox_root().resolve()
        resolved = write_root.resolve()
    except OSError:
        return True
    return resolved == sandbox or sandbox in resolved.parents or resolved in sandbox.parents


def staging_write_dir_for(
    correlation_id: str,
    *,
    root: Path | None = None,
    write_root: Path | None = None,
) -> Path | None:
    """Directory this process creates the file in, or None when staging must stop.

    ``write_root`` is the test seam for the split between the write and the
    path the governor is told. An explicit ``root`` with no ``write_root``
    writes where the governor is told to look. Unset ``HUB_ATTACHMENT_STAGING_DIR``
    does the same. A set value is accepted only when it is exactly
    ``HUB_STAGING_MOUNT`` and that directory exists. Any other set value
    stages nothing: a write to some other directory would still report the
    sandbox path, and the governor would Read a file that is not there.
    """
    reported = staging_dir_for(correlation_id, root=root)
    if write_root is not None:
        if not write_root.is_dir():
            logger.error("staging write root %s is not a directory", write_root)
            return None
        return write_root / reported.name
    if root is not None:
        return reported
    raw = os.environ.get(STAGING_DIR_ENV, "").strip()
    if not raw:
        return reported
    if raw != HUB_STAGING_MOUNT or not Path(raw).is_dir() or _write_root_reaches_sandbox(Path(raw)):
        logger.error(
            "%s=%s is not the attachments mount %s; refusing it",
            STAGING_DIR_ENV, raw, HUB_STAGING_MOUNT,
        )
        return None
    return Path(raw) / reported.name


def attachments_the_governor_can_open(attachments: Iterable[Any], *, correlation_id: str = "") -> list[Any]:
    """The attachments this process can open. The prompt must not name the rest.

    Hub's stat proves Hub's two mounts are one file. The governor is the
    process that Reads, and its sandbox mount can be a different disk. A
    missing path is logged and left out. The turn still runs.
    """
    kept: list[Any] = []
    for item in attachments:
        get = item.get if isinstance(item, dict) else (lambda k, d=None: getattr(item, k, d))
        path = str(get("path", "") or "").strip()
        if path and Path(path).is_file():
            kept.append(item)
            continue
        if path:
            logger.error("staged path missing path=%s corr=%s", path, correlation_id)
    return kept


def _governor_sees_written_file(reported: Path, written: Path) -> bool:
    """True when the path the governor is told is the file just written.

    Hub's read-only sandbox mount and the writable attachments mount are two
    container paths of one host directory. A missing path, or a different
    inode, means the governor would Read a file that is not the one Hub wrote.
    """
    try:
        seen = reported.stat()
        made = written.stat()
    except OSError:
        return False
    return seen.st_dev == made.st_dev and seen.st_ino == made.st_ino


def _safe_display_name(raw: Any) -> str | None:
    """Sanitise a client-declared filename before it can reach a prompt.

    This value is fully client-controlled -- the browser round-trips the ref --
    and ``describe_for_prompt`` interpolates it into the instruction block of a
    motor running under ``--permission-mode bypassPermissions``. Unbounded
    free text there is a prompt-injection surface, so: newlines collapsed,
    length capped, and anything exotic dropped.
    """
    text = str(raw or "").strip()
    if not text:
        return None
    text = re.sub(r"\s+", " ", text)
    text = re.sub(r"[^A-Za-z0-9 ._\-]", "", text)
    text = text.strip()[:64]
    return text or None


def _sniffed_mime(src_dir: Path, sha: str) -> str:
    """Read the store's own sniffed type, written beside the bytes.

    chat_attachments.py deliberately does not trust the declared Content-Type
    ("The declared MIME is not trusted") and records what the magic bytes
    actually say. Staging must use that answer, not the client's -- otherwise a
    payload claiming ``filename: "x.sh"`` lands real image bytes under a ``.sh``
    name inside the sandbox that Orion's own Bash tool can enumerate.
    """
    try:
        return (src_dir / f"{sha}.mime").read_text(encoding="utf-8").strip().lower()
    except OSError:
        return ""


def _suffix_for(mime: str) -> str:
    """Extension from the STORE-sniffed mime only. Never from client metadata."""
    return _MIME_SUFFIX.get(str(mime or "").strip().lower(), ".img")


def percept_store_url() -> str:
    return str(os.environ.get("PERCEPT_STORE_BASE_URL", "") or "").strip().rstrip("/")


def _percept_token() -> str:
    return str(os.environ.get("PERCEPT_STORE_TOKEN", "") or "").strip()


def fetch_percept(sha: str, *, base_url: str | None = None, timeout_sec: float = PERCEPT_FETCH_TIMEOUT_SEC) -> bytes | None:
    """The bytes of one percept from orion-percept-store, or None when the store answers 404 (gone or never
    there). Any other failure raises OSError. urllib: no new dependency in the harness package."""
    base = (base_url or percept_store_url()).rstrip("/")
    if not base:
        raise OSError("percept_store_unconfigured")
    req = urllib.request.Request(f"{base}/{sha}", method="GET")
    token = _percept_token()
    if token:
        req.add_header("X-Orion-Percept-Token", token)
    try:
        with urllib.request.urlopen(req, timeout=timeout_sec) as resp:  # noqa: S310 -- internal service URL
            return resp.read()
    except urllib.error.HTTPError as exc:
        if exc.code == 404:
            return None
        raise OSError(f"percept_http_{exc.code}") from exc


def _as_utc(value: Any) -> Optional[datetime]:
    if isinstance(value, datetime):
        return value if value.tzinfo else value.replace(tzinfo=timezone.utc)
    if isinstance(value, str) and value.strip():
        try:
            parsed = datetime.fromisoformat(value.strip().replace("Z", "+00:00"))
        except ValueError:
            return None
        return parsed if parsed.tzinfo else parsed.replace(tzinfo=timezone.utc)
    return None


def percept_state(expires_at: Any, now: Optional[datetime] = None) -> str:
    """``expired`` when the ref's ``frames_expire_at`` is past (the frame is gone by design: do not ask the
    store), ``live`` when it is in the future, ``unknown`` when the ref carries no readable time (ask the
    store; a 404 is then reported as lost)."""
    when = _as_utc(expires_at)
    if when is None:
        return "unknown"
    return "expired" if (now or datetime.now(timezone.utc)) >= when else "live"


def _percept_source(get: Callable[..., Any]) -> str:
    """``origin`` rides as a sibling key, not a field of ``AttachmentRefV1``.

    No origin keeps today's meaning: a game screen. A daydream ref says
    ``origin: "daydream"``. Anything else is copied through so the prompt can
    refuse to call it Juniper's upload.
    """
    origin = str(get("origin", "") or "").strip().lower()
    return origin or GAME_SCREEN


def _painted_minutes_ago(get: Callable[..., Any], now: Optional[datetime]) -> int | None:
    raw = get("painted_at", None)
    when = _as_utc(raw)
    if when is None:
        if raw not in (None, ""):
            logger.warning("daydream painted_at unreadable, age omitted: %r", str(raw)[:64])
        return None
    moment = now or datetime.now(timezone.utc)
    minutes = int((moment - when).total_seconds() // 60)
    # A future painted_at is a bad clock, not "just now". Zero is only a paint
    # in the last minute, which floor-divides to 0. Either way the omission is
    # logged, so a broken sender clock shows up instead of hiding as "no age".
    if minutes < 0 or minutes > _MAX_PAINTED_MINUTES:
        logger.warning("daydream painted_at out of range (%s minutes), age omitted", minutes)
        return None
    return minutes


# Keys only a server-side lane may set on an attachment ref. A browser or /api/chat
# client sends refs back to Hub, so without this any client could have an image
# introduced to Orion as their own painting.
CLIENT_FORBIDDEN_REF_KEYS = ("origin", "painted_at", "painted_minutes_ago")


def without_client_picture_origin(payload: Any) -> Any:
    """Return the payload with origin and painted_at removed from every attachment ref.

    A ref that carried a non-empty ``origin`` gets ``origin: UNVOUCHED`` in its place, so
    staging gives it the neutral line instead of calling it a game screen.

    The input dict is not mutated. Callers use ``refs_to_stage``, which applies this
    unless the turn's caller vouched for the origin.
    """
    if not isinstance(payload, dict):
        return payload
    raw = payload.get("attachments")
    if not isinstance(raw, list) or not raw:
        return payload
    cleaned: list[Any] = []
    dropped = 0
    for item in raw:
        if isinstance(item, dict) and any(k in item for k in CLIENT_FORBIDDEN_REF_KEYS):
            dropped += 1
            claimed = str(item.get("origin", "") or "").strip()
            item = {k: v for k, v in item.items() if k not in CLIENT_FORBIDDEN_REF_KEYS}
            if claimed:
                item["origin"] = UNVOUCHED
        cleaned.append(item)
    if not dropped:
        return payload
    logger.warning("client attachment ref carried a server-only origin key; removed on %s ref(s)", dropped)
    return {**payload, "attachments": cleaned}


def refs_to_stage(payload: Any, *, picture_origin_trusted: bool) -> list[Any]:
    """The attachment refs a unified turn stages. The one gate on picture origin.

    ``picture_origin_trusted`` is a keyword argument of the turn, set in code by a
    server lane (daydream outreach), never a payload key. Every other caller gets
    the default False, so a ref from a browser, /api/chat or any later entry point
    loses ``origin`` and ``painted_at`` before staging reads them. A new ingress
    that forgets to strip cannot claim a painting, because stripping is the default.
    """
    if not isinstance(payload, dict):
        return []
    source = payload if picture_origin_trusted else without_client_picture_origin(payload)
    raw = source.get("attachments") or []
    return list(raw) if isinstance(raw, list) else []


def _minutes_on_item(get: Callable[..., Any]) -> int | None:
    raw = get("painted_minutes_ago", None)
    if isinstance(raw, bool) or not isinstance(raw, (int, float)):
        return None
    if raw != raw or raw < 0 or raw > _MAX_PAINTED_MINUTES:  # NaN, negative, or a bomb
        return None
    return int(raw)


def _ago(minutes: int) -> str:
    if minutes == 0:
        return "just now"
    unit = "minute" if minutes == 1 else "minutes"
    return f"{minutes} {unit} ago"


def _stage_percept(get: Callable[..., Any], sha: str, write_dir: Path, reported_dir: Path,
                   correlation_id: str, fetch: Callable[[str], bytes | None],
                   now: Optional[datetime]) -> StagedAttachment | None:
    state = percept_state(get("frames_expire_at", None), now)
    if state == "expired":
        logger.info("percept %s expired by design (frames_expire_at passed) corr=%s", sha[:12], correlation_id)
        return None
    mime = str(get("mime", "") or "image/png").strip().lower()
    if mime not in _MIME_SUFFIX:
        mime = "image/png"
    name = f"{sha}{_suffix_for(mime)}"
    target = write_dir / name
    if not target.exists():
        data = fetch(sha)
        if data is None:
            # Before its time a missing frame is a fault, never "there was nothing to see".
            logger.error("percept %s lost: store has no frame before frames_expire_at corr=%s", sha[:12], correlation_id)
            return None
        write_dir.mkdir(parents=True, exist_ok=True)
        tmp = target.with_suffix(target.suffix + f".{os.getpid()}.part")
        tmp.write_bytes(data)
        tmp.replace(target)
    source = _percept_source(get)
    minutes = _painted_minutes_ago(get, now) if source == DAYDREAM else None
    return StagedAttachment(
        path=str(reported_dir / name), mime=mime, sha256=sha, filename=None,
        source=source, painted_minutes_ago=minutes,
    )


def stage_attachments(
    attachments: Sequence[Any],
    *,
    correlation_id: str,
    source_dir: Path | None = None,
    root: Path | None = None,
    write_root: Path | None = None,
    max_items: int | None = None,
    fetch: Callable[[str], bytes | None] | None = None,
    now: Optional[datetime] = None,
) -> list[StagedAttachment]:
    """Copy each attachment out of the store and into the sandbox.

    Bytes land in ``staging_write_dir_for``. The path on each result is
    ``staging_dir_for``: the path the governor opens. They are the same
    directory except in Hub, where the sandbox tree is read-only and the
    writable mount is a different container path of the same host directory.
    When neither ``root`` nor ``write_root`` is passed, a result is kept only
    if that governor path is the same file as the one just written.

    Accepts anything with ``sha256``/``mime``/``bytes``/``filename`` attributes
    (``AttachmentRefV1``) or the equivalent mapping keys.

    Best-effort per attachment: one unreadable image is logged and skipped
    rather than failing the turn. The caller decides what an empty result means
    -- and it should say something, because a turn that silently loses an image
    is exactly the failure this whole feature exists to prevent.
    """
    if not attachments:
        return []

    # Bounded because `attachments` arrives from a client payload: the browser
    # round-trips the refs, so a scripted caller could otherwise make one turn
    # stage an unbounded number of files into the sandbox.
    limit = max_items if max_items is not None else _default_max_items()
    if limit <= 0:
        # 0 is the intuitive way to say "no images"; treating it as unlimited
        # would remove the very bound the comment above claims to enforce.
        logger.warning("attachment staging disabled (max_items=%s) corr=%s", limit, correlation_id)
        return []
    if len(attachments) > limit:
        logger.warning(
            "turn carried %s attachments; staging only %s corr=%s",
            len(attachments), limit, correlation_id,
        )
        attachments = list(attachments)[:limit]

    src_dir = source_dir or store_dir()
    reported_dir = staging_dir_for(correlation_id, root=root)
    write_dir = staging_write_dir_for(correlation_id, root=root, write_root=write_root)
    if write_dir is None:
        logger.error("attachment staging refused corr=%s", correlation_id)
        return []
    staged: list[StagedAttachment] = []

    for item in attachments:
        get = item.get if isinstance(item, dict) else (lambda k, d=None: getattr(item, k, d))
        sha = str(get("sha256", "") or "").strip().lower()
        if not _SHA256_RE.match(sha):
            logger.warning("skipping attachment with non-hex sha256 corr=%s", correlation_id)
            continue
        if str(get("kind", "") or "").strip().lower() == "percept":
            try:
                item_staged = _stage_percept(
                    get, sha, write_dir, reported_dir, correlation_id, fetch or fetch_percept, now,
                )
            except OSError as exc:
                logger.warning("failed staging percept %s corr=%s: %s", sha[:12], correlation_id, exc)
                item_staged = None
            if item_staged is not None:
                staged.append(item_staged)
            continue
        filename = _safe_display_name(get("filename", None))

        source = src_dir / f"{sha}.bin"
        if not source.exists():
            logger.warning(
                "attachment %s missing from store at %s corr=%s", sha[:12], source, correlation_id
            )
            continue

        try:
            write_dir.mkdir(parents=True, exist_ok=True)
            mime = _sniffed_mime(src_dir, sha)
            name = f"{sha}{_suffix_for(mime)}"
            target = write_dir / name
            if not target.exists():
                # Copy to a temp name then rename, so a reader can never observe
                # a half-written image.
                tmp = target.with_suffix(target.suffix + f".{os.getpid()}.part")
                shutil.copyfile(source, tmp)
                tmp.replace(target)
            staged.append(
                StagedAttachment(
                    path=str(reported_dir / name),
                    mime=mime,
                    sha256=sha,
                    filename=str(filename) if filename else None,
                )
            )
        except OSError as exc:
            logger.warning("failed staging attachment %s corr=%s: %s", sha[:12], correlation_id, exc)

    # Tests pass root or write_root and assert a reported path that is not on
    # disk. Production calls pass neither, and Hub can stat the read-only
    # sandbox path. Drop a file the governor would not see.
    if root is None and write_root is None:
        kept: list[StagedAttachment] = []
        for item in staged:
            written = write_dir / Path(item.path).name
            if _governor_sees_written_file(Path(item.path), written):
                kept.append(item)
                continue
            logger.error(
                "governor path is not the staged file path=%s write=%s corr=%s",
                item.path, written, correlation_id,
            )
        staged = kept

    if staged:
        logger.info(
            "staged %s attachment(s) for corr=%s reported=%s write=%s",
            len(staged), correlation_id, reported_dir, write_dir,
        )
    return staged


def stage_picture_bytes(
    data: bytes, *, correlation_id: str, root: Path | None = None, write_root: Path | None = None,
) -> StagedAttachment | None:
    """Put one of Orion's own pictures into a running turn's folder. None: the turn could not read it there.

    The ``daydream_pictures`` tool calls this in the middle of a turn, so nothing here names the file in the
    prompt: the tool's answer carries the path. The caller has checked the hash.
    """
    from orion.reverie.visual_storage import sniff_image

    sniffed = sniff_image(data)
    write_dir = staging_write_dir_for(correlation_id, root=root, write_root=write_root)
    if sniffed is None or write_dir is None:
        logger.error("picture not staged corr=%s image=%s folder=%s", correlation_id, sniffed is not None, write_dir)
        return None
    sha, mime = hashlib.sha256(data).hexdigest(), sniffed[0]
    target = write_dir / f"{sha}{_suffix_for(mime)}"
    reported = staging_dir_for(correlation_id, root=root) / target.name
    try:
        write_dir.mkdir(parents=True, exist_ok=True)
        if not target.exists():
            # The thread is in the name: a read that Hub gave up on can still write while a second try does.
            tmp = target.with_suffix(target.suffix + f".{os.getpid()}.{threading.get_ident()}.part")
            tmp.write_bytes(data)
            tmp.replace(target)
    except OSError as exc:
        logger.warning("failed staging picture %s corr=%s: %s", sha[:12], correlation_id, exc)
        return None
    if root is None and write_root is None and not _governor_sees_written_file(reported, target):
        logger.error("governor path is not the staged file path=%s write=%s corr=%s", reported, target, correlation_id)
        return None
    return StagedAttachment(path=str(reported), mime=mime, sha256=sha, source=DAYDREAM)


def discard_staged_file(
    item: StagedAttachment, *, correlation_id: str, root: Path | None = None, write_root: Path | None = None,
) -> None:
    """Remove one staged file, and the turn's folder if that empties it. For a write that finished after its
    turn ended: the rest of the folder can still be in use by a run Hub stopped waiting for."""
    write_dir = staging_write_dir_for(correlation_id, root=root, write_root=write_root)
    if write_dir is None:
        return
    try:
        (write_dir / Path(item.path).name).unlink(missing_ok=True)
        write_dir.rmdir()
    except OSError as exc:
        logger.debug("staged file left corr=%s: %s", correlation_id, exc)


def prune_staging(
    correlation_id: str, *, root: Path | None = None, write_root: Path | None = None,
) -> None:
    """Drop a turn's staged images. Never raises -- cleanup must not fail a turn.

    ``ignore_errors=True`` keeps a cleanup problem from taking down a turn, but
    it also swallows the answer, so the result is checked afterwards and a
    survivor is logged. A prune that quietly does nothing would leak the sandbox
    a directory per turn with no signal that it was happening.
    """
    target = staging_write_dir_for(correlation_id, root=root, write_root=write_root)
    if target is None:
        logger.error("staging prune refused corr=%s", correlation_id)
        return
    try:
        shutil.rmtree(target, ignore_errors=True)
    except Exception as exc:  # noqa: BLE001
        logger.debug("staging prune raised corr=%s: %s", correlation_id, exc)
    if target.exists():
        logger.warning(
            "staging prune left %s in place corr=%s (permissions?)", target, correlation_id
        )


# Far past any turn: Hub stops waiting for the governor long before this, and a folder's time is its last write.
STAGING_MAX_AGE_SEC = 24 * 3600.0


def sweep_staging(
    *, max_age_sec: float = STAGING_MAX_AGE_SEC, root: Path | None = None, write_root: Path | None = None,
) -> int:
    """Remove the folders of turns that never completed: a timeout, a restart, a cancelled turn. prune_staging
    leaves those alone on purpose, because the governor may still be reading. Never raises. Returns how many went."""
    probe = staging_write_dir_for("sweep", root=root, write_root=write_root)
    if probe is None:
        return 0
    swept = 0
    try:
        cutoff = time.time() - max_age_sec
        for folder in list(probe.parent.iterdir()):
            try:
                if folder.is_symlink() or not folder.is_dir() or folder.stat().st_mtime >= cutoff:
                    continue
                shutil.rmtree(folder)
                swept += 1
            except OSError as exc:
                logger.warning("staging sweep left %s in place: %s", folder, exc)
    except OSError as exc:
        logger.debug("staging sweep could not list %s: %s", probe.parent, exc)
    if swept:
        logger.info("staging sweep removed %s folder(s) older than %.0f h", swept, max_age_sec / 3600)
    return swept


def _daydream_block(items: list[tuple[str, int | None]]) -> str:
    """One sentence for Orion's own painting. The age is omitted when we do not have it."""
    n = len(items)
    if n == 1:
        path, minutes = items[0]
        when = f" {_ago(minutes)}" if minutes is not None else ""
        head = (
            f"This is a picture your own painting organ made{when}. "
            "Any caption you saw was written by a vision host, not by you. "
            "Read it before you speak about it. "
            "If the Read does not show you the picture, say you could not see it."
        )
        return f"\n\n{head}\n- {path}"
    lines = []
    for path, minutes in items:
        age = f" ({_ago(minutes)})" if minutes is not None else ""
        lines.append(f"- {path}{age}")
    head = (
        f"These are {n} pictures your own painting organ made. "
        "Any caption you saw was written by a vision host, not by you. "
        "Read them before you speak about them. "
        "If the Read does not show you a picture, say you could not see it."
    )
    return f"\n\n{head}\n" + "\n".join(lines)


def _unnamed_block(paths: list[str]) -> str:
    """A source this build does not name. Never call it Juniper's upload."""
    n = len(paths)
    what = "An image is staged for this turn" if n == 1 else f"{n} images are staged for this turn"
    look = "it" if n == 1 else "them"
    where = "path" if n == 1 else "paths"
    return (
        f"\n\n{what}. Use your Read tool on the {where} below to look at {look} before you answer:\n"
        + "\n".join(paths)
    )


def describe_for_prompt(attachments: Iterable[Any]) -> str:
    """Render the prompt block that tells Orion the images exist and where.

    Without this the images sit on disk, perfectly readable, and nothing ever
    mentions them -- which is precisely how they were being dropped before.

    Only ``source is None`` is Juniper's upload. A game screen and a daydream
    each have their own sentence. Any other source gets a neutral line, so an
    old or unknown label is never introduced as something she attached.
    """
    uploads: list[str] = []
    frames: list[str] = []
    daydreams: list[tuple[str, int | None]] = []
    unnamed: list[str] = []
    for item in attachments:
        get = item.get if isinstance(item, dict) else (lambda k, d=None: getattr(item, k, d))
        path = str(get("path", "") or "").strip()
        if not path:
            continue
        source = get("source", None)
        if source == GAME_SCREEN:
            frames.append(f"- {path}")
        elif source == DAYDREAM:
            daydreams.append((path, _minutes_on_item(get)))
        elif source is None:
            name = get("filename", None)
            label = f" (sent as {name})" if name else ""
            uploads.append(f"- {path}{label}")
        else:
            unnamed.append(f"- {path}")
    out = ""
    if uploads:
        plural = "images" if len(uploads) > 1 else "an image"
        out += (
            f"\n\nJuniper attached {plural} to this message. Use your Read tool on "
            f"the path(s) below to look at {'them' if len(uploads) > 1 else 'it'} "
            f"before you answer -- you can see {'them' if len(uploads) > 1 else 'it'} "
            f"directly, so do not guess or ask for a description:\n" + "\n".join(uploads)
        )
    if frames:
        n = len(frames)
        what = (f"These are {n} frames of the game screen from the last 30 seconds, oldest first"
                if n > 1 else "This is 1 frame of the game screen from the last 30 seconds")
        out += (
            f"\n\n{what}. Use your Read tool on the path(s) below to look at "
            f"{'them' if n > 1 else 'it'} before you answer -- you can see {'them' if n > 1 else 'it'} directly:\n"
            + "\n".join(frames)
        )
    if daydreams:
        out += _daydream_block(daydreams)
    if unnamed:
        out += _unnamed_block(unnamed)
    return out
